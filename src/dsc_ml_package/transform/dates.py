"""Date/time feature engineering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..schema import infer_schema, resolve_columns, to_datetime

PARTS = ("year", "quarter", "month", "week", "day", "dayofweek", "dayofyear", "hour", "minute",
         "is_weekend", "is_month_start", "is_month_end")
CYCLE = {"month": 12, "quarter": 4, "week": 53, "day": 31, "dayofweek": 7, "dayofyear": 366, "hour": 24, "minute": 60}
UNITS = {"D": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0, "W": 604800.0}


def _part(d: pd.Series, part: str) -> pd.Series:
    if part == "week":
        return d.dt.isocalendar().week.astype(float)
    if part == "is_weekend":
        return (d.dt.dayofweek >= 5).astype(float).where(d.notna())
    if part in ("is_month_start", "is_month_end"):
        return getattr(d.dt, part).astype(float).where(d.notna())
    return getattr(d.dt, part).astype(float)


@register_component("date_parts", "transformer")
class DateParts(DSCTransformer):
    """Expand date columns into parts, cyclical sin/cos, elapsed time and holiday flags.

    ``elapsed_from``: None | "fit_date" (stored at fit) | "today" (at transform) |
    a column name | an ISO date.
    """

    def __init__(
        self,
        columns: Any = None,
        parts: tuple = ("year", "month", "day", "dayofweek"),
        cyclical: bool = True,
        elapsed_from: Any = None,
        elapsed_unit: str = "D",
        holidays: str | None = None,
        drop_original: bool = True,
        date_parse_ratio: float = 0.9,
    ):
        self.columns = columns
        self.parts = parts
        self.cyclical = cyclical
        self.elapsed_from = elapsed_from
        self.elapsed_unit = elapsed_unit
        self.holidays = holidays
        self.drop_original = drop_original
        self.date_parse_ratio = date_parse_ratio

    def _fit(self, X, y=None):
        bad = [p for p in self.parts if p not in PARTS]
        if bad:
            raise ValueError(f"Unknown date parts {bad}. Use {PARTS}")
        if self.columns is None:
            schema = infer_schema(X, date_parse_ratio=self.date_parse_ratio)
            self.columns_ = schema.columns("datetime")
        else:
            self.columns_ = resolve_columns(X, self.columns)
        self.reference_ = pd.Timestamp.now().normalize() if self.elapsed_from == "fit_date" else None
        self.holiday_calendar_ = None
        if self.holidays:
            from ..core.deps import require

            hol = require("holidays", "holiday features")
            self.holiday_calendar_ = hol.country_holidays(self.holidays)

    def _reference(self, X: pd.DataFrame) -> Any:
        ref = self.elapsed_from
        if ref is None:
            return None
        if ref == "fit_date":
            return self.reference_
        if ref == "today":
            return pd.Timestamp.now().normalize()
        if ref in X.columns:
            return to_datetime(X[ref])
        return pd.Timestamp(ref)

    def _transform(self, X):
        X = X.copy()
        ref = self._reference(X)
        for c in self.columns_:
            if c not in X.columns:
                continue
            d = to_datetime(X[c])
            for p in self.parts:
                v = _part(d, p)
                X[f"{c}_{p}"] = v
                if self.cyclical and p in CYCLE:
                    X[f"{c}_{p}_sin"] = np.sin(2 * np.pi * v / CYCLE[p])
                    X[f"{c}_{p}_cos"] = np.cos(2 * np.pi * v / CYCLE[p])
            if ref is not None:
                X[f"{c}_elapsed"] = (ref - d).dt.total_seconds() / UNITS.get(self.elapsed_unit, 86400.0) \
                    if isinstance(ref, pd.Series) or isinstance(ref, pd.Timestamp) else np.nan
            if self.holiday_calendar_ is not None:
                cal = self.holiday_calendar_
                X[f"{c}_is_holiday"] = d.map(lambda v, cal=cal: np.nan if pd.isna(v) else float(v.date() in cal))
            if self.drop_original:
                X = X.drop(columns=[c])
        return X


@register_component("date_diff", "transformer")
class DateDiff(DSCTransformer):
    """Durations between pairs of date columns: ``pairs=[[end, start], ...]`` in ``unit``."""

    def __init__(self, pairs: list | None = None, unit: str = "D"):
        self.pairs = pairs
        self.unit = unit

    def _fit(self, X, y=None):
        self.pairs_ = [tuple(p) for p in (self.pairs or []) if p[0] in X.columns and p[1] in X.columns]

    def _transform(self, X):
        X = X.copy()
        for a, b in self.pairs_:
            if a in X.columns and b in X.columns:
                X[f"{a}_minus_{b}"] = (to_datetime(X[a]) - to_datetime(X[b])).dt.total_seconds() / UNITS.get(self.unit, 86400.0)
        return X
