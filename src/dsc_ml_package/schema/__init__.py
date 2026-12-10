"""Semantic column typing and column selectors.

Types: numeric, categorical, ordinal, boolean, datetime, text, id, ignore.
``text`` (free text) is detected so it can be dropped: text and image modelling
are out of scope for this package.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

SEMANTIC_TYPES = ("numeric", "categorical", "ordinal", "boolean", "datetime", "text", "id", "ignore")
DEFAULT_ID_PATTERN = r"(?i)(^id$|_id$|^id_|refid|uuid|guid|^key$)"
_DATE_LIKE = re.compile(r"^\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})")

__all__ = [
    "SEMANTIC_TYPES",
    "ColumnInfo",
    "Schema",
    "infer_schema",
    "resolve_columns",
    "is_numeric",
    "is_datetime",
    "is_categorical_like",
    "to_datetime",
]


@dataclass
class ColumnInfo:
    name: Any
    type: str
    order: list | None = None
    reason: str = ""


class Schema(dict):
    """``{column: ColumnInfo}`` with helpers."""

    def columns(self, *types: str) -> list:
        return [c for c, info in self.items() if info.type in types]

    def to_dict(self) -> dict:
        return {str(c): {"type": i.type, **({"order": i.order} if i.order else {}), "reason": i.reason} for c, i in self.items()}

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([{"column": c, "type": i.type, "reason": i.reason} for c, i in self.items()])


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def is_datetime(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def is_categorical_like(s: pd.Series) -> bool:
    return not is_numeric(s) and not is_datetime(s)


def to_datetime(s: pd.Series) -> pd.Series:
    if is_datetime(s):
        out = s
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                out = pd.to_datetime(s, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                out = pd.to_datetime(s, errors="coerce")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_convert("UTC").dt.tz_localize(None)
    return out


def _looks_like_dates(s: pd.Series, ratio: float) -> bool:
    sample = s.dropna().astype(str).head(200)
    if sample.empty:
        return False
    if sample.map(lambda v: bool(_DATE_LIKE.match(v))).mean() < ratio:
        return False
    return to_datetime(sample).notna().mean() >= ratio


def _parse_override(v: Any) -> tuple[str, list | None]:
    if isinstance(v, str):
        t, order = v, None
    elif isinstance(v, dict):
        t, order = v.get("type"), v.get("order")
    else:
        raise ValueError(f"Invalid schema override {v!r}")
    if t not in SEMANTIC_TYPES:
        raise ValueError(f"Unknown semantic type '{t}'. Use one of {SEMANTIC_TYPES}")
    if t == "ordinal" and not order:
        raise ValueError("ordinal columns need an 'order' list")
    return t, order


def infer_schema(
    df: pd.DataFrame,
    overrides: dict | None = None,
    *,
    unique_ratio: float = 0.95,
    id_patterns: str | None = DEFAULT_ID_PATTERN,
    date_parse_ratio: float = 0.9,
    text_min_tokens: float = 5,
    max_numeric_levels: int = 0,
    min_rows_for_id: int = 20,
) -> Schema:
    """Assign a semantic type to each column. ``overrides`` (``{col: type | {type, order}}``) always win."""
    overrides = dict(overrides or {})
    schema = Schema()
    n = len(df)
    id_re = re.compile(id_patterns) if id_patterns else None
    for col in df.columns:
        if col in overrides:
            t, order = _parse_override(overrides[col])
            schema[col] = ColumnInfo(col, t, order, "override")
            continue
        s = df[col]
        non_null = s.dropna()
        if non_null.empty:
            schema[col] = ColumnInfo(col, "ignore", reason="all missing")
            continue
        nunique = non_null.nunique()
        ratio = nunique / max(len(non_null), 1)
        name_is_id = bool(id_re and id_re.search(str(col)))
        if is_datetime(s):
            schema[col] = ColumnInfo(col, "datetime", reason="datetime dtype")
        elif pd.api.types.is_bool_dtype(s) or nunique == 2:
            schema[col] = ColumnInfo(col, "boolean", reason="2 distinct values")
        elif is_numeric(s):
            integer = pd.api.types.is_integer_dtype(s) or bool(np.all(np.mod(non_null.astype(float), 1) == 0))
            if name_is_id and integer:
                schema[col] = ColumnInfo(col, "id", reason="name pattern")
            elif integer and n >= min_rows_for_id and ratio >= unique_ratio and non_null.is_monotonic_increasing:
                schema[col] = ColumnInfo(col, "id", reason=f"monotonic, unique ratio {ratio:.2f}")
            elif max_numeric_levels and nunique <= max_numeric_levels:
                schema[col] = ColumnInfo(col, "categorical", reason=f"{nunique} numeric levels")
            else:
                schema[col] = ColumnInfo(col, "numeric", reason="numeric dtype")
        else:
            str_vals = non_null.astype(str)
            tokens = str_vals.str.split().str.len().mean()
            if _looks_like_dates(s, date_parse_ratio):
                schema[col] = ColumnInfo(col, "datetime", reason="parseable dates")
            elif name_is_id:
                schema[col] = ColumnInfo(col, "id", reason="name pattern")
            elif tokens >= text_min_tokens:
                schema[col] = ColumnInfo(col, "text", reason=f"free text ({tokens:.1f} tokens avg); out of scope, dropped")
            elif n >= min_rows_for_id and ratio >= unique_ratio:
                schema[col] = ColumnInfo(col, "id", reason=f"unique ratio {ratio:.2f}")
            else:
                schema[col] = ColumnInfo(col, "categorical", reason="string values")
    return schema


def resolve_columns(X: pd.DataFrame, selector: Any = None, schema: Schema | None = None, **schema_kw: Any) -> list:
    """Resolve a selector to concrete column names.

    ``None`` -> all columns; ``"re:<regex>"``; ``"type:<semantic type>"`` or a bare
    semantic type (``"numeric"``); a column name; or a list of any of these.
    Unknown names are ignored so fitted steps tolerate dropped columns.
    """
    cols = list(X.columns)
    if selector is None:
        return cols
    if isinstance(selector, (list, tuple, set, pd.Index, np.ndarray)):
        out: list = []
        for s in selector:
            for c in resolve_columns(X, s, schema, **schema_kw):
                if c not in out:
                    out.append(c)
        return out
    if isinstance(selector, str):
        if selector.startswith("re:"):
            rx = re.compile(selector[3:])
            return [c for c in cols if rx.search(str(c))]
        typ = selector[5:] if selector.startswith("type:") else selector
        if typ in SEMANTIC_TYPES and selector not in cols:
            if typ == "numeric" and schema is None:
                return [c for c in cols if is_numeric(X[c])]
            if typ == "categorical" and schema is None:
                return [c for c in cols if is_categorical_like(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
            if typ == "datetime" and schema is None:
                return [c for c in cols if is_datetime(X[c])]
            schema = schema if schema is not None else infer_schema(X, **schema_kw)
            return [c for c in schema.columns(typ) if c in cols]
    return [selector] if selector in cols else []


def ensure_list(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def unique(items: Iterable) -> list:
    out: list = []
    for i in items:
        if i not in out:
            out.append(i)
    return out
