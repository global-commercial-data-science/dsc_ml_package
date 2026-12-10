"""Missing-value imputation with optional missing-indicator columns."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..schema import ensure_list, is_numeric, resolve_columns

NUMERIC_ONLY = {"mean", "median", "knn", "iterative", "group"}
STRATEGIES = ("mean", "median", "most_frequent", "constant", "knn", "iterative", "group", "ffill", "bfill", "random_sample")


def _is_nan(v: Any) -> bool:
    try:
        return v is None or bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def _mode(s: pd.Series) -> Any:
    m = s.dropna().mode()
    return m.iloc[0] if not m.empty else np.nan


@register_component("impute", "transformer")
class Impute(DSCTransformer):
    """Fill missing values.

    ``strategy``: mean | median | most_frequent | constant | knn | iterative |
    group | ffill | bfill | random_sample. ``add_indicator``: True | False |
    "auto" (adds ``<col>__missing`` when the training share missing >= ``indicator_min_missing``).
    """

    def __init__(
        self,
        strategy: str = "median",
        columns: Any = None,
        add_indicator: Any = "auto",
        indicator_min_missing: float = 0.05,
        fill_value: Any = None,
        n_neighbors: int = 5,
        max_iter: int = 10,
        by: Any = None,
        stat: str = "median",
        order_by: Any = None,
        group_by: Any = None,
        random_state: int = 0,
    ):
        self.strategy = strategy
        self.columns = columns
        self.add_indicator = add_indicator
        self.indicator_min_missing = indicator_min_missing
        self.fill_value = fill_value
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.by = by
        self.stat = stat
        self.order_by = order_by
        self.group_by = group_by
        self.random_state = random_state

    def _fit(self, X, y=None):
        if self.strategy not in STRATEGIES:
            raise ValueError(f"Unknown impute strategy '{self.strategy}'. Use one of {STRATEGIES}")
        cols = resolve_columns(X, self.columns)
        if self.strategy in NUMERIC_ONLY:
            cols = [c for c in cols if is_numeric(X[c])]
        self.columns_ = cols
        share = X[cols].isna().mean() if cols else pd.Series(dtype=float)
        if self.add_indicator is True:
            self.indicator_columns_ = [c for c in cols if share[c] > 0]
        elif self.add_indicator == "auto":
            self.indicator_columns_ = [c for c in cols if share[c] >= self.indicator_min_missing]
        else:
            self.indicator_columns_ = []
        # fallbacks used for anything a strategy leaves missing
        self.fallback_ = {c: (X[c].median() if is_numeric(X[c]) else _mode(X[c])) for c in cols}
        for c, v in self.fallback_.items():
            if _is_nan(v):
                self.fallback_[c] = 0.0 if is_numeric(X[c]) else "__missing__"
        s = self.strategy
        self.fill_values_ = {}
        self.model_ = None
        if s in ("mean", "median"):
            self.fill_values_ = {c: getattr(X[c], s)() for c in cols}
        elif s == "most_frequent":
            self.fill_values_ = {c: _mode(X[c]) for c in cols}
        elif s == "constant":
            self.fill_values_ = {
                c: self.fill_value if self.fill_value is not None else (0.0 if is_numeric(X[c]) else "__missing__")
                for c in cols
            }
        elif s in ("knn", "iterative") and cols:
            if s == "knn":
                from sklearn.impute import KNNImputer

                self.model_ = KNNImputer(n_neighbors=self.n_neighbors, keep_empty_features=True)
            else:
                from sklearn.experimental import enable_iterative_imputer  # noqa: F401
                from sklearn.impute import IterativeImputer

                self.model_ = IterativeImputer(max_iter=self.max_iter, random_state=self.random_state,
                                               keep_empty_features=True)
            self.model_.fit(X[cols].to_numpy(dtype=float, copy=True))
        elif s == "group":
            by = [b for b in ensure_list(self.by) if b in X.columns]
            if not by:
                raise ValueError("strategy='group' needs by=<column(s)>")
            self.by_ = by
            self.group_stats_ = X.groupby(by, dropna=False)[[c for c in cols if c not in by]].agg(self.stat)
        elif s == "random_sample":
            self.pool_ = {c: X[c].dropna().to_numpy() for c in cols}

    def _transform(self, X):
        X = X.copy()
        cols = [c for c in self.columns_ if c in X.columns]
        indicators = {f"{c}__missing": X[c].isna().astype(int) for c in self.indicator_columns_ if c in X.columns}
        s = self.strategy
        for c in cols:
            if X[c].dtype.name == "category":
                X[c] = X[c].astype(object)
        if s in ("mean", "median", "most_frequent", "constant"):
            for c in cols:
                X[c] = X[c].fillna(self.fill_values_[c]) if not _is_nan(self.fill_values_[c]) else X[c]
        elif s in ("knn", "iterative") and self.model_ is not None and cols == self.columns_:
            X[cols] = self.model_.transform(X[cols].to_numpy(dtype=float, copy=True))
        elif s == "group":
            targets = [c for c in cols if c in self.group_stats_.columns]
            if targets:
                key = X[self.by_]
                looked = key.merge(self.group_stats_[targets], left_on=self.by_, right_index=True, how="left")
                for c in targets:
                    X[c] = X[c].fillna(pd.Series(looked[c].to_numpy(), index=X.index))
        elif s in ("ffill", "bfill"):
            order = ensure_list(self.order_by)
            groups = ensure_list(self.group_by)
            frame = X.sort_values(order) if order else X
            filled = (frame.groupby(groups)[cols] if groups else frame[cols])
            filled = filled.ffill() if s == "ffill" else filled.bfill()
            X[cols] = filled.reindex(X.index)
        elif s == "random_sample":
            rng = np.random.default_rng(self.random_state)
            for c in cols:
                miss = X[c].isna()
                pool = self.pool_.get(c, np.array([]))
                if miss.any() and len(pool):
                    X.loc[miss, c] = rng.choice(pool, size=int(miss.sum()))
        for c in cols:  # anything still missing
            if X[c].isna().any():
                X[c] = X[c].fillna(self.fallback_[c])
        for name, ind in indicators.items():
            X[name] = ind
        return X
