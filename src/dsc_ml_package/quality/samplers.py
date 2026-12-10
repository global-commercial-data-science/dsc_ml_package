"""Row-level data-quality steps (samplers). They run during fit only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import DSCSampler
from ..core.catalog import register_component
from ..schema import is_numeric, resolve_columns


@register_component("drop_sparse_rows", "sampler")
class DropSparseRows(DSCSampler):
    """Drop rows whose share of missing values exceeds ``max_missing``."""

    def __init__(self, max_missing: float = 0.5, columns: Any = None):
        self.max_missing = max_missing
        self.columns = columns

    def _keep_mask(self, X, y):
        cols = resolve_columns(X, self.columns)
        if not cols:
            return np.ones(len(X), bool)
        return (X[cols].isna().mean(axis=1) <= self.max_missing).to_numpy()


@register_component("drop_duplicates", "sampler")
class DropDuplicates(DSCSampler):
    """Drop duplicate rows (optionally on a subset of columns)."""

    def __init__(self, subset: Any = None, keep: str = "first"):
        self.subset = subset
        self.keep = keep

    def _keep_mask(self, X, y):
        subset = resolve_columns(X, self.subset) if self.subset is not None else None
        return (~X.duplicated(subset=subset, keep=self.keep)).to_numpy()


@register_component("drop_missing_target", "sampler")
class DropMissingTarget(DSCSampler):
    """Drop rows whose target is missing (always applied for supervised tasks)."""

    def _keep_mask(self, X, y):
        if y is None:
            return np.ones(len(X), bool)
        if isinstance(y, pd.DataFrame):
            return y.notna().all(axis=1).to_numpy()
        return pd.notna(pd.Series(np.asarray(y, dtype=object))).to_numpy()


def _column_outlier_flags(x: pd.Series, method: str, factor: float) -> np.ndarray:
    v = x.astype(float)
    if method == "iqr":
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        iqr = q3 - q1
        return ((v < q1 - factor * iqr) | (v > q3 + factor * iqr)).to_numpy()
    if method == "zscore":
        sd = v.std()
        return (((v - v.mean()).abs() / sd) > factor).to_numpy() if sd and sd > 0 else np.zeros(len(v), bool)
    if method == "mad":
        med = v.median()
        mad = (v - med).abs().median() * 1.4826
        return (((v - med).abs() / mad) > factor).to_numpy() if mad and mad > 0 else np.zeros(len(v), bool)
    raise ValueError(f"Unknown outlier method '{method}'")


@register_component("outlier_rows", "sampler")
class OutlierRows(DSCSampler):
    """Remove outlier rows: ``iqr`` | ``zscore`` | ``mad`` (per column) or ``isolation_forest`` | ``lof`` (multivariate)."""

    def __init__(
        self,
        method: str = "iqr",
        factor: float = 3.0,
        contamination: Any = "auto",
        min_flagged_columns: int = 1,
        columns: Any = None,
        random_state: int = 0,
    ):
        self.method = method
        self.factor = factor
        self.contamination = contamination
        self.min_flagged_columns = min_flagged_columns
        self.columns = columns
        self.random_state = random_state

    def _keep_mask(self, X, y):
        cols = [c for c in resolve_columns(X, self.columns) if is_numeric(X[c])]
        if not cols:
            return np.ones(len(X), bool)
        if self.method in ("isolation_forest", "lof"):
            from sklearn.ensemble import IsolationForest
            from sklearn.neighbors import LocalOutlierFactor

            data = X[cols].astype(float)
            data = data.fillna(data.median())
            if self.method == "isolation_forest":
                pred = IsolationForest(contamination=self.contamination, random_state=self.random_state).fit_predict(data)
            else:
                pred = LocalOutlierFactor(contamination=self.contamination).fit_predict(data)
            return pred == 1
        flags = np.zeros(len(X), dtype=int)
        for c in cols:
            flags += _column_outlier_flags(X[c], self.method, self.factor).astype(int)
        return flags < self.min_flagged_columns


@register_component("filter_rows", "sampler")
class FilterRows(DSCSampler):
    """Keep rows matching a pandas ``query`` string, e.g. ``"VehOdo > 0"``."""

    def __init__(self, query: str = ""):
        self.query = query

    def _keep_mask(self, X, y):
        if not self.query:
            return np.ones(len(X), bool)
        keep = X.eval(self.query)
        return np.asarray(keep, dtype=bool)


@register_component("sample_rows", "sampler")
class SampleRows(DSCSampler):
    """Down-sample training rows (``n`` or ``frac``), stratified on the target when it is categorical."""

    def __init__(self, n: int | None = None, frac: float | None = None, stratify: bool = True, random_state: int = 0):
        self.n = n
        self.frac = frac
        self.stratify = stratify
        self.random_state = random_state

    def _keep_mask(self, X, y):
        n_rows = len(X)
        target = self.n if self.n is not None else int(round((self.frac or 1.0) * n_rows))
        if target >= n_rows:
            return np.ones(n_rows, bool)
        rng = np.random.default_rng(self.random_state)
        mask = np.zeros(n_rows, bool)
        ys = None if y is None or isinstance(y, pd.DataFrame) else pd.Series(np.asarray(y))
        if self.stratify and ys is not None and ys.nunique() <= 50:
            for _, idx in ys.groupby(ys).groups.items():
                idx = np.asarray(list(idx))
                k = max(1, int(round(len(idx) * target / n_rows)))
                mask[rng.choice(idx, size=min(k, len(idx)), replace=False)] = True
        else:
            mask[rng.choice(n_rows, size=target, replace=False)] = True
        return mask
