"""Inference input guard.

Samplers do not run at inference, so row-quality rules learned in training are
applied to incoming rows here, with an explicit policy per rule:

* ``on_sparse_row``:      score | flag | reject
* ``on_unseen_category``: score | flag
* ``on_out_of_range``:    score | flag | clip
* ``on_schema_mismatch``: reject (raise) | score (missing columns become NaN)

``GuardedModel`` wraps a fitted inference pipeline. Rejected rows get a NaN
prediction; ``quality_flags(X)`` returns the per-row reason codes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ..core.base import to_frame
from ..schema import is_categorical_like, is_numeric

FLAG_SPARSE = "SPARSE_ROW"
FLAG_UNSEEN = "UNSEEN_CATEGORY"
FLAG_RANGE = "OUT_OF_RANGE"
FLAG_SCHEMA = "MISSING_COLUMNS"


class SchemaMismatchError(ValueError):
    pass


class InputGuard(BaseEstimator):
    """Learns training-time ranges/categories and checks incoming rows."""

    def __init__(
        self,
        max_missing: float = 0.5,
        on_sparse_row: str = "score",
        on_unseen_category: str = "score",
        on_out_of_range: str = "score",
        on_schema_mismatch: str = "reject",
        range_tolerance: float = 0.0,
        max_tracked_categories: int = 1000,
    ):
        self.max_missing = max_missing
        self.on_sparse_row = on_sparse_row
        self.on_unseen_category = on_unseen_category
        self.on_out_of_range = on_out_of_range
        self.on_schema_mismatch = on_schema_mismatch
        self.range_tolerance = range_tolerance
        self.max_tracked_categories = max_tracked_categories

    def fit(self, X: Any, y: Any = None) -> InputGuard:
        X = to_frame(X)
        self.columns_ = list(X.columns)
        self.ranges_ = {}
        self.categories_ = {}
        for c in X.columns:
            s = X[c]
            if is_numeric(s) and s.notna().any():
                lo, hi = float(s.min()), float(s.max())
                pad = (hi - lo) * self.range_tolerance
                self.ranges_[c] = (lo - pad, hi + pad)
            elif is_categorical_like(s):
                vals = s.dropna().astype(str).unique()
                if len(vals) <= self.max_tracked_categories:
                    self.categories_[c] = set(vals)
        return self

    def check(self, X: Any) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
        """Return ``(X_checked, flags, reject_mask)``."""
        X = to_frame(X).copy()
        missing = [c for c in self.columns_ if c not in X.columns]
        flags = pd.Series([""] * len(X), index=X.index, dtype=object)
        if missing:
            if self.on_schema_mismatch == "reject":
                raise SchemaMismatchError(f"Input is missing columns: {missing}")
            for c in missing:
                X[c] = np.nan
            flags[:] = FLAG_SCHEMA
        X = X[self.columns_]
        reject = np.zeros(len(X), bool)

        def add(mask: np.ndarray, code: str) -> None:
            idx = X.index[mask]
            flags.loc[idx] = flags.loc[idx].map(lambda f: f"{f}|{code}" if f else code)

        sparse = (X.isna().mean(axis=1) > self.max_missing).to_numpy()
        if self.on_sparse_row != "score" and sparse.any():
            add(sparse, FLAG_SPARSE)
            if self.on_sparse_row == "reject":
                reject |= sparse
        if self.on_unseen_category != "score":
            unseen = np.zeros(len(X), bool)
            for c, cats in self.categories_.items():
                s = X[c]
                unseen |= (s.notna() & ~s.astype(str).isin(cats)).to_numpy()
            if unseen.any():
                add(unseen, FLAG_UNSEEN)
        if self.on_out_of_range != "score":
            oor = np.zeros(len(X), bool)
            for c, (lo, hi) in self.ranges_.items():
                v = pd.to_numeric(X[c], errors="coerce")
                bad = ((v < lo) | (v > hi)).to_numpy()
                oor |= bad
                if self.on_out_of_range == "clip":
                    X[c] = v.clip(lo, hi)
            if oor.any():
                add(oor, FLAG_RANGE)
        return X, flags, reject


class GuardedModel(BaseEstimator):
    """A fitted model plus an ``InputGuard``. Exposes predict methods and ``quality_flags``."""

    def __init__(self, model: Any = None, guard: InputGuard | None = None):
        self.model = model
        self.guard = guard

    def fit(self, X: Any, y: Any = None) -> GuardedModel:
        self.guard_ = (self.guard or InputGuard()).fit(X)
        self.model_ = self.model.fit(X, y) if y is not None else self.model.fit(X)
        self._sync()
        return self

    @classmethod
    def from_fitted(cls, model: Any, guard: InputGuard) -> GuardedModel:
        obj = cls(model=model, guard=guard)
        obj.model_, obj.guard_ = model, guard
        obj._sync()
        return obj

    def _sync(self) -> None:
        if hasattr(self.model_, "classes_"):
            self.classes_ = self.model_.classes_
        self.feature_names_in_ = np.asarray(self.guard_.columns_, dtype=object)

    def _call(self, method: str, X: Any) -> np.ndarray:
        Xc, _, reject = self.guard_.check(X)
        out = getattr(self.model_, method)(Xc)
        if reject.any():
            out = np.asarray(out, dtype=float if np.asarray(out).dtype.kind in "biuf" else object).copy()
            out[reject] = np.nan
        return out

    def predict(self, X):
        return self._call("predict", X)

    def predict_proba(self, X):
        return self._call("predict_proba", X)

    def decision_function(self, X):
        return self._call("decision_function", X)

    def score_samples(self, X):
        return self._call("score_samples", X)

    def quality_flags(self, X) -> pd.Series:
        return self.guard_.check(X)[1]
