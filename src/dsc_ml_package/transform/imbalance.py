"""Class-imbalance resampling (imbalanced-learn). Runs on training folds only.

``class_weight`` is a model parameter, not a resampler: pass
``Optimizer(class_weight="balanced")`` or ``Choice(["balanced", None])``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from ..core.base import to_frame
from ..core.catalog import register_component
from ..core.logging import get_logger
from ..schema import is_numeric

log = get_logger("transform.imbalance")

METHODS = (
    "none",
    "random_oversample",
    "random_undersample",
    "smote",
    "borderline_smote",
    "adasyn",
    "smotenc",
    "tomek",
    "edited_nn",
    "smote_tomek",
    "smote_enn",
)
_SMOTE_FAMILY = {"smote", "borderline_smote", "adasyn", "smote_tomek", "smote_enn"}


@register_component("resample", "sampler")
class ImbalanceSampler(BaseEstimator):
    """Resample to fix class imbalance. ``method`` is searchable; ``none`` passes through.

    SMOTE-family methods switch to SMOTE-NC automatically when non-numeric
    columns are present. Multilabel and regression targets pass through.
    """

    def __init__(self, method: str = "smote", sampling_strategy: Any = "auto", k_neighbors: int = 5,
                 random_state: int = 0):
        self.method = method
        self.sampling_strategy = sampling_strategy
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def _make(self, X: pd.DataFrame):
        from ..core.deps import require

        require("imblearn", "imbalance resampling")
        from imblearn import combine
        from imblearn import over_sampling as over
        from imblearn import under_sampling as under

        m, ss, k, rs = self.method, self.sampling_strategy, self.k_neighbors, self.random_state
        non_numeric = [i for i, c in enumerate(X.columns) if not is_numeric(X[c])]
        if m in _SMOTE_FAMILY and non_numeric:
            if len(non_numeric) == X.shape[1]:
                return over.SMOTEN(sampling_strategy=ss, k_neighbors=k, random_state=rs)
            m = "smotenc"
        if m == "random_oversample":
            return over.RandomOverSampler(sampling_strategy=ss, random_state=rs)
        if m == "random_undersample":
            return under.RandomUnderSampler(sampling_strategy=ss, random_state=rs)
        if m == "smote":
            return over.SMOTE(sampling_strategy=ss, k_neighbors=k, random_state=rs)
        if m == "borderline_smote":
            return over.BorderlineSMOTE(sampling_strategy=ss, k_neighbors=k, random_state=rs)
        if m == "adasyn":
            return over.ADASYN(sampling_strategy=ss, n_neighbors=k, random_state=rs)
        if m == "smotenc":
            return over.SMOTENC(categorical_features=non_numeric or "auto", sampling_strategy=ss, k_neighbors=k,
                                random_state=rs)
        if m == "tomek":
            return under.TomekLinks()
        if m == "edited_nn":
            return under.EditedNearestNeighbours()
        if m == "smote_tomek":
            return combine.SMOTETomek(sampling_strategy=ss, random_state=rs)
        if m == "smote_enn":
            return combine.SMOTEENN(sampling_strategy=ss, random_state=rs)
        raise ValueError(f"Unknown resampling method '{self.method}'. Use one of {METHODS}")

    def fit(self, X, y=None):
        self.fit_resample(X, y)
        return self

    def fit_resample(self, X, y=None, **params):
        X = to_frame(X)
        if self.method in (None, "none") or y is None:
            return X, y
        if isinstance(y, pd.DataFrame) or (np.asarray(y).ndim == 2 and np.asarray(y).shape[1] > 1):
            log.info("Resampling is not supported for multilabel targets; passing through")
            return X, y
        ys = pd.Series(np.asarray(y).ravel())
        if is_numeric(ys) and ys.nunique() > 20:
            log.info("Resampling skipped for a continuous target")
            return X, y
        if X.isna().any().any():
            raise ValueError("Resampling needs complete data: place 'resample' after imputation")
        sampler = self._make(X)
        if hasattr(sampler, "k_neighbors"):
            min_count = int(ys.value_counts().min())
            if min_count <= self.k_neighbors:
                sampler.set_params(k_neighbors=max(1, min_count - 1))
        Xr, yr = sampler.fit_resample(X, np.asarray(y).ravel())
        Xr = to_frame(Xr, X.columns)
        if isinstance(y, pd.Series):
            yr = pd.Series(yr, name=y.name)
        self.n_input_rows_, self.n_output_rows_ = len(X), len(Xr)
        return Xr, yr
