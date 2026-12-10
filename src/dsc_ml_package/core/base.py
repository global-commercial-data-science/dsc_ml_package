"""Base classes shared by every component.

* ``DSCTransformer``: pandas in, pandas out; remembers input and output column
  names; works inside sklearn ``Pipeline`` and ``ColumnTransformer``.
* ``DSCSampler``: removes (or adds) rows through ``fit_resample``. Samplers run
  only while fitting; ``imblearn.pipeline.Pipeline`` skips them at predict time
  and :func:`dsc_ml_package.pipeline.inference_pipeline` strips them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .logging import get_logger

log = get_logger("base")


def to_frame(X: Any, columns: Any = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    if isinstance(X, pd.Series):
        return X.to_frame()
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = list(columns) if columns is not None and len(columns) == arr.shape[1] else [f"x{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def take(y: Any, idx: Any) -> Any:
    """Positional row selection that works for None, ndarray, Series and DataFrame."""
    if y is None:
        return None
    if isinstance(y, (pd.Series, pd.DataFrame)):
        if np.asarray(idx).dtype == bool:
            return y[np.asarray(idx)]
        return y.iloc[idx]
    return np.asarray(y)[idx]


class DSCTransformer(TransformerMixin, BaseEstimator):
    """Base transformer. Subclasses implement ``_fit(X, y)`` and ``_transform(X)``."""

    def set_output(self, *, transform: Any = None) -> DSCTransformer:
        # Always returns pandas; accepted so ColumnTransformer/Pipeline can call it.
        return self

    def _frame(self, X: Any) -> pd.DataFrame:
        return to_frame(X, getattr(self, "feature_names_in_", None))

    def _fit(self, X: pd.DataFrame, y: Any = None) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, X: Any, y: Any = None, **fit_params: Any) -> DSCTransformer:
        X = self._frame(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = X.shape[1]
        self._fit(X, y)
        self.feature_names_out_ = list(self._transform(X.head(2)).columns)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_out_")
        return self._transform(self._frame(X))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "feature_names_out_")
        return np.asarray(self.feature_names_out_, dtype=object)


class DSCSampler(BaseEstimator):
    """Base row-level step. Subclasses implement ``_keep_mask(X, y) -> bool array``."""

    def _keep_mask(self, X: pd.DataFrame, y: Any) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, X: Any, y: Any = None) -> DSCSampler:
        self.fit_resample(X, y)
        return self

    def fit_resample(self, X: Any, y: Any = None, **params: Any) -> tuple:
        X = to_frame(X)
        mask = np.asarray(self._keep_mask(X, y), dtype=bool)
        self.n_input_rows_ = len(X)
        self.n_dropped_ = int((~mask).sum())
        if self.n_dropped_:
            log.info("%s dropped %d of %d rows", type(self).__name__, self.n_dropped_, len(X))
        return X[mask], take(y, mask)
