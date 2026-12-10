"""Dimensionality reduction of numeric columns (impute and scale first)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..schema import is_numeric, resolve_columns


@register_component("reduce", "transformer")
class Reduce(DSCTransformer):
    """Project numeric columns: pca | truncated_svd | kernel_pca | ica | umap.

    ``n_components`` may be an int, or a float in (0, 1) for PCA's explained-variance target.
    """

    def __init__(self, method: str = "pca", n_components: Any = 0.95, whiten: bool = False, kernel: str = "rbf",
                 n_neighbors: int = 15, min_dist: float = 0.1, keep_original: bool = False, columns: Any = None,
                 random_state: int = 0):
        self.method = method
        self.n_components = n_components
        self.whiten = whiten
        self.kernel = kernel
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.keep_original = keep_original
        self.columns = columns
        self.random_state = random_state

    def _make(self, n_features: int):
        from sklearn import decomposition as dec

        n = self.n_components
        if self.method != "pca" and (isinstance(n, float) and n < 1):
            n = max(2, int(round(n * n_features)))
        if isinstance(n, int):
            n = min(n, n_features)
        if self.method == "pca":
            return dec.PCA(n_components=n, whiten=self.whiten, random_state=self.random_state)
        if self.method == "truncated_svd":
            return dec.TruncatedSVD(n_components=min(n, max(n_features - 1, 1)), random_state=self.random_state)
        if self.method == "kernel_pca":
            return dec.KernelPCA(n_components=n, kernel=self.kernel, random_state=self.random_state)
        if self.method == "ica":
            return dec.FastICA(n_components=n, whiten="unit-variance", random_state=self.random_state)
        if self.method == "umap":
            from ..core.deps import require

            umap = require("umap", "reduce(method='umap')")
            return umap.UMAP(n_components=n, n_neighbors=self.n_neighbors, min_dist=self.min_dist,
                             random_state=self.random_state)
        raise ValueError(f"Unknown reduce method '{self.method}'")

    def _fit(self, X, y=None):
        self.columns_ = [c for c in resolve_columns(X, self.columns) if is_numeric(X[c])]
        data = X[self.columns_].astype(float)
        self.fill_ = data.median().fillna(0.0)
        self.model_ = self._make(len(self.columns_)).fit(data.fillna(self.fill_)) if self.columns_ else None

    def _transform(self, X):
        if self.model_ is None:
            return X
        arr = np.asarray(self.model_.transform(X[self.columns_].astype(float).fillna(self.fill_)))
        comps = pd.DataFrame(arr, columns=[f"{self.method}_{i + 1}" for i in range(arr.shape[1])], index=X.index)
        rest = X if self.keep_original else X.drop(columns=self.columns_)
        return pd.concat([rest, comps], axis=1)
