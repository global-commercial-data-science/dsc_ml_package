"""Clustering (segmentation). Algorithms without ``predict`` are wrapped so new rows can be scored."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin, clone

from ..core.space import Choice, FloatRange, IntRange
from .base import model

C = ("clustering",)


class InductiveClusterer(ClusterMixin, BaseEstimator):
    """Fit a transductive clusterer, then a classifier on its labels so ``predict`` works on new rows."""

    def __init__(self, clusterer: Any = None, classifier: Any = None):
        self.clusterer = clusterer
        self.classifier = classifier

    def fit(self, X, y=None):
        from sklearn.neighbors import KNeighborsClassifier

        self.clusterer_ = clone(self.clusterer)
        self.labels_ = np.asarray(self.clusterer_.fit_predict(X))
        clf = clone(self.classifier) if self.classifier is not None else KNeighborsClassifier(n_neighbors=5)
        if len(np.unique(self.labels_)) < 2:
            self.classifier_ = None
        else:
            self.classifier_ = clf.fit(X, self.labels_)
        return self

    def predict(self, X):
        if self.classifier_ is None:
            return np.full(len(X), self.labels_[0] if len(self.labels_) else -1)
        return self.classifier_.predict(X)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


def _k(default=8):
    return {"n_clusters": IntRange(2, 12, default=default)}


@model("kmeans", "clusterer", "cluster", tasks=C, space=lambda: _k())
def KMeans(**p: Any):
    """k-means."""
    from sklearn.cluster import KMeans as M

    return M(**{"n_init": "auto", **p})


@model("minibatch_kmeans", "clusterer", "cluster", tasks=C, space=lambda: _k())
def MiniBatchKMeans(**p: Any):
    """Mini-batch k-means (large data)."""
    from sklearn.cluster import MiniBatchKMeans as M

    return M(**{"n_init": "auto", **p})


@model("bisecting_kmeans", "clusterer", "cluster", tasks=C, space=lambda: _k())
def BisectingKMeans(**p: Any):
    """Bisecting k-means."""
    from sklearn.cluster import BisectingKMeans as M

    return M(**p)


@model("gaussian_mixture", "clusterer", "cluster", tasks=C,
       space=lambda: {"n_components": IntRange(2, 12, default=4), "covariance_type": Choice(["full", "diag", "tied", "spherical"])})
def GaussianMixture(**p: Any):
    """Gaussian mixture model."""
    from sklearn.mixture import GaussianMixture as M

    return M(**p)


@model("bayesian_gmm", "clusterer", "cluster", tasks=C,
       space=lambda: {"n_components": IntRange(2, 15, default=8),
                      "weight_concentration_prior": FloatRange(1e-3, 10.0, log=True, default=1.0)})
def BayesianGMM(**p: Any):
    """Bayesian Gaussian mixture (prunes unused components)."""
    from sklearn.mixture import BayesianGaussianMixture as M

    return M(**{"max_iter": 500, **p})


@model("dbscan", "clusterer", "cluster", tasks=C,
       space=lambda: {"eps": FloatRange(0.1, 5.0, log=True, default=0.5), "min_samples": IntRange(3, 30, default=5)})
def DBSCAN(**p: Any):
    """DBSCAN (wrapped for inductive prediction)."""
    from sklearn.cluster import DBSCAN as M

    return InductiveClusterer(M(**p))


@model("hdbscan", "clusterer", "cluster", tasks=C,
       space=lambda: {"min_cluster_size": IntRange(5, 100, log=True, default=5)})
def HDBSCAN(**p: Any):
    """HDBSCAN (wrapped for inductive prediction)."""
    from sklearn.cluster import HDBSCAN as M

    return InductiveClusterer(M(**p))


@model("optics", "clusterer", "cluster", tasks=C, space=lambda: {"min_samples": IntRange(3, 30, default=5)})
def OPTICS(**p: Any):
    """OPTICS (wrapped for inductive prediction)."""
    from sklearn.cluster import OPTICS as M

    return InductiveClusterer(M(**p))


@model("agglomerative", "clusterer", "cluster", tasks=C,
       space=lambda: {**_k(2), "linkage": Choice(["ward", "complete", "average", "single"])})
def Agglomerative(**p: Any):
    """Agglomerative (hierarchical) clustering (wrapped for inductive prediction)."""
    from sklearn.cluster import AgglomerativeClustering as M

    return InductiveClusterer(M(**p))


@model("birch", "clusterer", "cluster", tasks=C,
       space=lambda: {**_k(3), "threshold": FloatRange(0.1, 2.0, log=True, default=0.5)})
def Birch(**p: Any):
    """BIRCH."""
    from sklearn.cluster import Birch as M

    return M(**p)


@model("spectral", "clusterer", "cluster", tasks=C, space=lambda: _k())
def Spectral(**p: Any):
    """Spectral clustering (wrapped for inductive prediction)."""
    from sklearn.cluster import SpectralClustering as M

    return InductiveClusterer(M(**{"assign_labels": "cluster_qr", **p}))


@model("mean_shift", "clusterer", "cluster", tasks=C)
def MeanShift(**p: Any):
    """Mean shift (finds k automatically)."""
    from sklearn.cluster import MeanShift as M

    return M(**p)


@model("kprototypes", "clusterer", "cluster", tasks=C, requires=("kmodes",), space=lambda: _k(4))
def KPrototypes(**p: Any):
    """k-prototypes for mixed numeric + categorical data (skip categorical encoding in preprocessing)."""
    return KPrototypesAdapter(**p)


class KPrototypesAdapter(ClusterMixin, BaseEstimator):
    """sklearn-style adapter around ``kmodes.KPrototypes`` with automatic categorical column detection."""

    def __init__(self, n_clusters: int = 4, init: str = "Cao", n_init: int = 5, random_state: int | None = None):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.random_state = random_state

    def fit(self, X, y=None):
        import pandas as pd
        from kmodes.kprototypes import KPrototypes as KP

        X = pd.DataFrame(X)
        self.categorical_ = [i for i, c in enumerate(X.columns) if not pd.api.types.is_numeric_dtype(X[c])]
        self.model_ = KP(n_clusters=self.n_clusters, init=self.init, n_init=self.n_init, random_state=self.random_state)
        self.labels_ = self.model_.fit_predict(X.to_numpy(dtype=object), categorical=self.categorical_ or None)
        return self

    def predict(self, X):
        import pandas as pd

        return self.model_.predict(pd.DataFrame(X).to_numpy(dtype=object), categorical=self.categorical_ or None)
