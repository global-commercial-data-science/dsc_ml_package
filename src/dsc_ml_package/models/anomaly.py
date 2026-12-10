"""Anomaly / novelty detectors. ``predict`` returns -1 (anomaly) / 1 (normal); ``score_samples``: lower = more anomalous."""

from __future__ import annotations

from typing import Any

from ..core.space import Choice, FloatRange, IntRange
from .base import model

A = ("anomaly",)


@model("isolation_forest", "anomaly", "tree", tasks=A,
       space=lambda: {"n_estimators": IntRange(100, 500, default=100), "max_samples": Choice(["auto", 0.5, 1.0]),
                      "max_features": FloatRange(0.5, 1.0, default=1.0)})
def IsolationForest(**p: Any):
    """Isolation forest."""
    from sklearn.ensemble import IsolationForest as M

    return M(**{"contamination": "auto", **p})


@model("lof", "anomaly", "neighbors", tasks=A, space=lambda: {"n_neighbors": IntRange(5, 100, log=True, default=20)})
def LOF(**p: Any):
    """Local outlier factor in novelty mode (scores new rows)."""
    from sklearn.neighbors import LocalOutlierFactor

    return LocalOutlierFactor(**{"novelty": True, **p})


@model("one_class_svm", "anomaly", "kernel", tasks=A,
       space=lambda: {"nu": FloatRange(0.01, 0.5, log=True, default=0.5), "gamma": Choice(["scale", "auto"])})
def OneClassSVM(**p: Any):
    """One-class SVM."""
    from sklearn.svm import OneClassSVM as M

    return M(**p)


@model("elliptic_envelope", "anomaly", "linear", tasks=A,
       space=lambda: {"contamination": FloatRange(0.01, 0.3, log=True, default=0.1)})
def EllipticEnvelope(**p: Any):
    """Robust covariance (Gaussian) envelope."""
    from sklearn.covariance import EllipticEnvelope as M

    return M(**p)


@model("sgd_one_class_svm", "anomaly", "linear", tasks=A, space=lambda: {"nu": FloatRange(0.01, 0.5, log=True, default=0.5)})
def SGDOneClassSVM(**p: Any):
    """Linear one-class SVM trained with SGD (large data)."""
    from sklearn.linear_model import SGDOneClassSVM as M

    return M(**p)
