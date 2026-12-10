"""Post-processors that wrap the final model: calibration, decision thresholds, prediction intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.metrics import fbeta_score, make_scorer, precision_score, recall_score

from ..core.catalog import register_component
from .multilabel import multilabel_proba


class PostProcessor(BaseEstimator):
    """Base: ``wrap(estimator, context) -> estimator``. ``context`` has ``task`` and ``classes``."""

    tasks: tuple = ()

    def applies_to(self, task: str) -> bool:
        return task in self.tasks

    def wrap(self, estimator: Any, context: dict) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError


@register_component("calibrate", "postprocess", tasks=("binary", "multiclass", "multilabel"))
class Calibrate(PostProcessor):
    """Probability calibration: ``sigmoid`` | ``isotonic``."""

    tasks = ("binary", "multiclass", "multilabel")

    def __init__(self, method: str = "sigmoid", cv: int = 5):
        self.method = method
        self.cv = cv

    def wrap(self, estimator, context):
        from sklearn.calibration import CalibratedClassifierCV

        if context.get("task") == "multilabel":
            from sklearn.multioutput import MultiOutputClassifier

            return MultiOutputClassifier(CalibratedClassifierCV(estimator, method=self.method, cv=self.cv))
        return CalibratedClassifierCV(estimator, method=self.method, cv=self.cv)


def _neg_cost(y_true, y_pred, cost_fp=1.0, cost_fn=1.0, pos_label=1):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fp = np.sum((y_pred == pos_label) & (y_true != pos_label))
    fn = np.sum((y_pred != pos_label) & (y_true == pos_label))
    return -(cost_fp * fp + cost_fn * fn)


def _precision_at_recall(y_true, y_pred, min_recall=0.8, pos_label=1):
    if recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0) < min_recall:
        return 0.0
    return precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)


def threshold_scorer(objective: str, pos_label: Any, beta: float = 1.0, cost_fp: float = 1.0, cost_fn: float = 1.0,
                     min_recall: float = 0.8):
    if objective == "f1":
        return make_scorer(fbeta_score, beta=1.0, pos_label=pos_label)
    if objective == "f_beta":
        return make_scorer(fbeta_score, beta=beta, pos_label=pos_label)
    if objective == "youden":
        return "balanced_accuracy"  # max balanced accuracy == max Youden's J
    if objective == "cost":
        return make_scorer(_neg_cost, cost_fp=cost_fp, cost_fn=cost_fn, pos_label=pos_label)
    if objective == "precision_at_recall":
        return make_scorer(_precision_at_recall, min_recall=min_recall, pos_label=pos_label)
    raise ValueError(f"Unknown threshold objective '{objective}'")


class MultiLabelThreshold(ClassifierMixin, BaseEstimator):
    """Per-label decision thresholds chosen on out-of-fold probabilities (maximising F-beta)."""

    def __init__(self, estimator: Any = None, beta: float = 1.0, cv: int = 3, grid: int = 19, random_state: int = 0):
        self.estimator = estimator
        self.beta = beta
        self.cv = cv
        self.grid = grid
        self.random_state = random_state

    def fit(self, X, Y):
        from sklearn.model_selection import KFold

        Y = np.asarray(Y)
        oof = np.zeros(Y.shape, dtype=float)
        for tr, va in KFold(self.cv, shuffle=True, random_state=self.random_state).split(X):
            m = clone(self.estimator).fit(_rows(X, tr), Y[tr])
            oof[va] = multilabel_proba(m, _rows(X, va))
        grid = np.linspace(0.05, 0.95, self.grid)
        self.thresholds_ = np.array([
            grid[int(np.argmax([fbeta_score(Y[:, j], oof[:, j] >= t, beta=self.beta, zero_division=0) for t in grid]))]
            for j in range(Y.shape[1])
        ])
        self.estimator_ = clone(self.estimator).fit(X, Y)
        return self

    def predict_proba(self, X):
        return multilabel_proba(self.estimator_, X)

    def predict(self, X):
        return (self.predict_proba(X) >= self.thresholds_).astype(int)


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


@register_component("threshold", "postprocess", tasks=("binary", "multilabel"))
class Threshold(PostProcessor):
    """Tune the decision threshold: f1 | f_beta | youden | cost (cost_fp, cost_fn) | precision_at_recall (min_recall)."""

    tasks = ("binary", "multilabel")

    def __init__(self, objective: str = "f1", beta: float = 1.0, cost_fp: float = 1.0, cost_fn: float = 1.0,
                 min_recall: float = 0.8, cv: int = 5):
        self.objective = objective
        self.beta = beta
        self.cost_fp = cost_fp
        self.cost_fn = cost_fn
        self.min_recall = min_recall
        self.cv = cv

    def wrap(self, estimator, context):
        if context.get("task") == "multilabel":
            return MultiLabelThreshold(estimator, beta=self.beta if self.objective == "f_beta" else 1.0, cv=min(self.cv, 3))
        from sklearn.model_selection import TunedThresholdClassifierCV

        classes = list(context.get("classes") or [0, 1])
        pos = classes[-1]
        scorer = threshold_scorer(self.objective, pos, self.beta, self.cost_fp, self.cost_fn, self.min_recall)
        import inspect

        kwargs = {"scoring": scorer, "cv": self.cv}
        if "pos_label" in inspect.signature(TunedThresholdClassifierCV).parameters:  # older sklearn
            kwargs["pos_label"] = pos
        return TunedThresholdClassifierCV(estimator, **kwargs)


class ConformalRegressor(RegressorMixin, BaseEstimator):
    """Split-free (cross) conformal intervals: ``predict_interval(X)`` -> ``[[lower, upper], ...]`` at 1 - ``alpha``."""

    def __init__(self, estimator: Any = None, alpha: float = 0.1, cv: int = 5, random_state: int = 0):
        self.estimator = estimator
        self.alpha = alpha
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.model_selection import KFold, cross_val_predict

        y = np.asarray(y, dtype=float)
        oof = cross_val_predict(clone(self.estimator), X, y, cv=KFold(self.cv, shuffle=True, random_state=self.random_state))
        resid = np.abs(y - oof)
        n = len(resid)
        q = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.radius_ = float(np.quantile(resid, q))
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_interval(self, X):
        p = self.predict(X)
        return np.column_stack([p - self.radius_, p + self.radius_])


class QuantileIntervalRegressor(RegressorMixin, BaseEstimator):
    """Point model plus lower/upper quantile gradient-boosting models."""

    def __init__(self, estimator: Any = None, alpha: float = 0.1, random_state: int = 0):
        self.estimator = estimator
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingRegressor as H

        self.estimator_ = clone(self.estimator).fit(X, y)
        self.lower_ = H(loss="quantile", quantile=self.alpha / 2, random_state=self.random_state).fit(X, y)
        self.upper_ = H(loss="quantile", quantile=1 - self.alpha / 2, random_state=self.random_state).fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_interval(self, X):
        return np.column_stack([self.lower_.predict(X), self.upper_.predict(X)])


@register_component("prediction_interval", "postprocess", tasks=("regression",))
class PredictionInterval(PostProcessor):
    """Prediction intervals: ``conformal`` (any model) | ``quantile_models``; adds ``predict_interval``."""

    tasks = ("regression",)

    def __init__(self, method: str = "conformal", alpha: float = 0.1, cv: int = 5):
        self.method = method
        self.alpha = alpha
        self.cv = cv

    def wrap(self, estimator, context):
        if self.method == "conformal":
            return ConformalRegressor(estimator, alpha=self.alpha, cv=self.cv)
        if self.method == "quantile_models":
            return QuantileIntervalRegressor(estimator, alpha=self.alpha)
        raise ValueError(f"Unknown interval method '{self.method}'")
