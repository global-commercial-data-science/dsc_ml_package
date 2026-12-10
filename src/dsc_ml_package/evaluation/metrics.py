"""Metrics per task, scorer construction, and custom-metric registration."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from ..core.catalog import get_metric, register_metric
from ..core.logging import get_logger

log = get_logger("evaluation.metrics")

PROBA_METRICS = {
    "roc_auc", "roc_auc_ovr", "roc_auc_ovo", "roc_auc_ovr_weighted", "roc_auc_ovo_weighted", "average_precision",
    "neg_log_loss", "neg_brier_score", "top_k_accuracy",
}


# ----------------------------------------------------------------- helpers

def transform_features(est: Any, X: Any) -> Any:
    """Features as seen by the final model (pipeline without its last step)."""
    steps = getattr(est, "steps", None)
    if steps and len(steps) > 1:
        return est[:-1].transform(X)
    return X


def final_model(est: Any) -> Any:
    steps = getattr(est, "steps", None)
    return steps[-1][1] if steps else est


def positive_proba(est: Any, X: Any) -> np.ndarray | None:
    if not hasattr(est, "predict_proba"):
        return None
    p = np.asarray(est.predict_proba(X))
    return p[:, -1] if p.ndim == 2 else p


def needs_proba(name: str) -> bool:
    info = get_metric(name)
    return name in PROBA_METRICS or bool(info and info.needs == "proba")


def _safe(fn: Callable[[], float]) -> float:
    try:
        v = fn()
        return float(v) if v is not None else float("nan")
    except Exception as exc:  # metric not applicable to this data/model
        log.debug("metric failed: %s", exc)
        return float("nan")


# ----------------------------------------------------------------- custom metrics

@register_metric("silhouette", needs="X", tasks="clustering")
def silhouette(Xt, labels, sample_size: int = 5000, random_state: int = 0):
    if len(np.unique(labels)) < 2:
        return float("nan")
    return skm.silhouette_score(Xt, labels, sample_size=min(sample_size, len(labels)), random_state=random_state)


@register_metric("calinski_harabasz", needs="X", tasks="clustering")
def calinski_harabasz(Xt, labels):
    return skm.calinski_harabasz_score(Xt, labels) if len(np.unique(labels)) > 1 else float("nan")


@register_metric("davies_bouldin", needs="X", greater_is_better=False, tasks="clustering")
def davies_bouldin(Xt, labels):
    return skm.davies_bouldin_score(Xt, labels) if len(np.unique(labels)) > 1 else float("nan")


@register_metric("cluster_balance", needs="X", tasks="clustering")
def cluster_balance(Xt, labels):
    counts = pd.Series(labels).value_counts()
    return float(counts.min() / counts.max()) if len(counts) > 1 else 0.0


def _anomaly_truth(y) -> np.ndarray:
    y = np.asarray(y).ravel()
    vals = set(pd.unique(y))
    if vals <= {-1, 1}:
        return (y == -1).astype(int)
    return (y.astype(float) > 0).astype(int)


@register_metric("anomaly_average_precision", needs="score", tasks="anomaly")
def anomaly_average_precision(y_true, scores):
    return skm.average_precision_score(_anomaly_truth(y_true), -np.asarray(scores))


@register_metric("anomaly_roc_auc", needs="score", tasks="anomaly")
def anomaly_roc_auc(y_true, scores):
    return skm.roc_auc_score(_anomaly_truth(y_true), -np.asarray(scores))


@register_metric("precision_at_k", needs="score", tasks="anomaly")
def precision_at_k(y_true, scores, k: float | None = None):
    truth = _anomaly_truth(y_true)
    k = k or max(int(truth.sum()), 1)
    k = int(k * len(truth)) if isinstance(k, float) and k < 1 else int(k)
    top = np.argsort(np.asarray(scores))[:k]
    return float(truth[top].mean())


@register_metric("smape", greater_is_better=False, tasks=("regression", "multioutput_regression"))
def smape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    ok = denom > 0
    return float(np.mean(np.abs(y_true - y_pred)[ok] / denom[ok]))


@register_metric("ks", needs="proba", tasks="binary")
def ks_statistic(y_true, proba):
    fpr, tpr, _ = skm.roc_curve(y_true, proba)
    return float(np.max(tpr - fpr))


# Friendly names (lower-is-better metrics are ranked correctly; no "neg_" prefix needed)
_REG = ("regression", "multioutput_regression")
register_metric("rmse", greater_is_better=False, tasks=_REG)(lambda y, p: math.sqrt(skm.mean_squared_error(y, p)))
register_metric("mae", greater_is_better=False, tasks=_REG)(skm.mean_absolute_error)
register_metric("mape", greater_is_better=False, tasks=_REG)(skm.mean_absolute_percentage_error)
register_metric("median_ae", greater_is_better=False, tasks="regression")(skm.median_absolute_error)
register_metric("hamming_loss", greater_is_better=False, tasks="multilabel")(skm.hamming_loss)
register_metric("subset_accuracy", tasks="multilabel")(skm.accuracy_score)
register_metric("log_loss", greater_is_better=False, needs="proba", tasks=("binary", "multiclass"))(skm.log_loss)
register_metric("brier", greater_is_better=False, needs="proba", tasks="binary")(skm.brier_score_loss)
register_metric("pr_auc", needs="proba", tasks="binary")(skm.average_precision_score)
register_metric("mcc", tasks=("binary", "multiclass"))(skm.matthews_corrcoef)
register_metric("cohen_kappa", tasks=("binary", "multiclass"))(skm.cohen_kappa_score)


# ----------------------------------------------------------------- scorers

class Scorer:
    """Callable ``(estimator, X, y) -> float`` with ranking direction."""

    def __init__(self, name: str, fn: Callable, greater_is_better: bool = True):
        self.name, self.fn, self.greater_is_better = name, fn, greater_is_better

    def __call__(self, est, X, y=None) -> float:
        return float(self.fn(est, X, y))

    @property
    def sign(self) -> int:
        return 1 if self.greater_is_better else -1


def _pos_label(est: Any, y: Any) -> Any:
    classes = getattr(final_model(est), "classes_", None)
    if classes is None:
        classes = getattr(est, "classes_", None)
    if classes is not None and len(classes) == 2:
        return classes[-1]
    vals = sorted(pd.unique(np.asarray(y).ravel()), key=str)
    return vals[-1] if vals else 1


def make_scorer_for(name: str, task: str) -> Scorer:
    """Scorer for a registered custom metric or any sklearn scorer name."""
    info = get_metric(name)
    if info is not None:
        kw = dict(info.kwargs)
        if info.needs == "X":
            def fn(est, X, y):
                labels = np.asarray(est.predict(X))
                return info.fn(np.asarray(transform_features(est, X), dtype=float), labels, **kw)
        elif info.needs == "score":
            def fn(est, X, y):
                if y is None:
                    return float("nan")
                return info.fn(y, est.score_samples(X), **kw)
        elif info.needs == "proba":
            def fn(est, X, y):
                p = np.asarray(est.predict_proba(X))
                p = p[:, -1] if (p.ndim == 2 and task == "binary") else p
                yy = (np.asarray(y) == _pos_label(est, y)).astype(int) if task == "binary" else y
                return info.fn(yy, p, **kw)
        else:
            def fn(est, X, y):
                return info.fn(y, est.predict(X), **kw)
        return Scorer(name, fn, info.greater_is_better)
    sk = skm.get_scorer(name)
    if task == "binary" and name in ("f1", "precision", "recall", "jaccard"):
        def fn(est, X, y):
            score_fn = {"f1": skm.f1_score, "precision": skm.precision_score, "recall": skm.recall_score,
                        "jaccard": skm.jaccard_score}[name]
            return score_fn(y, est.predict(X), pos_label=_pos_label(est, y), zero_division=0)
        return Scorer(name, fn, True)
    return Scorer(name, lambda est, X, y: sk(est, X, y), True)


def make_scorers(names: list[str], task: str) -> dict[str, Scorer]:
    return {n: make_scorer_for(n, task) for n in names}


# ----------------------------------------------------------------- full metric sets

def _binary(est, X, y) -> dict:
    y = np.asarray(y)
    pred = np.asarray(est.predict(X))
    pos = _pos_label(est, y)
    yt = (y == pos).astype(int)
    yp = (pred == pos).astype(int)
    out = {
        "accuracy": _safe(lambda: skm.accuracy_score(y, pred)),
        "balanced_accuracy": _safe(lambda: skm.balanced_accuracy_score(y, pred)),
        "precision": _safe(lambda: skm.precision_score(yt, yp, zero_division=0)),
        "recall": _safe(lambda: skm.recall_score(yt, yp, zero_division=0)),
        "f1": _safe(lambda: skm.f1_score(yt, yp, zero_division=0)),
        "mcc": _safe(lambda: skm.matthews_corrcoef(yt, yp)),
    }
    p = _safe_proba(est, X)
    if p is not None:
        p1 = p[:, -1] if p.ndim == 2 else p
        auc = _safe(lambda: skm.roc_auc_score(yt, p1))
        out.update({
            "roc_auc": auc,
            "average_precision": _safe(lambda: skm.average_precision_score(yt, p1)),
            "log_loss": _safe(lambda: skm.log_loss(yt, np.clip(p1, 1e-15, 1 - 1e-15))),
            "brier": _safe(lambda: skm.brier_score_loss(yt, p1)),
            "ks": _safe(lambda: ks_statistic(yt, p1)),
            "gini": 2 * auc - 1 if not math.isnan(auc) else float("nan"),
            "lift_at_10pct": _safe(lambda: _lift(yt, p1, 0.1)),
        })
    return out


def _lift(yt, p, frac):
    n = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:n]
    base = yt.mean()
    return float(yt[top].mean() / base) if base > 0 else float("nan")


def _safe_proba(est, X):
    if not hasattr(est, "predict_proba"):
        return None
    try:
        return np.asarray(est.predict_proba(X))
    except Exception:
        return None


def _multiclass(est, X, y) -> dict:
    pred = est.predict(X)
    out = {
        "accuracy": _safe(lambda: skm.accuracy_score(y, pred)),
        "balanced_accuracy": _safe(lambda: skm.balanced_accuracy_score(y, pred)),
        "f1_macro": _safe(lambda: skm.f1_score(y, pred, average="macro", zero_division=0)),
        "f1_micro": _safe(lambda: skm.f1_score(y, pred, average="micro", zero_division=0)),
        "f1_weighted": _safe(lambda: skm.f1_score(y, pred, average="weighted", zero_division=0)),
        "precision_macro": _safe(lambda: skm.precision_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": _safe(lambda: skm.recall_score(y, pred, average="macro", zero_division=0)),
        "cohen_kappa": _safe(lambda: skm.cohen_kappa_score(y, pred)),
        "mcc": _safe(lambda: skm.matthews_corrcoef(y, pred)),
    }
    p = _safe_proba(est, X)
    if p is not None:
        labels = getattr(final_model(est), "classes_", getattr(est, "classes_", None))
        out.update({
            "roc_auc_ovr": _safe(lambda: skm.roc_auc_score(y, p, multi_class="ovr", labels=labels)),
            "roc_auc_ovo": _safe(lambda: skm.roc_auc_score(y, p, multi_class="ovo", labels=labels)),
            "log_loss": _safe(lambda: skm.log_loss(y, p, labels=labels)),
            "top_2_accuracy": _safe(lambda: skm.top_k_accuracy_score(y, p, k=2, labels=labels)),
        })
    return out


def _multilabel(est, X, Y) -> dict:
    from ..models.multilabel import multilabel_proba

    Y = np.asarray(Y)
    pred = np.asarray(est.predict(X))
    out = {
        "hamming_loss": _safe(lambda: skm.hamming_loss(Y, pred)),
        "subset_accuracy": _safe(lambda: skm.accuracy_score(Y, pred)),
        "f1_micro": _safe(lambda: skm.f1_score(Y, pred, average="micro", zero_division=0)),
        "f1_macro": _safe(lambda: skm.f1_score(Y, pred, average="macro", zero_division=0)),
        "f1_samples": _safe(lambda: skm.f1_score(Y, pred, average="samples", zero_division=0)),
        "jaccard_samples": _safe(lambda: skm.jaccard_score(Y, pred, average="samples", zero_division=0)),
    }
    try:
        P = multilabel_proba(est, X)
        out.update({
            "label_ranking_avg_precision": _safe(lambda: skm.label_ranking_average_precision_score(Y, P)),
            "coverage_error": _safe(lambda: skm.coverage_error(Y, P)),
            "roc_auc_micro": _safe(lambda: skm.roc_auc_score(Y, P, average="micro")),
        })
    except Exception:
        pass
    return out


def _regression(est, X, y) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(est.predict(X), dtype=float)
    out = {
        "rmse": _safe(lambda: math.sqrt(skm.mean_squared_error(y, pred))),
        "mae": _safe(lambda: skm.mean_absolute_error(y, pred)),
        "mape": _safe(lambda: skm.mean_absolute_percentage_error(y, pred)),
        "smape": _safe(lambda: smape(y, pred)),
        "median_ae": _safe(lambda: skm.median_absolute_error(y, pred)),
        "r2": _safe(lambda: skm.r2_score(y, pred)),
        "explained_variance": _safe(lambda: skm.explained_variance_score(y, pred)),
        "max_error": _safe(lambda: skm.max_error(y, pred)),
    }
    if (y >= 0).all() and (pred > 0).all():
        out["poisson_deviance"] = _safe(lambda: skm.mean_poisson_deviance(y, pred))
    if hasattr(est, "predict_interval") or hasattr(final_model(est), "predict_interval"):
        def coverage():
            iv = est.predict_interval(X) if hasattr(est, "predict_interval") else \
                final_model(est).predict_interval(transform_features(est, X))
            return float(np.mean((y >= iv[:, 0]) & (y <= iv[:, 1])))
        out["interval_coverage"] = _safe(coverage)
    return out


def _multioutput(est, X, Y) -> dict:
    Y = np.asarray(Y, dtype=float)
    P = np.asarray(est.predict(X), dtype=float)
    out = {
        "rmse": _safe(lambda: math.sqrt(skm.mean_squared_error(Y, P))),
        "mae": _safe(lambda: skm.mean_absolute_error(Y, P)),
        "r2_uniform": _safe(lambda: skm.r2_score(Y, P, multioutput="uniform_average")),
        "r2_variance_weighted": _safe(lambda: skm.r2_score(Y, P, multioutput="variance_weighted")),
    }
    for j in range(Y.shape[1]):
        out[f"rmse_output_{j}"] = _safe(lambda j=j: math.sqrt(skm.mean_squared_error(Y[:, j], P[:, j])))
        out[f"r2_output_{j}"] = _safe(lambda j=j: skm.r2_score(Y[:, j], P[:, j]))
    return out


def _clustering(est, X, y=None) -> dict:
    labels = np.asarray(est.predict(X))
    Xt = np.asarray(transform_features(est, X), dtype=float)
    counts = pd.Series(labels).value_counts()
    out = {
        "n_clusters": float((counts.index != -1).sum()),
        "noise_share": float((labels == -1).mean()),
        "silhouette": _safe(lambda: silhouette(Xt, labels)),
        "calinski_harabasz": _safe(lambda: calinski_harabasz(Xt, labels)),
        "davies_bouldin": _safe(lambda: davies_bouldin(Xt, labels)),
        "cluster_balance": _safe(lambda: cluster_balance(Xt, labels)),
    }
    if y is not None:
        yy = np.asarray(y).ravel()
        out.update({
            "adjusted_rand": _safe(lambda: skm.adjusted_rand_score(yy, labels)),
            "nmi": _safe(lambda: skm.normalized_mutual_info_score(yy, labels)),
            "homogeneity": _safe(lambda: skm.homogeneity_score(yy, labels)),
            "completeness": _safe(lambda: skm.completeness_score(yy, labels)),
        })
    return out


def _anomaly(est, X, y=None) -> dict:
    pred = np.asarray(est.predict(X))
    out = {"anomaly_share": float((pred == -1).mean())}
    if y is not None and hasattr(est, "score_samples"):
        s = est.score_samples(X)
        out.update({
            "anomaly_average_precision": _safe(lambda: anomaly_average_precision(y, s)),
            "anomaly_roc_auc": _safe(lambda: anomaly_roc_auc(y, s)),
            "precision_at_k": _safe(lambda: precision_at_k(y, s)),
        })
    return out


_TASK_FN = {
    "binary": _binary,
    "multiclass": _multiclass,
    "multilabel": _multilabel,
    "regression": _regression,
    "multioutput_regression": _multioutput,
    "clustering": _clustering,
    "anomaly": _anomaly,
}


def compute_metrics(task: str, est: Any, X: Any, y: Any = None) -> dict:
    """Every applicable metric for ``task`` on (X, y). Metrics that cannot be computed are NaN."""
    try:
        return _TASK_FN[task](est, X, y)
    except Exception as exc:
        log.warning("Could not compute %s metrics: %s", task, exc)
        return {}
