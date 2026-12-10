"""Figures. Functions return ``matplotlib.figure.Figure`` objects and never call ``plt.show()``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .metrics import final_model, transform_features


def _figure(w: float = 6, h: float = 4.5):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), layout="constrained")
    return fig, fig.add_subplot(111)


def roc_curve(est: Any, X: Any, y: Any, title: str = "ROC curve"):
    from sklearn.metrics import auc
    from sklearn.metrics import roc_curve as rc

    fig, ax = _figure()
    proba = np.asarray(est.predict_proba(X))
    classes = list(getattr(final_model(est), "classes_", getattr(est, "classes_", [])))
    y = np.asarray(y)
    if proba.ndim == 2 and proba.shape[1] > 2:
        for j, c in enumerate(classes):
            fpr, tpr, _ = rc(y == c, proba[:, j])
            ax.plot(fpr, tpr, label=f"{c} (AUC {auc(fpr, tpr):.3f})")
    else:
        pos = classes[-1] if classes else 1
        fpr, tpr, _ = rc(y == pos, proba[:, -1] if proba.ndim == 2 else proba)
        ax.plot(fpr, tpr, label=f"AUC {auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend(loc="lower right", fontsize=8)
    return fig


def pr_curve(est: Any, X: Any, y: Any, title: str = "Precision-recall curve"):
    from sklearn.metrics import average_precision_score, precision_recall_curve

    fig, ax = _figure()
    proba = np.asarray(est.predict_proba(X))
    classes = list(getattr(final_model(est), "classes_", getattr(est, "classes_", [])))
    pos = classes[-1] if classes else 1
    p1 = proba[:, -1] if proba.ndim == 2 else proba
    yt = (np.asarray(y) == pos).astype(int)
    prec, rec, _ = precision_recall_curve(yt, p1)
    ax.plot(rec, prec, label=f"AP {average_precision_score(yt, p1):.3f}")
    ax.axhline(yt.mean(), linestyle="--", color="grey", linewidth=1)
    ax.set(xlabel="Recall", ylabel="Precision", title=title)
    ax.legend(loc="lower left", fontsize=8)
    return fig


def confusion_matrix(est: Any, X: Any, y: Any, title: str = "Confusion matrix"):
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = _figure(5.5, 5)
    ConfusionMatrixDisplay.from_predictions(y, est.predict(X), ax=ax, colorbar=False)
    ax.set_title(title)
    return fig


def calibration_curve(est: Any, X: Any, y: Any, n_bins: int = 10, title: str = "Calibration"):
    from sklearn.calibration import calibration_curve as cc

    fig, ax = _figure()
    classes = list(getattr(final_model(est), "classes_", getattr(est, "classes_", [])))
    pos = classes[-1] if classes else 1
    p = np.asarray(est.predict_proba(X))[:, -1]
    frac, mean = cc(np.asarray(y) == pos, p, n_bins=n_bins, strategy="quantile")
    ax.plot(mean, frac, marker="o")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed frequency", title=title)
    return fig


def predicted_vs_actual(est: Any, X: Any, y: Any, title: str = "Predicted vs actual"):
    fig, ax = _figure()
    pred = np.asarray(est.predict(X), dtype=float)
    y = np.asarray(y, dtype=float)
    ax.scatter(y, pred, s=10, alpha=0.6)
    lo, hi = np.nanmin([y.min(), pred.min()]), np.nanmax([y.max(), pred.max()])
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="grey", linewidth=1)
    ax.set(xlabel="Actual", ylabel="Predicted", title=title)
    return fig


def residuals(est: Any, X: Any, y: Any, title: str = "Residuals"):
    fig, ax = _figure()
    pred = np.asarray(est.predict(X), dtype=float)
    res = np.asarray(y, dtype=float) - pred
    ax.scatter(pred, res, s=10, alpha=0.6)
    ax.axhline(0, linestyle="--", color="grey", linewidth=1)
    ax.set(xlabel="Predicted", ylabel="Actual - predicted", title=title)
    return fig


def correlation_heatmap(df: pd.DataFrame, method: str = "pearson", max_features: int = 40, title: str = "Correlation"):
    num = df.select_dtypes("number")
    if num.shape[1] > max_features:
        num = num[num.var().sort_values(ascending=False).index[:max_features]]
    corr = num.corr(method=method)
    fig, ax = _figure(7, 6)
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    return fig


def missing_matrix(df: pd.DataFrame, title: str = "Missing values by column"):
    share = df.isna().mean().sort_values(ascending=False)
    share = share[share > 0].head(40)
    fig, ax = _figure(6, max(2.5, 0.25 * len(share) + 1))
    ax.barh(share.index.astype(str)[::-1], share.to_numpy()[::-1])
    ax.set(xlabel="Share missing", title=title, xlim=(0, 1))
    return fig


def feature_importance_chart(imp: pd.DataFrame, top: int = 20, title: str = "Feature importance"):
    data = imp.head(top).iloc[::-1]
    fig, ax = _figure(6, max(3, 0.3 * len(data) + 1))
    ax.barh(data["feature"].astype(str), data["importance"])
    ax.set(xlabel="Importance", title=title)
    return fig


def cluster_projection(est: Any, X: Any, title: str = "Segments (PCA projection)"):
    from sklearn.decomposition import PCA

    Xt = np.asarray(transform_features(est, X), dtype=float)
    labels = np.asarray(est.predict(X))
    xy = PCA(n_components=2, random_state=0).fit_transform(np.nan_to_num(Xt)) if Xt.shape[1] > 2 else Xt
    fig, ax = _figure()
    for lab in np.unique(labels):
        m = labels == lab
        ax.scatter(xy[m, 0], xy[m, 1], s=10, alpha=0.7, label=str(lab))
    ax.legend(title="segment", fontsize=7, markerscale=2)
    ax.set_title(title)
    return fig


def cluster_sizes(est: Any, X: Any, title: str = "Segment sizes"):
    counts = pd.Series(np.asarray(est.predict(X))).value_counts().sort_index()
    fig, ax = _figure()
    ax.bar(counts.index.astype(str), counts.to_numpy())
    ax.set(xlabel="Segment", ylabel="Rows", title=title)
    return fig


def leaderboard_chart(lb: pd.DataFrame, metric: str, title: str | None = None):
    col = f"cv_{metric}"
    data = lb.dropna(subset=[col]).head(15).iloc[::-1]
    fig, ax = _figure(6.5, max(3, 0.3 * len(data) + 1))
    labels = (data["candidate"] + " (" + data["stage"] + ")").astype(str)
    ax.barh(labels, data[col], xerr=data.get(f"{col}_std"))
    ax.set(xlabel=f"CV {metric}", title=title or "Leaderboard")
    return fig


def figures_for_result(result: Any) -> dict:
    """Task-appropriate figures for the best model of an ``OptimizationResult``."""
    est = result.best_pipeline
    has_test = result.X_test is not None and len(result.X_test)
    X = result.X_test if has_test else result.X_sample
    y = result.y_test if has_test else None
    figs: dict = {}

    def add(name: str, fn, *args):
        try:
            figs[name] = fn(*args)
        except Exception:
            pass

    add("leaderboard", leaderboard_chart, result.leaderboard, result.refit_metric)
    add("missing_values", missing_matrix, result.X_sample)
    add("correlation", correlation_heatmap, result.X_sample)
    task = result.task
    if y is not None and task == "binary":
        add("roc", roc_curve, est, X, y)
        add("precision_recall", pr_curve, est, X, y)
        add("calibration", calibration_curve, est, X, y)
        add("confusion_matrix", confusion_matrix, est, X, y)
    elif y is not None and task == "multiclass":
        add("roc", roc_curve, est, X, y)
        add("confusion_matrix", confusion_matrix, est, X, y)
    elif y is not None and task == "regression":
        add("predicted_vs_actual", predicted_vs_actual, est, X, y)
        add("residuals", residuals, est, X, y)
    elif task == "clustering":
        add("segments", cluster_projection, est, X)
        add("segment_sizes", cluster_sizes, est, X)
    return figs


def save_figures(figs: dict, directory: str, fmt: str = "png") -> list[str]:
    import os

    os.makedirs(directory, exist_ok=True)
    paths = []
    for name, fig in figs.items():
        p = os.path.join(directory, f"{name}.{fmt}")
        fig.savefig(p, dpi=120)
        paths.append(p)
    return paths
