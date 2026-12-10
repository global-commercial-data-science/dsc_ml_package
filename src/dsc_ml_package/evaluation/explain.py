"""Feature importance and segment profiles (run artifacts; not part of the inference pipeline)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .metrics import final_model, make_scorer_for, transform_features


def feature_importance(result: Any, X: pd.DataFrame, y: Any = None, method: str = "permutation",
                       n_repeats: int = 5, random_state: int = 0) -> pd.DataFrame:
    """``permutation`` (on raw input columns, any model), ``model`` (native importances) or ``shap``."""
    est = result.best_pipeline
    if method == "permutation":
        from sklearn.inspection import permutation_importance

        if y is None:
            raise ValueError("permutation importance needs labelled data (a holdout set)")
        scorer = make_scorer_for(result.refit_metric, result.task)
        imp = permutation_importance(est, X, y, scoring=lambda e, a, b: scorer(e, a, b), n_repeats=n_repeats,
                                     random_state=random_state)
        out = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean, "std": imp.importances_std})
    elif method == "model":
        model = final_model(est)
        inner = getattr(model, "estimator_", getattr(model, "regressor_", model))
        values = getattr(model, "feature_importances_", getattr(inner, "feature_importances_", None))
        if values is None:
            coef = getattr(model, "coef_", getattr(inner, "coef_", None))
            if coef is None:
                raise ValueError("Model exposes neither feature_importances_ nor coef_")
            values = np.abs(np.atleast_2d(coef)).mean(axis=0)
        names = list(transform_features(est, X.head(2)).columns) if hasattr(est, "steps") else list(X.columns)
        out = pd.DataFrame({"feature": names[: len(values)], "importance": values})
    elif method == "shap":
        from ..core.deps import require

        shap = require("shap", "SHAP explanations")
        Xt = transform_features(est, X)
        explainer = shap.Explainer(final_model(est), Xt)
        sv = explainer(Xt)
        vals = np.abs(sv.values)
        vals = vals.mean(axis=0) if vals.ndim == 2 else vals.mean(axis=(0, 2))
        out = pd.DataFrame({"feature": list(Xt.columns), "importance": vals})
    else:
        raise ValueError(f"Unknown importance method '{method}'")
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def segment_profile(est: Any, X: pd.DataFrame, top_features: int = 5) -> pd.DataFrame:
    """Per-segment size, share, numeric means and the most distinguishing features (z-score vs overall)."""
    labels = pd.Series(np.asarray(est.predict(X)), index=X.index, name="segment")
    num = X.select_dtypes("number")
    overall_mean, overall_std = num.mean(), num.std().replace(0, np.nan)
    rows = []
    for seg, idx in labels.groupby(labels).groups.items():
        part = num.loc[idx]
        z = ((part.mean() - overall_mean) / overall_std).dropna()
        top = z.abs().sort_values(ascending=False).head(top_features)
        rows.append({
            "segment": seg,
            "size": len(idx),
            "share": len(idx) / len(X),
            "distinguishing": ", ".join(f"{f} {'high' if z[f] > 0 else 'low'} ({z[f]:+.2f} sd)" for f in top.index),
            **{f"mean_{c}": v for c, v in part.mean().items()},
        })
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
