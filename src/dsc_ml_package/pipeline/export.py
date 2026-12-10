"""Export a fitted training pipeline to its inference form and list its dependencies."""

from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline

from ..core.deps import pip_name
from ..core.space import iter_estimators
from .builder import is_sampler

# module root -> package name as published in the Snowflake Anaconda channel / PyPI
_PACKAGES = {
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "imblearn": "imbalanced-learn",
    "kmodes": "kmodes",
    "umap": "umap-learn",
    "holidays": "holidays",
}


def inference_pipeline(pipeline: Any) -> Any:
    """Drop sampler steps (they only run during fit) and return a plain sklearn ``Pipeline``.

    The fitted step objects are reused, so the result is ready to predict.
    """
    steps = getattr(pipeline, "steps", None)
    if steps is None:
        return pipeline
    kept = [(name, step) for name, step in steps if not is_sampler(step)]
    return Pipeline(kept)


def detect_dependencies(model: Any) -> list[str]:
    """Third-party packages the (inference) model imports, for registry conda/pip dependencies."""
    found = {"scikit-learn", "pandas", "numpy", "scipy"}
    for est in iter_estimators(model):
        root = type(est).__module__.split(".")[0]
        if root in _PACKAGES:
            found.add(_PACKAGES[root])
        for attr in vars(est).values() if hasattr(est, "__dict__") else []:
            sub_root = type(attr).__module__.split(".")[0]
            if sub_root in _PACKAGES:
                found.add(_PACKAGES[sub_root])
    return sorted(found)


def container_only_components(model: Any) -> list[str]:
    """Names of components flagged ``container_only`` (not scorable in a warehouse)."""
    from ..core.catalog import component_info

    out = []
    for est in iter_estimators(model):
        info = component_info(est)
        if info and info.container_only:
            out.append(info.name)
    return out


__all__ = ["inference_pipeline", "detect_dependencies", "container_only_components", "pip_name"]
