"""Compose components into one pipeline."""

from __future__ import annotations

from typing import Any

from sklearn.base import clone

from ..core.catalog import component_info, create_component
from ..core.space import iter_estimators


def is_sampler(step: Any) -> bool:
    return hasattr(step, "fit_resample") and not hasattr(step, "transform")


def make_component(spec: Any, kind: Any = ("sampler", "transformer")) -> Any:
    """A component from an instance (cloned), a registered name, or ``{name: params}``."""
    if isinstance(spec, str):
        return create_component(spec, kind=kind)
    if isinstance(spec, dict) and len(spec) == 1:
        (name, params), = spec.items()
        return create_component(name, kind=kind, **(params or {}))
    if hasattr(spec, "get_params"):
        return clone(spec)
    raise TypeError(f"Cannot build a pipeline step from {spec!r}")


def _step_name(i: int, step: Any) -> str:
    info = component_info(step)
    base = info.name if info else type(step).__name__.lower()
    return f"{i:02d}_{base.replace('.', '_')}"


def build_pipeline(steps: list | None = None, model: Any = None, clean_names: bool = True, memory: Any = None) -> Any:
    """Build an ``imblearn`` pipeline (samplers run at fit only) of ``steps`` + ``model``.

    ``steps`` items may be instances, names or ``{name: params}``. ``model`` may be a
    Candidate, an estimator or None. A ``CleanFeatureNames`` step is inserted before the
    model so every library accepts the column names.
    """
    from imblearn.pipeline import Pipeline

    from ..models.base import Candidate
    from ..transform.cleaning import CleanFeatureNames

    built = [make_component(s) for s in (steps or [])]
    if model is not None and clean_names and built:
        built.append(CleanFeatureNames())
    named = [(_step_name(i, s), s) for i, s in enumerate(built)]
    if model is not None:
        est = clone(model.estimator) if isinstance(model, Candidate) else clone(model)
        named.append(("model", est))
    if not named:
        raise ValueError("A pipeline needs at least one step or a model")
    return Pipeline(named, memory=memory)


def resolve_auto(pipeline: Any, context: dict) -> Any:
    """Let components resolve ``"auto"`` options from context (e.g. scaling vs model family)."""
    for est in iter_estimators(pipeline):
        fn = getattr(est, "_dsc_resolve_auto", None)
        if callable(fn):
            fn(context)
    return pipeline


def set_nested_param(obj: Any, name: str, value: Any, only_if: Any = "__any__") -> int:
    """Set ``name`` on every nested estimator that has it (optionally only when equal to ``only_if``)."""
    n = 0
    for est in iter_estimators(obj):
        try:
            params = est.get_params(deep=False)
        except Exception:  # pragma: no cover
            continue
        if name in params and (only_if == "__any__" or params[name] is only_if or params[name] == only_if):
            est.set_params(**{name: value})
            n += 1
    return n
