"""Model catalog. Importing registers every model; :func:`resolve_candidate` turns specs into candidates.

Usage::

    from dsc_ml_package.models import classification as clf, regression as reg, clustering as cl
    clf.RandomForest()                       # default search space
    clf.LightGBM(num_leaves=63, tune=False)  # fixed parameters
"""

from __future__ import annotations

from typing import Any

from sklearn.base import clone

from ..core.catalog import get_component, list_components
from ..tasks import TaskSpec, get_task
from . import anomaly, classification, clustering, ensembles, multilabel, postprocess, regression
from .base import Candidate, EncodedLabelClassifier, as_estimator, model
from .clustering import InductiveClusterer
from .multilabel import multilabel_proba

__all__ = [
    "Candidate",
    "EncodedLabelClassifier",
    "InductiveClusterer",
    "anomaly",
    "as_estimator",
    "classification",
    "clustering",
    "default_candidates",
    "ensembles",
    "model",
    "multilabel",
    "multilabel_proba",
    "postprocess",
    "regression",
    "resolve_candidate",
]


def _wrap_for_task(cand: Candidate, spec: TaskSpec) -> Candidate:
    """Wrap a single-output model so it works for multilabel / multi-output tasks."""
    if spec.name == "multilabel":
        from sklearn.multiclass import OneVsRestClassifier

        return Candidate(f"one_vs_rest[{cand.name}]", OneVsRestClassifier(clone(cand.estimator)), cand.family, "multilabel")
    if spec.name == "multioutput_regression":
        from sklearn.multioutput import MultiOutputRegressor

        return Candidate(f"multi_output[{cand.name}]", MultiOutputRegressor(clone(cand.estimator)), cand.family, "multioutput")
    return cand


def resolve_candidate(spec: Any, task: str) -> Candidate:
    """Candidate from a Candidate, estimator, registered name, or ``{name: params}`` for ``task``."""
    tspec = get_task(task)
    if isinstance(spec, Candidate):
        cand = spec
    elif isinstance(spec, (str, dict)):
        name, params = (spec, {}) if isinstance(spec, str) else next(iter(spec.items()))
        info = get_component(name, tspec.kinds + ((tspec.wrap_kind,) if tspec.wrap_kind else ()))
        cand = info.create(**(params or {}))
        if not isinstance(cand, Candidate):
            cand = Candidate(name, cand, info.family or "ensemble", info.kind)
        if task not in info.tasks and info.kind == tspec.wrap_kind:
            return _wrap_for_task(cand, tspec)
        return cand
    else:
        cand = Candidate(type(spec).__name__, spec, "unknown", tspec.kinds[0])
    if tspec.wrap_kind and cand.kind == tspec.wrap_kind:
        try:
            info = get_component(cand.name, tspec.wrap_kind)
            if task not in info.tasks:
                return _wrap_for_task(cand, tspec)
        except KeyError:
            pass
    return cand


def default_candidates(task: str, names: list | None = None) -> list[Candidate]:
    """Resolve names for ``task``, skipping models whose optional packages are missing."""
    tspec = get_task(task)
    out = []
    for n in names or []:
        key = n if isinstance(n, str) else next(iter(n)) if isinstance(n, dict) else None
        if key is not None:
            try:
                info = get_component(key, tspec.kinds + ((tspec.wrap_kind,) if tspec.wrap_kind else ()))
            except KeyError:
                continue
            if not info.available:
                continue
        out.append(resolve_candidate(n, task))
    return out


def models_for(task: str) -> list:
    tspec = get_task(task)
    return [i for i in list_components(kind=tspec.kinds) if task in i.tasks]
