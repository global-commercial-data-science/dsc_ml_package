"""Voting and stacking ensembles over any candidates (or full pipelines)."""

from __future__ import annotations

from typing import Any

from ..core.catalog import register_component
from .base import Candidate, as_estimator


def _named(members: list, kind: str) -> list:
    out = []
    for i, m in enumerate(members):
        if isinstance(m, tuple):
            out.append(m)
            continue
        name = m.name if isinstance(m, Candidate) else (m if isinstance(m, str) else type(m).__name__)
        out.append((f"m{i}_{name}", as_estimator(m, kind)))
    return out


@register_component("voting", "ensemble", tasks=("binary", "multiclass", "regression"), family="ensemble")
def Voting(members: list | None = None, kind: str = "classifier", voting: str = "soft", weights: Any = None) -> Candidate:
    """Average predictions (soft) or majority vote (hard) of several models."""
    from sklearn.ensemble import VotingClassifier, VotingRegressor

    est = _named(members or [], kind)
    model = VotingClassifier(est, voting=voting, weights=weights) if kind == "classifier" else VotingRegressor(est, weights=weights)
    return Candidate("voting", model, "ensemble", kind)


@register_component("stacking", "ensemble", tasks=("binary", "multiclass", "regression"), family="ensemble")
def Stacking(members: list | None = None, kind: str = "classifier", final_estimator: Any = None,
             passthrough: bool = False, cv: int = 5) -> Candidate:
    """Stack models with a meta-learner trained on out-of-fold predictions."""
    from sklearn.ensemble import StackingClassifier, StackingRegressor

    est = _named(members or [], kind)
    final = as_estimator(final_estimator, kind) if final_estimator is not None else None
    cls = StackingClassifier if kind == "classifier" else StackingRegressor
    return Candidate("stacking", cls(est, final_estimator=final, passthrough=passthrough, cv=cv), "ensemble", kind)
