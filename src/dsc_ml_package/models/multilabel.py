"""Multilabel wrappers (any binary classifier becomes multilabel) and multi-output regression wrappers."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from ..core.catalog import register_component
from .base import Candidate, as_estimator, family_of


def _wrapper_kwargs(cls: Any, est: Any) -> dict:
    params = inspect.signature(cls).parameters
    return {"estimator": est} if "estimator" in params else {"base_estimator": est}


def multilabel_proba(est: Any, X: Any) -> np.ndarray:
    """Positive-class probabilities as an ``(n_samples, n_labels)`` array, whatever the model's format."""
    proba = est.predict_proba(X)
    if isinstance(proba, list):
        return np.column_stack([p[:, -1] if p.ndim == 2 else p for p in proba])
    return np.asarray(proba)


@register_component("one_vs_rest", "multilabel", family="ensemble")
def OneVsRest(base: Any = "logistic", n_jobs: int | None = None) -> Candidate:
    """One binary model per label."""
    from sklearn.multiclass import OneVsRestClassifier

    return Candidate(f"one_vs_rest[{_n(base)}]", OneVsRestClassifier(as_estimator(base), n_jobs=n_jobs),
                     family_of(base), "multilabel")


@register_component("multi_output", "multilabel", family="ensemble")
def MultiOutput(base: Any = "logistic", n_jobs: int | None = None) -> Candidate:
    """Independent model per label (supports predict_proba per label)."""
    from sklearn.multioutput import MultiOutputClassifier

    return Candidate(f"multi_output[{_n(base)}]", MultiOutputClassifier(as_estimator(base), n_jobs=n_jobs),
                     family_of(base), "multilabel")


class ChainEnsemble(ClassifierMixin, BaseEstimator):
    """Average of ``n_chains`` classifier chains with random label orders."""

    def __init__(self, estimator: Any = None, n_chains: int = 5, random_state: int = 0):
        self.estimator = estimator
        self.n_chains = n_chains
        self.random_state = random_state

    def fit(self, X, Y):
        from sklearn.multioutput import ClassifierChain

        self.chains_ = []
        for i in range(self.n_chains):
            chain = ClassifierChain(**_wrapper_kwargs(ClassifierChain, clone(self.estimator)), order="random",
                                    random_state=self.random_state + i)
            self.chains_.append(chain.fit(X, Y))
        self.classes_ = self.chains_[0].classes_
        return self

    def predict_proba(self, X):
        return np.mean([c.predict_proba(X) for c in self.chains_], axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


@register_component("classifier_chain", "multilabel", family="ensemble")
def ClassifierChainModel(base: Any = "logistic", order: Any = None, n_chains: int = 1, random_state: int = 0) -> Candidate:
    """Classifier chain; ``n_chains`` > 1 averages an ensemble of randomly ordered chains."""
    from sklearn.multioutput import ClassifierChain

    est = as_estimator(base)
    if n_chains > 1:
        wrapped = ChainEnsemble(est, n_chains=n_chains, random_state=random_state)
    else:
        wrapped = ClassifierChain(**_wrapper_kwargs(ClassifierChain, est), order=order, random_state=random_state)
    return Candidate(f"classifier_chain[{_n(base)}]", wrapped, family_of(base), "multilabel")


@register_component("multi_output", "multioutput", family="ensemble")
def MultiOutputReg(base: Any = "ridge", n_jobs: int | None = None) -> Candidate:
    """Independent regressor per output."""
    from sklearn.multioutput import MultiOutputRegressor

    return Candidate(f"multi_output[{_n(base)}]", MultiOutputRegressor(as_estimator(base, "regressor"), n_jobs=n_jobs),
                     family_of(base), "multioutput")


@register_component("regressor_chain", "multioutput", family="ensemble")
def RegressorChainModel(base: Any = "ridge", order: Any = None, random_state: int = 0) -> Candidate:
    """Regressor chain (each output uses earlier predictions)."""
    from sklearn.multioutput import RegressorChain

    est = as_estimator(base, "regressor")
    return Candidate(f"regressor_chain[{_n(base)}]",
                     RegressorChain(**_wrapper_kwargs(RegressorChain, est), order=order, random_state=random_state),
                     family_of(base), "multioutput")


def _n(base: Any) -> str:
    if isinstance(base, Candidate):
        return base.name
    if isinstance(base, str):
        return base
    if isinstance(base, dict):
        return next(iter(base))
    return type(base).__name__
