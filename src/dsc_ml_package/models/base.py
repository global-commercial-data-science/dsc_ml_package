"""Model candidates.

A model factory returns a :class:`Candidate`: an *unfitted* estimator whose
hyper-parameters may hold search spaces (its default search space), plus its
name, family and kind. ``tune=False`` gives the plain estimator defaults.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from sklearn.base import BaseEstimator, ClassifierMixin, clone

from ..core.catalog import register_component
from ..core.deps import require
from ..core.space import resolve_defaults

FAMILIES = ("linear", "tree", "boosting", "kernel", "neighbors", "bayes", "neural", "gaussian_process",
            "dummy", "cluster", "anomaly", "ensemble")


@dataclass
class Candidate:
    name: str
    estimator: Any
    family: str
    kind: str

    def build(self, resolve: bool = True) -> Any:
        """A fresh estimator; with ``resolve`` all search spaces are set to their defaults."""
        est = clone(self.estimator)
        return resolve_defaults(est) if resolve else est

    def __repr__(self) -> str:
        return f"Candidate({self.name!r}, family={self.family!r}, kind={self.kind!r})"


def model(name: str, kind: str, family: str, *, tasks: Any = "all", requires: Iterable[str] = (),
          space: Callable[[], dict] | None = None, stable: bool = True) -> Callable:
    """Register a model factory.

    ``builder(**params)`` returns the estimator. ``space()`` returns the default
    ``{param: Space}`` merged *under* user params. A user param may itself be a Space.
    """

    def deco(builder: Callable[..., Any]) -> Callable[..., Candidate]:
        def factory(tune: bool = True, **params: Any) -> Candidate:
            for r in requires:
                require(r, f"model '{name}'")
            defaults = space() if (tune and space) else {}
            est = builder(**{**defaults, **params})
            return Candidate(name, est, family, kind)

        factory.__name__ = builder.__name__
        factory.__qualname__ = builder.__qualname__
        factory.__doc__ = builder.__doc__
        factory._dsc_space = space
        register_component(name, kind, tasks=tasks, requires=requires, family=family, stable=stable)(factory)
        return factory

    return deco


def as_estimator(base: Any, kind: Any = "classifier") -> Any:
    """Resolve a base learner given as Candidate, estimator, name or ``{name: params}``."""
    from ..core.catalog import get_component

    if isinstance(base, Candidate):
        return clone(base.estimator)
    if isinstance(base, str):
        return get_component(base, kind).create().estimator
    if isinstance(base, dict) and len(base) == 1:
        (n, p), = base.items()
        return get_component(n, kind).create(**(p or {})).estimator
    return clone(base)


def family_of(base: Any, default: str = "ensemble") -> str:
    from ..core.catalog import get_component

    if isinstance(base, Candidate):
        return base.family
    if isinstance(base, str):
        try:
            return get_component(base).family or default
        except KeyError:
            return default
    return default


class EncodedLabelClassifier(ClassifierMixin, BaseEstimator):
    """Label-encode the target for libraries that need 0..k-1 labels (e.g. XGBoost)."""

    def __init__(self, estimator: Any = None):
        self.estimator = estimator

    def fit(self, X, y, **fit_params):
        from sklearn.preprocessing import LabelEncoder

        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.estimator_ = clone(self.estimator).fit(X, self.le_.transform(y), **fit_params)
        return self

    def predict(self, X):
        return self.le_.inverse_transform(self.estimator_.predict(X).astype(int).ravel())

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_
