"""Component and metric catalog.

Every component is registered by name so the same building block can be
imported in Python or referenced from a YAML spec. Plugins register their own
components under a namespace (``team.component``).
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .deps import is_available, require

KINDS = (
    "sampler",
    "transformer",
    "classifier",
    "regressor",
    "multilabel",
    "multioutput",
    "clusterer",
    "anomaly",
    "ensemble",
    "postprocess",
)

ALL_TASKS = (
    "binary",
    "multiclass",
    "multilabel",
    "regression",
    "multioutput_regression",
    "clustering",
    "anomaly",
)


@dataclass
class ComponentInfo:
    name: str
    kind: str
    obj: Callable[..., Any]
    tasks: tuple = ALL_TASKS
    stable: bool = True
    requires: tuple = ()
    container_only: bool = False
    family: str | None = None
    description: str = ""

    @property
    def available(self) -> bool:
        return all(is_available(r) for r in self.requires)

    def create(self, **params: Any) -> Any:
        for r in self.requires:
            require(r, f"component '{self.name}'")
        return self.obj(**params)


@dataclass
class MetricInfo:
    name: str
    fn: Callable[..., float]
    greater_is_better: bool = True
    needs: str = "pred"  # pred | proba | score | X
    tasks: tuple = ALL_TASKS
    kwargs: dict = field(default_factory=dict)


_COMPONENTS: dict[tuple[str, str], ComponentInfo] = {}
_METRICS: dict[str, MetricInfo] = {}
_NAMESPACE: list[str] = []
_LOADED = {"builtins": False, "metrics": False}


def _tasks(tasks: str | Iterable[str]) -> tuple:
    if tasks == "all":
        return ALL_TASKS
    if isinstance(tasks, str):
        return (tasks,)
    return tuple(tasks)


def _first_line(doc: str | None) -> str:
    return (doc or "").strip().splitlines()[0] if (doc or "").strip() else ""


def register_component(
    name: str,
    kind: str,
    *,
    tasks: str | Iterable[str] = "all",
    stable: bool = True,
    requires: Iterable[str] = (),
    container_only: bool = False,
    family: str | None = None,
) -> Callable:
    """Decorator: register a class or factory function under ``name``."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind '{kind}'. Use one of {KINDS}")

    def deco(obj: Callable) -> Callable:
        full = f"{_NAMESPACE[-1]}.{name}" if _NAMESPACE else name
        info = ComponentInfo(
            name=full,
            kind=kind,
            obj=obj,
            tasks=_tasks(tasks),
            stable=stable,
            requires=tuple(requires),
            container_only=container_only,
            family=family,
            description=_first_line(obj.__doc__),
        )
        _COMPONENTS[(full, kind)] = info
        try:
            infos = dict(getattr(obj, "_dsc_components", {}))
            infos[kind] = info
            obj._dsc_components = infos
        except (AttributeError, TypeError):  # pragma: no cover
            pass
        return obj

    return deco


def register_metric(
    name: str,
    *,
    greater_is_better: bool = True,
    needs: str = "pred",
    tasks: str | Iterable[str] = "all",
    **kwargs: Any,
) -> Callable:
    """Decorator: register ``fn(y_true, y_pred_or_proba_or_scores)`` (or ``fn(Xt, labels)``) as a metric."""
    if needs not in ("pred", "proba", "score", "X"):
        raise ValueError("needs must be one of pred, proba, score, X")

    def deco(fn: Callable) -> Callable:
        _METRICS[name] = MetricInfo(name, fn, greater_is_better, needs, _tasks(tasks), kwargs)
        return fn

    return deco


def _ensure_loaded() -> None:
    if _LOADED["builtins"]:
        return
    _LOADED["builtins"] = True
    import importlib

    for mod in (
        "dsc_ml_package.quality",
        "dsc_ml_package.transform",
        "dsc_ml_package.models",
    ):
        importlib.import_module(mod)
    from .plugins import load_plugins

    load_plugins()


def _ensure_metrics() -> None:
    if not _LOADED["metrics"]:
        _LOADED["metrics"] = True
        import importlib

        importlib.import_module("dsc_ml_package.evaluation.metrics")


def _as_kinds(kind: str | Iterable[str] | None) -> tuple | None:
    if kind is None:
        return None
    return (kind,) if isinstance(kind, str) else tuple(kind)


def get_component(name: str, kind: str | Iterable[str] | None = None) -> ComponentInfo:
    _ensure_loaded()
    kinds = _as_kinds(kind)
    matches = [i for (n, k), i in _COMPONENTS.items() if n == name and (kinds is None or k in kinds)]
    if not matches:
        pool = sorted({n for (n, k) in _COMPONENTS if kinds is None or k in kinds})
        close = difflib.get_close_matches(name, pool, n=3)
        hint = f" Did you mean {', '.join(close)}?" if close else ""
        raise KeyError(f"Unknown component '{name}'{f' of kind {kinds}' if kinds else ''}.{hint}")
    if len(matches) > 1:
        if kinds:  # first kind listed wins
            for k in kinds:
                for m in matches:
                    if m.kind == k:
                        return m
        raise KeyError(f"'{name}' is registered as {[m.kind for m in matches]}; pass kind=")
    return matches[0]


def create_component(name: str, kind: str | Iterable[str] | None = None, **params: Any) -> Any:
    return get_component(name, kind).create(**params)


def list_components(kind: str | Iterable[str] | None = None, task: str | None = None) -> list[ComponentInfo]:
    _ensure_loaded()
    kinds = _as_kinds(kind)
    out = [
        i
        for (n, k), i in _COMPONENTS.items()
        if (kinds is None or k in kinds) and (task is None or task in i.tasks)
    ]
    return sorted(out, key=lambda i: (i.kind, i.name))


def component_info(obj: Any) -> ComponentInfo | None:
    infos = getattr(type(obj), "_dsc_components", None)
    if infos:
        return next(iter(infos.values()))
    return None


def get_metric(name: str) -> MetricInfo | None:
    _ensure_metrics()
    return _METRICS.get(name)


def list_metrics(task: str | None = None) -> list[MetricInfo]:
    _ensure_metrics()
    return [m for m in _METRICS.values() if task is None or task in m.tasks]
