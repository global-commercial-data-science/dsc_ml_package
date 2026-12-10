"""Search spaces that can be placed on *any* parameter of *any* component.

A ``Choice``/``IntRange``/``FloatRange`` can be the value of a model
hyper-parameter, a preprocessing option (scaler type, encoder, missing-value
threshold) or a nested component. The optimizer discovers every space inside a
pipeline with :func:`find_spaces` and sets concrete values with
:func:`apply_config`, so preprocessing choices are tuned exactly like
``max_depth``.
"""

from __future__ import annotations

import math
from typing import Any, Iterator

import numpy as np

_MISSING = object()
_MAX_DEPTH = 60


class Space:
    """Base class for a searchable parameter value."""

    default: Any = None

    def sample(self, rng: np.random.Generator) -> Any:
        raise NotImplementedError

    def grid(self, n_points: int = 5) -> list:
        raise NotImplementedError

    def suggest(self, trial: Any, name: str) -> Any:
        raise NotImplementedError

    def to_spec(self) -> dict:
        raise NotImplementedError


class Choice(Space):
    """One of a fixed list of options (strings, numbers, None or components)."""

    def __init__(self, options, default: Any = _MISSING):
        options = list(options)
        if not options:
            raise ValueError("Choice needs at least one option")
        self.options = options
        self.default = options[0] if default is _MISSING else default

    def sample(self, rng):
        return self.options[int(rng.integers(len(self.options)))]

    def grid(self, n_points=5):
        return list(self.options)

    def suggest(self, trial, name):
        return self.options[trial.suggest_categorical(name, list(range(len(self.options))))]

    def to_spec(self):
        return {"search": [_plain(o) for o in self.options]}

    def __repr__(self):
        return f"Choice({self.options!r})"


class IntRange(Space):
    """Integer in ``[low, high]`` (inclusive), optionally log-uniform."""

    def __init__(self, low: int, high: int, log: bool = False, step: int = 1, default: Any = None):
        if high < low:
            raise ValueError(f"IntRange: high ({high}) < low ({low})")
        if log and low <= 0:
            raise ValueError("IntRange(log=True) needs low > 0")
        self.low, self.high, self.log, self.step = int(low), int(high), bool(log), int(step)
        self.default = self.low if default is None else default

    def sample(self, rng):
        if self.log:
            v = int(round(math.exp(rng.uniform(math.log(self.low), math.log(self.high)))))
        else:
            v = self.low + int(rng.integers(0, (self.high - self.low) // self.step + 1)) * self.step
        return int(min(max(v, self.low), self.high))

    def grid(self, n_points=5):
        pts = (np.geomspace if self.log else np.linspace)(self.low, self.high, n_points)
        vals = sorted({int(round(p)) for p in pts})
        if self.step > 1:
            vals = sorted({self.low + ((v - self.low) // self.step) * self.step for v in vals})
        return vals

    def suggest(self, trial, name):
        return trial.suggest_int(name, self.low, self.high, step=1 if self.log else self.step, log=self.log)

    def to_spec(self):
        return {"search": {"low": self.low, "high": self.high, "log": self.log}}

    def __repr__(self):
        return f"IntRange({self.low}, {self.high}{', log=True' if self.log else ''})"


class FloatRange(Space):
    """Float in ``[low, high]``, optionally log-uniform."""

    def __init__(self, low: float, high: float, log: bool = False, default: Any = None):
        if high < low:
            raise ValueError(f"FloatRange: high ({high}) < low ({low})")
        if log and low <= 0:
            raise ValueError("FloatRange(log=True) needs low > 0")
        self.low, self.high, self.log = float(low), float(high), bool(log)
        if default is None:
            default = math.sqrt(self.low * self.high) if self.log else (self.low + self.high) / 2
        self.default = default

    def sample(self, rng):
        if self.log:
            return float(math.exp(rng.uniform(math.log(self.low), math.log(self.high))))
        return float(rng.uniform(self.low, self.high))

    def grid(self, n_points=5):
        return [float(p) for p in (np.geomspace if self.log else np.linspace)(self.low, self.high, n_points)]

    def suggest(self, trial, name):
        return trial.suggest_float(name, self.low, self.high, log=self.log)

    def to_spec(self):
        return {"search": {"low": self.low, "high": self.high, "log": self.log}}

    def __repr__(self):
        return f"FloatRange({self.low}, {self.high}{', log=True' if self.log else ''})"


def _plain(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return repr(v)


def from_spec(value: Any) -> Any:
    """Turn YAML ``{search: [...]}`` / ``{search: {low, high, log}}`` into spaces, recursively."""
    if isinstance(value, dict):
        if set(value) <= {"search", "default"} and "search" in value:
            s = value["search"]
            kw = {"default": value["default"]} if "default" in value else {}
            if isinstance(s, list):
                return Choice([from_spec(o) for o in s], **kw)
            if isinstance(s, dict):
                low, high, log = s["low"], s["high"], bool(s.get("log", False))
                if isinstance(low, int) and isinstance(high, int) and not isinstance(low, bool):
                    return IntRange(low, high, log=log, step=int(s.get("step", 1)), **kw)
                return FloatRange(float(low), float(high), log=log, **kw)
            raise ValueError(f"Invalid search spec: {value!r}")
        return {k: from_spec(v) for k, v in value.items()}
    if isinstance(value, list):
        return [from_spec(v) for v in value]
    return value


# ---------------------------------------------------------------- traversal

def _is_estimator(obj: Any) -> bool:
    return hasattr(obj, "get_params") and hasattr(obj, "set_params") and not isinstance(obj, type)


def _children(node: Any) -> list:
    if isinstance(node, Space):
        return []
    if _is_estimator(node):
        try:
            return list(node.get_params(deep=False).items())
        except Exception:  # pragma: no cover - exotic third-party estimators
            return []
    if isinstance(node, (list, tuple)):
        return list(enumerate(node))
    if isinstance(node, dict):
        return list(node.items())
    return []


def _walk(node: Any, path: tuple, label: tuple, depth: int = 0) -> Iterator[tuple]:
    yield node, path, label
    if depth > _MAX_DEPTH or isinstance(node, Space):
        return
    named_steps = isinstance(node, list) and all(
        isinstance(t, tuple) and len(t) >= 2 and isinstance(t[0], str) for t in node
    ) and len(node) > 0
    for key, child in _children(node):
        if named_steps:
            # (name, estimator[, columns]) tuples: label by step name, skip index noise
            for j, sub in enumerate(child):
                if j == 0 or isinstance(sub, str):
                    continue
                yield from _walk(sub, path + (key, j), label + (child[0],), depth + 2)
            continue
        if isinstance(node, (list, tuple)):
            lab = label + (str(key),)
        elif _is_estimator(node) and key == "steps":
            lab = label
        else:
            lab = label + (str(key),)
        yield from _walk(child, path + (key,), lab, depth + 1)


def find_spaces(obj: Any) -> list[tuple[tuple, str, Space]]:
    """Return ``(path, label, space)`` for every Space nested anywhere in ``obj``."""
    return [(p, "__".join(lab), n) for n, p, lab in _walk(obj, (), ()) if isinstance(n, Space)]


def iter_estimators(obj: Any) -> Iterator[Any]:
    """Yield every estimator nested in ``obj`` (including ``obj`` itself)."""
    for node, _, _ in _walk(obj, (), ()):
        if _is_estimator(node):
            yield node


def _get_child(node: Any, key: Any) -> Any:
    if _is_estimator(node):
        return node.get_params(deep=False)[key]
    return node[key]


def _set_in(node: Any, path: tuple, value: Any) -> Any:
    key = path[0]
    new_child = value if len(path) == 1 else _set_in(_get_child(node, key), path[1:], value)
    if _is_estimator(node):
        node.set_params(**{key: new_child})
        return node
    if isinstance(node, (list, dict)):
        node[key] = new_child
        return node
    if isinstance(node, tuple):
        items = list(node)
        items[key] = new_child
        return tuple(items)
    raise TypeError(f"Cannot set a value inside {type(node).__name__}")


def set_path(root: Any, path: tuple, value: Any) -> Any:
    if not path:
        raise ValueError("Empty path")
    if _is_estimator(value):
        from sklearn.base import clone

        value = clone(value)
    return _set_in(root, path, value)


def apply_config(root: Any, config: dict) -> Any:
    """Set concrete values (``{path: value}``) on a pipeline, in place."""
    for path, value in config.items():
        set_path(root, path, value)
    return root


def resolve_defaults(root: Any) -> Any:
    """Replace every remaining Space with its default, in place. Repeats for nested spaces."""
    for _ in range(10):
        spaces = find_spaces(root)
        if not spaces:
            return root
        for path, _, sp in spaces:
            set_path(root, path, sp.default)
    return root


def default_config(root: Any) -> dict:
    return {path: sp.default for path, _, sp in find_spaces(root)}
