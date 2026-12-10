"""Numeric transforms: power, functions, binning, polynomial, splines, arithmetic features."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..schema import is_numeric, resolve_columns
from .scale import _signed_log1p

FUNCTIONS: dict[str, Callable] = {}


def register_function(name: str) -> Callable:
    """Register a custom element-wise numeric function usable as ``function_transform(func=name)``."""

    def deco(fn: Callable) -> Callable:
        FUNCTIONS[name] = fn
        return fn

    return deco


def _numeric_cols(X: pd.DataFrame, selector: Any) -> list:
    return [c for c in resolve_columns(X, selector) if is_numeric(X[c]) and not str(c).endswith("__missing")]


@register_component("power_transform", "transformer")
class PowerTransform(DSCTransformer):
    """Yeo-Johnson (any sign) or Box-Cox (positive) power transform."""

    def __init__(self, method: str = "yeo_johnson", standardize: bool = True, columns: Any = None):
        self.method = method
        self.standardize = standardize
        self.columns = columns

    def _fit(self, X, y=None):
        from sklearn.preprocessing import PowerTransformer

        self.columns_ = _numeric_cols(X, self.columns)
        method = "box-cox" if self.method in ("box_cox", "box-cox") else "yeo-johnson"
        if method == "box-cox" and (X[self.columns_] <= 0).any().any():
            method = "yeo-johnson"
        self.model_ = PowerTransformer(method=method, standardize=self.standardize).fit(X[self.columns_].astype(float)) if self.columns_ else None

    def _transform(self, X):
        if self.model_ is None:
            return X
        X = X.copy()
        X[self.columns_] = self.model_.transform(X[self.columns_].astype(float))
        return X


@register_component("function_transform", "transformer")
class FunctionTransform(DSCTransformer):
    """Element-wise function: log1p (signed) | log | sqrt (signed) | reciprocal | clip | a registered custom function."""

    def __init__(self, func: str = "log1p", offset: float = 1.0, lower: float | None = None,
                 upper: float | None = None, columns: Any = None):
        self.func = func
        self.offset = offset
        self.lower = lower
        self.upper = upper
        self.columns = columns

    def _fit(self, X, y=None):
        if self.func not in ("log1p", "log", "sqrt", "reciprocal", "clip") and self.func not in FUNCTIONS:
            raise ValueError(f"Unknown function '{self.func}'")
        self.columns_ = _numeric_cols(X, self.columns)

    def _apply(self, v: np.ndarray) -> np.ndarray:
        f = self.func
        with np.errstate(divide="ignore", invalid="ignore"):
            if f == "log1p":
                out = _signed_log1p(v)
            elif f == "log":
                out = np.log(v + self.offset)
            elif f == "sqrt":
                out = np.sign(v) * np.sqrt(np.abs(v))
            elif f == "reciprocal":
                out = 1.0 / (v + self.offset)
            elif f == "clip":
                out = np.clip(v, self.lower, self.upper)
            else:
                out = FUNCTIONS[f](v)
        out = np.asarray(out, dtype=float)
        out[~np.isfinite(out)] = np.nan
        return out

    def _transform(self, X):
        X = X.copy()
        for c in self.columns_:
            if c in X.columns:
                X[c] = self._apply(X[c].astype(float).to_numpy())
        return X


@register_component("discretize", "transformer")
class Discretize(DSCTransformer):
    """Bin numeric columns: ``strategy`` uniform | quantile | kmeans | tree (supervised); ``encode`` ordinal | onehot."""

    def __init__(self, n_bins: int = 5, strategy: str = "quantile", encode: str = "ordinal",
                 keep_original: bool = False, columns: Any = None, random_state: int = 0):
        self.n_bins = n_bins
        self.strategy = strategy
        self.encode = encode
        self.keep_original = keep_original
        self.columns = columns
        self.random_state = random_state

    def _fit(self, X, y=None):
        self.columns_ = _numeric_cols(X, self.columns)
        self.edges_ = {}
        strategy = self.strategy
        if strategy == "tree" and (y is None or isinstance(y, pd.DataFrame)):
            strategy = "quantile"
        for c in self.columns_:
            v = X[c].astype(float)
            ok = v.notna().to_numpy()
            if ok.sum() < 2:
                continue
            if strategy == "tree":
                from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

                yy = np.asarray(y)[ok]
                tree_cls = DecisionTreeRegressor if (is_numeric(pd.Series(yy)) and len(np.unique(yy)) > 20) else DecisionTreeClassifier
                t = tree_cls(max_leaf_nodes=self.n_bins, random_state=self.random_state).fit(v[ok].to_frame(), yy)
                thr = sorted(set(t.tree_.threshold[t.tree_.feature >= 0]))
                edges = thr
            elif strategy == "uniform":
                edges = list(np.linspace(v.min(), v.max(), self.n_bins + 1)[1:-1])
            elif strategy == "quantile":
                edges = list(np.unique(v.quantile(np.linspace(0, 1, self.n_bins + 1)[1:-1]).to_numpy()))
            elif strategy == "kmeans":
                from sklearn.preprocessing import KBinsDiscretizer

                kb = KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal", strategy="kmeans")
                kb.fit(v[ok].to_frame())
                edges = list(kb.bin_edges_[0][1:-1])
            else:
                raise ValueError(f"Unknown discretize strategy '{self.strategy}'")
            self.edges_[c] = [float(e) for e in edges]

    def _transform(self, X):
        X = X.copy()
        for c, edges in self.edges_.items():
            if c not in X.columns:
                continue
            v = X[c].astype(float)
            b = pd.Series(np.digitize(v.fillna(np.nan), edges), index=X.index).astype(float)
            b[v.isna()] = np.nan
            name = f"{c}__bin" if self.keep_original else c
            if self.encode == "onehot":
                for k in range(len(edges) + 1):
                    X[f"{c}__bin{k}"] = (b == k).astype(int)
                if not self.keep_original:
                    X = X.drop(columns=[c])
            else:
                X[name] = b
        return X


class _AppendSklearn(DSCTransformer):
    def _make(self):  # pragma: no cover - abstract
        raise NotImplementedError

    def _fit(self, X, y=None):
        self.columns_ = _numeric_cols(X, self.columns)
        self.model_ = self._make().fit(X[self.columns_].astype(float)) if self.columns_ else None

    def _transform(self, X):
        if self.model_ is None:
            return X
        arr = self.model_.transform(X[self.columns_].astype(float))
        names = [str(n).replace(" ", "*") for n in self.model_.get_feature_names_out(self.columns_)]
        new = pd.DataFrame(np.asarray(arr), columns=names, index=X.index)
        new = new[[n for n in names if n not in X.columns]]
        return pd.concat([X, new], axis=1)


@register_component("polynomial", "transformer")
class Polynomial(_AppendSklearn):
    """Append polynomial / interaction features of numeric columns (impute first)."""

    def __init__(self, degree: int = 2, interaction_only: bool = False, columns: Any = None):
        self.degree = degree
        self.interaction_only = interaction_only
        self.columns = columns

    def _make(self):
        from sklearn.preprocessing import PolynomialFeatures

        return PolynomialFeatures(degree=self.degree, interaction_only=self.interaction_only, include_bias=False)


@register_component("splines", "transformer")
class Splines(_AppendSklearn):
    """Append B-spline basis features of numeric columns (impute first)."""

    def __init__(self, n_knots: int = 5, degree: int = 3, columns: Any = None):
        self.n_knots = n_knots
        self.degree = degree
        self.columns = columns

    def _make(self):
        from sklearn.preprocessing import SplineTransformer

        return SplineTransformer(n_knots=self.n_knots, degree=self.degree)


@register_component("arithmetic", "transformer")
class Arithmetic(DSCTransformer):
    """Declared pairwise features: ``[{name, op: ratio|diff|sum|product, a, b}]``."""

    def __init__(self, features: list | None = None):
        self.features = features

    def _fit(self, X, y=None):
        for f in self.features or []:
            if f.get("op") not in ("ratio", "diff", "sum", "product"):
                raise ValueError(f"Unknown arithmetic op in {f}")

    def _transform(self, X):
        X = X.copy()
        for f in self.features or []:
            a, b = f["a"], f["b"]
            if a not in X.columns or b not in X.columns:
                continue
            va, vb = X[a].astype(float), X[b].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                out = {"ratio": va / vb, "diff": va - vb, "sum": va + vb, "product": va * vb}[f["op"]]
            X[f.get("name", f"{a}_{f['op']}_{b}")] = out.replace([np.inf, -np.inf], np.nan)
        return X
