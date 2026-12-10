"""Categorical encoders.

All encoders are implemented on numpy/pandas/sklearn only, so pipelines that use
them can be scored in a Snowflake warehouse without extra packages.

Target-based encoders (target, woe, leave_one_out, catboost, quantile_target)
support binary, multiclass (one column per class), multilabel (one column per
label) and regression targets, and are *cross-fitted* inside ``fit_transform``
so training rows never see their own target.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import create_component, register_component
from ..core.logging import get_logger
from ..schema import is_categorical_like, is_numeric, resolve_columns

log = get_logger("transform.encode")
MISSING = "__missing__"
TARGET_ENCODERS = {"target", "woe", "leave_one_out", "catboost", "quantile_target"}


def _as_str(s: pd.Series) -> pd.Series:
    out = s.astype(object).where(s.notna(), MISSING)
    return out.map(str)


class _CategoricalEncoder(DSCTransformer):
    """Selects categorical columns (default) and replaces them with encoded columns."""

    def _select(self, X: pd.DataFrame) -> list:
        sel = getattr(self, "columns", None)
        cols = resolve_columns(X, sel) if sel is not None else [c for c in X.columns if is_categorical_like(X[c])]
        return cols

    def _replace(self, X: pd.DataFrame, encoded: dict) -> pd.DataFrame:
        """``encoded``: {original column: DataFrame of new columns}. Keeps column order."""
        parts, done = [], set()
        for c in X.columns:
            if c in encoded:
                parts.append(encoded[c])
                done.add(c)
            else:
                parts.append(X[[c]])
        return pd.concat(parts, axis=1) if parts else X


# ------------------------------------------------------------------ unsupervised encoders

@register_component("onehot", "transformer", family="encoder")
class OneHotEncode(_CategoricalEncoder):
    """One-hot encoding with rare-level grouping (``max_categories``, ``min_frequency``)."""

    def __init__(self, max_categories: int | None = None, min_frequency: Any = None, drop: Any = "if_binary",
                 handle_unknown: str = "infrequent_if_exist", columns: Any = None):
        self.max_categories = max_categories
        self.min_frequency = min_frequency
        self.drop = drop
        self.handle_unknown = handle_unknown
        self.columns = columns

    def _fit(self, X, y=None):
        from sklearn.preprocessing import OneHotEncoder

        self.columns_ = self._select(X)
        handle = self.handle_unknown
        if handle == "infrequent_if_exist" and self.max_categories is None and self.min_frequency is None:
            handle = "ignore"
        self.encoders_ = {}
        for c in self.columns_:
            enc = OneHotEncoder(max_categories=self.max_categories, min_frequency=self.min_frequency, drop=self.drop,
                                handle_unknown=handle, sparse_output=False)
            self.encoders_[c] = enc.fit(_as_str(X[c]).to_frame())

    def _transform(self, X):
        encoded = {}
        for c, enc in self.encoders_.items():
            if c not in X.columns:
                continue
            arr = enc.transform(_as_str(X[c]).to_frame())
            names = [str(n) for n in enc.get_feature_names_out([str(c)])]
            encoded[c] = pd.DataFrame(arr, columns=names, index=X.index)
        return self._replace(X, encoded)


@register_component("ordinal", "transformer", family="encoder")
class OrdinalEncode(_CategoricalEncoder):
    """Integer codes; ``categories`` = {col: ordered list} for true ordinals, else sorted by frequency."""

    def __init__(self, categories: dict | None = None, unknown_value: float = -1, columns: Any = None):
        self.categories = categories
        self.unknown_value = unknown_value
        self.columns = columns

    def _select(self, X):
        cols = super()._select(X)
        for c in (self.categories or {}):
            if c in X.columns and c not in cols:
                cols.append(c)
        return cols

    def _fit(self, X, y=None):
        self.columns_ = self._select(X)
        self.mapping_ = {}
        for c in self.columns_:
            order = (self.categories or {}).get(c)
            if order is None:
                order = list(X[c].dropna().astype(str).value_counts().index)
            self.mapping_[c] = {str(v): float(i) for i, v in enumerate(order)}

    def _transform(self, X):
        X = X.copy()
        for c, m in self.mapping_.items():
            if c in X.columns:
                s = X[c]
                X[c] = s.astype(object).map(lambda v, m=m: self.unknown_value if pd.isna(v) else m.get(str(v), self.unknown_value)).astype(float)
        return X


@register_component("frequency", "transformer", family="encoder")
class FrequencyEncode(_CategoricalEncoder):
    """Replace each category by its training frequency (share if ``normalize`` else count)."""

    def __init__(self, normalize: bool = True, columns: Any = None):
        self.normalize = normalize
        self.columns = columns

    def _fit(self, X, y=None):
        self.columns_ = self._select(X)
        self.mapping_ = {c: _as_str(X[c]).value_counts(normalize=self.normalize).to_dict() for c in self.columns_}

    def _transform(self, X):
        X = X.copy()
        for c, m in self.mapping_.items():
            if c in X.columns:
                X[c] = _as_str(X[c]).map(m).fillna(0.0).astype(float)
        return X


@register_component("count", "transformer", family="encoder")
def CountEncode(columns: Any = None) -> FrequencyEncode:
    """Replace each category by its training count."""
    return FrequencyEncode(normalize=False, columns=columns)


@register_component("hashing", "transformer", family="encoder")
class HashingEncode(_CategoricalEncoder):
    """Hash ``column=value`` tokens of all selected columns into ``n_features`` columns."""

    def __init__(self, n_features: int = 32, columns: Any = None):
        self.n_features = n_features
        self.columns = columns

    def _fit(self, X, y=None):
        self.columns_ = self._select(X)

    def _transform(self, X):
        if not self.columns_:
            return X
        from sklearn.feature_extraction import FeatureHasher

        cols = [c for c in self.columns_ if c in X.columns]
        tokens = [[f"{c}={v}" for c, v in zip(cols, row)] for row in X[cols].apply(_as_str).itertuples(index=False)]
        arr = FeatureHasher(n_features=self.n_features, input_type="string", alternate_sign=False).transform(tokens)
        hashed = pd.DataFrame(arr.toarray(), columns=[f"hash_{i}" for i in range(self.n_features)], index=X.index)
        return pd.concat([X.drop(columns=cols), hashed], axis=1)


@register_component("binary", "transformer", family="encoder")
class BinaryEncode(_CategoricalEncoder):
    """Binary encoding: ordinal code written as bits (log2(levels) columns)."""

    def __init__(self, columns: Any = None):
        self.columns = columns

    def _fit(self, X, y=None):
        self.columns_ = self._select(X)
        self.mapping_, self.bits_ = {}, {}
        for c in self.columns_:
            levels = list(_as_str(X[c]).value_counts().index)
            self.mapping_[c] = {v: i + 1 for i, v in enumerate(levels)}  # 0 = unknown
            self.bits_[c] = max(1, int(np.ceil(np.log2(len(levels) + 1))))

    def _transform(self, X):
        encoded = {}
        for c in self.columns_:
            if c not in X.columns:
                continue
            codes = _as_str(X[c]).map(self.mapping_[c]).fillna(0).astype(int).to_numpy()
            bits = ((codes[:, None] >> np.arange(self.bits_[c])) & 1).astype(int)
            encoded[c] = pd.DataFrame(bits, columns=[f"{c}__b{i}" for i in range(self.bits_[c])], index=X.index)
        return self._replace(X, encoded)


# ------------------------------------------------------------------ target-based encoders

def target_matrix(y: Any) -> tuple[pd.DataFrame, str, list]:
    """Numeric target columns for encoding: (T, kind, classes)."""
    if isinstance(y, pd.DataFrame):
        return y.astype(float).reset_index(drop=True), "multilabel", list(y.columns)
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] > 1:
        return pd.DataFrame(arr.astype(float)), "multilabel", list(range(arr.shape[1]))
    s = pd.Series(arr.ravel())
    if is_numeric(s) and s.nunique() > 20:
        return pd.DataFrame({"target": s.astype(float)}), "regression", []
    classes = sorted(s.dropna().unique(), key=str)
    if len(classes) <= 2:
        pos = classes[-1]
        return pd.DataFrame({"target": (s == pos).astype(float)}), "binary", classes
    if is_numeric(s) and s.nunique() > 2 and not all(float(c).is_integer() for c in classes):
        return pd.DataFrame({"target": s.astype(float)}), "regression", []
    return pd.DataFrame({str(c): (s == c).astype(float) for c in classes}), "multiclass", classes


class _TargetEncoder(_CategoricalEncoder):
    """Base: per-category statistic of each target column, cross-fitted in fit_transform."""

    cv: int = 5

    def _stat(self, cats: pd.Series, t: pd.Series) -> tuple[dict, float]:  # pragma: no cover - abstract
        raise NotImplementedError

    def _fit_stats(self, Xc: pd.DataFrame, T: pd.DataFrame) -> dict:
        stats = {}
        for c in Xc.columns:
            cats = _as_str(Xc[c]).reset_index(drop=True)
            stats[c] = {tc: self._stat(cats, T[tc]) for tc in T.columns}
        return stats

    def _apply(self, Xc: pd.DataFrame, stats: dict, single: bool) -> dict:
        encoded = {}
        for c in Xc.columns:
            cats = _as_str(Xc[c])
            cols = {}
            for tc, (mapping, prior) in stats[c].items():
                name = c if single else f"{c}__{tc}"
                cols[name] = cats.map(mapping).fillna(prior).astype(float).to_numpy()
            encoded[c] = pd.DataFrame(cols, index=Xc.index)
        return encoded

    def _fit(self, X, y=None):
        if y is None:
            raise ValueError(f"{type(self).__name__} needs a target; use 'frequency' for unsupervised tasks")
        self.columns_ = self._select(X)
        T, self.target_kind_, self.classes_ = target_matrix(y)
        self._check_target()
        self.single_ = T.shape[1] == 1
        self.stats_ = self._fit_stats(X[self.columns_].reset_index(drop=True), T)

    def _check_target(self) -> None:
        return None

    def _transform(self, X):
        cols = [c for c in self.columns_ if c in X.columns]
        return self._replace(X, self._apply(X[cols], {c: self.stats_[c] for c in cols}, self.single_))

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        X = self._frame(X)
        if not self.columns_:
            return X
        from sklearn.model_selection import KFold

        T, _, _ = target_matrix(y)
        Xc = X[self.columns_].reset_index(drop=True)
        n_splits = min(int(getattr(self, "cv", 5) or 0), len(Xc))
        if n_splits < 2:
            return self.transform(X)
        oof = {c: [] for c in self.columns_}
        idx_order = []
        for tr, va in KFold(n_splits=n_splits, shuffle=True, random_state=getattr(self, "random_state", 0)).split(Xc):
            stats = self._fit_stats(Xc.iloc[tr], T.iloc[tr].reset_index(drop=True))
            enc = self._apply(Xc.iloc[va], stats, self.single_)
            for c in self.columns_:
                oof[c].append(enc[c])
            idx_order.append(va)
        encoded = {}
        for c in self.columns_:
            frame = pd.concat(oof[c]).sort_index()
            frame.index = X.index
            encoded[c] = frame
        return self._replace(X, encoded)


@register_component("target", "transformer", family="encoder")
class TargetEncode(_TargetEncoder):
    """Smoothed mean-target encoding (empirical-Bayes shrinkage when ``smoothing='auto'``), cross-fitted."""

    def __init__(self, smoothing: Any = "auto", cv: int = 5, columns: Any = None, random_state: int = 0):
        self.smoothing = smoothing
        self.cv = cv
        self.columns = columns
        self.random_state = random_state

    def _stat(self, cats, t):
        prior = float(t.mean())
        g = t.groupby(cats.to_numpy())
        n, mean = g.count(), g.mean()
        if self.smoothing == "auto":
            var_y = float(t.var()) or 1e-9
            var_i = g.var().fillna(var_y)
            m = var_i / var_y
        else:
            m = float(self.smoothing)
        enc = (n * mean + m * prior) / (n + m)
        return enc.to_dict(), prior


@register_component("woe", "transformer", family="encoder")
class WOEEncode(_TargetEncoder):
    """Weight of evidence (binary targets only), cross-fitted."""

    def __init__(self, regularization: float = 1.0, cv: int = 5, columns: Any = None, random_state: int = 0):
        self.regularization = regularization
        self.cv = cv
        self.columns = columns
        self.random_state = random_state

    def _check_target(self):
        if self.target_kind_ != "binary":
            raise ValueError("woe encoding needs a binary target")

    def _stat(self, cats, t):
        a = self.regularization
        pos_total, neg_total = float(t.sum()), float((1 - t).sum())
        g = t.groupby(cats.to_numpy())
        pos, cnt = g.sum(), g.count()
        neg = cnt - pos
        k = len(cnt)
        woe = np.log(((pos + a) / (pos_total + a * k)) / ((neg + a) / (neg_total + a * k)))
        return woe.to_dict(), 0.0


@register_component("leave_one_out", "transformer", family="encoder")
class LeaveOneOutEncode(_TargetEncoder):
    """Leave-one-out mean encoding; training rows exclude their own target (optional Gaussian noise ``sigma``)."""

    def __init__(self, sigma: float = 0.0, columns: Any = None, random_state: int = 0):
        self.sigma = sigma
        self.columns = columns
        self.random_state = random_state

    def _stat(self, cats, t):
        g = t.groupby(cats.to_numpy())
        return g.mean().to_dict(), float(t.mean())

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        X = self._frame(X)
        T, _, _ = target_matrix(y)
        rng = np.random.default_rng(self.random_state)
        encoded = {}
        for c in self.columns_:
            cats = _as_str(X[c]).reset_index(drop=True)
            cols = {}
            for tc in T.columns:
                t = T[tc]
                s = t.groupby(cats).transform("sum")
                n = t.groupby(cats).transform("count")
                prior = float(t.mean())
                loo = ((s - t) / (n - 1)).where(n > 1, prior)
                if self.sigma:
                    loo = loo * rng.normal(1.0, self.sigma, len(loo))
                cols[c if self.single_ else f"{c}__{tc}"] = loo.to_numpy()
            encoded[c] = pd.DataFrame(cols, index=X.index)
        return self._replace(X, encoded)


@register_component("catboost", "transformer", family="encoder")
class CatBoostEncode(_TargetEncoder):
    """Ordered target statistics (CatBoost-style); prior weight ``a``."""

    def __init__(self, a: float = 1.0, columns: Any = None, random_state: int = 0):
        self.a = a
        self.columns = columns
        self.random_state = random_state

    def _stat(self, cats, t):
        prior = float(t.mean())
        g = t.groupby(cats.to_numpy())
        return ((g.sum() + self.a * prior) / (g.count() + self.a)).to_dict(), prior

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        X = self._frame(X)
        T, _, _ = target_matrix(y)
        perm = np.random.default_rng(self.random_state).permutation(len(X))
        encoded = {}
        for c in self.columns_:
            cats = _as_str(X[c]).reset_index(drop=True).iloc[perm].reset_index(drop=True)
            cols = {}
            for tc in T.columns:
                t = T[tc].iloc[perm].reset_index(drop=True)
                prior = float(t.mean())
                cum_sum = t.groupby(cats).cumsum() - t
                cum_cnt = t.groupby(cats).cumcount()
                enc = (cum_sum + self.a * prior) / (cum_cnt + self.a)
                out = np.empty(len(enc))
                out[perm] = enc.to_numpy()
                cols[c if self.single_ else f"{c}__{tc}"] = out
            encoded[c] = pd.DataFrame(cols, index=X.index)
        return self._replace(X, encoded)


@register_component("quantile_target", "transformer", family="encoder")
class QuantileTargetEncode(_TargetEncoder):
    """Per-category target quantile shrunk toward the global quantile (for skewed regression targets), cross-fitted."""

    def __init__(self, quantile: float = 0.5, smoothing: float = 10.0, cv: int = 5, columns: Any = None,
                 random_state: int = 0):
        self.quantile = quantile
        self.smoothing = smoothing
        self.cv = cv
        self.columns = columns
        self.random_state = random_state

    def _stat(self, cats, t):
        prior = float(t.quantile(self.quantile))
        g = t.groupby(cats.to_numpy())
        n, q = g.count(), g.quantile(self.quantile)
        m = self.smoothing
        return ((n * q + m * prior) / (n + m)).to_dict(), prior


# ------------------------------------------------------------------ router

def make_encoder(spec: Any, **params: Any) -> Any:
    """Encoder from a name (``"onehot"``), an instance, or ``{name: params}``."""
    from sklearn.base import clone

    if isinstance(spec, str):
        return create_component(spec, kind="transformer", **params)
    if isinstance(spec, dict):
        (name, p), = spec.items()
        return create_component(name, kind="transformer", **{**(p or {}), **params})
    return clone(spec)


@register_component("encode", "transformer", family="encoder")
class Encode(_CategoricalEncoder):
    """Cardinality-based encoder choice: ``low`` for <= ``cutoff`` levels, ``high`` above.

    Target-based ``high`` encoders fall back to ``unsupervised_fallback`` when there
    is no target (clustering, anomaly) or the target type is unsupported.
    """

    def __init__(self, low: Any = "onehot", high: Any = "target", cutoff: int = 15, columns: Any = None,
                 low_params: dict | None = None, high_params: dict | None = None,
                 unsupervised_fallback: str = "frequency"):
        self.low = low
        self.high = high
        self.cutoff = cutoff
        self.columns = columns
        self.low_params = low_params
        self.high_params = high_params
        self.unsupervised_fallback = unsupervised_fallback

    def _plan(self, X, y):
        cols = self._select(X)
        low_cols = [c for c in cols if X[c].nunique(dropna=True) <= self.cutoff]
        high_cols = [c for c in cols if c not in low_cols]
        plan = []
        if low_cols:
            plan.append((self.low, dict(self.low_params or {}), low_cols))
        if high_cols:
            plan.append((self.high, dict(self.high_params or {}), high_cols))
        out = []
        for spec, params, cs in plan:
            name = spec if isinstance(spec, str) else getattr(spec, "_dsc_name", None)
            if (name in TARGET_ENCODERS or isinstance(spec, _TargetEncoder)) and y is None:
                log.info("No target: using '%s' instead of '%s' for %s", self.unsupervised_fallback, spec, cs)
                spec, params = self.unsupervised_fallback, {}
            enc = make_encoder(spec, **params)
            enc.set_params(columns=cs)
            if isinstance(enc, WOEEncode) and y is not None and target_matrix(y)[1] != "binary":
                enc = TargetEncode(columns=cs)
            out.append(enc)
        return out

    def fit_transform(self, X, y=None, **fit_params):
        X = self._frame(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = X.shape[1]
        self.encoders_ = self._plan(X, y)
        for enc in self.encoders_:
            X = enc.fit_transform(X, y)
        self.feature_names_out_ = list(X.columns)
        return X

    def fit(self, X, y=None, **fit_params):
        self.fit_transform(X, y)
        return self

    def _transform(self, X):
        for enc in self.encoders_:
            X = enc.transform(X)
        return X


@register_component("boolean_encode", "transformer", family="encoder")
class BooleanEncode(_CategoricalEncoder):
    """Map two-valued columns to 0/1 (unseen/missing -> NaN)."""

    def __init__(self, columns: Any = None):
        self.columns = columns

    def _select(self, X):
        if self.columns is not None:
            return resolve_columns(X, self.columns)
        return [c for c in X.columns if X[c].nunique(dropna=True) <= 2]

    def _fit(self, X, y=None):
        self.columns_ = self._select(X)
        self.mapping_ = {}
        for c in self.columns_:
            vals = sorted(X[c].dropna().astype(str).unique())
            true_like = {"true", "1", "1.0", "yes", "y", "t"}
            pos = next((v for v in vals if v.lower() in true_like), vals[-1] if vals else None)
            self.mapping_[c] = {v: float(v == pos) for v in vals}

    def _transform(self, X):
        X = X.copy()
        for c, m in self.mapping_.items():
            if c in X.columns:
                X[c] = X[c].map(lambda v, m=m: np.nan if pd.isna(v) else m.get(str(v), np.nan)).astype(float)
        return X
