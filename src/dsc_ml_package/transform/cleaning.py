"""Column-level cleaning. Every decision is learned on training data and replayed at inference."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..core.logging import get_logger
from ..schema import DEFAULT_ID_PATTERN, infer_schema, is_categorical_like, is_numeric, resolve_columns

log = get_logger("transform.cleaning")


class _DropBase(DSCTransformer):
    def _transform(self, X):
        return X.drop(columns=[c for c in self.columns_to_drop_ if c in X.columns])

    def _log(self, why: str) -> None:
        if self.columns_to_drop_:
            log.info("%s: dropping %d column(s) (%s): %s", type(self).__name__, len(self.columns_to_drop_), why,
                     self.columns_to_drop_[:20])


@register_component("drop_columns", "transformer")
class DropColumns(_DropBase):
    """Drop named columns and/or columns matching regex ``patterns``."""

    def __init__(self, columns: Any = None, patterns: Any = None):
        self.columns = columns
        self.patterns = patterns

    def _fit(self, X, y=None):
        drop = resolve_columns(X, self.columns) if self.columns is not None else []
        for p in [self.patterns] if isinstance(self.patterns, str) else (self.patterns or []):
            drop += [c for c in X.columns if re.search(p, str(c)) and c not in drop]
        self.columns_to_drop_ = drop
        self._log("requested")


@register_component("drop_sparse_columns", "transformer")
class DropSparseColumns(_DropBase):
    """Drop columns whose share of missing values exceeds ``max_missing`` (0-1)."""

    def __init__(self, max_missing: float = 0.5, columns: Any = None):
        self.max_missing = max_missing
        self.columns = columns

    def _fit(self, X, y=None):
        cols = resolve_columns(X, self.columns)
        share = X[cols].isna().mean()
        self.missing_share_ = share.to_dict()
        self.columns_to_drop_ = share[share > self.max_missing].index.tolist()
        self._log(f"> {self.max_missing:.0%} missing")


@register_component("drop_constant", "transformer")
class DropConstant(_DropBase):
    """Drop constant columns; with ``max_top_share`` < 1 also quasi-constant ones."""

    def __init__(self, min_unique: int = 2, max_top_share: float = 1.0, columns: Any = None):
        self.min_unique = min_unique
        self.max_top_share = max_top_share
        self.columns = columns

    def _fit(self, X, y=None):
        drop = []
        for c in resolve_columns(X, self.columns):
            s = X[c]
            if s.nunique(dropna=True) < self.min_unique:
                drop.append(c)
            elif self.max_top_share < 1.0:
                top = s.value_counts(normalize=True, dropna=False).iloc[0]
                if top > self.max_top_share:
                    drop.append(c)
        self.columns_to_drop_ = drop
        self._log("constant")


@register_component("drop_identifiers", "transformer")
class DropIdentifiers(_DropBase):
    """Drop ID-like columns.

    * string columns with unique ratio >= ``unique_ratio``;
    * any non-float column whose name matches ``name_patterns``;
    * integer-like numeric columns with unique ratio >= ``unique_ratio`` that look
      like a sequence (value span <= ``max_span_ratio`` x row count). With
      ``numeric_rule="unique_ratio"`` the span check is skipped (the original
      notebook rule, which also drops high-cardinality measures such as odometer readings).
    """

    def __init__(self, unique_ratio: float = 0.95, name_patterns: str | None = DEFAULT_ID_PATTERN,
                 numeric_rule: str = "sequential", max_span_ratio: float = 1.5, columns: Any = None):
        self.unique_ratio = unique_ratio
        self.name_patterns = name_patterns
        self.numeric_rule = numeric_rule
        self.max_span_ratio = max_span_ratio
        self.columns = columns

    def _fit(self, X, y=None):
        drop = []
        rx = re.compile(self.name_patterns) if self.name_patterns else None
        for c in resolve_columns(X, self.columns):
            s = X[c].dropna()
            if s.empty or pd.api.types.is_datetime64_any_dtype(s):
                continue
            numeric = is_numeric(s)
            is_float = numeric and pd.api.types.is_float_dtype(s) and not np.all(np.mod(s, 1) == 0)
            if is_float:
                continue
            ratio = s.nunique() / len(s)
            if rx and rx.search(str(c)):
                drop.append(c)
            elif len(s) < 20 or ratio < self.unique_ratio:
                continue
            elif not numeric:
                drop.append(c)
            elif self.numeric_rule == "unique_ratio":
                drop.append(c)
            elif (float(s.max()) - float(s.min()) + 1) <= self.max_span_ratio * len(s):
                drop.append(c)
        self.columns_to_drop_ = drop
        self._log("identifier-like")


@register_component("drop_high_cardinality", "transformer")
class DropHighCardinality(_DropBase):
    """Drop categorical columns with more than ``max_levels`` levels or unique ratio above ``max_unique_ratio``."""

    def __init__(self, max_levels: int | None = None, max_unique_ratio: float = 0.5, columns: Any = None):
        self.max_levels = max_levels
        self.max_unique_ratio = max_unique_ratio
        self.columns = columns

    def _fit(self, X, y=None):
        drop = []
        for c in resolve_columns(X, self.columns):
            s = X[c]
            if not is_categorical_like(s):
                continue
            n = s.nunique()
            if (self.max_levels is not None and n > self.max_levels) or n / max(s.notna().sum(), 1) > self.max_unique_ratio:
                drop.append(c)
        self.columns_to_drop_ = drop
        self._log("high cardinality")


@register_component("drop_leakage", "transformer")
class DropLeakage(_DropBase):
    """Detect target leakage: ``target_corr`` or ``single_feature_auc`` above ``threshold``; ``action`` = warn | drop."""

    def __init__(self, method: str = "single_feature_auc", threshold: float = 0.98, action: str = "warn", columns: Any = None):
        self.method = method
        self.threshold = threshold
        self.action = action
        self.columns = columns

    def _fit(self, X, y=None):
        self.suspects_ = {}
        self.columns_to_drop_ = []
        if y is None or isinstance(y, pd.DataFrame):
            return
        ys = pd.Series(np.asarray(y), index=X.index)
        classes = ys.dropna().unique()
        for c in resolve_columns(X, self.columns):
            s = X[c]
            x = s.astype(float) if is_numeric(s) else s.astype("category").cat.codes.replace(-1, np.nan).astype(float)
            ok = x.notna() & ys.notna()
            if ok.sum() < 10 or x[ok].nunique() < 2:
                continue
            try:
                if self.method == "single_feature_auc" and len(classes) == 2:
                    from sklearn.metrics import roc_auc_score

                    score = roc_auc_score(ys[ok] == classes[1], x[ok])
                    score = max(score, 1 - score)
                else:
                    yy = ys[ok].astype(float) if is_numeric(ys) else ys[ok].astype("category").cat.codes.astype(float)
                    score = abs(np.corrcoef(x[ok], yy)[0, 1])
            except Exception:
                continue
            if score >= self.threshold:
                self.suspects_[c] = float(score)
        if self.suspects_:
            log.warning("Possible target leakage (%s >= %.2f): %s", self.method, self.threshold, self.suspects_)
            if self.action == "drop":
                self.columns_to_drop_ = list(self.suspects_)


@register_component("cast_types", "transformer")
class CastTypes(DSCTransformer):
    """Cast columns to their semantic type (``{col: numeric|categorical|datetime|boolean}``) or the inferred one."""

    def __init__(self, schema: dict | None = None, infer: bool = False):
        self.schema = schema
        self.infer = infer

    def _fit(self, X, y=None):
        mapping = dict(self.schema or {})
        if self.infer:
            inferred = infer_schema(X)
            for c, info in inferred.items():
                mapping.setdefault(c, info.type)
        self.mapping_ = {c: (t["type"] if isinstance(t, dict) else t) for c, t in mapping.items() if c in X.columns}

    def _transform(self, X):
        from ..schema import to_datetime

        X = X.copy()
        for c, t in self.mapping_.items():
            if c not in X.columns:
                continue
            if t == "numeric":
                X[c] = pd.to_numeric(X[c], errors="coerce")
            elif t in ("categorical", "ordinal", "id"):
                X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
                X[c] = X[c].map(lambda v: v if (isinstance(v, float) and np.isnan(v)) else str(v))
            elif t == "datetime":
                X[c] = to_datetime(X[c])
        return X


@register_component("outlier_clip", "transformer")
class OutlierClip(DSCTransformer):
    """Cap numeric values at fitted bounds: ``iqr`` | ``zscore`` | ``mad`` (``factor``) or ``quantile`` (``quantiles``)."""

    def __init__(self, method: str = "iqr", factor: float = 3.0, quantiles: tuple = (0.01, 0.99), columns: Any = None):
        self.method = method
        self.factor = factor
        self.quantiles = quantiles
        self.columns = columns

    def _fit(self, X, y=None):
        self.bounds_ = {}
        for c in resolve_columns(X, self.columns):
            if not is_numeric(X[c]) or X[c].notna().sum() == 0 or str(c).endswith("__missing"):
                continue
            v = X[c].astype(float)
            if self.method == "quantile":
                lo, hi = v.quantile(self.quantiles[0]), v.quantile(self.quantiles[1])
            elif self.method == "iqr":
                q1, q3 = v.quantile(0.25), v.quantile(0.75)
                lo, hi = q1 - self.factor * (q3 - q1), q3 + self.factor * (q3 - q1)
            elif self.method == "zscore":
                lo, hi = v.mean() - self.factor * v.std(), v.mean() + self.factor * v.std()
            elif self.method == "mad":
                med = v.median()
                mad = (v - med).abs().median() * 1.4826
                lo, hi = med - self.factor * mad, med + self.factor * mad
            else:
                raise ValueError(f"Unknown outlier_clip method '{self.method}'")
            self.bounds_[c] = (float(lo), float(hi))

    def _transform(self, X):
        X = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            if c in X.columns:
                X[c] = X[c].astype(float).clip(lo, hi)
        return X


@register_component("rare_categories", "transformer")
class RareCategories(DSCTransformer):
    """Group categories below ``min_frequency`` (share if < 1, else count) or beyond ``max_categories`` into ``other_label``."""

    def __init__(self, min_frequency: float | None = 0.01, max_categories: int | None = None,
                 other_label: str = "__other__", columns: Any = None):
        self.min_frequency = min_frequency
        self.max_categories = max_categories
        self.other_label = other_label
        self.columns = columns

    def _fit(self, X, y=None):
        self.keep_ = {}
        cols = resolve_columns(X, self.columns if self.columns is not None else "categorical")
        for c in cols:
            vc = X[c].dropna().astype(str).value_counts()
            if vc.empty:
                continue
            keep = vc
            if self.min_frequency is not None:
                thr = self.min_frequency * vc.sum() if self.min_frequency < 1 else self.min_frequency
                keep = keep[keep >= thr]
            if self.max_categories is not None:
                keep = keep.head(self.max_categories)
            self.keep_[c] = set(keep.index)

    def _transform(self, X):
        X = X.copy()
        for c, keep in self.keep_.items():
            if c in X.columns:
                s = X[c]
                as_str = s.astype(str)
                X[c] = np.where(s.isna(), None, np.where(as_str.isin(keep), as_str, self.other_label))
                X[c] = X[c].astype(object)
        return X


@register_component("string_clean", "transformer")
class StringClean(DSCTransformer):
    """Normalise string columns: lower-case, strip, unify null tokens."""

    def __init__(self, lower: bool = True, strip: bool = True, normalize_unicode: bool = True,
                 null_tokens: tuple = ("", "NA", "N/A", "null", "NULL", "None", "?", "nan"), columns: Any = None):
        self.lower = lower
        self.strip = strip
        self.normalize_unicode = normalize_unicode
        self.null_tokens = null_tokens
        self.columns = columns

    def _fit(self, X, y=None):
        self.columns_ = resolve_columns(X, self.columns if self.columns is not None else "categorical")

    def _transform(self, X):
        import unicodedata

        X = X.copy()
        nulls = set(self.null_tokens)
        for c in self.columns_:
            if c not in X.columns:
                continue

            def clean(v: Any) -> Any:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return np.nan
                s = str(v)
                if self.normalize_unicode:
                    s = unicodedata.normalize("NFKC", s)
                if self.strip:
                    s = s.strip()
                if s in nulls:
                    return np.nan
                return s.lower() if self.lower else s

            X[c] = X[c].map(clean).astype(object)
        return X


@register_component("clean_feature_names", "transformer")
class CleanFeatureNames(DSCTransformer):
    """Make column names safe for every model library (alphanumeric + underscore, unique)."""

    def _fit(self, X, y=None):
        seen: dict = {}
        mapping = {}
        for c in X.columns:
            base = re.sub(r"[^0-9a-zA-Z_]+", "_", str(c)).strip("_") or "f"
            name, i = base, 1
            while name in seen:
                i += 1
                name = f"{base}_{i}"
            seen[name] = True
            mapping[c] = name
        self.mapping_ = mapping

    def _transform(self, X):
        out = X.rename(columns=self.mapping_)
        return out[[self.mapping_[c] for c in X.columns if c in self.mapping_]] if set(X.columns) <= set(self.mapping_) else out
