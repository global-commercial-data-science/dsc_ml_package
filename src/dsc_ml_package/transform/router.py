"""Route columns to per-type sub-pipelines based on the inferred (or overridden) schema."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from ..core.base import DSCTransformer
from ..core.catalog import create_component, register_component
from ..core.logging import get_logger
from ..schema import DEFAULT_ID_PATTERN, infer_schema

log = get_logger("transform.router")


def make_step(spec: Any, kind: Any = "transformer") -> Any:
    """A component from an instance, a registered name, or ``{name: params}``."""
    if isinstance(spec, str):
        return create_component(spec, kind=kind)
    if isinstance(spec, dict) and len(spec) == 1:
        (name, params), = spec.items()
        return create_component(name, kind=kind, **(params or {}))
    return clone(spec)


def _steps(specs: Any) -> list:
    if specs is None:
        return []
    if not isinstance(specs, (list, tuple)):
        specs = [specs]
    return [make_step(s) for s in specs]


def _sub_pipeline(steps: list) -> Any:
    if not steps:
        return "passthrough"
    return Pipeline([(f"s{i}_{type(s).__name__.lower()}", s) for i, s in enumerate(steps)])


@register_component("column_router", "transformer")
class ColumnRouter(DSCTransformer):
    """Send each semantic column type through its own list of steps.

    ``numeric``, ``categorical``, ``boolean``, ``datetime``, ``ordinal``: lists of
    components (instances, names or ``{name: params}``); ``None`` = defaults.
    ``per_column``: ``{column | "re:<regex>": [steps]}`` overrides.
    ``overrides``: schema overrides ``{column: type | {type: ordinal, order: [...]}}``.
    ``id``, ``ignore`` and ``text`` columns are dropped (text modelling is out of scope).
    """

    def __init__(self, numeric: Any = None, categorical: Any = None, boolean: Any = None, datetime: Any = None,
                 ordinal: Any = None, per_column: dict | None = None, overrides: dict | None = None,
                 unique_ratio: float = 0.95, id_patterns: str | None = DEFAULT_ID_PATTERN,
                 date_parse_ratio: float = 0.9, max_numeric_levels: int = 0):
        self.numeric = numeric
        self.categorical = categorical
        self.boolean = boolean
        self.datetime = datetime
        self.ordinal = ordinal
        self.per_column = per_column
        self.overrides = overrides
        self.unique_ratio = unique_ratio
        self.id_patterns = id_patterns
        self.date_parse_ratio = date_parse_ratio
        self.max_numeric_levels = max_numeric_levels

    # defaults ---------------------------------------------------------
    def _default_steps(self, typ: str, schema: Any) -> list:
        from .dates import DateParts
        from .encode import BooleanEncode, Encode, OrdinalEncode
        from .impute import Impute

        if typ == "numeric":
            return [Impute("median")]
        if typ == "categorical":
            return [Impute("constant"), Encode()]
        if typ == "boolean":
            return [BooleanEncode(), Impute("most_frequent", add_indicator=False)]
        if typ == "datetime":
            return [DateParts(columns="re:.*", date_parse_ratio=0.0), Impute("median", add_indicator=False)]
        if typ == "ordinal":
            orders = {c: info.order for c, info in schema.items() if info.type == "ordinal"}
            return [OrdinalEncode(categories=orders)]
        return []

    def _type_steps(self, typ: str, schema: Any) -> list:
        given = getattr(self, typ)
        return _steps(given) if given is not None else self._default_steps(typ, schema)

    def _per_column_steps(self, X: pd.DataFrame, schema: Any) -> list:
        out, taken = [], set()
        for sel, specs in (self.per_column or {}).items():
            if isinstance(sel, str) and sel.startswith("re:"):
                rx = re.compile(sel[3:])
                cols = [c for c in X.columns if rx.search(str(c)) and c not in taken]
            else:
                cols = [sel] if sel in X.columns and sel not in taken else []
            cols = [c for c in cols if schema[c].type not in ("id", "ignore", "text")]
            if not cols:
                continue
            taken.update(cols)
            out.append((f"col_{len(out)}", _steps(specs), cols))
        return out

    def _build(self, X: pd.DataFrame) -> ColumnTransformer:
        schema = infer_schema(X, self.overrides, unique_ratio=self.unique_ratio, id_patterns=self.id_patterns,
                              date_parse_ratio=self.date_parse_ratio, max_numeric_levels=self.max_numeric_levels)
        self.schema_ = schema
        dropped = schema.columns("id", "ignore", "text")
        if dropped:
            log.info("ColumnRouter dropping id/ignore/text columns: %s", dropped[:20])
        transformers = []
        per_col = self._per_column_steps(X, schema)
        taken = {c for _, _, cols in per_col for c in cols}
        for typ in ("numeric", "categorical", "boolean", "datetime", "ordinal"):
            cols = [c for c in schema.columns(typ) if c not in taken]
            if cols:
                transformers.append((typ, _sub_pipeline(self._type_steps(typ, schema)), cols))
        for name, steps, cols in per_col:
            transformers.append((name, _sub_pipeline(steps), cols))
        ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
        return ct.set_output(transform="pandas")

    def fit_transform(self, X, y=None, **fit_params):
        X = self._frame(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.n_features_in_ = X.shape[1]
        self.ct_ = self._build(X)
        out = self.ct_.fit_transform(X, y) if self.ct_.transformers else pd.DataFrame(index=X.index)
        out = self._post(out)
        self.feature_names_out_ = list(out.columns)
        return out

    def fit(self, X, y=None, **fit_params):
        self.fit_transform(X, y)
        return self

    def _post(self, out: pd.DataFrame) -> pd.DataFrame:
        obj = [c for c in out.columns if out[c].dtype == object]
        for c in obj:  # leftover object columns from passthrough lists
            converted = pd.to_numeric(out[c], errors="coerce")
            if converted.notna().sum() == out[c].notna().sum():
                out[c] = converted
        return out

    def _transform(self, X):
        if not self.ct_.transformers:
            return pd.DataFrame(index=X.index)
        return self._post(self.ct_.transform(X))
