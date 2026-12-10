"""AutoPreprocessor: schema-driven preprocessing with flat, searchable options."""

from __future__ import annotations

from typing import Any

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..schema import DEFAULT_ID_PATTERN, infer_schema
from .cleaning import OutlierClip, RareCategories
from .dates import DateParts
from .encode import BooleanEncode, Encode, OrdinalEncode
from .impute import Impute
from .numeric import FunctionTransform, PowerTransform
from .router import ColumnRouter, make_step
from .scale import NO_SCALING_FAMILIES, Scale

_TRANSFORMS = {"log1p", "log", "sqrt", "reciprocal"}


@register_component("auto_preprocessor", "transformer")
class AutoPreprocessor(DSCTransformer):
    """Impute, transform, scale and encode every column by semantic type.

    Every option is a plain value, so any of them can be given a search space,
    e.g. ``scale=Choice(["standard", "robust", "quantile_normal"])``.
    """

    def __init__(
        self,
        numeric_impute: str = "median",
        add_indicator: Any = "auto",
        outlier_clip: str | None = None,
        power: str | None = None,
        scale: str = "auto",
        cat_impute: str = "constant",
        rare_min_frequency: float | None = 0.01,
        encode_low: Any = "onehot",
        encode_high: Any = "target",
        cardinality_cutoff: int = 15,
        max_categories: int | None = None,
        date_parts: tuple = ("year", "month", "day", "dayofweek"),
        cyclical: bool = True,
        elapsed_from: Any = None,
        per_column: dict | None = None,
        overrides: dict | None = None,
        unique_ratio: float = 0.95,
        id_patterns: str | None = DEFAULT_ID_PATTERN,
        date_parse_ratio: float = 0.9,
        max_numeric_levels: int = 0,
    ):
        self.numeric_impute = numeric_impute
        self.add_indicator = add_indicator
        self.outlier_clip = outlier_clip
        self.power = power
        self.scale = scale
        self.cat_impute = cat_impute
        self.rare_min_frequency = rare_min_frequency
        self.encode_low = encode_low
        self.encode_high = encode_high
        self.cardinality_cutoff = cardinality_cutoff
        self.max_categories = max_categories
        self.date_parts = date_parts
        self.cyclical = cyclical
        self.elapsed_from = elapsed_from
        self.per_column = per_column
        self.overrides = overrides
        self.unique_ratio = unique_ratio
        self.id_patterns = id_patterns
        self.date_parse_ratio = date_parse_ratio
        self.max_numeric_levels = max_numeric_levels

    def _dsc_resolve_auto(self, context: dict) -> None:
        if self.scale == "auto":
            self.scale = "none" if context.get("family") in NO_SCALING_FAMILIES else "standard"

    # step builders ----------------------------------------------------
    def _numeric_steps(self, impute=None, transform=None, scale=None, outliers=None) -> list:
        steps: list = [Impute(impute or self.numeric_impute, add_indicator=self.add_indicator)]
        clip = outliers if outliers is not None else self.outlier_clip
        if clip:
            steps.append(OutlierClip(**clip) if isinstance(clip, dict) else OutlierClip(method=clip))
        tr = transform or self.power
        if tr in ("yeo_johnson", "box_cox"):
            steps.append(PowerTransform(method=tr))
        elif tr in _TRANSFORMS:
            steps.append(FunctionTransform(func=tr))
        sc = scale or self.scale
        steps.append(Scale(method="standard" if sc == "auto" else sc))
        return steps

    def _categorical_steps(self, impute=None, encode=None) -> list:
        steps: list = []
        if self.rare_min_frequency:
            steps.append(RareCategories(min_frequency=self.rare_min_frequency))
        steps.append(Impute(impute or self.cat_impute, add_indicator=False))
        low = encode or self.encode_low
        high = encode or self.encode_high
        low_params = {"max_categories": self.max_categories} if (low == "onehot" and self.max_categories) else None
        steps.append(Encode(low=low, high=high, cutoff=self.cardinality_cutoff, low_params=low_params))
        return steps

    def _per_column(self, schema) -> dict:
        out = {}
        for sel, spec in (self.per_column or {}).items():
            if isinstance(spec, (list, tuple)) or not isinstance(spec, dict) or not (
                set(spec) <= {"impute", "transform", "scale", "outliers", "encode", "type"}
            ):
                out[sel] = spec if isinstance(spec, (list, tuple)) else [make_step(spec)]
                continue
            col_type = None
            if sel in schema:
                col_type = schema[sel].type
            if spec.get("encode") or col_type in ("categorical",):
                out[sel] = self._categorical_steps(spec.get("impute"), spec.get("encode"))
            else:
                imp = spec.get("impute")
                imp = imp.get("strategy") if isinstance(imp, dict) else imp
                out[sel] = self._numeric_steps(imp, spec.get("transform"), spec.get("scale"), spec.get("outliers"))
        return out

    def _router(self, X) -> ColumnRouter:
        schema = infer_schema(X, self.overrides, unique_ratio=self.unique_ratio, id_patterns=self.id_patterns,
                              date_parse_ratio=self.date_parse_ratio, max_numeric_levels=self.max_numeric_levels)
        orders = {c: i.order for c, i in schema.items() if i.type == "ordinal"}
        return ColumnRouter(
            numeric=self._numeric_steps(),
            categorical=self._categorical_steps(),
            boolean=[BooleanEncode(), Impute("most_frequent", add_indicator=False)],
            datetime=[DateParts(columns="re:.*", parts=tuple(self.date_parts), cyclical=self.cyclical,
                                elapsed_from=self.elapsed_from, date_parse_ratio=0.0),
                      Impute("median", add_indicator=False),
                      Scale(method="standard" if self.scale == "auto" else self.scale)],
            ordinal=[OrdinalEncode(categories=orders)],
            per_column=self._per_column(schema),
            overrides=self.overrides,
            unique_ratio=self.unique_ratio,
            id_patterns=self.id_patterns,
            date_parse_ratio=self.date_parse_ratio,
            max_numeric_levels=self.max_numeric_levels,
        )

    def fit_transform(self, X, y=None, **fit_params):
        X = self._frame(X)
        self.feature_names_in_ = list(X.columns)
        self.n_features_in_ = X.shape[1]
        self.router_ = self._router(X)
        out = self.router_.fit_transform(X, y)
        self.schema_ = self.router_.schema_
        self.feature_names_out_ = list(out.columns)
        return out

    def fit(self, X, y=None, **fit_params):
        self.fit_transform(X, y)
        return self

    def _transform(self, X):
        return self.router_.transform(X)
