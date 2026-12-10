"""Scaling of numeric columns. ``method`` is searchable (``Choice([...])``)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.base import DSCTransformer
from ..core.catalog import register_component
from ..core.logging import get_logger
from ..schema import is_numeric, resolve_columns

log = get_logger("transform.scale")

SCALERS = (
    "standard",
    "minmax",
    "maxabs",
    "robust",
    "quantile_uniform",
    "quantile_normal",
    "normalize_l1",
    "normalize_l2",
    "power_yeo_johnson",
    "power_box_cox",
    "log1p",
    "none",
    "auto",
)

NO_SCALING_FAMILIES = {"tree", "boosting", "dummy"}


def make_scaler(method: str, feature_range=(0, 1), quantile_range=(25.0, 75.0), n_quantiles=1000, random_state=0):
    from sklearn import preprocessing as pp

    if method == "standard":
        return pp.StandardScaler()
    if method == "minmax":
        return pp.MinMaxScaler(feature_range=tuple(feature_range))
    if method == "maxabs":
        return pp.MaxAbsScaler()
    if method == "robust":
        return pp.RobustScaler(quantile_range=tuple(quantile_range))
    if method in ("quantile_uniform", "quantile_normal"):
        return pp.QuantileTransformer(n_quantiles=n_quantiles, output_distribution=method.split("_")[1],
                                      random_state=random_state)
    if method in ("normalize_l1", "normalize_l2"):
        return pp.Normalizer(norm=method.split("_")[1])
    if method == "power_yeo_johnson":
        return pp.PowerTransformer(method="yeo-johnson")
    if method == "power_box_cox":
        return pp.PowerTransformer(method="box-cox")
    if method == "log1p":
        return pp.FunctionTransformer(_signed_log1p, inverse_func=_signed_expm1, check_inverse=False)
    raise ValueError(f"Unknown scaler '{method}'. Use one of {SCALERS}")


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def _signed_expm1(x):
    return np.sign(x) * np.expm1(np.abs(x))


@register_component("scale", "transformer")
class Scale(DSCTransformer):
    """Scale numeric columns.

    ``method``: standard | minmax | maxabs | robust | quantile_uniform |
    quantile_normal | normalize_l1 | normalize_l2 | power_yeo_johnson |
    power_box_cox | log1p | none | auto. ``auto`` is resolved by the optimizer
    (no scaling for tree/boosting models, ``standard`` otherwise).
    """

    def __init__(
        self,
        method: str = "standard",
        columns: Any = None,
        feature_range: tuple = (0, 1),
        quantile_range: tuple = (25.0, 75.0),
        n_quantiles: int = 1000,
        exclude_indicators: bool = True,
        random_state: int = 0,
    ):
        self.method = method
        self.columns = columns
        self.feature_range = feature_range
        self.quantile_range = quantile_range
        self.n_quantiles = n_quantiles
        self.exclude_indicators = exclude_indicators
        self.random_state = random_state

    def _dsc_resolve_auto(self, context: dict) -> None:
        if self.method == "auto":
            self.method = "none" if context.get("family") in NO_SCALING_FAMILIES else "standard"

    def _fit(self, X, y=None):
        method = "standard" if self.method == "auto" else self.method
        cols = [c for c in resolve_columns(X, self.columns) if is_numeric(X[c])]
        if self.exclude_indicators:
            cols = [c for c in cols if not str(c).endswith("__missing")]
        self.columns_ = cols
        self.method_ = method
        self.scaler_ = None
        if method == "none" or not cols:
            return
        data = X[cols].astype(float)
        if method == "power_box_cox" and (data <= 0).any().any():
            log.warning("box_cox needs positive values; using yeo_johnson instead")
            method = self.method_ = "power_yeo_johnson"
        if method.startswith("normalize"):
            data = data.fillna(0.0)
        n_q = min(self.n_quantiles, max(len(data), 10))
        self.scaler_ = make_scaler(method, self.feature_range, self.quantile_range, n_q, self.random_state).fit(data)

    def _transform(self, X):
        if self.scaler_ is None:
            return X
        X = X.copy()
        cols = self.columns_
        data = X[cols].astype(float)
        if self.method_.startswith("normalize"):
            data = data.fillna(0.0)
        X[cols] = np.asarray(self.scaler_.transform(data), dtype=float)
        return X
