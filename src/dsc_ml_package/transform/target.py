"""Target transforms for regression (``method`` is searchable)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone

from .scale import _signed_expm1, _signed_log1p

TARGET_TRANSFORMS = ("none", "log1p", "box_cox", "yeo_johnson", "quantile_normal", "standard")


def make_target_transformer(method: str) -> Any:
    from sklearn import preprocessing as pp

    if method == "log1p":
        return pp.FunctionTransformer(_signed_log1p, inverse_func=_signed_expm1, check_inverse=False)
    if method == "box_cox":
        return pp.PowerTransformer(method="box-cox")
    if method == "yeo_johnson":
        return pp.PowerTransformer(method="yeo-johnson")
    if method == "quantile_normal":
        return pp.QuantileTransformer(output_distribution="normal", n_quantiles=1000)
    if method == "standard":
        return pp.StandardScaler()
    raise ValueError(f"Unknown target transform '{method}'. Use one of {TARGET_TRANSFORMS}")


class TargetTransformed(RegressorMixin, BaseEstimator):
    """Fit ``regressor`` on a transformed target and invert predictions."""

    def __init__(self, regressor: Any = None, method: str = "standard"):
        self.regressor = regressor
        self.method = method

    def fit(self, X, y, **fit_params):
        from sklearn.compose import TransformedTargetRegressor

        if self.method in (None, "none"):
            self.model_ = clone(self.regressor).fit(X, y, **fit_params)
        else:
            method = self.method
            if method == "box_cox" and np.nanmin(np.asarray(y, dtype=float)) <= 0:
                method = "yeo_johnson"
            transformer = make_target_transformer(method)
            if method == "quantile_normal":
                transformer.set_params(n_quantiles=min(1000, len(y)))
            self.model_ = TransformedTargetRegressor(regressor=clone(self.regressor), transformer=transformer,
                                                     check_inverse=False).fit(X, y, **fit_params)
        if hasattr(self.model_, "n_features_in_"):
            self.n_features_in_ = self.model_.n_features_in_
        return self

    def predict(self, X):
        return self.model_.predict(X)

    @property
    def feature_importances_(self):
        inner = getattr(self.model_, "regressor_", self.model_)
        return inner.feature_importances_
