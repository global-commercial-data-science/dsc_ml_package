"""Regressors (natives also multi-output). Each ships a default search space."""

from __future__ import annotations

from typing import Any

from ..core.space import Choice, FloatRange, IntRange
from ..transform.target import TargetTransformed
from .base import model

R = ("regression",)
RM = ("regression", "multioutput_regression")


def _alpha(default=1.0):
    return lambda: {"alpha": FloatRange(1e-4, 1e2, log=True, default=default)}


def _rf_space():
    return {
        "n_estimators": IntRange(100, 600, default=100),
        "max_depth": Choice([None, 5, 10, 20]),
        "min_samples_leaf": IntRange(1, 20, log=True, default=1),
        "max_features": Choice([1.0, "sqrt", 0.5]),
    }


@model("linear", "regressor", "linear", tasks=RM)
def Linear(**p: Any):
    """Ordinary least squares."""
    from sklearn.linear_model import LinearRegression

    return LinearRegression(**p)


@model("ridge", "regressor", "linear", tasks=RM, space=_alpha())
def Ridge(**p: Any):
    """Ridge regression."""
    from sklearn.linear_model import Ridge as M

    return M(**p)


@model("lasso", "regressor", "linear", tasks=RM, space=lambda: {"alpha": FloatRange(1e-4, 10.0, log=True, default=1.0)})
def Lasso(**p: Any):
    """Lasso regression."""
    from sklearn.linear_model import Lasso as M

    return M(**{"max_iter": 5000, **p})


@model("elastic_net", "regressor", "linear", tasks=RM,
       space=lambda: {"alpha": FloatRange(1e-4, 10.0, log=True, default=1.0), "l1_ratio": FloatRange(0.05, 0.95, default=0.5)})
def ElasticNet(**p: Any):
    """Elastic net."""
    from sklearn.linear_model import ElasticNet as M

    return M(**{"max_iter": 5000, **p})


@model("huber", "regressor", "linear", tasks=R,
       space=lambda: {"epsilon": FloatRange(1.1, 2.0, default=1.35), "alpha": FloatRange(1e-5, 1.0, log=True, default=1e-4)})
def Huber(**p: Any):
    """Huber (outlier-robust) regression."""
    from sklearn.linear_model import HuberRegressor

    return HuberRegressor(**{"max_iter": 1000, **p})


@model("quantile", "regressor", "linear", tasks=R, space=lambda: {"alpha": FloatRange(1e-4, 1.0, log=True, default=1.0)})
def Quantile(quantile: float = 0.5, **p: Any):
    """Linear quantile regression (``quantile`` in (0, 1))."""
    from sklearn.linear_model import QuantileRegressor

    return QuantileRegressor(**{"quantile": quantile, "solver": "highs", **p})


@model("poisson", "regressor", "linear", tasks=R, space=_alpha())
def Poisson(**p: Any):
    """Poisson GLM (counts)."""
    from sklearn.linear_model import PoissonRegressor

    return PoissonRegressor(**{"max_iter": 1000, **p})


@model("tweedie", "regressor", "linear", tasks=R,
       space=lambda: {"alpha": FloatRange(1e-4, 1e2, log=True, default=1.0), "power": Choice([1.5, 1.2, 1.8])})
def Tweedie(**p: Any):
    """Tweedie GLM (``power`` 1-2 for compound Poisson-gamma)."""
    from sklearn.linear_model import TweedieRegressor

    return TweedieRegressor(**{"link": "log", "max_iter": 1000, **p})


@model("gamma", "regressor", "linear", tasks=R, space=_alpha())
def Gamma(**p: Any):
    """Gamma GLM (positive, skewed targets)."""
    from sklearn.linear_model import GammaRegressor

    return GammaRegressor(**{"max_iter": 1000, **p})


@model("bayesian_ridge", "regressor", "linear", tasks=R)
def BayesianRidge(**p: Any):
    """Bayesian ridge regression."""
    from sklearn.linear_model import BayesianRidge as M

    return M(**p)


@model("knn", "regressor", "neighbors", tasks=RM,
       space=lambda: {"n_neighbors": IntRange(3, 50, log=True, default=5), "weights": Choice(["uniform", "distance"])})
def KNN(**p: Any):
    """k-nearest neighbours."""
    from sklearn.neighbors import KNeighborsRegressor

    return KNeighborsRegressor(**p)


@model("svr", "regressor", "kernel", tasks=R,
       space=lambda: {"C": FloatRange(1e-2, 1e2, log=True, default=1.0), "epsilon": FloatRange(0.01, 1.0, log=True, default=0.1),
                      "gamma": Choice(["scale", "auto"])})
def SVR(scale_target: bool = True, **p: Any):
    """Support vector regression; ``scale_target`` standardises y (as the notebook did)."""
    from sklearn.svm import SVR as M

    est = M(**p)
    return TargetTransformed(est, method="standard") if scale_target else est


@model("linear_svr", "regressor", "linear", tasks=R, space=lambda: {"C": FloatRange(1e-3, 1e2, log=True, default=1.0)})
def LinearSVR(**p: Any):
    """Linear SVR."""
    from sklearn.svm import LinearSVR as M

    return M(**{"max_iter": 5000, **p})


@model("decision_tree", "regressor", "tree", tasks=RM,
       space=lambda: {"max_depth": Choice([None, 3, 5, 10, 20]), "min_samples_leaf": IntRange(1, 50, log=True, default=1)})
def DecisionTree(**p: Any):
    """Decision tree."""
    from sklearn.tree import DecisionTreeRegressor

    return DecisionTreeRegressor(**p)


@model("random_forest", "regressor", "tree", tasks=RM, space=_rf_space)
def RandomForest(**p: Any):
    """Random forest."""
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(**{"n_jobs": -1, **p})


@model("extra_trees", "regressor", "tree", tasks=RM, space=_rf_space)
def ExtraTrees(**p: Any):
    """Extremely randomised trees."""
    from sklearn.ensemble import ExtraTreesRegressor

    return ExtraTreesRegressor(**{"n_jobs": -1, **p})


@model("gradient_boosting", "regressor", "boosting", tasks=R,
       space=lambda: {"n_estimators": IntRange(50, 500, default=100), "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
                      "max_depth": IntRange(2, 8, default=3), "subsample": FloatRange(0.6, 1.0, default=1.0)})
def GradientBoosting(**p: Any):
    """sklearn gradient boosting."""
    from sklearn.ensemble import GradientBoostingRegressor

    return GradientBoostingRegressor(**p)


@model("hist_gradient_boosting", "regressor", "boosting", tasks=R,
       space=lambda: {"learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
                      "max_leaf_nodes": IntRange(15, 127, log=True, default=31),
                      "l2_regularization": FloatRange(1e-6, 10.0, log=True, default=1e-6),
                      "max_iter": IntRange(100, 500, default=100)})
def HistGradientBoosting(**p: Any):
    """Histogram gradient boosting (also ``loss='poisson'``/``'quantile'``)."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(**p)


@model("xgboost", "regressor", "boosting", tasks=R, requires=("xgboost",),
       space=lambda: {"n_estimators": IntRange(100, 800, default=300), "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
                      "max_depth": IntRange(3, 10, default=6), "subsample": FloatRange(0.6, 1.0, default=1.0),
                      "colsample_bytree": FloatRange(0.5, 1.0, default=1.0)})
def XGBoost(**p: Any):
    """XGBoost."""
    from xgboost import XGBRegressor

    return XGBRegressor(**{"n_jobs": -1, "verbosity": 0, **p})


@model("lightgbm", "regressor", "boosting", tasks=R, requires=("lightgbm",),
       space=lambda: {"n_estimators": IntRange(100, 800, default=100),
                      "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
                      "num_leaves": IntRange(15, 255, log=True, default=31),
                      "min_child_samples": IntRange(5, 100, log=True, default=20),
                      "subsample": FloatRange(0.6, 1.0, default=1.0),
                      "colsample_bytree": FloatRange(0.5, 1.0, default=1.0)})
def LightGBM(**p: Any):
    """LightGBM."""
    from lightgbm import LGBMRegressor

    return LGBMRegressor(**{"verbose": -1, **p})


@model("catboost", "regressor", "boosting", tasks=R, requires=("catboost",),
       space=lambda: {"iterations": IntRange(200, 1000, default=500), "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.05),
                      "depth": IntRange(4, 10, default=6)})
def CatBoost(**p: Any):
    """CatBoost."""
    from catboost import CatBoostRegressor

    return CatBoostRegressor(**{"verbose": 0, "allow_writing_files": False, **p})


@model("gaussian_process", "regressor", "gaussian_process", tasks=RM,
       space=lambda: {"alpha": FloatRange(1e-10, 1e-1, log=True, default=1e-10)})
def GaussianProcess(**p: Any):
    """Gaussian process regression (small data)."""
    from sklearn.gaussian_process import GaussianProcessRegressor

    return GaussianProcessRegressor(**{"normalize_y": True, **p})


@model("mlp_net", "regressor", "neural", tasks=RM,
       space=lambda: {"hidden_layer_sizes": Choice([(64,), (128,), (64, 32)]),
                      "alpha": FloatRange(1e-6, 1e-2, log=True, default=1e-4),
                      "learning_rate_init": FloatRange(1e-4, 1e-2, log=True, default=1e-3)})
def MLPNet(**p: Any):
    """Multi-layer perceptron (sklearn)."""
    from sklearn.neural_network import MLPRegressor

    return MLPRegressor(**{"max_iter": 1000, "early_stopping": True, **p})


@model("dummy", "regressor", "dummy", tasks=RM)
def Dummy(**p: Any):
    """Baseline: predicts the training mean."""
    from sklearn.dummy import DummyRegressor

    return DummyRegressor(**{"strategy": "mean", **p})
