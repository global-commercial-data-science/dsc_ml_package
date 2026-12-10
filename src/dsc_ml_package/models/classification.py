"""Classifiers (binary, multiclass; natives also multilabel). Each ships a default search space."""

from __future__ import annotations

from typing import Any

from ..core.space import Choice, FloatRange, IntRange
from .base import EncodedLabelClassifier, model

BM = ("binary", "multiclass")
BML = ("binary", "multiclass", "multilabel")


def _rf_space():
    return {
        "n_estimators": IntRange(100, 600, default=100),
        "max_depth": Choice([None, 5, 10, 20]),
        "min_samples_leaf": IntRange(1, 20, log=True, default=1),
        "max_features": Choice(["sqrt", 0.5, 1.0]),
    }


def _gbm_space():
    return {
        "n_estimators": IntRange(100, 800, default=300),
        "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
        "max_depth": IntRange(3, 10, default=6),
        "subsample": FloatRange(0.6, 1.0, default=1.0),
        "colsample_bytree": FloatRange(0.5, 1.0, default=1.0),
    }


@model("logistic", "classifier", "linear", tasks=BM,
       space=lambda: {"C": FloatRange(1e-3, 1e2, log=True, default=1.0)})
def Logistic(**p: Any):
    """Logistic regression."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(**{"max_iter": 2000, **p})


@model("ridge_classifier", "classifier", "linear", tasks=BM,
       space=lambda: {"alpha": FloatRange(1e-3, 1e2, log=True, default=1.0)})
def RidgeClassifier(**p: Any):
    """Ridge classifier (no predict_proba; calibrated automatically when needed)."""
    from sklearn.linear_model import RidgeClassifier as M

    return M(**p)


@model("sgd", "classifier", "linear", tasks=BM,
       space=lambda: {"alpha": FloatRange(1e-6, 1e-2, log=True, default=1e-4), "penalty": Choice(["l2", "l1", "elasticnet"])})
def SGD(**p: Any):
    """Linear model trained with SGD (log loss)."""
    from sklearn.linear_model import SGDClassifier

    return SGDClassifier(**{"loss": "log_loss", "max_iter": 2000, "tol": 1e-4, **p})


@model("lda", "classifier", "linear", tasks=BM, space=lambda: {"solver": Choice(["svd", "lsqr"])})
def LDA(**p: Any):
    """Linear discriminant analysis."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    return LinearDiscriminantAnalysis(**p)


@model("qda", "classifier", "bayes", tasks=BM, space=lambda: {"reg_param": FloatRange(0.0, 1.0, default=0.0)})
def QDA(**p: Any):
    """Quadratic discriminant analysis."""
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    return QuadraticDiscriminantAnalysis(**p)


@model("naive_bayes", "classifier", "bayes", tasks=BM,
       space=lambda: {"var_smoothing": FloatRange(1e-11, 1e-6, log=True, default=1e-9)})
def NaiveBayes(variant: str = "gaussian", **p: Any):
    """Naive Bayes: gaussian | multinomial | bernoulli | complement | categorical."""
    from sklearn import naive_bayes as nb

    cls = {"gaussian": nb.GaussianNB, "multinomial": nb.MultinomialNB, "bernoulli": nb.BernoulliNB,
           "complement": nb.ComplementNB, "categorical": nb.CategoricalNB}[variant]
    if variant != "gaussian":
        p.pop("var_smoothing", None)
    return cls(**p)


@model("knn", "classifier", "neighbors", tasks=BML,
       space=lambda: {"n_neighbors": IntRange(3, 50, log=True, default=5), "weights": Choice(["uniform", "distance"])})
def KNN(**p: Any):
    """k-nearest neighbours."""
    from sklearn.neighbors import KNeighborsClassifier

    return KNeighborsClassifier(**p)


@model("svm", "classifier", "kernel", tasks=BM,
       space=lambda: {"C": FloatRange(1e-2, 1e2, log=True, default=1.0), "gamma": Choice(["scale", "auto"]),
                      "kernel": Choice(["rbf", "poly", "sigmoid"])})
def SVM(calibrate: bool = False, calibration_method: str = "sigmoid", **p: Any):
    """Support vector classifier; ``calibrate=True`` wraps it for probabilities (as the notebook did)."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC

    est = SVC(**p)
    return CalibratedClassifierCV(est, method=calibration_method, cv=3) if calibrate else est


@model("linear_svm", "classifier", "linear", tasks=BM,
       space=lambda: {"C": FloatRange(1e-3, 1e2, log=True, default=1.0)})
def LinearSVM(**p: Any):
    """Linear SVM (calibrated automatically when probabilities are needed)."""
    from sklearn.svm import LinearSVC

    return LinearSVC(**{"max_iter": 5000, **p})


@model("decision_tree", "classifier", "tree", tasks=BML,
       space=lambda: {"max_depth": Choice([None, 3, 5, 10, 20]), "min_samples_leaf": IntRange(1, 50, log=True, default=1),
                      "criterion": Choice(["gini", "entropy"])})
def DecisionTree(**p: Any):
    """Decision tree."""
    from sklearn.tree import DecisionTreeClassifier

    return DecisionTreeClassifier(**p)


@model("random_forest", "classifier", "tree", tasks=BML, space=_rf_space)
def RandomForest(**p: Any):
    """Random forest."""
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(**{"n_jobs": -1, **p})


@model("extra_trees", "classifier", "tree", tasks=BML, space=_rf_space)
def ExtraTrees(**p: Any):
    """Extremely randomised trees."""
    from sklearn.ensemble import ExtraTreesClassifier

    return ExtraTreesClassifier(**{"n_jobs": -1, **p})


@model("gradient_boosting", "classifier", "boosting", tasks=BM,
       space=lambda: {"n_estimators": IntRange(50, 500, default=100), "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
                      "max_depth": IntRange(2, 8, default=3), "subsample": FloatRange(0.6, 1.0, default=1.0)})
def GradientBoosting(**p: Any):
    """sklearn gradient boosting."""
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier(**p)


@model("hist_gradient_boosting", "classifier", "boosting", tasks=BM,
       space=lambda: {"learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
                      "max_leaf_nodes": IntRange(15, 127, log=True, default=31),
                      "l2_regularization": FloatRange(1e-6, 10.0, log=True, default=1e-6),
                      "max_iter": IntRange(100, 500, default=100)})
def HistGradientBoosting(**p: Any):
    """Histogram gradient boosting (handles NaN natively)."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**p)


@model("adaboost", "classifier", "boosting", tasks=BM,
       space=lambda: {"n_estimators": IntRange(50, 400, default=50), "learning_rate": FloatRange(0.01, 2.0, log=True, default=1.0)})
def AdaBoost(**p: Any):
    """AdaBoost."""
    from sklearn.ensemble import AdaBoostClassifier

    return AdaBoostClassifier(**p)


@model("xgboost", "classifier", "boosting", tasks=BM, requires=("xgboost",), space=_gbm_space)
def XGBoost(**p: Any):
    """XGBoost (labels encoded automatically)."""
    from xgboost import XGBClassifier

    return EncodedLabelClassifier(XGBClassifier(**{"n_jobs": -1, "verbosity": 0, **p}))


@model("lightgbm", "classifier", "boosting", tasks=BM, requires=("lightgbm",),
       space=lambda: {"n_estimators": IntRange(100, 800, default=100),
                      "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.1),
                      "num_leaves": IntRange(15, 255, log=True, default=31),
                      "min_child_samples": IntRange(5, 100, log=True, default=20),
                      "subsample": FloatRange(0.6, 1.0, default=1.0),
                      "colsample_bytree": FloatRange(0.5, 1.0, default=1.0)})
def LightGBM(**p: Any):
    """LightGBM."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**{"verbose": -1, **p})


@model("catboost", "classifier", "boosting", tasks=BM, requires=("catboost",),
       space=lambda: {"iterations": IntRange(200, 1000, default=500), "learning_rate": FloatRange(0.01, 0.3, log=True, default=0.05),
                      "depth": IntRange(4, 10, default=6)})
def CatBoost(**p: Any):
    """CatBoost."""
    from catboost import CatBoostClassifier

    return CatBoostClassifier(**{"verbose": 0, "allow_writing_files": False, **p})


@model("mlp_net", "classifier", "neural", tasks=BML,
       space=lambda: {"hidden_layer_sizes": Choice([(64,), (128,), (64, 32)]),
                      "alpha": FloatRange(1e-6, 1e-2, log=True, default=1e-4),
                      "learning_rate_init": FloatRange(1e-4, 1e-2, log=True, default=1e-3)})
def MLPNet(**p: Any):
    """Multi-layer perceptron (sklearn)."""
    from sklearn.neural_network import MLPClassifier

    return MLPClassifier(**{"max_iter": 500, "early_stopping": True, **p})


@model("dummy", "classifier", "dummy", tasks=BML)
def Dummy(**p: Any):
    """Baseline: predicts class priors."""
    from sklearn.dummy import DummyClassifier

    return DummyClassifier(**{"strategy": "prior", **p})
