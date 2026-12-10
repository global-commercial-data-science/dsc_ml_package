"""Task definitions. Each ``TaskSpec`` says which models, metrics, CV and inference methods are valid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["TaskSpec", "TASKS", "infer_task", "register_task", "get_task", "is_list_valued"]


@dataclass(frozen=True)
class TaskSpec:
    name: str
    supervised: bool
    kinds: tuple  # component kinds that are native for the task, in lookup order
    default_metric: str
    prediction_methods: tuple
    wrap_kind: str | None = None  # kind whose non-native models get wrapped automatically
    classification: bool = False
    description: str = ""


TASKS: dict[str, TaskSpec] = {}


def register_task(spec: TaskSpec) -> TaskSpec:
    TASKS[spec.name] = spec
    return spec


register_task(TaskSpec("binary", True, ("classifier",), "roc_auc", ("predict", "predict_proba"), classification=True,
                       description="Two classes"))
register_task(TaskSpec("multiclass", True, ("classifier",), "f1_macro", ("predict", "predict_proba"), classification=True,
                       description="Three or more mutually exclusive classes"))
register_task(TaskSpec("multilabel", True, ("multilabel", "classifier"), "f1_micro", ("predict", "predict_proba"),
                       wrap_kind="classifier", classification=True, description="Several 0/1 labels per row"))
register_task(TaskSpec("regression", True, ("regressor",), "neg_root_mean_squared_error", ("predict",),
                       description="One numeric target"))
register_task(TaskSpec("multioutput_regression", True, ("multioutput", "regressor"), "neg_root_mean_squared_error",
                       ("predict",), wrap_kind="regressor", description="Several numeric targets"))
register_task(TaskSpec("clustering", False, ("clusterer",), "silhouette", ("predict",),
                       description="Segmentation without a target"))
register_task(TaskSpec("anomaly", False, ("anomaly",), "anomaly_average_precision", ("predict", "score_samples"),
                       description="Outlier / novelty detection; labels optional, used only for evaluation"))


def get_task(name: str) -> TaskSpec:
    try:
        return TASKS[name]
    except KeyError:
        raise KeyError(f"Unknown task '{name}'. Available: {sorted(TASKS)}") from None


def is_list_valued(y: Any) -> bool:
    if not isinstance(y, pd.Series):
        return False
    sample = y.dropna().head(50)
    return len(sample) > 0 and all(isinstance(v, (list, tuple, set, frozenset, np.ndarray)) for v in sample)


def _is_binary_frame(df: pd.DataFrame) -> bool:
    for c in df.columns:
        vals = set(pd.unique(df[c].dropna()))
        if not vals <= {0, 1}:
            return False
    return True


def infer_task(y: Any, max_class_levels: int = 20) -> str:
    """Infer the task from the target.

    * no target                       -> clustering
    * several 0/1 columns / lists      -> multilabel
    * several numeric columns          -> multioutput_regression
    * 2 distinct values                -> binary
    * non-numeric, or integer-like with <= ``max_class_levels`` values -> multiclass
    * otherwise numeric                -> regression
    """
    if y is None:
        return "clustering"
    if isinstance(y, pd.DataFrame) or (isinstance(y, np.ndarray) and y.ndim == 2 and y.shape[1] > 1):
        df = pd.DataFrame(y)
        if df.shape[1] == 1:
            return infer_task(df.iloc[:, 0], max_class_levels)
        return "multilabel" if _is_binary_frame(df) else "multioutput_regression"
    s = pd.Series(np.asarray(y).ravel()) if not isinstance(y, pd.Series) else y
    if is_list_valued(s):
        return "multilabel"
    s = s.dropna()
    n_unique = s.nunique()
    if n_unique <= 1:
        raise ValueError("Target has fewer than 2 distinct values")
    if n_unique == 2:
        return "binary"
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "multiclass"
    integer_like = bool(np.all(np.mod(s.astype(float), 1) == 0))
    if integer_like and n_unique <= max_class_levels:
        return "multiclass"
    return "regression"
