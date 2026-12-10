"""Cross-validation splitters and the train/holdout split."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn import model_selection as ms

from ..core.deps import is_available
from ..core.logging import get_logger

log = get_logger("optimize.cv")

CV_STRATEGIES = ("auto", "kfold", "stratified", "multilabel_stratified", "group", "stratified_group", "time_series",
                 "repeated", "holdout", "nested", "unsupervised")


def _min_class_count(y: Any) -> int:
    return int(pd.Series(np.asarray(y).ravel()).value_counts().min())


def make_cv(cv: Any = "auto", task: str = "binary", y: Any = None, n_splits: int = 5, groups: Any = None,
            ordered: bool = False, n_repeats: int = 3, shuffle: bool = True, random_state: int = 1,
            holdout_size: float = 0.2) -> Any:
    """Return an sklearn-style splitter for the task and data (or pass through a splitter object)."""
    if not isinstance(cv, str):
        return ms.KFold(int(cv), shuffle=shuffle, random_state=random_state) if isinstance(cv, int) else cv
    classification = task in ("binary", "multiclass")
    strategy = cv
    if strategy in ("auto", "nested"):
        if ordered:
            strategy = "time_series"
        elif groups is not None:
            strategy = "stratified_group" if classification else "group"
        elif classification:
            strategy = "stratified"
        elif task == "multilabel":
            strategy = "multilabel_stratified"
        else:
            strategy = "kfold"
    if strategy == "stratified":
        if y is not None and _min_class_count(y) < n_splits:
            log.info("Smallest class has fewer rows than n_splits; falling back to KFold")
            return ms.KFold(n_splits, shuffle=shuffle, random_state=random_state)
        return ms.StratifiedKFold(n_splits, shuffle=shuffle, random_state=random_state)
    if strategy == "multilabel_stratified":
        if is_available("iterstrat"):
            from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

            return MultilabelStratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
        log.info("iterative-stratification not installed; using KFold for multilabel")
        return ms.KFold(n_splits, shuffle=shuffle, random_state=random_state)
    if strategy == "group":
        return ms.GroupKFold(n_splits)
    if strategy == "stratified_group":
        return ms.StratifiedGroupKFold(n_splits, shuffle=shuffle, random_state=random_state)
    if strategy == "time_series":
        return ms.TimeSeriesSplit(n_splits)
    if strategy == "repeated":
        cls = ms.RepeatedStratifiedKFold if classification else ms.RepeatedKFold
        return cls(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    if strategy == "holdout":
        if classification:
            return ms.StratifiedShuffleSplit(1, test_size=holdout_size, random_state=random_state)
        return ms.ShuffleSplit(1, test_size=holdout_size, random_state=random_state)
    if strategy in ("kfold", "unsupervised"):
        return ms.KFold(n_splits, shuffle=shuffle, random_state=random_state)
    raise ValueError(f"Unknown cv '{cv}'. Use one of {CV_STRATEGIES}")


def holdout_split(X: pd.DataFrame, y: Any, task: str, size: float, groups: Any = None, ordered: bool = False,
                  random_state: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Row positions for (train, test). ``ordered`` keeps the last ``size`` share as test."""
    n = len(X)
    idx = np.arange(n)
    if not size:
        return idx, np.array([], dtype=int)
    if ordered:
        cut = int(round(n * (1 - size)))
        return idx[:cut], idx[cut:]
    if groups is not None:
        tr, te = next(ms.GroupShuffleSplit(1, test_size=size, random_state=random_state).split(X, groups=groups))
        return tr, te
    stratify = None
    if task in ("binary", "multiclass") and y is not None and _min_class_count(y) >= 2:
        stratify = np.asarray(y).ravel()
    tr, te = ms.train_test_split(idx, test_size=size, stratify=stratify, random_state=random_state)
    return np.sort(tr), np.sort(te)
