"""The result of an optimization run."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class OptimizationResult:
    task: str
    target: Any
    leaderboard: pd.DataFrame
    best_name: str
    best_stage: str
    best_pipeline: Any
    inference_pipeline: Any
    best_params: dict
    trials: pd.DataFrame
    holdout_metrics: dict
    scoring: list
    refit_metric: str
    resolved_config: dict
    X_sample: pd.DataFrame
    X_test: pd.DataFrame | None = None
    y_test: Any = None
    classes: list | None = None
    label_names: list | None = None
    feature_names_in: list = field(default_factory=list)
    nested_scores: list | None = None
    duration_s: float = 0.0
    _figures: dict | None = field(default=None, repr=False)

    # ---------------------------------------------------------------- scoring
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.inference_pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.inference_pipeline.predict_proba(X)

    # ---------------------------------------------------------------- reporting
    @property
    def figures(self) -> dict:
        """Figures for the best model on the holdout data (computed once)."""
        if self._figures is None:
            from ..evaluation.plots import figures_for_result

            self._figures = figures_for_result(self)
        return self._figures

    def feature_importance(self, method: str = "permutation", n_repeats: int = 5) -> pd.DataFrame:
        from ..evaluation.explain import feature_importance

        X = self.X_test if self.X_test is not None and len(self.X_test) else self.X_sample
        y = self.y_test if self.X_test is not None and len(self.X_test) else None
        return feature_importance(self, X, y, method=method, n_repeats=n_repeats)

    def model_card(self, title: str | None = None) -> str:
        from ..evaluation.model_card import model_card

        return model_card(self, title)

    def to_yaml(self) -> str:
        from ..core.config import dump_yaml

        return dump_yaml({"best": {"candidate": self.best_name, "stage": self.best_stage, "params": _plain(self.best_params)},
                          "config": _plain(self.resolved_config)})

    def save(self, path: str) -> None:
        import joblib

        figs, self._figures = self._figures, None
        try:
            joblib.dump(self, path)
        finally:
            self._figures = figs

    @staticmethod
    def load(path: str) -> OptimizationResult:
        import joblib

        return joblib.load(path)

    def summary(self) -> str:
        top = self.leaderboard.head(5)
        return f"task={self.task} best={self.best_name} ({self.best_stage})\n{top.to_string(index=False)}"


def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (np.integer, np.floating)):
        return v.item()
    return repr(v)
