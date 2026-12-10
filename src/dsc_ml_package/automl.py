"""Zero-config entry point: ``AutoML(preset="balanced").fit(df, target="y")``."""

from __future__ import annotations

from typing import Any

import pandas as pd


class AutoML:
    """Fit a preset (``fast`` | ``balanced`` | ``thorough`` | ``notebook_v1`` | ``clustering_default`` | team presets).

    Keyword overrides use the spec layout, e.g. ``AutoML("fast", optimize={"n_trials": 5})``.
    """

    def __init__(self, preset: str = "balanced", **spec_overrides: Any):
        self.preset = preset
        self.spec_overrides = spec_overrides

    def fit(self, data: pd.DataFrame, target: Any = None):
        from .pipeline.spec import build_optimizer, load_spec

        spec = load_spec({"preset": self.preset, **self.spec_overrides})
        if target is not None:
            spec["target"] = target
        self.spec_ = spec
        self.result_ = build_optimizer(spec, resolved=True).fit(data, spec.get("target"))
        return self.result_
