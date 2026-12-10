"""dsc_ml_package: composable AutoML building blocks for the Snowflake ML platform.

Top-level names are imported lazily so that scoring a registered model (which
imports only the transformer modules it needs) never pulls in optional or heavy
dependencies such as matplotlib, PyYAML or the Snowflake client.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY = {
    "Optimizer": "dsc_ml_package.optimize",
    "OptimizationResult": "dsc_ml_package.optimize",
    "AutoML": "dsc_ml_package.automl",
    "build_pipeline": "dsc_ml_package.pipeline",
    "inference_pipeline": "dsc_ml_package.pipeline",
    "load_spec": "dsc_ml_package.pipeline",
    "build_optimizer": "dsc_ml_package.pipeline",
    "run_spec": "dsc_ml_package.pipeline",
    "Choice": "dsc_ml_package.core.space",
    "IntRange": "dsc_ml_package.core.space",
    "FloatRange": "dsc_ml_package.core.space",
    "register_component": "dsc_ml_package.core.catalog",
    "register_metric": "dsc_ml_package.core.catalog",
    "list_components": "dsc_ml_package.core.catalog",
    "create_component": "dsc_ml_package.core.catalog",
    "infer_task": "dsc_ml_package.tasks",
    "infer_schema": "dsc_ml_package.schema",
}

__all__ = sorted(_LAZY) + ["__version__"]


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'dsc_ml_package' has no attribute {name!r}")
