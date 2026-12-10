"""Optional-dependency helpers: fail with an actionable message, never at import time."""

from __future__ import annotations

import importlib
import importlib.util
from functools import cache
from types import ModuleType

# import name -> pip distribution name
PIP_NAMES = {
    "sklearn": "scikit-learn",
    "imblearn": "imbalanced-learn",
    "umap": "umap-learn",
    "iterstrat": "iterative-stratification",
    "yaml": "pyyaml",
    "snowflake": "snowflake-ml-python",
}

# import name -> extra that installs it
EXTRAS = {
    "xgboost": "boost",
    "lightgbm": "boost",
    "catboost": "boost",
    "optuna": "tune",
    "kmodes": "cluster",
    "umap": "cluster",
    "iterstrat": "multilabel",
    "shap": "explain",
    "holidays": "dates",
    "snowflake": "snowflake",
    "snowflake.ml": "snowflake",
    "snowflake.snowpark": "snowflake",
}


@cache
def is_available(module: str) -> bool:
    """True when ``module`` is installed *and* imports (native libraries load)."""
    try:
        if importlib.util.find_spec(module) is None:
            return False
    except (ImportError, ValueError):
        return False
    try:
        importlib.import_module(module)
        return True
    except Exception:  # e.g. OSError when a native dependency such as libomp is missing
        return False


def require(module: str, feature: str = "") -> ModuleType:
    """Import ``module`` or raise an ImportError naming the extra to install."""
    try:
        return importlib.import_module(module)
    except Exception as exc:  # ImportError, OSError, library-specific load errors
        extra = EXTRAS.get(module, EXTRAS.get(module.split(".")[0]))
        what = feature or module
        hint = f'pip install "dsc-ml-package[{extra}]"' if extra else f"pip install {pip_name(module)}"
        raise ImportError(f"{what} needs the '{pip_name(module)}' package: {hint}") from exc


def pip_name(module: str) -> str:
    root = module.split(".")[0]
    return PIP_NAMES.get(module, PIP_NAMES.get(root, root.replace("_", "-")))
