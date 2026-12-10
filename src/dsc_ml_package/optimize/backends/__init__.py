"""Search backends: ``local`` (in-process, joblib) and ``snowflake`` (Container Runtime tuner)."""

from __future__ import annotations

from typing import Any

from ..search import LocalSearch


def get_backend(name: str, **kwargs: Any) -> Any:
    if name == "local":
        kwargs.pop("max_concurrent_trials", None)
        return LocalSearch(**kwargs)
    if name == "snowflake":
        from .snowflake import SnowflakeSearch

        return SnowflakeSearch(**kwargs)
    raise ValueError(f"Unknown backend '{name}'. Use 'local' or 'snowflake'")
