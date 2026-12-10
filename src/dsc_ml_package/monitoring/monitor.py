"""Attach Snowflake ML Observability model monitors (native) for supported tasks.

NOTE: uses ``Registry.add_monitor`` with ``ModelMonitorSourceConfig`` /
``ModelMonitorConfig`` as documented at the time of writing. Native monitors are
assumed to cover binary classification and regression; other tasks get the
custom drift job (``DriftJob``). Verify against your snowflake-ml-python version.
"""

from __future__ import annotations

from typing import Any

from ..core.deps import require
from ..core.logging import get_logger
from ..core.sf import call_supported

log = get_logger("monitoring")
NATIVE_TASKS = ("binary", "regression")


def attach_monitor(
    registry: Any,
    mv: Any,
    task: str,
    source: str,
    timestamp_col: str = "SCORED_AT",
    id_cols: list | None = None,
    prediction_col: str = "PREDICTION",
    score_col: str | None = "SCORE",
    actual_col: str | None = None,
    baseline: str | None = None,
    warehouse: str | None = None,
    refresh: str = "1 day",
    aggregation_window: str = "1 day",
    monitor_name: str | None = None,
    function_name: str | None = None,
) -> Any:
    """Create a native model monitor over the predictions table (``source``).

    ``registry``: a ``ModelRegistry`` (or a snowflake ``Registry``). Returns the monitor,
    or None (with a log message) for tasks that need the custom ``DriftJob`` instead.
    """
    if task not in NATIVE_TASKS:
        log.info("Task '%s' is monitored with DriftJob (custom drift metrics), not a native monitor", task)
        return None
    cfg_mod = require("snowflake.ml.monitoring.entities.model_monitor_config", "native model monitors")
    reg = getattr(registry, "registry", registry)
    session = getattr(registry, "session", None)
    warehouse = warehouse or (session.get_current_warehouse() if session is not None else None)
    name = monitor_name or f"{getattr(mv, 'model_name', 'MODEL')}_{getattr(mv, 'version_name', 'V')}_MONITOR".upper()
    if task == "binary":
        pred = {"prediction_score_columns": [score_col] if score_col else [], "prediction_class_columns": [prediction_col]}
        actual = {"actual_class_columns": [actual_col]} if actual_col else {}
        fn = function_name or "predict_proba"
    else:
        pred = {"prediction_score_columns": [prediction_col]}
        actual = {"actual_score_columns": [actual_col]} if actual_col else {}
        fn = function_name or "predict"
    source_cfg = call_supported(cfg_mod.ModelMonitorSourceConfig, source=source, timestamp_column=timestamp_col,
                                id_columns=id_cols or [], baseline=baseline, **pred, **actual)
    monitor_cfg = call_supported(cfg_mod.ModelMonitorConfig, model_version=mv, model_function_name=fn,
                                 background_compute_warehouse_name=warehouse, refresh_interval=refresh,
                                 aggregation_window=aggregation_window)
    log.info("Adding model monitor %s on %s", name, source)
    return call_supported(reg.add_monitor, name=name, source_config=source_cfg, model_monitor_config=monitor_cfg)
