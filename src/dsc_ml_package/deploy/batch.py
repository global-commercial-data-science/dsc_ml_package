"""Scheduled batch scoring in the warehouse: a Snowflake TASK that calls the model's methods in SQL.

Generated SQL (one INSERT per run)::

    INSERT INTO <target>
    WITH mv AS MODEL <db.schema.model> VERSION <v>
    SELECT s.*, mv!PREDICT(s.c1, s.c2, ...):output_feature_0 AS PREDICTION, ...,
           '<model>' AS MODEL_NAME, '<v>' AS MODEL_VERSION, CURRENT_TIMESTAMP() AS SCORED_AT
    FROM <source> s [WHERE <filter>]

NOTE: the ``WITH ... AS MODEL`` syntax and ``output_feature_N`` output names
follow the Snowflake docs at the time of writing; verify for your account.
Use ``run_batch`` for a one-off Python-side scoring via ``ModelVersion.run``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.logging import get_logger
from ..core.sf import ident, literal, qualified, run_sql

log = get_logger("deploy.batch")


@dataclass
class BatchJob:
    task_name: str
    target: str
    sql: list


def _columns_sql(prefix: str, cols: list) -> str:
    return ", ".join(f"{prefix}.{ident(str(c))}" for c in cols)


def output_columns(task: str, mv_alias: str, args: str, n_outputs: int = 1, label_names: list | None = None) -> list[str]:
    """SELECT expressions for the model outputs of each task."""
    exprs = []
    if task in ("binary",):
        exprs.append(f"{mv_alias}!PREDICT({args}):output_feature_0 AS PREDICTION")
        exprs.append(f"{mv_alias}!PREDICT_PROBA({args}):output_feature_1::FLOAT AS SCORE")
    elif task == "multiclass":
        exprs.append(f"{mv_alias}!PREDICT({args}):output_feature_0 AS PREDICTION")
        exprs.append(f"{mv_alias}!PREDICT_PROBA({args}) AS CLASS_PROBABILITIES")
    elif task in ("multilabel", "multioutput_regression"):
        names = label_names or [str(i) for i in range(n_outputs)]
        for i, n in enumerate(names):
            exprs.append(f"{mv_alias}!PREDICT({args}):output_feature_{i} AS {ident('PRED_' + str(n).upper())}")
    elif task == "anomaly":
        exprs.append(f"{mv_alias}!PREDICT({args}):output_feature_0::INT AS PREDICTION")
        exprs.append(f"{mv_alias}!SCORE_SAMPLES({args}):output_feature_0::FLOAT AS SCORE")
    elif task == "clustering":
        exprs.append(f"{mv_alias}!PREDICT({args}):output_feature_0 AS SEGMENT")
    else:  # regression
        exprs.append(f"{mv_alias}!PREDICT({args}):output_feature_0::FLOAT AS PREDICTION")
    return exprs


def scoring_select(model_fqn: str, version: str, source: str, feature_columns: list, task: str,
                   model_name: str, filter_sql: str | None = None, label_names: list | None = None,
                   quality_flags: bool = False, n_outputs: int = 1) -> str:
    args = _columns_sql("s", feature_columns)
    outs = output_columns(task, "mv", args, n_outputs, label_names)
    if quality_flags:
        outs.append(f"mv!QUALITY_FLAGS({args}):output_feature_0::STRING AS QUALITY_FLAGS")
    where = f" WHERE {filter_sql}" if filter_sql else ""
    return (
        f"WITH mv AS MODEL {model_fqn} VERSION {version}\n"
        f"SELECT s.*, {', '.join(outs)}, {literal(model_name)} AS MODEL_NAME, {literal(version)} AS MODEL_VERSION, "
        f"CURRENT_TIMESTAMP() AS SCORED_AT\nFROM {source} s{where}"
    )


def batch_sql(model_fqn: str, version: str, model_name: str, source: str, target: str, feature_columns: list,
              task: str, warehouse: str, schedule: str, task_name: str, filter_sql: str | None = None,
              label_names: list | None = None, quality_flags: bool = False, n_outputs: int = 1) -> list[str]:
    select = scoring_select(model_fqn, version, source, feature_columns, task, model_name, filter_sql, label_names,
                            quality_flags, n_outputs)
    return [
        f"CREATE TABLE IF NOT EXISTS {target} AS SELECT * FROM ({select}) WHERE 1 = 0",
        f"CREATE OR REPLACE TASK {task_name}\n  WAREHOUSE = {ident(warehouse)}\n  SCHEDULE = {literal(schedule)}\n"
        f"AS\nINSERT INTO {target}\n{select}",
        f"ALTER TASK {task_name} RESUME",
    ]


def schedule_batch(session: Any, mv: Any, source: str, target: str, schedule: str, warehouse: str | None = None,
                   feature_columns: list | None = None, task: str = "regression", task_name: str | None = None,
                   filter_sql: str | None = None, label_names: list | None = None, quality_flags: bool = False,
                   execute: bool = True) -> BatchJob:
    """Create a scheduled TASK that scores ``source`` into ``target`` with model version ``mv``."""
    model_name = getattr(mv, "model_name", None) or mv["model_name"]
    version = getattr(mv, "version_name", None) or mv["version_name"]
    fqn = getattr(mv, "fully_qualified_model_name", None) or qualified(model_name)
    if feature_columns is None:
        raise ValueError("feature_columns are required (pass result.feature_names_in)")
    warehouse = warehouse or session.get_current_warehouse()
    task_name = task_name or qualified(f"SCORE_{model_name}".upper())
    sql = batch_sql(fqn, version, model_name, source, target, feature_columns, task, warehouse, schedule, task_name,
                    filter_sql, label_names, quality_flags, len(label_names or []) or 1)
    if execute:
        for stmt in sql:
            run_sql(session, stmt)
    return BatchJob(task_name, target, sql)


def run_batch(session: Any, mv: Any, source: str, target: str, method: str = "predict", mode: str = "append") -> int:
    """One-off scoring through ``ModelVersion.run`` (Python side), written to ``target``."""
    from ..core.sf import call_supported

    df = session.table(source)
    scored = call_supported(mv.run, X=df, function_name=method)
    scored.write.save_as_table(target, mode=mode)
    return scored.count()
