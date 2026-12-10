"""Custom drift metrics (pure pandas) and a job that writes them to a Snowflake metrics table.

Used for every task, and as the only monitor for tasks the native model
monitors do not cover (multilabel, multi-output, clustering, anomaly).

Metrics table columns: MODEL_NAME, MODEL_VERSION, METRIC, FEATURE, VALUE,
WINDOW_START, WINDOW_END, COMPUTED_AT.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..core.logging import get_logger
from ..core.sf import literal, run_sql
from ..schema import is_numeric
from ..transform.selection import psi

log = get_logger("monitoring.drift")

METRICS_TABLE_DDL = """CREATE TABLE IF NOT EXISTS {table} (
  MODEL_NAME STRING, MODEL_VERSION STRING, METRIC STRING, FEATURE STRING, VALUE FLOAT,
  WINDOW_START TIMESTAMP_NTZ, WINDOW_END TIMESTAMP_NTZ, COMPUTED_AT TIMESTAMP_NTZ)"""


def categorical_psi(expected: pd.Series, actual: pd.Series, max_levels: int = 50) -> float:
    e = expected.astype(str).value_counts(normalize=True)
    a = actual.astype(str).value_counts(normalize=True)
    levels = e.index[:max_levels].union(a.index[:max_levels])
    e = e.reindex(levels).fillna(0).clip(lower=1e-6)
    a = a.reindex(levels).fillna(0).clip(lower=1e-6)
    return float(((a - e) * np.log(a / e)).sum())


def ks_statistic(expected: pd.Series, actual: pd.Series) -> float:
    from scipy.stats import ks_2samp

    e, a = pd.to_numeric(expected, errors="coerce").dropna(), pd.to_numeric(actual, errors="coerce").dropna()
    if e.empty or a.empty:
        return float("nan")
    return float(ks_2samp(e, a).statistic)


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list | None = None,
                  prediction_columns: list | None = None, flag_column: str | None = "QUALITY_FLAGS") -> pd.DataFrame:
    """Rows of (METRIC, FEATURE, VALUE): psi and ks per feature, prediction drift, missing-rate change, flag rate."""
    cols = columns or [c for c in reference.columns if c in current.columns]
    rows = []
    for c in cols:
        if c not in current.columns:
            continue
        r, k = reference[c], current[c]
        if is_numeric(r):
            rows.append(("psi", c, psi(r.to_numpy(dtype=float), pd.to_numeric(k, errors="coerce").to_numpy(dtype=float))))
            rows.append(("ks", c, ks_statistic(r, k)))
        else:
            rows.append(("psi", c, categorical_psi(r.dropna(), k.dropna())))
        rows.append(("missing_rate_delta", c, float(k.isna().mean() - r.isna().mean())))
    for c in prediction_columns or []:
        if c in reference.columns and c in current.columns:
            r, k = reference[c], current[c]
            value = psi(r.to_numpy(dtype=float), k.to_numpy(dtype=float)) if is_numeric(r) else categorical_psi(r, k)
            rows.append(("prediction_psi", c, value))
            if not is_numeric(r):  # class / segment / label mix
                share_r, share_k = r.astype(str).value_counts(normalize=True), k.astype(str).value_counts(normalize=True)
                for level in share_r.index.union(share_k.index):
                    rows.append(("prediction_share_delta", f"{c}={level}",
                                 float(share_k.get(level, 0.0) - share_r.get(level, 0.0))))
    if flag_column and flag_column in current.columns:
        rows.append(("quality_flag_rate", flag_column, float(current[flag_column].fillna("").astype(str).ne("").mean())))
    out = pd.DataFrame(rows, columns=["METRIC", "FEATURE", "VALUE"])
    out["VALUE"] = out["VALUE"].astype(float)
    return out


@dataclass
class DriftJob:
    """Compare a reference table (training/baseline) to the latest scoring window and store metrics."""

    session: Any
    model_name: str
    model_version: str
    reference_table: str
    scored_table: str
    metrics_table: str
    timestamp_col: str = "SCORED_AT"
    window: str = "1 day"
    feature_columns: list | None = None
    prediction_columns: list = field(default_factory=lambda: ["PREDICTION"])
    sample_rows: int = 200_000

    def _window_bounds(self) -> tuple:
        n, unit = self.window.split()
        delta = {"hour": "hours", "hours": "hours", "day": "days", "days": "days", "week": "weeks", "weeks": "weeks"}[unit.lower()]
        end = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)
        return end - _dt.timedelta(**{delta: float(n)}), end

    def run(self) -> pd.DataFrame:
        start, end = self._window_bounds()
        ref = self.session.sql(f"SELECT * FROM {self.reference_table} SAMPLE ({self.sample_rows} ROWS)").to_pandas()
        cur = self.session.sql(
            f"SELECT * FROM {self.scored_table} WHERE {self.timestamp_col} >= {literal(start.isoformat(sep=' '))} "
            f"AND {self.timestamp_col} < {literal(end.isoformat(sep=' '))} "
            f"AND MODEL_VERSION = {literal(self.model_version)}"
        ).to_pandas()
        if cur.empty:
            log.info("No scored rows in window %s - %s", start, end)
            return pd.DataFrame()
        metrics = compute_drift(ref, cur, self.feature_columns, self.prediction_columns)
        metrics.insert(0, "MODEL_VERSION", self.model_version)
        metrics.insert(0, "MODEL_NAME", self.model_name)
        metrics["WINDOW_START"], metrics["WINDOW_END"] = start, end
        metrics["COMPUTED_AT"] = _dt.datetime.now(_dt.timezone.utc).replace(tzinfo=None)
        run_sql(self.session, METRICS_TABLE_DDL.format(table=self.metrics_table))
        db_schema_table = self.metrics_table.split(".")
        kwargs = {"table_name": db_schema_table[-1], "auto_create_table": False, "overwrite": False}
        if len(db_schema_table) == 3:
            kwargs.update(database=db_schema_table[0], schema=db_schema_table[1])
        self.session.write_pandas(metrics, **kwargs)
        return metrics
