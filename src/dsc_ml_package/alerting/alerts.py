"""Snowflake ALERT objects on monitoring metrics, with notification integrations.

``notify`` targets:
* ``"integration:<NAME>"``  any notification integration (Slack / Teams webhook, queue)
* ``"slack:<NAME>"`` / ``"teams:<NAME>"``  webhook notification integrations (same as above)
* ``"email:<INTEGRATION>:a@x.com,b@y.com"``  email integration + recipients

``on_breach``: ``"dispatch:<WEBHOOK_INTEGRATION>"`` posts to a webhook integration
whose body template calls GitHub ``repository_dispatch`` (see
``github_dispatch_integration_sql``), which starts the ``retrain`` workflow.

NOTE: ``SYSTEM$SEND_SNOWFLAKE_NOTIFICATION`` / ``SNOWFLAKE.NOTIFICATION.*`` and
webhook integration syntax follow the Snowflake docs at the time of writing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.logging import get_logger
from ..core.sf import ident, literal, qualified, run_sql

log = get_logger("alerting")

_INTERVAL_UNITS = {"hour": "HOUR", "hours": "HOUR", "day": "DAY", "days": "DAY", "minute": "MINUTE", "minutes": "MINUTE",
                   "week": "WEEK", "weeks": "WEEK"}


@dataclass
class Alert:
    name: str
    sql: list


def _window(window: str) -> tuple[int, str]:
    n, unit = str(window).split()
    return int(float(n)), _INTERVAL_UNITS[unit.lower()]


def metric_condition(metrics_table: str, metric: str, threshold: float, window: str = "1 day",
                     model_name: str | None = None, feature: str | None = None, comparison: str = ">") -> str:
    """``EXISTS`` condition over the drift metrics table."""
    n, unit = _window(window)
    clauses = [f"METRIC = {literal(metric)}", f"VALUE {comparison} {float(threshold)}",
               f"COMPUTED_AT >= DATEADD({unit}, -{n}, CURRENT_TIMESTAMP())"]
    if model_name:
        clauses.append(f"MODEL_NAME = {literal(model_name)}")
    if feature:
        clauses.append(f"FEATURE = {literal(feature)}")
    return f"SELECT 1 FROM {metrics_table} WHERE " + " AND ".join(clauses)


def notification_calls(notify: Any, message: str, subject: str) -> list[str]:
    calls = []
    for target in [notify] if isinstance(notify, str) else (notify or []):
        kind, _, rest = target.partition(":")
        if kind in ("integration", "slack", "teams"):
            body = f"SNOWFLAKE.NOTIFICATION.TEXT_PLAIN(SNOWFLAKE.NOTIFICATION.SANITIZE_WEBHOOK_CONTENT({literal(message)}))" \
                if kind in ("slack", "teams") else f"SNOWFLAKE.NOTIFICATION.TEXT_PLAIN({literal(message)})"
            calls.append(f"CALL SYSTEM$SEND_SNOWFLAKE_NOTIFICATION({body}, "
                         f"SNOWFLAKE.NOTIFICATION.INTEGRATION({literal(rest)}))")
        elif kind == "email":
            integration, _, recipients = rest.partition(":")
            calls.append(f"CALL SYSTEM$SEND_EMAIL({literal(integration)}, {literal(recipients)}, "
                         f"{literal(subject)}, {literal(message)})")
        else:
            raise ValueError(f"Unknown notify target {target!r}")
    return calls


def alert_sql(name: str, condition_sql: str, actions: list[str], warehouse: str, schedule: str = "60 MINUTE") -> list[str]:
    if not actions:
        raise ValueError("An alert needs at least one notify or on_breach action")
    if len(actions) == 1:
        action = actions[0]
    else:
        block = "\n".join(f"  {a};" for a in actions)
        action = f"EXECUTE IMMEDIATE $$\nBEGIN\n{block}\nEND;\n$$"
    return [
        f"CREATE OR REPLACE ALERT {name}\n  WAREHOUSE = {ident(warehouse)}\n  SCHEDULE = {literal(schedule)}\n"
        f"  IF (EXISTS ({condition_sql}))\n  THEN {action}",
        f"ALTER ALERT {name} RESUME",
    ]


def create_alert(
    session: Any,
    metric: str | None = None,
    threshold: float | None = None,
    window: str = "1 day",
    notify: Any = None,
    on_breach: str | None = None,
    model_name: str | None = None,
    feature: str | None = None,
    metrics_table: str = "ML_MONITORING.DRIFT_METRICS",
    condition_sql: str | None = None,
    name: str | None = None,
    warehouse: str | None = None,
    schedule: str = "60 MINUTE",
    comparison: str = ">",
    execute: bool = True,
) -> Alert:
    """Create an ALERT that fires when ``metric`` crosses ``threshold`` (or a custom ``condition_sql``)."""
    if condition_sql is None:
        if metric is None or threshold is None:
            raise ValueError("Pass metric and threshold, or condition_sql")
        condition_sql = metric_condition(metrics_table, metric, threshold, window, model_name, feature, comparison)
    label = f"{model_name or 'model'}: {metric or 'custom condition'} {comparison} {threshold} within {window}"
    message = f"[dsc_ml_package] Alert for {label}"
    actions = notification_calls(notify, message, subject=f"ML alert: {label}")
    if on_breach:
        kind, _, integration = on_breach.partition(":")
        if kind != "dispatch":
            raise ValueError("on_breach must look like 'dispatch:<WEBHOOK_INTEGRATION>'")
        actions.append(f"CALL SYSTEM$SEND_SNOWFLAKE_NOTIFICATION(SNOWFLAKE.NOTIFICATION.TEXT_PLAIN("
                       f"SNOWFLAKE.NOTIFICATION.SANITIZE_WEBHOOK_CONTENT({literal(label)})), "
                       f"SNOWFLAKE.NOTIFICATION.INTEGRATION({literal(integration)}))")
    name = name or qualified(f"ALERT_{model_name or 'MODEL'}_{metric or 'CUSTOM'}".upper())
    warehouse = warehouse or (session.get_current_warehouse() if session is not None else None)
    if not warehouse:
        raise ValueError("warehouse is required")
    sql = alert_sql(name, condition_sql, actions, warehouse, schedule)
    if execute:
        for stmt in sql:
            run_sql(session, stmt)
    return Alert(name, sql)


def webhook_integration_sql(name: str, url: str, secret_name: str | None = None, secret_value: str | None = None,
                            body_template: str | None = None, headers: dict | None = None) -> list[str]:
    """DDL for a webhook notification integration (Slack, Teams, or GitHub dispatch). Run by an admin role.

    Put the secret part of the URL (or a token) in a SECRET and reference it as
    ``SNOWFLAKE_WEBHOOK_SECRET`` in ``url`` / ``headers``.
    """
    stmts = []
    if secret_name and secret_value:
        stmts.append(f"CREATE OR REPLACE SECRET {secret_name} TYPE = GENERIC_STRING SECRET_STRING = {literal(secret_value)}")
    parts = [f"CREATE OR REPLACE NOTIFICATION INTEGRATION {name}", "  TYPE = WEBHOOK", "  ENABLED = TRUE",
             f"  WEBHOOK_URL = {literal(url)}"]
    if secret_name:
        parts.append(f"  WEBHOOK_SECRET = {secret_name}")
    if body_template:
        parts.append(f"  WEBHOOK_BODY_TEMPLATE = {literal(body_template)}")
    if headers:
        hdr = ", ".join(f"{literal(k)}={literal(v)}" for k, v in headers.items())
        parts.append(f"  WEBHOOK_HEADERS = ({hdr})")
    stmts.append("\n".join(parts))
    return stmts


def github_dispatch_integration_sql(name: str, owner_repo: str, secret_name: str, event_type: str = "retrain") -> list[str]:
    """Webhook integration that calls ``POST /repos/<owner_repo>/dispatches`` (token held in ``secret_name``)."""
    body = '{"event_type": "' + event_type + '", "client_payload": {"reason": "SNOWFLAKE_WEBHOOK_MESSAGE"}}'
    return webhook_integration_sql(
        name,
        f"https://api.github.com/repos/{owner_repo}/dispatches",
        secret_name=secret_name,
        body_template=body,
        headers={"Authorization": "Bearer SNOWFLAKE_WEBHOOK_SECRET", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json"},
    )
