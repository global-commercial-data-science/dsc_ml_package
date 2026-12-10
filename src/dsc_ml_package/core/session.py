"""Snowflake session resolution for notebooks, ML Jobs and GitHub Actions.

Order:
1. An active session (Snowflake Notebooks, Container Runtime, stored procedures).
2. GitHub Actions OIDC (workload identity federation), when running in Actions
   and ``SNOWFLAKE_USE_OIDC`` is not "false".
3. A named connection from ``connections.toml`` (``SNOWFLAKE_CONNECTION_NAME``
   or ``connection_name``), or plain ``SNOWFLAKE_*`` environment variables.

NOTE: the workload-identity connector options (``authenticator="WORKLOAD_IDENTITY"``,
``workload_identity_provider="OIDC"``, ``token``) follow the Snowflake connector
docs at the time of writing; verify against your connector version.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from .deps import require
from .logging import get_logger

log = get_logger("session")

_ENV_KEYS = ("account", "user", "role", "warehouse", "database", "schema", "password", "authenticator", "host")


def _github_oidc_token(audience: str) -> str:
    url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"] + f"&audience={audience}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['ACTIONS_ID_TOKEN_REQUEST_TOKEN']}"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed GitHub endpoint
        return json.loads(resp.read())["value"]


def session_config(connection_name: str | None = None, **overrides: Any) -> dict:
    cfg: dict[str, Any] = {}
    name = connection_name or os.environ.get("SNOWFLAKE_CONNECTION_NAME")
    if name:
        cfg["connection_name"] = name
    for k in _ENV_KEYS:
        v = os.environ.get(f"SNOWFLAKE_{k.upper()}")
        if v:
            cfg[k] = v
    in_actions = "ACTIONS_ID_TOKEN_REQUEST_URL" in os.environ
    if in_actions and os.environ.get("SNOWFLAKE_USE_OIDC", "true").lower() != "false" and "password" not in cfg:
        audience = os.environ.get("SNOWFLAKE_OIDC_AUDIENCE", "snowflakecomputing.com")
        cfg.update(authenticator="WORKLOAD_IDENTITY", workload_identity_provider="OIDC", token=_github_oidc_token(audience))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def get_session(connection_name: str | None = None, **overrides: Any) -> Any:
    """Return a Snowpark session (active one if available)."""
    snowpark = require("snowflake.snowpark", "Snowflake features")
    if not connection_name and not overrides:
        try:
            from snowflake.snowpark.context import get_active_session

            return get_active_session()
        except Exception:
            pass
    cfg = session_config(connection_name, **overrides)
    log.info("Creating Snowflake session (%s)", ", ".join(sorted(k for k in cfg if k not in ("password", "token"))))
    return snowpark.Session.builder.configs(cfg).create()


def query_tag(**fields: Any) -> str:
    """JSON query tag for cost attribution (use_case, git_sha, workflow…)."""
    base = {"app": "dsc_ml_package"}
    if os.environ.get("GITHUB_SHA"):
        base["git_sha"] = os.environ["GITHUB_SHA"][:12]
    if os.environ.get("GITHUB_WORKFLOW"):
        base["workflow"] = os.environ["GITHUB_WORKFLOW"]
    base.update({k: v for k, v in fields.items() if v is not None})
    return json.dumps(base, sort_keys=True)
