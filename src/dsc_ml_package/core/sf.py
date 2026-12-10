"""Small helpers shared by the Snowflake modules."""

from __future__ import annotations

import inspect
import re
from typing import Any, Callable

from .logging import get_logger

log = get_logger("snowflake")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")


def ident(name: str) -> str:
    """Quote an identifier part unless it is a plain unquoted identifier."""
    if _IDENT.match(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def qualified(*parts: str | None) -> str:
    """``db.schema.name`` from parts; each part may itself be dotted (already qualified)."""
    out: list[str] = []
    for p in parts:
        if not p:
            continue
        out.extend(ident(x) if not x.startswith('"') else x for x in str(p).split("."))
    return ".".join(out)


def literal(value: Any) -> str:
    """SQL string literal."""
    return "'" + str(value).replace("\\", "\\\\").replace("'", "''") + "'"


def call_supported(fn: Callable, /, **kwargs: Any) -> Any:
    """Call ``fn`` with only the keyword arguments its signature accepts (logs what was dropped).

    Lets one code path work across snowflake-ml-python versions whose method
    signatures differ.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return fn(**kwargs)
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return fn(**kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in params}
    dropped = sorted(set(kwargs) - set(accepted))
    if dropped:
        log.warning("%s does not accept %s in this snowflake-ml-python version; ignored",
                    getattr(fn, "__name__", fn), dropped)
    return fn(**accepted)


def run_sql(session: Any, sql: str) -> list:
    log.info("SQL: %s", " ".join(sql.split())[:500])
    return session.sql(sql).collect()
