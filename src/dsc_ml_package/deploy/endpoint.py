"""REST scoring endpoint on Snowpark Container Services (``ModelVersion.create_service``).

NOTE: ``create_service`` keyword names and the endpoint request format follow
the snowflake-ml-python docs at the time of writing; unsupported keywords are
dropped with a warning (``call_supported``). Verify against your version.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import Any

import pandas as pd

from ..core.logging import get_logger
from ..core.sf import call_supported, ident, run_sql

log = get_logger("deploy.endpoint")


@dataclass
class Endpoint:
    service_name: str
    url: str | None
    model_name: str | None = None
    version_name: str | None = None

    def payload(self, df: pd.DataFrame) -> dict:
        """Request body: ``{"data": [[row_index, col1, col2, ...], ...]}``."""
        rows = df.astype(object).where(df.notna(), None).itertuples(index=False)
        return {"data": [[i, *row] for i, row in enumerate(rows)]}

    def score(self, df: pd.DataFrame, method: str = "predict", token: str | None = None, timeout: int = 60) -> pd.DataFrame:
        """POST rows to ``<url>/<method>`` with a Snowflake token (``Authorization: Snowflake Token="..."``)."""
        if not self.url:
            raise ValueError("Endpoint has no public URL (ingress disabled?)")
        url = self.url if self.url.startswith("http") else f"https://{self.url}"
        req = urllib.request.Request(
            f"{url.rstrip('/')}/{method.replace('_', '-')}",
            data=json.dumps(self.payload(df)).encode(),
            headers={"Content-Type": "application/json", **({"Authorization": f'Snowflake Token="{token}"'} if token else {})},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - caller-provided service URL
            body = json.loads(resp.read())
        return pd.DataFrame([r[1] for r in body.get("data", [])])


def endpoint_url(session: Any, service_name: str) -> str | None:
    try:
        rows = run_sql(session, f"SHOW ENDPOINTS IN SERVICE {service_name}")
    except Exception as exc:
        log.warning("Could not read endpoints of %s: %s", service_name, exc)
        return None
    for r in rows:
        d = r.as_dict() if hasattr(r, "as_dict") else dict(r)
        url = d.get("ingress_url") or d.get("INGRESS_URL")
        if url and "provisioning" not in str(url).lower():
            return str(url)
    return None


def deploy_endpoint(
    mv: Any,
    service_name: str,
    compute_pool: str,
    session: Any = None,
    image_repo: str | None = None,
    image_build_compute_pool: str | None = None,
    min_instances: int = 1,
    max_instances: int = 1,
    cpu_requests: str | None = None,
    memory_requests: str | None = None,
    gpu_requests: str | None = None,
    num_workers: int | None = None,
    ingress: bool = True,
    external_access_integrations: list | None = None,
    force_rebuild: bool = False,
    block: bool = True,
) -> Endpoint:
    """Create (or replace) an inference service for ``mv`` and return its endpoint."""
    kwargs = dict(
        service_name=service_name,
        service_compute_pool=compute_pool,
        image_build_compute_pool=image_build_compute_pool or compute_pool,
        image_repo=image_repo,
        ingress_enabled=ingress,
        min_instances=min_instances,
        max_instances=max_instances,
        cpu_requests=cpu_requests,
        memory_requests=memory_requests,
        gpu_requests=gpu_requests,
        num_workers=num_workers,
        force_rebuild=force_rebuild,
        build_external_access_integrations=external_access_integrations,
        block=block,
    )
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    log.info("Creating inference service %s on %s", service_name, compute_pool)
    call_supported(mv.create_service, **kwargs)
    url = endpoint_url(session, ident(service_name)) if session is not None and ingress else None
    return Endpoint(service_name, url, getattr(mv, "model_name", None), getattr(mv, "version_name", None))
