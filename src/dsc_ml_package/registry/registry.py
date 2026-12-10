"""Snowflake Model Registry wrapper: register, tag, alias, promote, rollback.

The same calls run in a notebook (DEV) and in GitHub Actions (promotion to
PROD). Snowflake RBAC, not this library, decides who can write where.

NOTE: wraps ``snowflake.ml.registry.Registry`` / ``log_model`` as documented at
the time of writing. Keyword arguments are filtered against the installed
signature (``call_supported``), and aliases use SQL (``ALTER MODEL ... VERSION
... SET ALIAS``). Verify against your snowflake-ml-python version.
"""

from __future__ import annotations

import datetime as _dt
import os
import subprocess
from pathlib import Path
from typing import Any

from ..core.deps import require
from ..core.logging import get_logger
from ..core.sf import call_supported, literal, qualified, run_sql
from ..pipeline.export import container_only_components, detect_dependencies, inference_pipeline

log = get_logger("registry")

TARGET_METHODS = {
    "binary": ["predict", "predict_proba"],
    "multiclass": ["predict", "predict_proba"],
    "multilabel": ["predict", "predict_proba"],
    "regression": ["predict"],
    "multioutput_regression": ["predict"],
    "clustering": ["predict"],
    "anomaly": ["predict", "score_samples"],
}
PROD_ALIASES = ("PRODUCTION",)


def git_sha() -> str | None:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                              check=True).stdout.strip() or None
    except Exception:
        return None


def default_version_name() -> str:
    sha = (git_sha() or "local")[:7]
    return f"V{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{sha}".upper()


def package_path() -> str:
    return str(Path(__file__).resolve().parent.parent)


def _sanitize_metric(v: Any) -> Any:
    try:
        f = float(v)
        return None if f != f else f
    except (TypeError, ValueError):
        return v


class ModelRegistry:
    """Register optimization results (or fitted pipelines) in a Snowflake Model Registry schema."""

    def __init__(self, session: Any, database: str | None = None, schema: str | None = None, registry: Any = None):
        self.session = session
        self.database = database or session.get_current_database()
        self.schema = schema or session.get_current_schema()
        if registry is None:
            mod = require("snowflake.ml.registry", "the model registry")
            registry = call_supported(mod.Registry, session=session, database_name=self.database, schema_name=self.schema)
        self.registry = registry

    def fqn(self, model_name: str) -> str:
        return qualified(self.database, self.schema, model_name)

    # ------------------------------------------------------------------ register
    def register(
        self,
        result_or_model: Any,
        name: str,
        version: str | None = None,
        tags: dict | None = None,
        task: str | None = None,
        sample_input: Any = None,
        target_platforms: tuple = ("WAREHOUSE", "SNOWPARK_CONTAINER_SERVICES"),
        input_guard: dict | None = None,
        dataset_version: str | None = None,
        comment: str | None = None,
        extra_pip: list | None = None,
        set_model_tags: bool = False,
        **log_model_kwargs: Any,
    ) -> Any:
        """Log the *inference* pipeline (samplers stripped) with metrics, model card and lineage.

        ``input_guard``: InputGuard settings; the model is wrapped in ``GuardedModel``
        and ``quality_flags`` is exposed as an extra method.
        """
        from ..optimize.result import OptimizationResult

        res = result_or_model if isinstance(result_or_model, OptimizationResult) else None
        model = res.inference_pipeline if res else inference_pipeline(result_or_model)
        task = task or (res.task if res else None)
        sample = sample_input if sample_input is not None else (res.X_sample if res else None)
        if sample is None:
            raise ValueError("sample_input is required when registering a bare pipeline")
        methods = list(TARGET_METHODS.get(task or "", ["predict"]))
        methods = [m for m in methods if hasattr(model, m)]
        if input_guard is not None:
            from ..quality import GuardedModel, InputGuard

            guard = InputGuard(**(input_guard or {})).fit(sample if res is None else res.X_sample)
            model = GuardedModel.from_fitted(model, guard)
            methods.append("quality_flags")
        blocked = container_only_components(model)
        platforms = list(target_platforms)
        if blocked and "WAREHOUSE" in platforms:
            log.warning("Components %s are container-only; removing WAREHOUSE target platform", blocked)
            platforms.remove("WAREHOUSE")
        deps = [d for d in detect_dependencies(model) if d not in ("pandas", "numpy", "scipy")] + list(extra_pip or [])
        version = version or default_version_name()
        metrics = {k: _sanitize_metric(v) for k, v in (res.holdout_metrics.items() if res else [])}
        lineage = {
            "git_sha": git_sha(),
            "dataset_version": dataset_version,
            "task": task,
            "dsc_ml_package_version": _version(),
            "best_candidate": res.best_name if res else None,
            "refit_metric": res.refit_metric if res else None,
        }
        kwargs = dict(
            model=model,
            model_name=name,
            version_name=version,
            sample_input_data=sample.head(100),
            conda_dependencies=deps,
            code_paths=[package_path()],
            target_platforms=platforms,
            metrics={**metrics, "lineage": lineage, "tags": tags or {}},
            comment=comment or (f"{task} model, best={res.best_name}" if res else None),
            options={"relax_version": True, "target_methods": methods},
        )
        kwargs.update(log_model_kwargs)
        log.info("Registering %s version %s (%s) in %s.%s", name, version, task, self.database, self.schema)
        mv = call_supported(self.registry.log_model, **kwargs)
        if res is not None:
            self._attach_card(mv, res)
        if set_model_tags and tags:
            self.set_tags(name, tags)
        return mv

    def _attach_card(self, mv: Any, res: Any) -> None:
        try:
            card = res.model_card()
            if hasattr(mv, "set_metric"):
                mv.set_metric("model_card_md", card[:60000])
        except Exception as exc:  # never fail a registration on the card
            log.warning("Could not attach model card: %s", exc)

    # ------------------------------------------------------------------ tags and aliases
    def set_tags(self, name: str, tags: dict) -> None:
        """Set Snowflake object tags on the model (tags must already exist as TAG objects)."""
        model = self.registry.get_model(name)
        for k, v in tags.items():
            model.set_tag(k, str(v))

    def set_alias(self, name: str, version: str, alias: str) -> None:
        """Point ``alias`` at ``version`` (moves it if another version holds it)."""
        fqn = self.fqn(name)
        try:
            run_sql(self.session, f"ALTER MODEL {fqn} VERSION {alias} UNSET ALIAS")
        except Exception:
            pass  # alias not in use
        run_sql(self.session, f"ALTER MODEL {fqn} VERSION {version} SET ALIAS = {alias}")

    def promote(self, name: str, version: str, alias: str = "PRODUCTION", make_default: bool = True) -> None:
        """Move ``alias`` to ``version`` and (optionally) make it the default version."""
        self.set_alias(name, version, alias)
        if make_default:
            run_sql(self.session, f"ALTER MODEL {self.fqn(name)} SET DEFAULT_VERSION = {version}")
        log.info("Promoted %s %s to %s", name, version, alias)

    def rollback(self, name: str, to_version: str, alias: str = "PRODUCTION") -> None:
        self.promote(name, to_version, alias)

    def get_version(self, name: str, version_or_alias: str | None = None) -> Any:
        model = self.registry.get_model(name)
        return model.version(version_or_alias) if version_or_alias else model.default

    def comment(self, name: str, version: str, text: str) -> None:
        run_sql(self.session, f"ALTER MODEL {self.fqn(name)} MODIFY VERSION {version} SET COMMENT = {literal(text)}")


def check_warehouse_packages(session: Any, packages: list[str]) -> dict:
    """Which packages are available to warehouse (Anaconda channel) Python, with latest version."""
    names = ", ".join(literal(p.lower()) for p in packages)
    rows = run_sql(session, "SELECT PACKAGE_NAME, MAX(VERSION) AS VERSION FROM INFORMATION_SCHEMA.PACKAGES "
                            f"WHERE LANGUAGE = 'python' AND PACKAGE_NAME IN ({names}) GROUP BY PACKAGE_NAME")
    found = {str(r["PACKAGE_NAME"]).lower(): r["VERSION"] for r in rows}
    return {p: found.get(p.lower()) for p in packages}


def _version() -> str:
    from .. import __version__

    return __version__
