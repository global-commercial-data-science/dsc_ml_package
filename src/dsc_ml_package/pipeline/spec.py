"""YAML pipeline specs: resolve presets, build the Optimizer, and (optionally) ship to Snowflake."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.config import deep_merge, load_preset, parse_override, read_yaml
from ..core.logging import get_logger
from ..core.space import from_spec
from ..schema import DEFAULT_ID_PATTERN
from .builder import make_component

log = get_logger("pipeline.spec")

TOP_LEVEL_KEYS = {
    "preset", "preset_version", "extends", "task", "target", "groups", "order_by", "schema", "rows", "columns",
    "features", "selection", "imbalance", "target_transform", "candidates", "optimize", "postprocess", "register",
    "deploy", "monitor", "alerts", "data",
}


def load_spec(spec: str | Path | dict, overrides: list[str] | dict | None = None) -> dict:
    """Resolve a spec: preset (default ``balanced``) <- spec file <- overrides (``key.path=value``)."""
    raw = dict(spec) if isinstance(spec, dict) else read_yaml(spec)
    unknown = set(raw) - TOP_LEVEL_KEYS
    if unknown:
        raise ValueError(f"Unknown top-level spec keys: {sorted(unknown)}")
    resolved = deep_merge(load_preset(raw.get("preset", "balanced")), raw)
    if isinstance(overrides, dict):
        resolved = deep_merge(resolved, overrides)
    else:
        for item in overrides or []:
            resolved = deep_merge(resolved, parse_override(item))
    resolved.pop("extends", None)
    return resolved


def _strategy(v: Any, key: str = "strategy", default: Any = None) -> Any:
    if isinstance(v, dict) and "search" not in v:
        return v.get(key, default)
    return default if v is None else v


def auto_preprocessor_from_spec(features: dict | None, schema: dict | None) -> Any:
    from ..transform.auto import AutoPreprocessor

    f = from_spec(features or {})
    s = schema or {}
    num, cat, dt = f.get("numeric") or {}, f.get("categorical") or {}, f.get("datetime") or {}
    enc = cat.get("encode") or {}
    num_imp = num.get("impute")
    rare = cat.get("rare", {"min_frequency": 0.01})
    return AutoPreprocessor(
        numeric_impute=_strategy(num_imp, default="median"),
        add_indicator=num_imp.get("add_indicator", "auto") if isinstance(num_imp, dict) else "auto",
        outlier_clip=num.get("outliers"),
        power=num.get("power") or num.get("transform"),
        scale=num.get("scale", "auto"),
        cat_impute=_strategy(cat.get("impute"), default="constant"),
        rare_min_frequency=rare.get("min_frequency") if isinstance(rare, dict) else rare,
        encode_low=enc.get("low", "onehot") if isinstance(enc, dict) else enc,
        encode_high=enc.get("high", "target") if isinstance(enc, dict) else enc,
        cardinality_cutoff=enc.get("cutoff", 15) if isinstance(enc, dict) else 15,
        max_categories=enc.get("max_categories") if isinstance(enc, dict) else None,
        date_parts=tuple(dt.get("parts", ("year", "month", "day", "dayofweek"))),
        cyclical=dt.get("cyclical", True),
        elapsed_from=dt.get("elapsed_from"),
        per_column=f.get("per_column") or None,
        overrides=s.get("overrides") or None,
        unique_ratio=s.get("unique_ratio", 0.95),
        id_patterns=s.get("id_patterns", DEFAULT_ID_PATTERN),
        date_parse_ratio=s.get("date_parse_ratio", 0.9),
        max_numeric_levels=s.get("max_numeric_levels", 0),
    )


def steps_from_spec(spec: dict) -> list:
    steps: list = []
    for item in spec.get("rows") or []:
        steps.append(make_component(from_spec(item), kind="sampler"))
    for item in spec.get("columns") or []:
        steps.append(make_component(from_spec(item), kind="transformer"))
    if spec.get("features") is not False:
        steps.append(auto_preprocessor_from_spec(spec.get("features"), spec.get("schema")))
    for item in spec.get("selection") or []:
        steps.append(make_component(from_spec(item), kind="transformer"))
    imb = spec.get("imbalance") or {}
    method = from_spec(imb.get("method", "none"))
    if method not in (None, "none"):
        from ..transform.imbalance import ImbalanceSampler

        steps.append(ImbalanceSampler(method=method, sampling_strategy=imb.get("sampling_strategy", "auto"),
                                      k_neighbors=imb.get("k_neighbors", 5)))
    return steps


def preset_steps(name: str) -> list:
    return steps_from_spec(load_spec({"preset": name}))


def build_optimizer(spec: str | Path | dict, overrides: Any = None, resolved: bool = False) -> Any:
    from ..optimize import Optimizer

    s = spec if resolved else load_spec(spec, overrides)
    opt = dict(s.get("optimize") or {})
    imb = s.get("imbalance") or {}
    return Optimizer(
        task=s.get("task", "auto"),
        preprocess=steps_from_spec(s),
        candidates=from_spec(s.get("candidates")),
        scoring=opt.get("scoring"),
        refit_metric=opt.get("refit_metric"),
        search=opt.get("search", "random"),
        n_trials=opt.get("n_trials", 20),
        time_budget=opt.get("time_budget"),
        grid_points=opt.get("grid_points", 5),
        cv=opt.get("cv", "auto"),
        n_splits=opt.get("n_splits", 5),
        groups=s.get("groups"),
        order_by=s.get("order_by"),
        holdout=opt.get("holdout", 0.25),
        include_baselines=opt.get("include_baselines", True),
        ensemble_top_k=opt.get("ensemble_top_k", 0),
        class_weight=from_spec(imb.get("class_weight")),
        target_transform=from_spec(s.get("target_transform")),
        postprocess=[from_spec(p) for p in s.get("postprocess") or []],
        backend=opt.get("backend", "local"),
        max_concurrent_trials=opt.get("max_concurrent_trials"),
        n_jobs=opt.get("n_jobs", 1),
        random_state=opt.get("random_state", 1),
        max_class_levels=opt.get("max_class_levels", 20),
        refit_full=opt.get("refit_full", False),
    )


def run_spec(spec: str | Path | dict, data: Any, overrides: Any = None, session: Any = None, ship: bool = False) -> dict:
    """Fit a spec on ``data`` (DataFrame). With ``ship=True`` also register / deploy / monitor / alert."""
    s = load_spec(spec, overrides)
    result = build_optimizer(s, resolved=True).fit(data, s.get("target"))
    out: dict = {"spec": s, "result": result}
    if ship:
        out["shipped"] = ship_result(result, s, session)
    return out


def ship_result(result: Any, spec: dict, session: Any = None) -> dict:
    """Register, deploy, monitor and alert according to the spec's sections."""
    from ..core.session import get_session

    session = session or get_session()
    shipped: dict = {}
    reg_cfg = dict(spec.get("register") or {})
    if not reg_cfg:
        return shipped
    from ..core.sf import qualified
    from ..registry import ModelRegistry

    reg = ModelRegistry(session, database=reg_cfg.pop("database", None), schema=reg_cfg.pop("schema", None))
    name = reg_cfg["name"]
    deploy = spec.get("deploy") or {}
    guard_cfg = deploy.get("input_guard")
    alias = reg_cfg.pop("alias", None)
    mv = reg.register(result, input_guard=guard_cfg, **reg_cfg)
    shipped["model_version"] = mv
    if alias:
        reg.set_alias(name, mv.version_name, alias)
    if deploy.get("endpoint"):
        from ..deploy import deploy_endpoint

        ep = dict(deploy["endpoint"])
        ep.setdefault("service_name", f"{name}_SVC".upper())
        shipped["endpoint"] = deploy_endpoint(mv, session=session, **ep)
    predictions = None
    if deploy.get("batch"):
        from ..deploy import schedule_batch

        batch = dict(deploy["batch"])
        batch.setdefault("target", qualified(reg.database, reg.schema, f"{name}_PREDICTIONS".upper()))
        predictions = batch["target"]
        shipped["batch_task"] = schedule_batch(session, mv, feature_columns=result.feature_names_in, task=result.task,
                                               label_names=result.label_names, quality_flags=guard_cfg is not None,
                                               **batch)
    mon = dict(spec.get("monitor") or {})
    if mon:
        from ..monitoring import NATIVE_TASKS, attach_monitor

        mon.setdefault("source", predictions)
        if not mon.get("source"):
            raise ValueError("monitor.source is required when deploy.batch is not configured")
        if result.task in NATIVE_TASKS:
            shipped["monitor"] = attach_monitor(reg, mv, task=result.task, **mon)
        else:
            shipped["monitor"] = "drift_job"  # schedule dsc_ml_package.monitoring.DriftJob (see docs)
    for alert in spec.get("alerts") or []:
        from ..alerting import create_alert

        shipped.setdefault("alerts", []).append(create_alert(session, model_name=name, **alert))
    return shipped
