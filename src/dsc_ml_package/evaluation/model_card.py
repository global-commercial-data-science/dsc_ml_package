"""Markdown model card from an OptimizationResult."""

from __future__ import annotations

import datetime as _dt
import math
from typing import Any

from .. import __version__


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "n/a" if math.isnan(v) else f"{v:.4f}"
    return str(v)


def model_card(result: Any, title: str | None = None) -> str:
    lb = result.leaderboard
    cols = [c for c in lb.columns if c.startswith(("cv_", "holdout_")) and not c.endswith("_std")]
    head = ["candidate", "stage", *cols]
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in lb.head(10).iterrows():
        rows.append("| " + " | ".join(_fmt(r[c]) for c in head) + " |")
    metrics = "\n".join(f"| {k} | {_fmt(v)} |" for k, v in result.holdout_metrics.items())
    params = "\n".join(f"- `{k}`: {v}" for k, v in (result.best_params or {}).items()) or "- defaults"
    cfg = result.resolved_config
    lines = [
        f"# Model card: {title or result.best_name}",
        "",
        f"- **Task:** {result.task}",
        f"- **Target:** {result.target}",
        f"- **Best candidate:** {result.best_name} ({result.best_stage})",
        f"- **Selection metric:** {result.refit_metric} (cross-validated on the training split)",
        f"- **Rows:** {cfg.get('n_train')} train / {cfg.get('n_test')} holdout · CV: {cfg.get('cv_splitter')}",
        f"- **Built with:** dsc_ml_package {__version__} on {_dt.date.today().isoformat()}",
        "",
        "## Holdout metrics",
        "",
        "| metric | value |",
        "|---|---|",
        metrics or "| n/a | n/a |",
        "",
        "## Leaderboard (top 10)",
        "",
        *rows,
        "",
        "## Selected parameters",
        "",
        params,
        "",
        "## Input features",
        "",
        ", ".join(f"`{c}`" for c in result.feature_names_in),
        "",
    ]
    if result.classes:
        lines += ["## Classes", "", ", ".join(map(str, result.classes)), ""]
    if result.label_names:
        lines += ["## Labels", "", ", ".join(result.label_names), ""]
    if result.nested_scores:
        ns = [s for s in result.nested_scores if not math.isnan(s)]
        if ns:
            lines += ["## Nested CV estimate", "", f"{sum(ns) / len(ns):.4f} over {len(ns)} outer folds", ""]
    lines += ["## Intended use and limitations", "", "_To be completed by the model owner._", ""]
    return "\n".join(lines)
