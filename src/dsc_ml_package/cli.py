"""Command line: ``dsc-ml``.

    dsc-ml components [--kind transformer] [--task binary]
    dsc-ml presets
    dsc-ml validate pipeline.yaml [--set optimize.n_trials=5]
    dsc-ml run pipeline.yaml --data train.csv [--out runs/001] [--set key=value ...] [--ship]
    dsc-ml run pipeline.yaml --table DB.SCHEMA.TRAIN [--ship]          # reads from Snowflake
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _read_data(args: argparse.Namespace):
    import pandas as pd

    if args.data:
        p = Path(args.data)
        if p.suffix in (".parquet", ".pq"):
            return pd.read_parquet(p), None
        return pd.read_csv(p), None
    if args.table or args.query:
        from .core.session import get_session

        session = get_session()
        sql = args.query or f"SELECT * FROM {args.table}"
        return session.sql(sql).to_pandas(), session
    raise SystemExit("Pass --data <file> or --table <name> / --query <sql>")


def cmd_components(args: argparse.Namespace) -> int:
    from .core.catalog import list_components

    for info in list_components(kind=args.kind, task=args.task):
        flag = "" if info.available else "  (extra not installed)"
        print(f"{info.kind:12s} {info.name:28s} {info.description}{flag}")
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    from .core.config import list_presets

    print("\n".join(list_presets()))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from .core.config import dump_yaml
    from .pipeline.spec import build_optimizer, load_spec

    spec = load_spec(args.spec, args.set)
    build_optimizer(spec, resolved=True)
    print(dump_yaml(spec))
    print("# spec is valid", file=sys.stderr)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .core.config import dump_yaml
    from .evaluation.plots import save_figures
    from .pipeline.spec import load_spec, run_spec, ship_result

    df, session = _read_data(args)
    spec = load_spec(args.spec, args.set)
    out = run_spec(spec, df)
    result = out["result"]
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    result.leaderboard.to_csv(od / "leaderboard.csv", index=False)
    result.trials.to_csv(od / "trials.csv", index=False)
    (od / "model_card.md").write_text(result.model_card(), encoding="utf-8")
    (od / "resolved_spec.yaml").write_text(dump_yaml(spec), encoding="utf-8")
    (od / "holdout_metrics.json").write_text(json.dumps(result.holdout_metrics, indent=2, default=str), encoding="utf-8")
    result.save(str(od / "result.joblib"))
    if not args.no_figures:
        save_figures(result.figures, str(od / "figures"))
    print(result.summary())
    if args.ship:
        shipped = ship_result(result, spec, session)
        print(f"Shipped: {sorted(shipped)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dsc-ml", description="dsc_ml_package command line")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("components", help="list registered components")
    p.add_argument("--kind")
    p.add_argument("--task")
    p.set_defaults(fn=cmd_components)

    p = sub.add_parser("presets", help="list presets")
    p.set_defaults(fn=cmd_presets)

    for name, fn in (("validate", cmd_validate), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("spec")
        p.add_argument("--set", action="append", default=[], help="override, e.g. optimize.n_trials=50")
        if name == "run":
            p.add_argument("--data")
            p.add_argument("--table")
            p.add_argument("--query")
            p.add_argument("--out", default="dsc_ml_run")
            p.add_argument("--ship", action="store_true", help="register / deploy / monitor / alert per the spec")
            p.add_argument("--no-figures", action="store_true")
        p.set_defaults(fn=fn)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return args.fn(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
