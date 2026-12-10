"""Distributed search on Snowflake Container Runtime (``snowflake.ml.modeling.tune``).

Experimental. Run this inside a Snowflake Notebook on Container Runtime or an
ML Job, where the tuner can fan trials out across the compute pool. Each trial
evaluates the same CV function as the local backend.

NOTE: written against the ``snowflake.ml.modeling.tune`` API as documented at
the time of writing (``Tuner``, ``TunerConfig``, ``get_tuner_context``,
``search`` algorithms). Verify against your installed snowflake-ml-python.
"""

from __future__ import annotations

import math
from typing import Any

from ...core.deps import require
from ...core.logging import get_logger
from ...core.space import Choice, FloatRange, IntRange
from ..search import EvaluateFn, Trial, parse_duration

log = get_logger("optimize.snowflake")


def _to_tune_space(tune: Any, spaces: list) -> dict:
    out = {}
    for _, label, sp in spaces:
        if isinstance(sp, Choice):
            out[label] = tune.choice(list(range(len(sp.options))))
        elif isinstance(sp, IntRange):
            out[label] = tune.randint(sp.low, sp.high + 1)
        elif isinstance(sp, FloatRange):
            out[label] = tune.loguniform(sp.low, sp.high) if sp.log else tune.uniform(sp.low, sp.high)
        else:  # pragma: no cover
            raise TypeError(f"Unsupported space {sp!r}")
    return out


def _decode(spaces: list, hp: dict) -> tuple[dict, dict]:
    cfg, labels = {}, {}
    for path, label, sp in spaces:
        v = hp[label]
        if isinstance(sp, Choice):
            v = sp.options[int(v)]
        elif isinstance(sp, IntRange):
            v = int(v)
        else:
            v = float(v)
        cfg[path], labels[label] = v, v
    return cfg, labels


class SnowflakeSearch:
    def __init__(self, strategy: str = "random", n_trials: int = 20, time_budget: Any = None,
                 max_concurrent_trials: int | None = None, random_state: int = 1, **_: Any):
        self.strategy = strategy
        self.n_trials = n_trials
        self.time_budget = parse_duration(time_budget)
        self.max_concurrent_trials = max_concurrent_trials
        self.random_state = random_state

    def run(self, spaces: list, evaluate: EvaluateFn, metric: str, sign: int) -> list[Trial]:
        tune = require("snowflake.ml.modeling.tune", "backend='snowflake'")
        from snowflake.ml.modeling.tune import search as tsearch

        if not spaces:
            scores, stds, fit_time, err = evaluate({}, 1.0, None)
            return [Trial(0, {}, {}, scores, stds, fit_time, "complete" if not err else "failed", err)]
        algo = {
            "random": lambda: tsearch.RandomSearch(),
            "grid": lambda: tsearch.GridSearch(),
            "bayesian": lambda: tsearch.BayesOpt(),
        }.get(self.strategy)
        if algo is None:
            log.info("search='%s' not supported by the Snowflake tuner; using random", self.strategy)
            algo = lambda: tsearch.RandomSearch()  # noqa: E731

        def train_func() -> None:
            ctx = tune.get_tuner_context()
            cfg, _ = _decode(spaces, ctx.get_hyper_params())
            scores, _, _, _ = evaluate(cfg, 1.0, None)
            ctx.report(metrics={k: (sign * v if k == metric else v) if not math.isnan(v) else -1e18 for k, v in scores.items()},
                       model=None)

        config_kwargs = dict(metric=metric, mode="max", search_alg=algo(), num_trials=self.n_trials)
        if self.max_concurrent_trials:
            config_kwargs["max_concurrent_trials"] = self.max_concurrent_trials
        tuner = tune.Tuner(train_func=train_func, search_space=_to_tune_space(tune, spaces),
                           tuner_config=tune.TunerConfig(**config_kwargs))
        results = tuner.run()
        return self._parse(results, spaces, metric, sign)

    @staticmethod
    def _parse(results: Any, spaces: list, metric: str, sign: int) -> list[Trial]:
        frame = getattr(results, "results", None)
        trials: list[Trial] = []
        if frame is None:
            log.warning("Tuner returned no results table")
            return trials
        labels = [lab for _, lab, _ in spaces]
        for i, row in enumerate(frame.to_dict("records")):
            hp = {}
            for lab in labels:
                for key in (lab, f"config/{lab}", f"config.{lab}"):
                    if key in row:
                        hp[lab] = row[key]
                        break
            if len(hp) != len(labels):
                continue
            cfg, lab_values = _decode(spaces, hp)
            scores = {k: float(v) for k, v in row.items() if isinstance(v, (int, float)) and not str(k).startswith("config")}
            if metric in scores:
                scores[metric] = sign * scores[metric]
            trials.append(Trial(i, cfg, lab_values, scores))
        return trials
