"""Search strategies shared by all backends.

The optimizer hands a backend the list of spaces found in a pipeline and an
``evaluate(config, fraction, report)`` function. Strategies:

* ``grid``      every combination (ranges discretised to ``grid_points``)
* ``random``    ``n_trials`` random draws
* ``halving``   successive halving on growing training-data fractions
* ``bayesian``  Optuna TPE, with median pruning across CV folds
* ``hyperband`` Optuna TPE with the Hyperband pruner
"""

from __future__ import annotations

import itertools
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from ..core.logging import get_logger

log = get_logger("optimize.search")
STRATEGIES = ("grid", "random", "halving", "bayesian", "hyperband")


@dataclass
class Trial:
    number: int
    config: dict  # {path: value}
    params: dict  # {label: value} for display
    scores: dict = field(default_factory=dict)
    scores_std: dict = field(default_factory=dict)
    fit_time: float = 0.0
    state: str = "complete"  # complete | pruned | failed
    error: str | None = None
    fraction: float = 1.0


class Pruned(Exception):
    pass


def parse_duration(v: Any) -> float | None:
    """``"30m"``, ``"1h"``, ``"90s"``, ``45`` (seconds) -> seconds."""
    if v in (None, "", 0):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", str(v))
    if not m:
        raise ValueError(f"Invalid duration {v!r}")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def objective_value(trial: Trial, metric: str, sign: int) -> float:
    v = trial.scores.get(metric, float("nan"))
    return -math.inf if v is None or (isinstance(v, float) and math.isnan(v)) else sign * v


EvaluateFn = Callable[[dict, float, Any], tuple]


class LocalSearch:
    """In-process search. ``evaluate(config, fraction, report) -> (scores, stds, fit_time, error)``."""

    def __init__(self, strategy: str = "random", n_trials: int = 20, time_budget: Any = None, grid_points: int = 5,
                 halving_factor: int = 3, min_fraction: float = 0.1, random_state: int = 1):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown search '{strategy}'. Use one of {STRATEGIES}")
        self.strategy = strategy
        self.n_trials = n_trials
        self.time_budget = parse_duration(time_budget)
        self.grid_points = grid_points
        self.halving_factor = halving_factor
        self.min_fraction = min_fraction
        self.random_state = random_state

    # ------------------------------------------------------------------
    def run(self, spaces: list, evaluate: EvaluateFn, metric: str, sign: int) -> list[Trial]:
        self._deadline = time.monotonic() + self.time_budget if self.time_budget else None
        if not spaces:
            return [self._eval(0, {}, {}, evaluate)]
        if self.strategy in ("bayesian", "hyperband"):
            return self._optuna(spaces, evaluate, metric, sign)
        if self.strategy == "halving":
            return self._halving(spaces, evaluate, metric, sign)
        configs = self._grid(spaces) if self.strategy == "grid" else self._random(spaces)
        trials = []
        for i, (cfg, labels) in enumerate(configs):
            if self._out_of_time():
                log.info("Time budget reached after %d trials", i)
                break
            trials.append(self._eval(i, cfg, labels, evaluate))
        return trials

    def _out_of_time(self) -> bool:
        return self._deadline is not None and time.monotonic() > self._deadline

    @staticmethod
    def _eval(i: int, cfg: dict, labels: dict, evaluate: EvaluateFn, fraction: float = 1.0, report: Any = None) -> Trial:
        scores, stds, fit_time, err = evaluate(cfg, fraction, report)
        state = "failed" if err and all(math.isnan(v) for v in scores.values()) else "complete"
        return Trial(i, cfg, labels, scores, stds, fit_time, state, err, fraction)

    def _random(self, spaces: list) -> list:
        rng = np.random.default_rng(self.random_state)
        out, seen = [], set()
        attempts = 0
        while len(out) < self.n_trials and attempts < self.n_trials * 20:
            attempts += 1
            cfg, labels = {}, {}
            for path, label, sp in spaces:
                v = sp.sample(rng)
                cfg[path], labels[label] = v, v
            key = repr(sorted(labels.items(), key=lambda kv: kv[0]))
            if key in seen:
                continue
            seen.add(key)
            out.append((cfg, labels))
        return out

    def _grid(self, spaces: list) -> list:
        axes = [sp.grid(self.grid_points) for _, _, sp in spaces]
        total = int(np.prod([len(a) for a in axes]))
        combos = list(itertools.product(*axes))
        if total > self.n_trials:
            log.info("Grid has %d points; evaluating a random %d (raise n_trials to cover all)", total, self.n_trials)
            rng = np.random.default_rng(self.random_state)
            combos = [combos[i] for i in rng.choice(total, size=self.n_trials, replace=False)]
        out = []
        for combo in combos:
            cfg = {p: v for (p, _, _), v in zip(spaces, combo)}
            labels = {lab: v for (_, lab, _), v in zip(spaces, combo)}
            out.append((cfg, labels))
        return out

    def _halving(self, spaces: list, evaluate: EvaluateFn, metric: str, sign: int) -> list[Trial]:
        configs = self._random(spaces)
        fraction = max(self.min_fraction, self.halving_factor ** -max(1, int(math.log(max(len(configs), 1), self.halving_factor))))
        trials: list[Trial] = []
        n = 0
        while configs:
            rung = []
            for cfg, labels in configs:
                if self._out_of_time():
                    break
                t = self._eval(n, cfg, labels, evaluate, fraction=min(1.0, fraction))
                n += 1
                rung.append(t)
                trials.append(t)
            if fraction >= 1.0 or len(rung) <= 1 or self._out_of_time():
                break
            rung.sort(key=lambda t: objective_value(t, metric, sign), reverse=True)
            keep = max(1, len(rung) // self.halving_factor)
            configs = [(t.config, t.params) for t in rung[:keep]]
            for t in rung[keep:]:
                t.state = "pruned"
            fraction *= self.halving_factor
        # only full-data trials are comparable to other candidates
        full = [t for t in trials if t.fraction >= 1.0]
        if not full and trials:
            best = max(trials, key=lambda t: objective_value(t, metric, sign))
            full = [self._eval(n, best.config, best.params, evaluate)]
            trials.extend(full)
        for t in trials:
            if t.fraction < 1.0 and t.state == "complete":
                t.state = "pruned"
        return trials

    def _optuna(self, spaces: list, evaluate: EvaluateFn, metric: str, sign: int) -> list[Trial]:
        from ..core.deps import require

        optuna = require("optuna", f"search='{self.strategy}'")
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        pruner = optuna.pruners.HyperbandPruner() if self.strategy == "hyperband" else optuna.pruners.MedianPruner(n_startup_trials=5)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.random_state),
                                    pruner=pruner)
        trials: list[Trial] = []

        def objective(ot):
            cfg, labels = {}, {}
            for path, label, sp in spaces:
                v = sp.suggest(ot, label)
                cfg[path], labels[label] = v, v

            def report(step: int, value: float) -> None:
                ot.report(sign * value, step)
                if ot.should_prune():
                    raise Pruned()

            try:
                t = self._eval(ot.number, cfg, labels, evaluate, report=report)
            except Pruned:
                trials.append(Trial(ot.number, cfg, labels, state="pruned"))
                raise optuna.TrialPruned() from None
            trials.append(t)
            v = objective_value(t, metric, sign)
            return v if math.isfinite(v) else float("-1e18")

        study.optimize(objective, n_trials=self.n_trials, timeout=self.time_budget, catch=(Exception,))
        return trials
