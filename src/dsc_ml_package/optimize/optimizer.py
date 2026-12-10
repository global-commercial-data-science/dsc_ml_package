"""The Optimizer: search models *and* preprocessing choices for any supported task."""

from __future__ import annotations

import copy
import math
import time
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from ..core.base import take
from ..core.logging import get_logger
from ..core.space import apply_config, default_config, find_spaces, resolve_defaults
from ..evaluation.metrics import compute_metrics, make_scorers, needs_proba
from ..models import Candidate, default_candidates, resolve_candidate
from ..pipeline.builder import build_pipeline, make_component, resolve_auto, set_nested_param
from ..pipeline.export import inference_pipeline
from ..tasks import get_task, infer_task, is_list_valued
from .backends import get_backend
from .cv import holdout_split, make_cv
from .result import OptimizationResult
from .search import Pruned, Trial, objective_value

log = get_logger("optimize")

DEFAULT_CANDIDATES = {
    "binary": ["logistic", "random_forest", "hist_gradient_boosting", "lightgbm"],
    "multiclass": ["logistic", "random_forest", "hist_gradient_boosting", "lightgbm"],
    "multilabel": ["random_forest", "logistic", "hist_gradient_boosting"],
    "regression": ["ridge", "random_forest", "hist_gradient_boosting", "lightgbm"],
    "multioutput_regression": ["ridge", "random_forest", "hist_gradient_boosting"],
    "clustering": ["kmeans", "gaussian_mixture", "birch"],
    "anomaly": ["isolation_forest", "lof"],
}
CLASSIFICATION = ("binary", "multiclass")


def _nanmean(values: list) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")


def _nanstd(values: list) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanstd(arr)) if np.isfinite(arr).sum() > 1 else float("nan")


def _fit(est: Any, X: Any, y: Any, supervised: bool) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return est.fit(X, y) if supervised else est.fit(X)


def _fit_score(template, config, X, y, tr, va, scorers, supervised, fraction, seed):
    est = resolve_defaults(apply_config(clone(template), config))
    tr = np.asarray(tr)
    if fraction < 1.0:
        k = min(len(tr), max(20, int(len(tr) * fraction)))
        tr = np.sort(np.random.default_rng(seed).choice(tr, size=k, replace=False))
    t0 = time.perf_counter()
    _fit(est, X.iloc[tr], take(y, tr), supervised)
    fit_time = time.perf_counter() - t0
    Xva, yva = X.iloc[va], take(y, va)
    scores = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, sc in scorers.items():
            try:
                scores[name] = sc(est, Xva, yva)
            except Exception:
                scores[name] = float("nan")
    return scores, fit_time


@dataclass
class _Row:
    candidate: str
    stage: str
    family: str
    template: Any
    config: dict
    params: dict
    cv_scores: dict
    cv_std: dict
    n_trials: int
    fit_time: float
    error: str | None = None
    fitted: Any = None
    holdout: dict | None = None


class Optimizer:
    """Search candidate models and preprocessing options for any task.

    Parameters (all optional):

    task: "auto" | binary | multiclass | multilabel | regression | multioutput_regression | clustering | anomaly
    preprocess: list of steps (instances, names, ``{name: params}``), or "auto" (AutoPreprocessor)
    candidates: list of candidates/names, a ``{task: [names]}`` dict, "all", or "preset"/None (defaults)
    scoring: metric name or list (None = task default); refit_metric picks the winner
    search: grid | random | halving | bayesian | hyperband;  n_trials, time_budget ("30m"), grid_points
    cv: auto | kfold | stratified | multilabel_stratified | group | stratified_group | time_series |
        repeated | holdout | nested | an int | a splitter;  n_splits, groups (column), order_by (column)
    holdout: share kept untouched for final metrics (0 disables)
    include_baselines: also score each candidate at its default parameters, plus a dummy model
    ensemble_top_k: >= 2 adds a voting ensemble of the best k candidates
    class_weight: e.g. "balanced" (or a Choice) for classifiers that support it
    target_transform: none | log1p | box_cox | yeo_johnson | quantile_normal | standard (or a Choice), regression only
    postprocess: list of post-processors (calibrate, threshold, prediction_interval) applied to the winner
    backend: local | snowflake;  n_jobs (folds in parallel), random_state
    refit_full: refit the winner on train + holdout after evaluation
    """

    def __init__(
        self,
        task: str = "auto",
        preprocess: Any = "auto",
        candidates: Any = None,
        scoring: Any = None,
        refit_metric: str | None = None,
        search: str = "random",
        n_trials: int = 20,
        time_budget: Any = None,
        grid_points: int = 5,
        cv: Any = "auto",
        n_splits: int = 5,
        groups: str | None = None,
        order_by: str | None = None,
        holdout: float = 0.25,
        include_baselines: bool = True,
        ensemble_top_k: int = 0,
        class_weight: Any = None,
        target_transform: Any = None,
        postprocess: list | None = None,
        backend: str = "local",
        max_concurrent_trials: int | None = None,
        n_jobs: int = 1,
        random_state: int = 1,
        max_class_levels: int = 20,
        refit_full: bool = False,
        holdout_all: bool = True,
    ):
        self.task = task
        self.preprocess = preprocess
        self.candidates = candidates
        self.scoring = scoring
        self.refit_metric = refit_metric
        self.search = search
        self.n_trials = n_trials
        self.time_budget = time_budget
        self.grid_points = grid_points
        self.cv = cv
        self.n_splits = n_splits
        self.groups = groups
        self.order_by = order_by
        self.holdout = holdout
        self.include_baselines = include_baselines
        self.ensemble_top_k = ensemble_top_k
        self.class_weight = class_weight
        self.target_transform = target_transform
        self.postprocess = postprocess
        self.backend = backend
        self.max_concurrent_trials = max_concurrent_trials
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.max_class_levels = max_class_levels
        self.refit_full = refit_full
        self.holdout_all = holdout_all

    def get_params(self) -> dict:
        return {k: getattr(self, k) for k in self.__init__.__code__.co_varnames[1:self.__init__.__code__.co_argcount]}

    # ================================================================ public
    def fit(self, data: pd.DataFrame, target: Any = None) -> OptimizationResult:
        t_start = time.perf_counter()
        if not isinstance(data, pd.DataFrame):
            raise TypeError("Optimizer.fit expects a pandas DataFrame")
        X, y, label_names = self._split_target(data.reset_index(drop=True), target)
        task = infer_task(y, self.max_class_levels) if self.task == "auto" else self.task
        spec = get_task(task)
        log.info("Task: %s", task)
        if spec.supervised and y is None:
            raise ValueError(f"Task '{task}' needs a target")
        groups = X[self.groups].to_numpy() if self.groups else None
        if y is not None:
            keep = (y.notna().all(axis=1) if isinstance(y, pd.DataFrame) else y.notna()).to_numpy()
            if (~keep).any():
                log.info("Dropping %d rows with a missing target", int((~keep).sum()))
                X, y = X[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
                groups = groups[keep] if groups is not None else None
        ordered = bool(self.order_by)
        if ordered:
            order = np.argsort(X[self.order_by].to_numpy(), kind="stable")
            X, y = X.iloc[order].reset_index(drop=True), take(y, order)
            y = y.reset_index(drop=True) if isinstance(y, (pd.Series, pd.DataFrame)) else y
            groups = groups[order] if groups is not None else None
        y = self._coerce_target(y, task)

        # ---- holdout and CV
        tr_idx, te_idx = holdout_split(X, y if task in CLASSIFICATION else None, task, self.holdout, groups, ordered,
                                       self.random_state)
        X_train, X_test = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
        y_train, y_test = _reset(take(y, tr_idx)), _reset(take(y, te_idx))
        g_train = groups[tr_idx] if groups is not None else None
        cv_obj = make_cv(self.cv, task, y_train if task in CLASSIFICATION else None, self.n_splits, g_train, ordered,
                         random_state=self.random_state)
        split_y = y_train if task in CLASSIFICATION + ("multilabel",) else None
        splits = list(cv_obj.split(X_train, split_y, g_train))

        # ---- scoring
        names = self._scoring_names(spec)
        refit = self.refit_metric or names[0]
        if refit not in names:
            names.append(refit)
        scorers = make_scorers(names, task)
        sign = scorers[refit].sign
        can_score = spec.supervised or task == "clustering" or (task == "anomaly" and y is not None)
        proba = any(needs_proba(n) for n in names)

        # ---- candidates
        prep = self._prep_steps()
        cands = self._resolve_candidates(task)
        if not cands:
            raise ValueError(f"No usable candidates for task '{task}'")
        backend = get_backend(self.backend, strategy=self.search, n_trials=self.n_trials, time_budget=self.time_budget,
                              grid_points=self.grid_points, random_state=self.random_state,
                              max_concurrent_trials=self.max_concurrent_trials)
        rows: list[_Row] = []
        all_trials: list[dict] = []
        for cand in cands:
            log.info("Candidate %s", cand.name)
            template = self._template(cand, prep, task, proba)
            spaces = find_spaces(template)
            evaluate = self._evaluator(template, X_train, y_train, splits, scorers, spec.supervised, refit)
            if self.include_baselines and spaces and can_score:
                cfg = default_config(template)
                scores, stds, ft, err = evaluate(cfg, 1.0, None)
                rows.append(_Row(cand.name, "baseline", cand.family, template, cfg,
                                 {lab: sp.default for _, lab, sp in spaces}, scores, stds, 1, ft, err))
            if spaces and can_score:
                trials = backend.run(spaces, evaluate, refit, sign)
            else:
                if not can_score:
                    log.warning("No labels to score '%s'; fitting default parameters only", task)
                cfg = default_config(template)
                scores, stds, ft, err = evaluate(cfg, 1.0, None) if can_score else ({n: float("nan") for n in names}, {}, 0.0, None)
                trials = [Trial(0, cfg, {lab: sp.default for _, lab, sp in spaces}, scores, stds, ft,
                                "complete" if not err else "failed", err)]
            for t in trials:
                all_trials.append({"candidate": cand.name, "trial": t.number, "state": t.state, "fraction": t.fraction,
                                   **{f"cv_{k}": v for k, v in t.scores.items()}, "fit_time_s": t.fit_time,
                                   "params": t.params, "error": t.error})
            usable = [t for t in trials if t.state == "complete" and t.fraction >= 1.0] or trials
            best = max(usable, key=lambda t: objective_value(t, refit, sign))
            rows.append(_Row(cand.name, "tuned" if spaces and can_score else "default", cand.family, template,
                             best.config, best.params, best.scores, best.scores_std, len(trials), best.fit_time,
                             best.error))

        if self.include_baselines and spec.supervised:
            rows.append(self._dummy_row(task, X_train, y_train, splits, scorers, refit))
        if self.ensemble_top_k and self.ensemble_top_k >= 2:
            ens = self._ensemble_row(rows, task, X_train, y_train, splits, scorers, refit, sign)
            if ens is not None:
                rows.append(ens)

        # ---- final fits and holdout
        ranked = sorted([r for r in rows if r.stage != "dummy"], key=lambda r: _row_objective(r, refit, sign), reverse=True)
        if can_score and not any(math.isfinite(_row_objective(r, refit, sign)) for r in ranked):
            errors = "; ".join(f"{r.candidate}: {r.error}" for r in rows if r.error)
            raise RuntimeError(f"Every candidate failed to score. {errors}")
        best_row = ranked[0]
        targets = rows if self.holdout_all else [best_row]
        for r in targets:
            if r.fitted is None:
                try:
                    r.fitted = _fit(resolve_defaults(apply_config(clone(r.template), r.config)), X_train, y_train,
                                    spec.supervised)
                except Exception as exc:
                    r.error = r.error or f"{type(exc).__name__}: {exc}"
                    continue
            if len(X_test) and r.fitted is not None and can_score:
                r.holdout = {n: _safe_score(sc, r.fitted, X_test, y_test) for n, sc in scorers.items()}
        if best_row.fitted is None:
            raise RuntimeError(f"Best candidate {best_row.candidate} failed to fit: {best_row.error}")

        best_est, best_stage, best_name = best_row.fitted, best_row.stage, best_row.candidate
        context = {"task": task, "classes": _classes(y_train, task)}
        post = self._postprocessors(task)
        if post:
            est = resolve_defaults(apply_config(clone(best_row.template), best_row.config))
            for pp in post:
                est = _wrap_final(est, pp, context)
            best_est = _fit(est, X_train, y_train, spec.supervised)
            best_stage = "postprocessed"
            pp_row = _Row(best_name, best_stage, best_row.family, est, {}, {"postprocess": [type(p).__name__ for p in post]},
                          {}, {}, 0, 0.0, fitted=best_est)
            if len(X_test) and can_score:
                pp_row.holdout = {n: _safe_score(sc, best_est, X_test, y_test) for n, sc in scorers.items()}
            rows.append(pp_row)

        eval_X, eval_y = (X_test, y_test) if len(X_test) else (X_train, y_train)
        holdout_metrics = compute_metrics(task, best_est, eval_X, eval_y)
        if self.refit_full and len(X_test):
            best_est = _fit(clone(best_est), X, y, spec.supervised)

        nested = self._nested(data, target) if self.cv == "nested" else None
        leaderboard = self._leaderboard(rows, names, refit, sign)
        resolved = {**self.get_params(), "task": task, "scoring": names, "refit_metric": refit,
                    "candidates": [c.name for c in cands], "n_train": len(X_train), "n_test": len(X_test),
                    "cv_splitter": type(cv_obj).__name__}
        return OptimizationResult(
            task=task,
            target=target,
            leaderboard=leaderboard,
            best_name=best_name,
            best_stage=best_stage,
            best_pipeline=best_est,
            inference_pipeline=inference_pipeline(best_est),
            best_params=best_row.params,
            trials=pd.DataFrame(all_trials),
            holdout_metrics=holdout_metrics,
            scoring=names,
            refit_metric=refit,
            resolved_config=resolved,
            X_sample=X_train.head(100).copy(),
            X_test=X_test,
            y_test=y_test,
            classes=context["classes"],
            label_names=label_names,
            feature_names_in=list(X.columns),
            nested_scores=nested,
            duration_s=time.perf_counter() - t_start,
        )

    # ================================================================ helpers
    def _split_target(self, df: pd.DataFrame, target: Any) -> tuple:
        if target is None:
            return df, None, None
        cols = list(target) if isinstance(target, (list, tuple)) else [target]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise KeyError(f"Target column(s) not found: {missing}")
        X = df.drop(columns=cols)
        if len(cols) > 1:
            return X, df[cols].copy(), [str(c) for c in cols]
        y = df[cols[0]]
        if is_list_valued(y):
            from sklearn.preprocessing import MultiLabelBinarizer

            mlb = MultiLabelBinarizer()
            Y = mlb.fit_transform(y.map(lambda v: list(v) if isinstance(v, (list, tuple, set, frozenset, np.ndarray)) else []))
            names = [str(c) for c in mlb.classes_]
            return X, pd.DataFrame(Y, columns=names), names
        return X, y.copy(), None

    @staticmethod
    def _coerce_target(y: Any, task: str) -> Any:
        if y is None:
            return None
        if task == "multilabel":
            return y.astype(int).to_numpy() if isinstance(y, pd.DataFrame) else np.asarray(y, dtype=int)
        if task == "multioutput_regression":
            return y.astype(float).to_numpy() if isinstance(y, pd.DataFrame) else np.asarray(y, dtype=float)
        if task == "regression":
            return pd.to_numeric(y, errors="coerce").astype(float)
        if task in CLASSIFICATION and pd.api.types.is_bool_dtype(y):
            return y.astype(int)
        return y

    def _scoring_names(self, spec) -> list:
        if self.scoring is None:
            return [spec.default_metric]
        return [self.scoring] if isinstance(self.scoring, str) else list(self.scoring)

    def _prep_steps(self) -> list:
        prep = self.preprocess
        if prep in (None, "none"):
            return []
        if prep == "auto":
            from ..transform.auto import AutoPreprocessor

            return [AutoPreprocessor()]
        if isinstance(prep, str) and prep.startswith("preset:"):
            from ..pipeline.spec import preset_steps

            return preset_steps(prep.split(":", 1)[1])
        if not isinstance(prep, (list, tuple)):
            prep = [prep]
        out = []
        for p in prep:
            if isinstance(p, str) and p.startswith("preset:"):
                from ..pipeline.spec import preset_steps

                out.extend(preset_steps(p.split(":", 1)[1]))
            else:
                out.append(make_component(p))
        return out

    def _resolve_candidates(self, task: str) -> list[Candidate]:
        c = self.candidates
        if isinstance(c, dict):
            c = c.get(task, c.get("default"))
        if c in (None, "preset"):
            return default_candidates(task, DEFAULT_CANDIDATES[task])
        if c == "all":
            from ..models import models_for

            return default_candidates(task, [i.name for i in models_for(task) if i.family != "dummy"])
        return [resolve_candidate(x, task) for x in (c if isinstance(c, (list, tuple)) else [c])]

    def _template(self, cand: Candidate, prep: list, task: str, proba: bool) -> Any:
        pipe = build_pipeline(prep, model=cand)
        model = pipe.steps[-1][1]
        if task in ("regression", "multioutput_regression") and self.target_transform not in (None, "none"):
            from ..transform.target import TargetTransformed

            model = TargetTransformed(model, method=self.target_transform)
        if task in CLASSIFICATION + ("multilabel",) and self.class_weight is not None:
            set_nested_param(model, "class_weight", self.class_weight)
        if proba and task in CLASSIFICATION:
            probe = resolve_defaults(clone(model))
            if not hasattr(probe, "predict_proba"):
                from sklearn.calibration import CalibratedClassifierCV

                log.info("%s has no predict_proba; wrapping in CalibratedClassifierCV", cand.name)
                model = CalibratedClassifierCV(model, cv=3)
        pipe.steps[-1] = ("model", model)
        set_nested_param(pipe, "random_state", self.random_state, only_if=None)
        resolve_auto(pipe, {"family": cand.family, "task": task})
        return pipe

    def _evaluator(self, template, X, y, splits, scorers, supervised, refit):
        n_jobs = self.n_jobs
        seed = self.random_state

        def evaluate(config: dict, fraction: float = 1.0, report: Any = None) -> tuple:
            t0 = time.perf_counter()
            try:
                if report is None and n_jobs not in (1, None) and len(splits) > 1:
                    from joblib import Parallel, delayed

                    results = Parallel(n_jobs=n_jobs)(
                        delayed(_fit_score)(template, config, X, y, tr, va, scorers, supervised, fraction, seed)
                        for tr, va in splits
                    )
                else:
                    results = []
                    for step, (tr, va) in enumerate(splits):
                        results.append(_fit_score(template, config, X, y, tr, va, scorers, supervised, fraction, seed))
                        if report is not None:
                            report(step, _nanmean([r[0][refit] for r in results]))
            except Pruned:
                raise
            except Exception as exc:
                nan = {n: float("nan") for n in scorers}
                return nan, dict(nan), time.perf_counter() - t0, f"{type(exc).__name__}: {exc}"
            means = {n: _nanmean([r[0][n] for r in results]) for n in scorers}
            stds = {n: _nanstd([r[0][n] for r in results]) for n in scorers}
            return means, stds, float(sum(r[1] for r in results)), None

        return evaluate

    def _dummy_row(self, task, X, y, splits, scorers, refit) -> _Row:
        cand = resolve_candidate("dummy", task)
        template = build_pipeline([], model=cand, clean_names=False)
        scores, stds, ft, err = self._evaluator(template, X, y, splits, scorers, True, refit)({}, 1.0, None)
        return _Row("dummy", "dummy", "dummy", template, {}, {}, scores, stds, 1, ft, err)

    def _ensemble_row(self, rows, task, X, y, splits, scorers, refit, sign) -> _Row | None:
        if task not in CLASSIFICATION + ("regression",):
            log.info("ensemble_top_k is not supported for task '%s'", task)
            return None
        from sklearn.ensemble import VotingClassifier, VotingRegressor

        ranked = sorted([r for r in rows if r.stage in ("tuned", "default") and math.isfinite(_row_objective(r, refit, sign))],
                        key=lambda r: _row_objective(r, refit, sign), reverse=True)[: self.ensemble_top_k]
        if len(ranked) < 2:
            return None
        members = [(f"m{i}", resolve_defaults(apply_config(clone(r.template), r.config))) for i, r in enumerate(ranked)]
        if task in CLASSIFICATION:
            soft = all(hasattr(m, "predict_proba") for _, m in members)
            template = VotingClassifier(members, voting="soft" if soft else "hard")
        else:
            template = VotingRegressor(members)
        scores, stds, ft, err = self._evaluator(template, X, y, splits, scorers, True, refit)({}, 1.0, None)
        name = "ensemble[" + "+".join(r.candidate for r in ranked) + "]"
        return _Row(name, "ensemble", "ensemble", template, {}, {"members": [r.candidate for r in ranked]},
                    scores, stds, 1, ft, err)

    def _postprocessors(self, task: str) -> list:
        out = []
        for p in self.postprocess or []:
            pp = make_component(p, kind="postprocess")
            if pp.applies_to(task):
                out.append(pp)
            else:
                log.info("Post-processor %s does not apply to task '%s'; skipped", type(pp).__name__, task)
        return out

    def _nested(self, data: pd.DataFrame, target: Any) -> list:
        """Outer-CV estimate of the whole search (cv='nested')."""
        X, y, _ = self._split_target(data.reset_index(drop=True), target)
        task = infer_task(y, self.max_class_levels) if self.task == "auto" else self.task
        outer = make_cv("auto", task, y if task in CLASSIFICATION else None, self.n_splits, random_state=self.random_state + 1)
        y_split = y if task in CLASSIFICATION else None
        scores = []
        for tr, te in outer.split(data, y_split):
            inner = copy.copy(self)
            inner.cv, inner.holdout, inner.ensemble_top_k, inner.include_baselines = "auto", 0, 0, False
            res = inner.fit(data.iloc[tr], target)
            yy = self._coerce_target(take(y, te), task)
            sc = make_scorers([res.refit_metric], task)[res.refit_metric]
            scores.append(_safe_score(sc, res.best_pipeline, X.iloc[te], yy))
        return scores

    @staticmethod
    def _leaderboard(rows, names, refit, sign) -> pd.DataFrame:
        recs = []
        for r in rows:
            rec = {"candidate": r.candidate, "stage": r.stage, "family": r.family}
            for n in names:
                rec[f"cv_{n}"] = r.cv_scores.get(n, float("nan"))
                rec[f"cv_{n}_std"] = r.cv_std.get(n, float("nan"))
            for n in names:
                rec[f"holdout_{n}"] = (r.holdout or {}).get(n, float("nan"))
            rec.update({"n_trials": r.n_trials, "fit_time_s": round(r.fit_time, 3), "params": r.params, "error": r.error})
            recs.append(rec)
        lb = pd.DataFrame(recs)
        key = f"cv_{refit}"
        if key in lb and lb[key].notna().any():
            lb = lb.sort_values(key, ascending=(sign < 0), na_position="last")
        else:
            hk = f"holdout_{refit}"
            if hk in lb:
                lb = lb.sort_values(hk, ascending=(sign < 0), na_position="last")
        return lb.reset_index(drop=True)


# -------------------------------------------------------------------- utilities

def _reset(y: Any) -> Any:
    return y.reset_index(drop=True) if isinstance(y, (pd.Series, pd.DataFrame)) else y


def _row_objective(r: _Row, metric: str, sign: int) -> float:
    v = r.cv_scores.get(metric, float("nan"))
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return -math.inf
    return sign * v


def _safe_score(scorer: Any, est: Any, X: Any, y: Any) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(scorer(est, X, y))
    except Exception:
        return float("nan")


def _classes(y: Any, task: str) -> list | None:
    if task not in CLASSIFICATION or y is None:
        return None
    return sorted(pd.unique(np.asarray(y).ravel()).tolist(), key=str)


def _wrap_final(est: Any, pp: Any, context: dict) -> Any:
    steps = getattr(est, "steps", None)
    if steps:
        name, final = steps[-1]
        est.steps[-1] = (name, pp.wrap(final, context))
        return est
    return pp.wrap(est, context)
