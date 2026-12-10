"""End-to-end optimizer runs for every task, search strategy and key option."""

import numpy as np
import pandas as pd
import pytest

from dsc_ml_package import Choice, IntRange, Optimizer
from dsc_ml_package.core.deps import is_available
from dsc_ml_package.models import classification as clf
from dsc_ml_package.models import clustering as cl
from dsc_ml_package.models import multilabel as ml
from dsc_ml_package.models import regression as reg
from dsc_ml_package.pipeline import build_pipeline, inference_pipeline
from dsc_ml_package.quality import DropDuplicates, DropSparseRows, OutlierRows
from dsc_ml_package.transform import AutoPreprocessor, DropColumns, ImbalanceSampler

from .conftest import FAST

TARGETS = ["IsBadBuy", "Price", "Segment3"]


def _assert_result(res, task):
    assert res.task == task
    assert len(res.leaderboard) >= 1
    assert res.best_pipeline is not None and res.inference_pipeline is not None
    assert res.holdout_metrics


def test_binary_with_baselines_and_dummy(df):
    res = Optimizer(candidates=["logistic", "random_forest"], **FAST).fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    _assert_result(res, "binary")
    stages = set(res.leaderboard["stage"])
    assert {"tuned", "baseline", "dummy"} <= stages
    assert res.leaderboard.iloc[0]["cv_roc_auc"] >= res.leaderboard["cv_roc_auc"].min()
    assert {"roc_auc", "f1", "ks", "lift_at_10pct"} <= set(res.holdout_metrics)
    proba = res.predict_proba(df.drop(columns=TARGETS).head(5))
    assert proba.shape == (5, 2)


def test_multiclass_string_labels(df):
    res = Optimizer(candidates=["logistic", "hist_gradient_boosting"], **FAST).fit(df.drop(columns=["IsBadBuy", "Price"]), "Segment3")
    _assert_result(res, "multiclass")
    assert set(res.predict(df.drop(columns=TARGETS).head(20))) <= {"low", "mid", "high"}
    assert "f1_macro" in res.holdout_metrics and res.classes == ["high", "low", "mid"]


def test_regression_with_target_transform_and_intervals(df):
    res = Optimizer(candidates=["ridge", reg.RandomForest(n_estimators=IntRange(20, 60))],
                    target_transform=Choice(["none", "log1p"]), postprocess=[{"prediction_interval": {"alpha": 0.2}}],
                    scoring=["neg_mean_absolute_error", "r2"], **FAST).fit(df.drop(columns=["IsBadBuy", "Segment3"]), "Price")
    _assert_result(res, "regression")
    assert res.best_stage == "postprocessed"
    assert 0.5 <= res.holdout_metrics["interval_coverage"] <= 1.0
    assert "cv_r2" in res.leaderboard.columns


def test_multilabel_from_list_column_and_wrappers(df):
    data = df.drop(columns=["IsBadBuy", "Price", "Segment3"]).copy()
    rng = np.random.default_rng(1)
    data["tags"] = [[t for t, keep in zip(("A", "B", "C"), rng.random(3) < [0.4, 0.3, 0.5]) if keep] for _ in range(len(data))]
    res = Optimizer(candidates=["random_forest", ml.ClassifierChainModel(base="logistic"), "logistic"],
                    scoring=["f1_micro", "hamming_loss"], **FAST).fit(data, "tags")
    _assert_result(res, "multilabel")
    assert res.label_names == ["A", "B", "C"]
    assert any(c.startswith("one_vs_rest[logistic") for c in res.leaderboard["candidate"])
    assert res.predict(data.drop(columns="tags").head(4)).shape == (4, 3)
    assert {"hamming_loss", "f1_samples", "label_ranking_avg_precision"} <= set(res.holdout_metrics)


def test_multioutput_regression(df):
    data = df.drop(columns=["IsBadBuy", "Segment3"]).copy()
    data["Price2"] = data["Price"] * 0.5 + np.random.default_rng(0).normal(0, 100, len(data))
    res = Optimizer(candidates=["ridge", "hist_gradient_boosting"], **FAST).fit(data, ["Price", "Price2"])
    _assert_result(res, "multioutput_regression")
    assert any(c.startswith("multi_output[hist_gradient_boosting") for c in res.leaderboard["candidate"])
    assert res.predict(data.drop(columns=["Price", "Price2"]).head(3)).shape == (3, 2)


def test_clustering_with_inductive_wrapper(df):
    data = df.drop(columns=TARGETS)
    res = Optimizer(task="clustering", candidates=[cl.KMeans(n_clusters=IntRange(2, 5)), "agglomerative"],
                    scoring=["silhouette", "davies_bouldin"], **FAST).fit(data)
    _assert_result(res, "clustering")
    labels = res.predict(data.head(30))
    assert len(labels) == 30
    assert {"silhouette", "n_clusters", "cluster_balance"} <= set(res.holdout_metrics)


def test_anomaly_with_eval_labels(df):
    data = df.drop(columns=["Price", "Segment3"]).copy()
    res = Optimizer(task="anomaly", candidates=["isolation_forest", "lof"], **FAST).fit(data, "IsBadBuy")
    _assert_result(res, "anomaly")
    assert set(np.unique(res.predict(data.drop(columns="IsBadBuy")))) <= {-1, 1}


def test_anomaly_without_labels_fits_defaults(df):
    res = Optimizer(task="anomaly", candidates=["isolation_forest"], **FAST).fit(df.drop(columns=TARGETS))
    assert res.leaderboard.iloc[0]["stage"] == "default"


@pytest.mark.parametrize("search", ["grid", "random", "halving"] + (["bayesian", "hyperband"] if is_available("optuna") else []))
def test_search_strategies(search, df):
    opt = Optimizer(candidates=[clf.RandomForest(n_estimators=IntRange(10, 40), max_depth=Choice([3, 6]))],
                    search=search, n_trials=4, n_splits=3, grid_points=2, include_baselines=False)
    res = opt.fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    assert len(res.trials) >= 1
    assert res.leaderboard.iloc[0]["stage"] == "tuned"


def test_time_budget_stops_search(df):
    res = Optimizer(candidates=["random_forest"], n_trials=500, time_budget=1, n_splits=2,
                    include_baselines=False).fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    assert len(res.trials) < 500


def test_searching_preprocessing_and_row_samplers(df):
    prep = [
        DropDuplicates(),
        DropSparseRows(max_missing=0.4),
        OutlierRows(method=Choice(["iqr", "zscore"]), factor=3.0),
        DropColumns(["Constant"]),
        AutoPreprocessor(scale=Choice(["standard", "robust", "quantile_normal"]),
                         encode_high=Choice(["target", "frequency", "catboost"]),
                         numeric_impute=Choice(["median", "knn"])),
        ImbalanceSampler(method=Choice(["none", "random_oversample", "smote"])),
    ]
    res = Optimizer(preprocess=prep, candidates=["logistic"], class_weight=Choice(["balanced", None]),
                    **FAST).fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    params = res.leaderboard.query("stage == 'tuned'").iloc[0]["params"]
    assert any(k.endswith("auto_preprocessor__scale") for k in params)
    assert any(k.endswith("resample__method") for k in params)
    steps = [n for n, _ in res.inference_pipeline.steps]
    assert not any("drop_duplicates" in s or "resample" in s or "sparse_rows" in s for s in steps)


def test_ensemble_and_threshold_postprocess(df):
    res = Optimizer(candidates=["logistic", "random_forest", "hist_gradient_boosting"], ensemble_top_k=2,
                    postprocess=["calibrate", {"threshold": {"objective": "cost", "cost_fp": 1, "cost_fn": 5}}],
                    **FAST).fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    assert "ensemble" in set(res.leaderboard["stage"])
    assert res.best_stage == "postprocessed"
    assert res.predict(df.drop(columns=TARGETS).head(5)).shape == (5,)


def test_time_series_cv_and_groups(df):
    data = df.drop(columns=["Price", "Segment3"])
    res = Optimizer(candidates=["logistic"], order_by="PurchDate", **FAST).fit(data, "IsBadBuy")
    assert res.resolved_config["cv_splitter"] == "TimeSeriesSplit"
    res = Optimizer(candidates=["logistic"], groups="Make", **FAST).fit(data, "IsBadBuy")
    assert res.resolved_config["cv_splitter"] == "StratifiedGroupKFold"


def test_nested_cv(df):
    res = Optimizer(candidates=["logistic"], cv="nested", n_trials=2, n_splits=2, include_baselines=False).fit(
        df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    assert res.nested_scores and len(res.nested_scores) == 2


def test_failed_candidates_are_reported_not_fatal(df):
    res = Optimizer(candidates=["logistic", {"naive_bayes": {"variant": "multinomial"}}], **FAST).fit(
        df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    nb = res.leaderboard[res.leaderboard["candidate"] == "naive_bayes"]
    assert nb["cv_roc_auc"].isna().all() and nb["error"].notna().any()


def test_inference_pipeline_strips_samplers():
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.pipeline import Pipeline

    pipe = build_pipeline([DropSparseRows(), AutoPreprocessor()], model=clf.Logistic(tune=False))
    assert isinstance(pipe, ImbPipeline)
    inf = inference_pipeline(pipe)
    assert isinstance(inf, Pipeline) and not isinstance(inf, ImbPipeline)
    assert "00_drop_sparse_rows" not in dict(inf.steps)


def test_result_reporting(df, tmp_path):
    res = Optimizer(candidates=["random_forest"], **FAST).fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    card = res.model_card()
    assert "# Model card" in card and "roc_auc" in card
    assert {"roc", "confusion_matrix", "leaderboard"} <= set(res.figures)
    imp = res.feature_importance(n_repeats=2)
    assert {"feature", "importance"} <= set(imp.columns)
    path = tmp_path / "r.joblib"
    res.save(str(path))
    from dsc_ml_package.optimize import OptimizationResult

    loaded = OptimizationResult.load(str(path))
    pd.testing.assert_frame_equal(loaded.leaderboard, res.leaderboard)
    assert "best:" in res.to_yaml()
