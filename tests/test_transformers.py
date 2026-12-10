"""Contract tests: every registered transformer fits, transforms unseen rows, pickles and reports column names."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from dsc_ml_package.core.catalog import list_components
from dsc_ml_package.transform import (
    AutoPreprocessor,
    CatBoostEncode,
    DateParts,
    DropCorrelated,
    DropIdentifiers,
    DropSparseColumns,
    Encode,
    Impute,
    LeaveOneOutEncode,
    OneHotEncode,
    OutlierClip,
    QuantileTargetEncode,
    RareCategories,
    Reduce,
    Scale,
    TargetEncode,
    WOEEncode,
)
from dsc_ml_package.transform.encode import target_matrix
from dsc_ml_package.transform.scale import SCALERS

NEEDS_ARGS = {
    "group_aggregates": {"by": "Make"},
    "arithmetic": {"features": [{"name": "ratio", "op": "ratio", "a": "VehBCost", "b": "VehOdo"}]},
    "date_diff": {"pairs": [["PurchDate", "PurchDate"]]},
    "filter_rows": {"query": "VehicleAge > 0"},
}
NEEDS_COMPLETE_NUMERIC = {"polynomial", "splines", "reduce", "univariate", "model_based", "rfe", "sequential",
                          "permutation"}


def _prepared(X):
    """Numeric-only, imputed frame for transformers that need complete numeric input."""
    num = X.select_dtypes("number").drop(columns=["RefId"])
    return num.fillna(num.median()).fillna(0.0)


@pytest.mark.parametrize("info", [i for i in list_components(kind="transformer")], ids=lambda i: i.name)
def test_transformer_contract(info, X, df):
    if not info.available or "." in info.name:
        pytest.skip("optional dependency or plugin")
    params = NEEDS_ARGS.get(info.name, {})
    est = info.create(**params)
    data = _prepared(X) if info.name in NEEDS_COMPLETE_NUMERIC else X
    y = df["IsBadBuy"]
    train, unseen = data.iloc[:200], data.iloc[200:].copy()
    out = clone(est).fit_transform(train, y.iloc[:200])
    assert isinstance(out, pd.DataFrame) and len(out) == len(train)
    fitted = est.fit(train, y.iloc[:200])
    res = fitted.transform(unseen)
    assert isinstance(res, pd.DataFrame) and len(res) == len(unseen)
    assert list(res.columns) == list(fitted.get_feature_names_out())
    again = pickle.loads(pickle.dumps(fitted)).transform(unseen)
    pd.testing.assert_frame_equal(res, again)


# ------------------------------------------------------------------ cleaning decisions learned on train only
def test_drop_sparse_and_identifiers_learn_on_train(X):
    d = DropSparseColumns(max_missing=0.5).fit(X)
    assert "Sparse" in d.columns_to_drop_
    ids = DropIdentifiers().fit(X)
    assert "RefId" in ids.columns_to_drop_ and "VehOdo" not in ids.columns_to_drop_
    late = X.copy()
    late["Sparse"] = 1.0  # fully populated later must still be dropped (replay, not re-learn)
    assert "Sparse" not in d.transform(late).columns


def test_drop_correlated_methods(X):
    data = _prepared(X)
    data["dup"] = data["VehBCost"] * 2 + 1
    for method in ("pearson", "spearman", "kendall"):
        assert "dup" in DropCorrelated(method=method, threshold=0.95).fit(data).columns_to_drop_
    assert DropCorrelated(method="vif", threshold=10).fit(data).columns_to_drop_
    assert isinstance(DropCorrelated(method="cramers_v", threshold=0.99).fit(X).columns_to_drop_, list)


@pytest.mark.parametrize("strategy", ["mean", "median", "most_frequent", "constant", "knn", "iterative", "random_sample"])
def test_impute_strategies_fill_everything(strategy, X):
    num = X[["VehOdo", "VehBCost", "Sparse"]]
    out = Impute(strategy).fit(num).transform(num)
    assert not out[["VehOdo", "VehBCost", "Sparse"]].isna().any().any()
    assert "VehOdo__missing" in out.columns  # 10% missing >= 5% -> indicator


def test_group_impute(X):
    out = Impute("group", by="Make", columns=["VehOdo"]).fit(X).transform(X)
    assert out["VehOdo"].notna().all()


@pytest.mark.parametrize("method", [m for m in SCALERS if m not in ("auto",)])
def test_every_scaler(method, X):
    num = _prepared(X)
    out = Scale(method).fit(num).transform(num)
    assert out.shape == num.shape and np.isfinite(out.to_numpy()).all()


def test_outlier_clip_and_rare(X):
    clipped = OutlierClip(method="quantile", quantiles=(0.05, 0.95)).fit(X).transform(X)
    assert clipped["VehBCost"].max() <= X["VehBCost"].quantile(0.95) + 1e-9
    rare = RareCategories(min_frequency=0.08).fit(X).transform(X)
    assert "__other__" in set(rare["Make"])


# ------------------------------------------------------------------ encoders
@pytest.mark.parametrize("enc", [TargetEncode(), LeaveOneOutEncode(), CatBoostEncode(), QuantileTargetEncode()])
def test_target_encoders_cross_fit(enc, X, df):
    y = df["IsBadBuy"]
    cols = ["Make", "VNZIP1"]
    out = clone(enc).set_params(columns=cols).fit_transform(X[cols], y)
    full = clone(enc).set_params(columns=cols).fit(X[cols], y).transform(X[cols])
    assert out.shape == full.shape
    assert not np.allclose(out.to_numpy(), full.to_numpy())  # training rows never see their own target


def test_target_encoder_multiclass_and_multilabel(X, df):
    out = TargetEncode(columns=["Make"]).fit(X, df["Segment3"]).transform(X)
    assert {"Make__high", "Make__low", "Make__mid"} <= set(out.columns)
    Y = pd.DataFrame({"a": df["IsBadBuy"], "b": 1 - df["IsBadBuy"]})
    out = TargetEncode(columns=["Make"]).fit(X, Y).transform(X)
    assert {"Make__a", "Make__b"} <= set(out.columns)
    assert target_matrix(df["Price"])[1] == "regression"


def test_woe_requires_binary(X, df):
    WOEEncode(columns=["Make"]).fit(X, df["IsBadBuy"])
    with pytest.raises(ValueError):
        WOEEncode(columns=["Make"]).fit(X, df["Segment3"])


def test_encode_router_by_cardinality(X, df):
    enc = Encode(low="onehot", high="target", cutoff=10).fit(X[["Make", "VNZIP1"]], df["IsBadBuy"])
    out = enc.transform(X[["Make", "VNZIP1"]])
    assert any(c.startswith("Make_") for c in out.columns) and "VNZIP1" in out.columns
    unsup = Encode(high="target", cutoff=10).fit(X[["VNZIP1"]])  # no target -> frequency
    assert unsup.transform(X[["VNZIP1"]])["VNZIP1"].between(0, 1).all()


def test_onehot_unseen_category(X):
    enc = OneHotEncode(columns=["Make"]).fit(X)
    new = X.head(3).copy()
    new["Make"] = "TESLA"
    assert enc.transform(new).filter(like="Make_").sum().sum() == 0


# ------------------------------------------------------------------ dates and auto preprocessor
def test_date_parts(X):
    out = DateParts(parts=("year", "month", "dayofweek", "is_weekend"), cyclical=True, elapsed_from="2012-01-01").fit(X).transform(X)
    assert {"PurchDate_year", "PurchDate_month_sin", "PurchDate_elapsed", "PurchDate_is_weekend"} <= set(out.columns)
    assert "PurchDate" not in out.columns


def test_auto_preprocessor_outputs_numeric(X, df):
    ap = AutoPreprocessor(scale="robust", encode_high="frequency", per_column={"VehBCost": {"transform": "log1p"}})
    out = ap.fit_transform(X, df["IsBadBuy"])
    assert all(pd.api.types.is_numeric_dtype(out[c]) for c in out.columns)
    assert "RefId" not in out.columns and not out.isna().any().any()
    assert list(ap.transform(X.head(5)).columns) == list(out.columns)


def test_reduce_pca(X):
    data = _prepared(X)
    out = Reduce("pca", n_components=2).fit(data).transform(data)
    assert {"pca_1", "pca_2"} <= set(out.columns)
