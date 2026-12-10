import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from dsc_ml_package.core.catalog import create_component, get_component, list_components, register_component
from dsc_ml_package.core.config import deep_merge, list_presets, load_preset, parse_override
from dsc_ml_package.core.space import (
    Choice,
    FloatRange,
    IntRange,
    apply_config,
    default_config,
    find_spaces,
    from_spec,
    resolve_defaults,
)
from dsc_ml_package.models import classification as clf
from dsc_ml_package.pipeline import build_pipeline
from dsc_ml_package.schema import infer_schema, resolve_columns
from dsc_ml_package.tasks import infer_task
from dsc_ml_package.transform import AutoPreprocessor, Impute, Scale


# ------------------------------------------------------------------ spaces
def test_space_sampling_and_grid():
    rng = np.random.default_rng(0)
    c, i, f = Choice(["a", "b"]), IntRange(1, 100, log=True), FloatRange(0.1, 10, log=True)
    assert c.sample(rng) in ("a", "b") and c.default == "a"
    assert 1 <= i.sample(rng) <= 100 and i.grid(3) == [1, 10, 100]
    assert 0.1 <= f.sample(rng) <= 10 and abs(f.default - 1.0) < 1e-9


def test_from_spec_converts_nested_search():
    spec = from_spec({"scale": {"search": ["standard", "robust"]}, "k": {"search": {"low": 2, "high": 9}},
                      "alpha": {"search": {"low": 0.01, "high": 1.0, "log": True}}, "plain": 3})
    assert isinstance(spec["scale"], Choice) and isinstance(spec["k"], IntRange)
    assert isinstance(spec["alpha"], FloatRange) and spec["plain"] == 3


def test_find_and_apply_spaces_in_nested_pipeline():
    pipe = build_pipeline([AutoPreprocessor(scale=Choice(["standard", "robust"]))], model=clf.RandomForest())
    spaces = find_spaces(pipe)
    labels = {lab for _, lab, _ in spaces}
    assert any(lab.endswith("auto_preprocessor__scale") for lab in labels)
    assert "model__n_estimators" in labels
    cfg = {p: (sp.options[-1] if isinstance(sp, Choice) else sp.default) for p, _, sp in spaces}
    est = apply_config(clone(pipe), cfg)
    assert est.steps[0][1].scale == "robust"
    assert not find_spaces(est)


def test_space_inside_list_and_tuple_step():
    from dsc_ml_package.transform import ColumnRouter

    router = ColumnRouter(numeric=[Impute("median"), Scale(Choice(["minmax", "standard"]))])
    (path, label, sp), = find_spaces(router)
    resolve_defaults(router)
    assert router.numeric[1].method == "minmax"
    assert default_config(router) == {}


# ------------------------------------------------------------------ catalog
def test_catalog_lists_every_kind():
    kinds = {i.kind for i in list_components()}
    assert {"sampler", "transformer", "classifier", "regressor", "multilabel", "clusterer", "anomaly",
            "postprocess"} <= kinds
    assert len(list_components(kind="transformer")) >= 40


def test_catalog_kind_disambiguation():
    assert get_component("random_forest", "regressor").kind == "regressor"
    with pytest.raises(KeyError, match="pass kind"):
        get_component("random_forest")
    with pytest.raises(KeyError, match="Did you mean"):
        get_component("random_forrest", "classifier")


def test_register_custom_component_usable_by_name(X):
    from dsc_ml_package.core.base import DSCTransformer

    @register_component("test_add_one", "transformer")
    class AddOne(DSCTransformer):
        def __init__(self, column="VehicleAge"):
            self.column = column

        def _fit(self, X, y=None):
            pass

        def _transform(self, X):
            X = X.copy()
            X[self.column] = X[self.column] + 1
            return X

    out = create_component("test_add_one").fit_transform(X)
    assert (out["VehicleAge"] == X["VehicleAge"] + 1).all()


# ------------------------------------------------------------------ config
def test_presets_and_merge():
    assert {"balanced", "fast", "thorough", "notebook_v1", "clustering_default"} <= set(list_presets())
    nb = load_preset("notebook_v1")
    assert nb["features"]["numeric"]["scale"] == "minmax"
    assert nb["candidates"]["clustering"]  # inherited from _defaults
    with pytest.raises(ValueError):
        load_preset("balanced@2")
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 5}})
    assert merged == {"a": {"b": 5, "c": 2}}
    assert parse_override("optimize.n_trials=7") == {"optimize": {"n_trials": 7}}


# ------------------------------------------------------------------ schema and tasks
def test_infer_schema_types(X):
    s = infer_schema(X)
    assert s["RefId"].type == "id"
    assert s["VehOdo"].type == "numeric"
    assert s["Make"].type == "categorical"
    assert s["Transmission"].type == "boolean"
    assert s["PurchDate"].type == "datetime"
    s2 = infer_schema(X, {"Color": {"type": "ordinal", "order": ["BLACK", "WHITE"]}})
    assert s2["Color"].type == "ordinal"


def test_text_columns_detected_and_out_of_scope():
    df = pd.DataFrame({"note": ["the car had a long history of repairs and issues"] * 30, "x": range(30)})
    assert infer_schema(df)["note"].type == "text"


def test_resolve_columns_selectors(X):
    assert resolve_columns(X, "re:^Veh") == ["VehOdo", "VehBCost", "VehicleAge"]
    assert "Make" in resolve_columns(X, "categorical")
    assert resolve_columns(X, ["Make", "missing_col"]) == ["Make"]


@pytest.mark.parametrize("y,expected", [
    (pd.Series([0, 1] * 10), "binary"),
    (pd.Series(list("abc") * 10), "multiclass"),
    (pd.Series(np.linspace(0, 1, 30)), "regression"),
    (pd.DataFrame({"a": [0, 1] * 5, "b": [1, 1, 0, 0, 1] * 2}), "multilabel"),
    (pd.DataFrame({"a": np.linspace(0, 1, 10), "b": np.linspace(1, 3, 10)}), "multioutput_regression"),
    (pd.Series([["x"], ["x", "y"], []] * 5), "multilabel"),
    (None, "clustering"),
])
def test_infer_task(y, expected):
    assert infer_task(y) == expected
