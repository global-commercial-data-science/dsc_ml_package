import json

import pytest
import yaml

from dsc_ml_package import AutoML
from dsc_ml_package.cli import main
from dsc_ml_package.core.space import Choice, find_spaces
from dsc_ml_package.pipeline import build_optimizer, load_spec

SPEC = """
preset: fast
task: auto
target: IsBadBuy
schema:
  overrides:
    RefId: id
rows:
  - drop_duplicates: {}
  - drop_sparse_rows: { max_missing: 0.4 }
columns:
  - drop_columns: { columns: [Constant] }
  - drop_sparse_columns: { max_missing: 0.5 }
features:
  numeric:
    impute: { strategy: { search: [median, mean] }, add_indicator: true }
    scale: { search: [standard, robust] }
  categorical:
    encode: { low: onehot, high: { search: [target, frequency] }, cutoff: 10 }
  per_column:
    VehBCost: { transform: yeo_johnson }
selection:
  - drop_correlated: { method: spearman, threshold: 0.95 }
imbalance: { method: { search: [none, random_oversample] }, class_weight: { search: [balanced, null] } }
candidates: [logistic, random_forest]
optimize: { scoring: [roc_auc, f1], n_trials: 3, n_splits: 3 }
postprocess:
  - calibrate: { method: sigmoid }
"""


@pytest.fixture
def spec_file(tmp_path):
    p = tmp_path / "pipeline.yaml"
    p.write_text(SPEC)
    return p


def test_load_spec_merges_preset_and_overrides(spec_file):
    spec = load_spec(spec_file, ["optimize.n_trials=2", "optimize.cv=kfold"])
    assert spec["optimize"]["n_trials"] == 2 and spec["optimize"]["cv"] == "kfold"
    assert spec["candidates"] == ["logistic", "random_forest"]
    assert spec["optimize"]["n_splits"] == 3  # spec beats preset
    with pytest.raises(ValueError, match="Unknown top-level"):
        load_spec({"preset": "fast", "optimise": {}})


def test_build_optimizer_has_searchable_preprocessing(spec_file):
    opt = build_optimizer(spec_file)
    spaces = find_spaces(opt.preprocess)
    assert any(isinstance(sp, Choice) and "robust" in sp.options for _, _, sp in spaces)
    assert isinstance(opt.class_weight, Choice)


def test_run_spec_end_to_end(spec_file, df):
    from dsc_ml_package.pipeline import run_spec

    out = run_spec(spec_file, df.drop(columns=["Price", "Segment3"]))
    res = out["result"]
    assert res.task == "binary" and res.best_stage == "postprocessed"


def test_notebook_preset_reproduces_notebook_settings(df):
    spec = load_spec({"preset": "notebook_v1", "target": "IsBadBuy", "optimize": {"n_trials": 2}})
    opt = build_optimizer(spec, resolved=True)
    ap = [s for s in opt.preprocess if type(s).__name__ == "AutoPreprocessor"][0]
    assert ap.scale == "minmax" and ap.numeric_impute == "mean" and ap.encode_high == "onehot"
    assert opt.n_splits == 3 and opt.holdout == 0.25
    res = opt.fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")
    assert set(res.leaderboard["candidate"]) >= {"random_forest", "svm"}


def test_automl_presets(df):
    res = AutoML("fast", optimize={"n_trials": 2, "n_splits": 2}).fit(df.drop(columns=["IsBadBuy", "Segment3"]), "Price")
    assert res.task == "regression"
    seg = AutoML("clustering_default", optimize={"n_trials": 2, "n_splits": 2},
                 candidates={"clustering": ["kmeans"]}).fit(df.drop(columns=["IsBadBuy", "Price", "Segment3"]))
    assert seg.task == "clustering"


def test_cli_run_validate_components(spec_file, df, tmp_path, capsys):
    data = tmp_path / "train.csv"
    df.drop(columns=["Price", "Segment3"]).to_csv(data, index=False)
    out_dir = tmp_path / "run"
    assert main(["run", str(spec_file), "--data", str(data), "--out", str(out_dir), "--set", "optimize.n_trials=2"]) == 0
    for f in ("leaderboard.csv", "trials.csv", "model_card.md", "resolved_spec.yaml", "holdout_metrics.json", "result.joblib"):
        assert (out_dir / f).exists(), f
    assert (out_dir / "figures" / "roc.png").exists()
    assert "roc_auc" in json.loads((out_dir / "holdout_metrics.json").read_text())
    capsys.readouterr()
    assert main(["validate", str(spec_file)]) == 0
    assert yaml.safe_load(capsys.readouterr().out)["target"] == "IsBadBuy"
    assert main(["components", "--kind", "postprocess"]) == 0
    assert "threshold" in capsys.readouterr().out
    assert main(["presets"]) == 0
