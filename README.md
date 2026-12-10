# dsc_ml_package

Composable AutoML for **tabular data** on the Snowflake ML platform.

You can work in Python or in YAML. In either case you describe the preprocessing, the candidate models and the search. The package then:

- builds sklearn/imblearn pipelines;
- runs cross-validation on a holdout split, searching over both the hyperparameters and the preprocessing choices;
- ranks the candidates;
- ships the winner to Snowflake: Model Registry, SPCS endpoint, batch TASK, monitor and ALERTs.

> **Scope:** tabular data only. Image and text classification are out of scope.
> Free-text columns are detected as `text` and dropped by default.

## Install

The package is published internally as GitHub Releases. It is **not** on public PyPI, so always install from the repository and pin a release tag:

```bash
REPO=git+https://github.com/global-commercial-data-science/dsc_ml_package
pip install "dsc-ml-package @ $REPO@v0.1.0"                 # core: pandas, scikit-learn, imbalanced-learn
pip install "dsc-ml-package[tune,boost] @ $REPO@v0.1.0"     # + Optuna and XGBoost/LightGBM/CatBoost
pip install "dsc-ml-package[snowflake] @ $REPO@v0.1.0"      # + registry/deploy/monitor/alerts
pip install "dsc-ml-package[all] @ $REPO@v0.1.0"
```

In a `requirements.txt` or `pyproject.toml`, use `dsc-ml-package[tune] @ git+https://github.com/global-commercial-data-science/dsc_ml_package@v0.1.0`. The built wheel is also attached to each [release](https://github.com/global-commercial-data-science/dsc_ml_package/releases).

| Extra | Adds |
| --- | --- |
| `boost` | xgboost, lightgbm, catboost |
| `tune` | optuna (bayesian / hyperband search with fold pruning) |
| `cluster` | kmodes (k-prototypes), umap-learn |
| `multilabel` | iterative-stratification (multilabel CV) |
| `explain` | shap |
| `dates` | holidays (holiday flags in date features) |
| `snowflake` | snowflake-ml-python, snowflake-snowpark-python |

> On macOS, LightGBM and XGBoost need OpenMP: `brew install libomp`.

## Supported tasks

`binary`, `multiclass`, `multilabel`, `regression`, `multioutput_regression`, `clustering`, `anomaly`. With `task="auto"` the task is inferred from the target:

- a list-valued column, or several target columns, means multilabel or multi-output;
- no target means clustering.

## Quickstart (Python)

```python
from dsc_ml_package import Optimizer, Choice

opt = Optimizer(
    preprocess=[
        {"drop_sparse_rows": {"max_missing": 0.4}},   # drop rows with more than 40% missing values
        {"auto_preprocessor": {
            "numeric_impute": Choice(["median", "iterative"]),
            "scale": "auto",                          # none for tree models, standard otherwise
            "encode_low": "onehot",
            "encode_high": Choice(["target", "woe", "frequency"]),
        }},
    ],
    candidates=["logistic", "random_forest", "hist_gradient_boosting"],
    scoring=["roc_auc", "f1"],
    search="bayesian", n_trials=40, cv="stratified", n_splits=5,
    postprocess=["calibrate", {"threshold": {"objective": "f1"}}],
)
result = opt.fit(df, target="IsBadBuy")

print(result.summary())
result.leaderboard                # one row per candidate, baselines included
result.holdout_metrics
result.figures                    # dict of ROC, PR, confusion, calibration, ... (matplotlib)
result.feature_importance()
result.inference_pipeline         # plain sklearn Pipeline, samplers stripped
```

To use a preset with a few overrides:

```python
from dsc_ml_package import AutoML
result = AutoML("fast", optimize={"n_trials": 10}).fit(df, "Price")
```

Presets: `fast`, `balanced`, `thorough`, `notebook_v1` (reproduces the original kickcars notebook) and `clustering_default`.

## Quickstart (YAML + CLI)

```yaml
# pipeline.yaml
preset: balanced
target: IsBadBuy
rows:
  - drop_duplicates: {}
  - drop_sparse_rows: { max_missing: 0.4 }
features:
  numeric:
    impute: { strategy: { search: [median, mean, iterative] } }
    scale: { search: [standard, robust, quantile_normal] }
  categorical:
    encode: { low: onehot, high: { search: [target, woe] }, cutoff: 10 }
imbalance: { method: { search: [none, smote] }, class_weight: { search: [balanced, null] } }
candidates: [logistic, random_forest, xgboost]
optimize: { scoring: [roc_auc, f1], search: bayesian, n_trials: 40 }
postprocess:
  - calibrate: { method: isotonic }
register: { name: BAD_BUY, database: ML_PROD, schema: KICKCARS, alias: production }
deploy:
  batch: { source: RAW.KICKCARS.DAILY, schedule: "USING CRON 0 6 * * * UTC" }
  input_guard: { on_sparse_row: flag, on_unseen_category: flag }
monitor: { baseline: ML_PROD.KICKCARS.TRAIN }
alerts:
  - { metric: psi, threshold: 0.2, window: 7 days, notify: ["slack:SLACK_ML"] }
```

```bash
dsc-ml validate pipeline.yaml                       # print the fully resolved spec
dsc-ml run pipeline.yaml --data train.csv --out runs/v1 --set optimize.n_trials=10
dsc-ml run pipeline.yaml --table ML_DEV.KICKCARS.TRAIN --ship   # train from Snowflake and ship
dsc-ml components --kind transformer                # browse the catalog
dsc-ml presets
```

`dsc-ml run --out` writes these files:

- `leaderboard.csv`
- `trials.csv`
- `holdout_metrics.json`
- `model_card.md`
- `resolved_spec.yaml`
- `result.joblib`
- `figures/*.png`

## What's configurable

| Area | Options |
| --- | --- |
| Row quality | duplicates; sparse rows (`max_missing`); missing target; outlier rows (iqr, zscore, mad, isolation_forest, lof); filters; sampling |
| Column cleaning | drop sparse, constant, identifier (`numeric_rule`: sequential / unique_ratio), high-cardinality and leakage columns; cast types; clip outliers; group rare categories; clean strings |
| Imputation | mean, median, most_frequent, constant, knn, iterative, group, ffill, bfill, random_sample, plus missing-indicator columns |
| Scaling | standard, minmax, maxabs, robust, quantile_uniform, quantile_normal, power_yeo_johnson, power_box_cox, log1p, normalize_l1, normalize_l2, none, auto |
| Encoding | onehot, ordinal, frequency, count, hashing, binary, target, woe, leave_one_out, catboost, quantile_target. Target-based encoders are cross-fitted and work for binary, multiclass, multilabel and regression |
| Features | date parts, date differences, group aggregates, polynomial, splines, arithmetic, binning, custom functions |
| Selection | correlation (pearson / spearman / kendall / Cramér's V / VIF), variance, univariate, model-based, RFE, sequential, permutation, stability |
| Reduction | pca, kernel_pca, truncated_svd, ica, umap |
| Imbalance | class_weight; random_oversample, random_undersample, smote, smotenc, adasyn, borderline_smote, tomek, edited_nn, smote_tomek, smote_enn |
| Search | grid, random, halving, bayesian, hyperband; time budget; local or Snowflake backend |
| CV | auto, kfold, stratified, multilabel, group, time_series, repeated, nested |
| Post-processing | calibration (sigmoid / isotonic), decision threshold, prediction intervals (conformal / quantile) |

Any parameter at any depth can be a search space: `Choice([...])`, `IntRange(a, b)`, `FloatRange(a, b, log=True)`. In YAML, write it as `{search: [...]}` or `{search: {low: .., high: ..}}`.

## Extending

```python
import numpy as np
from dsc_ml_package import register_component
from dsc_ml_package.core.base import DSCTransformer

@register_component("log_price", kind="transformer")
class LogPrice(DSCTransformer):
    def _fit(self, X, y=None):
        return self
    def _transform(self, X):
        X = X.copy(); X["log_price"] = np.log1p(X["price"]); return X
```

Team packages can publish components without changing this repository. They declare an entry point in the `dsc_ml_package.components` group, and their components load under a namespace (`team.component`).

## Snowflake

```python
from dsc_ml_package.registry import ModelRegistry
from dsc_ml_package.deploy import deploy_endpoint, schedule_batch

reg = ModelRegistry(session, "ML_PROD", "KICKCARS")
mv = reg.register(result, name="BAD_BUY", tags={"owner": "pricing-ds"})
reg.promote("BAD_BUY", mv.version_name)          # sets the PRODUCTION alias
schedule_batch(session, mv, source="RAW.KICKCARS.DAILY", target="ML_PROD.KICKCARS.PREDICTIONS",
               schedule="USING CRON 0 6 * * * UTC", feature_columns=result.feature_names_in, task=result.task)
```

The session is resolved in this order:

1. The active Snowpark session.
2. GitHub OIDC (workload identity).
3. `SNOWFLAKE_CONNECTION_NAME` / `connections.toml`.

> The Snowflake calls are written against snowflake-ml-python 1.7+. Before relying on them in production, check them against the version your account runs. Keyword arguments that the installed version does not accept are dropped, and a warning is logged.

## Releasing

1. Bump `__version__` in `src/dsc_ml_package/__init__.py` and add a section to `CHANGELOG.md` in the same PR.
2. After it merges, tag `main`: `git tag v0.2.0 && git push origin v0.2.0`.
3. The `release` workflow checks that the tag matches the version, then lints, tests, builds and creates the GitHub Release with the wheel and sdist attached.
   - Optional: set the repository variable `PACKAGE_INDEX_URL` (plus the `PACKAGE_INDEX_USER` / `PACKAGE_INDEX_TOKEN` secrets) to also upload to an internal package index.
   - Optional: set `SNOWFLAKE_PACKAGE_STAGE` to copy the wheel to a Snowflake stage.

## Development

```bash
pip install -e ".[dev,tune]"
pytest                       # live Snowflake tests are skipped unless SNOWFLAKE_CONNECTION_NAME is set
ruff check src tests
python -m build
```

Design document: [../PACKAGE_DESIGN.md](../PACKAGE_DESIGN.md).
