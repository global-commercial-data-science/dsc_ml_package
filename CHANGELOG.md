# Changelog

All notable changes to this project are documented here. Versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

### Added
- Component catalog and plugin entry points (`dsc_ml_package.components`). Every step is an sklearn-compatible transformer or an imblearn sampler.
- Tasks: binary, multiclass, multilabel, regression, multi-output regression, clustering and anomaly detection. The task is inferred from the target.
- Data quality: row samplers (duplicates, sparse rows, outliers, filters) and an inference-time `InputGuard`.
- Preprocessing:
  - imputers;
  - scalers (with `auto`);
  - 11 native encoders (target-based ones are cross-fitted);
  - date features and aggregates;
  - feature selection and dimensionality reduction;
  - imbalance handling;
  - target transforms.
- `Optimizer`:
  - search: grid / random / halving / bayesian / hyperband, with preprocessing choices included in the search space;
  - CV strategies: stratified, group, time-series, multilabel, nested;
  - baselines and ensembles;
  - post-processing: calibration, decision thresholds, prediction intervals.
- Results: leaderboard, holdout metrics, matplotlib figures, feature importance, model card, save / load.
- YAML specs with presets (`fast`, `balanced`, `thorough`, `notebook_v1`, `clustering_default`) and the `dsc-ml` CLI.
- Snowflake:
  - Model Registry with lineage, tags and aliases;
  - SPCS endpoints;
  - batch scoring TASKs;
  - native monitors plus a PSI/KS drift job;
  - ALERTs with Slack, email and GitHub dispatch notifications.
- Internal release workflow: version tags create a GitHub Release with the wheel and sdist attached. Uploads to a package index and a Snowflake stage are optional.

### Scope
- Python 3.10+ (3.9 is end of life and has no build on the Ubuntu 26.04 GitHub runners). CI tests 3.10–3.13.
- Tabular data only. Image and text classification are out of scope.
