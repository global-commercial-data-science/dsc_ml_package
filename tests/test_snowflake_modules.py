"""Snowflake modules against in-memory fakes (no account needed). Live tests are marked ``snowflake``."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from dsc_ml_package import Optimizer
from dsc_ml_package.alerting import create_alert, github_dispatch_integration_sql, notification_calls
from dsc_ml_package.core.sf import call_supported, ident, literal, qualified
from dsc_ml_package.deploy import Endpoint, batch_sql, deploy_endpoint, schedule_batch
from dsc_ml_package.monitoring import attach_monitor, compute_drift
from dsc_ml_package.pipeline.export import detect_dependencies
from dsc_ml_package.quality import GuardedModel, InputGuard, SchemaMismatchError
from dsc_ml_package.registry import ModelRegistry

from .conftest import FAST


class FakeSession:
    def __init__(self):
        self.statements = []

    def sql(self, q):
        self.statements.append(q)
        return SimpleNamespace(collect=lambda: [])

    def get_current_database(self):
        return "ML_DEV"

    def get_current_schema(self):
        return "KICKCARS"

    def get_current_warehouse(self):
        return "ML_DEV_WH"


class FakeRegistry:
    def __init__(self):
        self.logged = None

    def log_model(self, model, model_name, version_name, sample_input_data, conda_dependencies, code_paths,
                  target_platforms, metrics, comment, options):
        self.logged = dict(model=model, model_name=model_name, version_name=version_name, sample=sample_input_data,
                           deps=conda_dependencies, code_paths=code_paths, platforms=target_platforms, metrics=metrics,
                           options=options)
        return SimpleNamespace(model_name=model_name, version_name=version_name,
                               fully_qualified_model_name=f"ML_DEV.KICKCARS.{model_name}",
                               set_metric=lambda k, v: self.logged.setdefault("extra", {}).__setitem__(k, v),
                               create_service=self._create_service)

    def _create_service(self, service_name, service_compute_pool, ingress_enabled, max_instances, block=True,
                        image_build_compute_pool=None):
        self.service = dict(name=service_name, pool=service_compute_pool, ingress=ingress_enabled, max=max_instances)


@pytest.fixture
def result(df):
    return Optimizer(candidates=["random_forest"], **FAST).fit(df.drop(columns=["Price", "Segment3"]), "IsBadBuy")


def test_register_logs_inference_pipeline_with_lineage(result):
    session, fake = FakeSession(), FakeRegistry()
    reg = ModelRegistry(session, "ML_DEV", "KICKCARS", registry=fake)
    mv = reg.register(result, name="BAD_BUY", version="V1", tags={"owner": "pricing-ds"},
                      input_guard={"on_sparse_row": "flag"})
    logged = fake.logged
    assert isinstance(logged["model"], GuardedModel)
    assert logged["options"]["target_methods"] == ["predict", "predict_proba", "quality_flags"]
    assert logged["code_paths"][0].endswith("dsc_ml_package")
    assert "scikit-learn" in logged["deps"]
    assert logged["metrics"]["lineage"]["task"] == "binary" and "roc_auc" in logged["metrics"]
    assert "model_card_md" in logged["extra"]
    assert mv.version_name == "V1"


def test_aliases_promote_rollback_sql():
    session = FakeSession()
    reg = ModelRegistry(session, "ML_PROD", "KICKCARS", registry=FakeRegistry())
    reg.promote("BAD_BUY", "V2")
    reg.rollback("BAD_BUY", "V1")
    joined = "\n".join(session.statements)
    assert "ALTER MODEL ML_PROD.KICKCARS.BAD_BUY VERSION V2 SET ALIAS = PRODUCTION" in joined
    assert "SET DEFAULT_VERSION = V1" in joined


def test_deploy_endpoint_filters_unsupported_kwargs():
    fake = FakeRegistry()
    mv = fake.log_model(None, "M", "V1", None, [], [], [], {}, None, {})
    ep = deploy_endpoint(mv, service_name="bad_buy_svc", compute_pool="POOL", min_instances=1, max_instances=3,
                         gpu_requests="1")
    assert fake.service == {"name": "bad_buy_svc", "pool": "POOL", "ingress": True, "max": 3}
    assert isinstance(ep, Endpoint)
    payload = Endpoint("s", "x.snowflakecomputing.app").payload(pd.DataFrame({"a": [1, None], "b": ["x", "y"]}))
    assert payload == {"data": [[0, 1.0, "x"], [1, None, "y"]]}


@pytest.mark.parametrize("task,expect", [
    ("binary", "PREDICT_PROBA"), ("regression", "::FLOAT AS PREDICTION"), ("clustering", "AS SEGMENT"),
    ("anomaly", "SCORE_SAMPLES"), ("multiclass", "CLASS_PROBABILITIES"),
])
def test_batch_sql_per_task(task, expect):
    sql = batch_sql("DB.S.M", "V1", "M", "RAW.T", "DB.S.PRED", ["a", "b c"], task, "WH", "USING CRON 0 6 * * * UTC", "DB.S.SCORE_M")
    assert expect in sql[1] and 'mv!PREDICT(s.a, s."b c")' in sql[1]
    assert sql[0].startswith("CREATE TABLE IF NOT EXISTS DB.S.PRED")
    assert sql[2] == "ALTER TASK DB.S.SCORE_M RESUME"


def test_schedule_batch_multilabel_executes():
    session = FakeSession()
    mv = SimpleNamespace(model_name="TAGS", version_name="V3", fully_qualified_model_name="DB.S.TAGS")
    job = schedule_batch(session, mv, source="RAW.T", target="DB.S.P", schedule="60 MINUTE", feature_columns=["x"],
                         task="multilabel", label_names=["a", "b"], quality_flags=True)
    assert len(session.statements) == 3 and "PRED_A" in job.sql[1] and "QUALITY_FLAGS" in job.sql[1]


def test_attach_monitor_skips_non_native_tasks():
    assert attach_monitor(SimpleNamespace(), SimpleNamespace(), task="clustering", source="T") is None


def test_compute_drift_detects_shift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 2000), "c": rng.choice(list("ab"), 2000), "PREDICTION": rng.random(2000)})
    cur = pd.DataFrame({"x": rng.normal(1.5, 1, 2000), "c": rng.choice(list("ab"), 2000, p=[.9, .1]),
                        "PREDICTION": rng.random(2000), "QUALITY_FLAGS": ["", "SPARSE_ROW"] * 1000})
    m = compute_drift(ref, cur, ["x", "c"], ["PREDICTION"]).set_index(["METRIC", "FEATURE"])["VALUE"]
    assert m[("psi", "x")] > 0.25 and m[("psi", "c")] > 0.1 and m[("prediction_psi", "PREDICTION")] < 0.1
    assert m[("quality_flag_rate", "QUALITY_FLAGS")] == 0.5


def test_alert_sql_with_slack_email_and_dispatch():
    session = FakeSession()
    alert = create_alert(session, metric="psi", threshold=0.2, window="7 days", model_name="BAD_BUY",
                         notify=["slack:SLACK_ML", "email:EMAIL_INT:ds@example.com"], on_breach="dispatch:GH_RETRAIN",
                         metrics_table="ML_MON.DRIFT")
    create_sql = alert.sql[0]
    assert "DATEADD(DAY, -7, CURRENT_TIMESTAMP())" in create_sql and "VALUE > 0.2" in create_sql
    assert "EXECUTE IMMEDIATE" in create_sql and "SYSTEM$SEND_EMAIL('EMAIL_INT'" in create_sql
    assert "INTEGRATION('GH_RETRAIN')" in create_sql and session.statements[-1].startswith("ALTER ALERT")
    with pytest.raises(ValueError):
        notification_calls(["pager:x"], "m", "s")
    ddl = github_dispatch_integration_sql("GH_RETRAIN", "org/repo", "GH_TOKEN")
    assert "api.github.com/repos/org/repo/dispatches" in ddl[0] and "SNOWFLAKE_WEBHOOK_SECRET" in ddl[0]


def test_input_guard_policies(X):
    guard = InputGuard(max_missing=0.3, on_sparse_row="reject", on_unseen_category="flag",
                       on_out_of_range="clip").fit(X)
    new = X.head(4).copy()
    new.loc[new.index[0], ["VehOdo", "VehBCost", "Make", "Color", "MMRAcquisitionAuctionAveragePrice"]] = None
    new.loc[new.index[1], "Make"] = "TESLA"
    new.loc[new.index[2], "VehBCost"] = 1e9
    Xc, flags, reject = guard.check(new)
    assert reject.tolist() == [True, False, False, False]
    assert "UNSEEN_CATEGORY" in flags.iloc[1] and "OUT_OF_RANGE" in flags.iloc[2]
    assert Xc["VehBCost"].iloc[2] <= X["VehBCost"].max()
    with pytest.raises(SchemaMismatchError):
        guard.check(new.drop(columns=["Make"]))


def test_guarded_model_nan_for_rejected(result, X):
    guard = InputGuard(max_missing=0.2, on_sparse_row="reject").fit(X)
    gm = GuardedModel.from_fitted(result.inference_pipeline, guard)
    rows = X.head(3).copy()
    rows.iloc[0, 1:9] = None
    proba = gm.predict_proba(rows)
    assert np.isnan(proba[0]).all() and not np.isnan(proba[1]).any()


def test_helpers():
    assert ident("ABC_1") == "ABC_1" and ident("b c") == '"b c"'
    assert qualified("DB", "S.T") == "DB.S.T" and literal("it's") == "'it''s'"
    assert call_supported(lambda a, b=1: a + b, a=1, b=2, c=3) == 3
    assert "xgboost" not in detect_dependencies(SimpleNamespace())


@pytest.mark.snowflake
def test_live_session_smoke():  # pragma: no cover - needs SNOWFLAKE_CONNECTION_NAME
    import os

    if not os.environ.get("SNOWFLAKE_CONNECTION_NAME"):
        pytest.skip("no Snowflake connection configured")
    from dsc_ml_package.core.session import get_session

    assert get_session().sql("SELECT 1 AS X").collect()[0]["X"] == 1
