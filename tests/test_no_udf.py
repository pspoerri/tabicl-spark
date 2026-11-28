"""Scoring paths that avoid Python UDFs: driver-side (transformToTable) and
Model Serving (logToMlflow + transformWithEndpoint)."""

import datetime
import json
import subprocess
import sys

import numpy as np
import pytest

from tabicl_spark import TabICLClassifier, TabICLRegressor

SCHEMA = "id INT, x1 DOUBLE, n INT, flag BOOLEAN, color STRING, ts TIMESTAMP, label STRING"
FEATURES = ["x1", "n", "flag", "color"]


def _rows(n, seed):
    """Rows with nulls in an int, a boolean and a string feature, plus a
    timestamp pass-through column."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x1 = float(rng.standard_normal())
        k = int(rng.integers(0, 5))
        flag = bool(rng.integers(0, 2))
        color = str(rng.choice(["red", "green", "blue"]))
        label = "high" if x1 + k * 0.5 + flag > 1.5 else "low"
        rows.append((
            i, x1,
            None if i % 7 == 0 else k,
            None if i % 5 == 0 else flag,
            None if i % 11 == 0 else color,
            datetime.datetime(2026, 1, 1) + datetime.timedelta(hours=i),
            label,
        ))
    return rows


def _fit(spark, tabicl_params, **extra):
    train = spark.createDataFrame(_rows(150, 1), SCHEMA)
    params = {**tabicl_params, **extra}
    return TabICLClassifier(labelCol="label", featuresCols=FEATURES, **params).fit(train)


@pytest.fixture(scope="module")
def fitted(spark, tabicl_params):
    return _fit(spark, tabicl_params)


@pytest.fixture(scope="module", params=[False, True], ids=["plain", "kv_cache"])
def fitted_for_serving(request, spark, tabicl_params, fitted):
    """kv_cache=True is what the README recommends for serving."""
    return _fit(spark, tabicl_params, kv_cache=True) if request.param else fitted


@pytest.fixture(scope="module")
def test_df(spark):
    return spark.createDataFrame(_rows(45, 2), SCHEMA).drop("label")


def test_scorer_does_not_capture_the_model(fitted):
    """The scorer travels in every task closure; capturing `self` would drag
    the ~110 MB estimator blob along."""
    import cloudpickle

    assert len(cloudpickle.dumps(fitted._scoring()[0])) < 100_000


def test_driver_scoring_matches_transform(spark, fitted, test_df):
    expected = fitted.transform(test_df).orderBy("id").collect()
    # batchRows below the row count: several chunks, the last one partial
    got_df = fitted.transformToTable(test_df, "driver_scored", mode="overwrite", batchRows=20)
    got = got_df.orderBy("id").collect()

    assert got_df.schema == fitted.transform(test_df).schema
    # pass-through columns keep their type, features included
    assert got_df.schema["flag"].dataType.simpleString() == "boolean"
    assert got_df.schema["n"].dataType.simpleString() == "int"
    assert got_df.schema["ts"].dataType.simpleString() == "timestamp"
    assert len(got) == len(expected) == 45
    for g, e in zip(got, expected):
        assert g.asDict() | {"probability": None} == e.asDict() | {"probability": None}
    np.testing.assert_allclose(
        [r.probability for r in got], [r.probability for r in expected], rtol=0, atol=1e-6
    )


def test_driver_scoring_empty_input_creates_table(spark, fitted, test_df):
    out = fitted.transformToTable(test_df.limit(0), "driver_scored_empty", mode="overwrite")
    assert out.count() == 0
    assert "prediction" in out.columns


def test_driver_scoring_regressor_with_quantiles(spark, tabicl_reg_params):
    rng = np.random.default_rng(3)
    rows = [(i, float(x), float(2 * x + rng.standard_normal() * 0.1))
            for i, x in enumerate(rng.standard_normal(120))]
    df = spark.createDataFrame(rows, "id INT, x DOUBLE, y DOUBLE")
    model = TabICLRegressor(
        labelCol="y", featuresCols=["x"], quantiles=[0.1, 0.9], **tabicl_reg_params
    ).fit(df)
    test = df.drop("y").limit(30)
    expected = model.transform(test).orderBy("id").collect()
    got = model.transformToTable(test, "driver_scored_reg", mode="overwrite", batchRows=16)
    got = got.orderBy("id").collect()
    np.testing.assert_allclose(
        [[r.prediction] + r.quantiles for r in got],
        [[r.prediction] + r.quantiles for r in expected], rtol=0, atol=1e-5,
    )


# The serving container has neither pyspark nor tabicl_spark: block both and
# check the saved model still loads and predicts.
_SERVING_SCRIPT = """
import sys, json
sys.modules["pyspark"] = None
sys.modules["tabicl_spark"] = None
import mlflow, pandas as pd
from mlflow.models import validate_serving_input
# the scoring server's own JSON parsing + schema enforcement + predict
out = validate_serving_input({path!r}, json.dumps({{"dataframe_records": json.loads({records!r})}}))
print("SERVING_OUT" + pd.DataFrame(out).to_json(orient="records"))
"""


def test_pyfunc_predicts_without_pyspark(fitted_for_serving, test_df, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    fitted = fitted_for_serving

    path = str(tmp_path / "pyfunc")
    mlflow.pyfunc.save_model(path=path, **fitted._pyfunc_kwargs(test_df))

    # what ai_query sends: numerics/booleans as double, nulls as JSON null
    expected = fitted.transform(test_df).orderBy("id").collect()
    records = [
        {
            "x1": r.x1,
            "n": None if r.n is None else float(r.n),
            "flag": None if r.flag is None else float(r.flag),
            "color": r.color,
        }
        for r in expected
    ]
    script = _SERVING_SCRIPT.format(path=path, records=json.dumps(records))
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=600,
        cwd=str(tmp_path),  # not the repo: tabicl_spark must not be importable by accident
    )
    lines = [l for l in result.stdout.splitlines() if l.startswith("SERVING_OUT")]
    assert lines, result.stderr[-3000:]
    got = json.loads(lines[0][len("SERVING_OUT"):])

    assert [g["prediction"] for g in got] == [r.prediction for r in expected]
    np.testing.assert_allclose(
        [g["probability"] for g in got], [r.probability for r in expected], rtol=0, atol=1e-5
    )


def test_pyfunc_requires_embedded_weights(fitted, test_df):
    pytest.importorskip("mlflow")
    model = fitted.copy()
    model._estimator_blob, model._feature_cols = fitted._estimator_blob, fitted._feature_cols
    model._set(embedModelWeights=False)
    with pytest.raises(ValueError, match="embedModelWeights"):
        model._pyfunc_kwargs(test_df)


def test_ai_query_expression_is_valid_sql(fitted, test_df):
    """ai_query exists only on Databricks. Locally we can only show that the
    generated expression parses: the failure must be the missing function,
    not a syntax error."""
    from pyspark.errors import AnalysisException

    with pytest.raises(AnalysisException) as exc:
        fitted.transformWithEndpoint(test_df, "tabicl-endpoint").schema
    assert "UNRESOLVED_ROUTINE" in str(exc.value) and "ai_query" in str(exc.value)


def test_endpoint_name_is_validated(fitted, test_df):
    with pytest.raises(ValueError, match="endpoint"):
        fitted.transformWithEndpoint(test_df, "x') OR ('")
