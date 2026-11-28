"""Exercise the Spark Connect code path — the same one Databricks serverless uses.

``SparkSession.builder.remote("local[2]")`` starts an in-process Connect
server, so ``sparkContext`` is unavailable and the model must be distributed
via session artifacts, exactly as on serverless.
"""

import numpy as np
import pytest

from tabicl_spark import TabICLClassifier


@pytest.fixture(scope="module")
def connect_spark(spark):
    # The classic session fixture must not hold the JVM exclusively; stop it
    # for the duration of the Connect tests to avoid two local clusters.
    pytest.importorskip("grpc", reason="pyspark[connect] extras not installed")
    from pyspark.sql import SparkSession

    spark.stop()
    session = (
        SparkSession.builder.remote("local[2]")
        .appName("tabicl-spark-connect-tests")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    yield session
    session.stop()


def test_connect_fit_transform(connect_spark, train_test, tabicl_params):
    train, test = train_test
    clf = TabICLClassifier(labelCol="label", **tabicl_params)
    model = clf.fit(connect_spark.createDataFrame(train))

    # On Connect the payload must go through session artifacts, not broadcast
    kind, _ = model._get_payload(connect_spark.createDataFrame(test))
    assert kind == "artifact"

    scored = model.transform(connect_spark.createDataFrame(test.reset_index()))
    rows = scored.orderBy("index").collect()
    assert len(rows) == len(test)

    expected = model.estimator().predict_proba(test[["x1", "x2", "color"]])
    got = np.array([r.probability for r in rows])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_connect_save_load(connect_spark, train_test, tabicl_params, tmp_path):
    from tabicl_spark import TabICLClassificationModel

    train, test = train_test
    model = TabICLClassifier(labelCol="label", **tabicl_params).fit(
        connect_spark.createDataFrame(train)
    )
    path = str(tmp_path / "connect_model")
    model.write().save(path)
    loaded = TabICLClassificationModel.load(path)
    assert loaded.classes_ == model.classes_
    loaded.transform(connect_spark.createDataFrame(test)).collect()


def test_connect_estimator_save_load(connect_spark, tabicl_params, tmp_path):
    path = str(tmp_path / "connect_estimator")
    TabICLClassifier(labelCol="y", **tabicl_params).save(path)
    loaded = TabICLClassifier.load(path)
    assert loaded.getLabelCol() == "y"
    assert loaded.getTabiclParams() == tabicl_params
