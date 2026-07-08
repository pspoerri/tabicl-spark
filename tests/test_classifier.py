import numpy as np
import pytest

from tabicl_spark import TabICLClassificationModel, TabICLClassifier


@pytest.fixture(scope="module")
def fitted(spark, train_test, tabicl_params):
    train, _ = train_test
    clf = TabICLClassifier(labelCol="label", **tabicl_params)
    model = clf.fit(spark.createDataFrame(train))
    return model


def test_transform_schema_and_values(spark, train_test, fitted):
    _, test = train_test
    test_df = spark.createDataFrame(test)
    scored = fitted.transform(test_df)

    assert scored.schema["prediction"].dataType.simpleString() == "string"
    assert scored.schema["probability"].dataType.simpleString() == "array<double>"

    rows = scored.orderBy("x2").collect()
    assert len(rows) == len(test)
    n_classes = len(fitted.classes_)
    for r in rows:
        assert r.prediction in fitted.classes_
        assert len(r.probability) == n_classes
        assert abs(sum(r.probability) - 1.0) < 1e-5
        # prediction is the argmax class
        assert r.prediction == fitted.classes_[int(np.argmax(r.probability))]


def test_matches_local_tabicl_exactly(spark, train_test, fitted):
    """Spark inference must reproduce the driver-side sklearn estimator bit-for-bit
    (same fitted object, same code path)."""
    _, test = train_test
    local_est = fitted.estimator()
    expected = local_est.predict_proba(test[["x1", "x2", "color"]])

    scored = fitted.transform(spark.createDataFrame(test.reset_index()))
    got_rows = scored.orderBy("index").collect()
    got = np.array([r.probability for r in got_rows])

    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_accuracy_is_sane(spark, train_test, fitted):
    _, test = train_test
    scored = fitted.transform(spark.createDataFrame(test)).collect()
    acc = np.mean([r.prediction == r.label for r in scored])
    assert acc > 0.7, f"accuracy {acc} unexpectedly low"


def test_numeric_label_roundtrip(spark, train_test, tabicl_params):
    train, test = train_test
    train_num = train.copy()
    mapping = {"low": 0, "mid": 1, "high": 2}
    train_num["label"] = train_num["label"].map(mapping).astype("int64")
    model = TabICLClassifier(labelCol="label", **tabicl_params).fit(
        spark.createDataFrame(train_num)
    )
    scored = model.transform(spark.createDataFrame(test.drop(columns=["label"])))
    assert scored.schema["prediction"].dataType.simpleString() == "bigint"
    preds = {r.prediction for r in scored.collect()}
    assert preds <= {0, 1, 2}


def test_explicit_feature_cols(spark, train_test, tabicl_params):
    train, test = train_test
    extra = train.copy()
    extra["ignore_me"] = "junk"
    model = TabICLClassifier(
        labelCol="label", featuresCols=["x1", "x2", "color"], **tabicl_params
    ).fit(spark.createDataFrame(extra))
    assert model.featureCols == ["x1", "x2", "color"]
    # transform works on a frame that has no 'ignore_me'
    model.transform(spark.createDataFrame(test)).collect()


def test_max_train_rows_enforced(spark, train_test, tabicl_params):
    train, _ = train_test
    clf = TabICLClassifier(labelCol="label", maxTrainRows=10, **tabicl_params)
    with pytest.raises(ValueError, match="maxTrainRows"):
        clf.fit(spark.createDataFrame(train))


def test_save_load_roundtrip(spark, train_test, fitted, tmp_path):
    _, test = train_test
    path = str(tmp_path / "tabicl_model")
    fitted.write().save(path)
    loaded = TabICLClassificationModel.load(path)

    assert loaded.classes_ == fitted.classes_
    assert loaded.featureCols == fitted.featureCols
    assert loaded.getLabelCol() == fitted.getLabelCol()

    test_df = spark.createDataFrame(test.reset_index())
    a = fitted.transform(test_df).orderBy("index").collect()
    b = loaded.transform(test_df).orderBy("index").collect()
    np.testing.assert_allclose(
        [r.probability for r in a], [r.probability for r in b], atol=1e-6
    )


def test_output_column_collision(spark, train_test, fitted):
    _, test = train_test
    import pyspark.sql.functions as F

    df = spark.createDataFrame(test).withColumn("prediction", F.lit(0))
    with pytest.raises(ValueError, match="prediction"):
        fitted.transform(df)
