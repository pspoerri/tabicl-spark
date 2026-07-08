import numpy as np
import pandas as pd
import pytest

from tabicl_spark import TabICLRegressionModel, TabICLRegressor


@pytest.fixture(scope="module")
def reg_data():
    rng = np.random.default_rng(11)
    n = 240
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    cat = rng.choice(["a", "b"], size=n)
    y = 3.0 * x1 - 2.0 * x2 + (cat == "a") * 1.5 + rng.standard_normal(n) * 0.2
    pdf = pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "target": y})
    return pdf.iloc[:180].reset_index(drop=True), pdf.iloc[180:].reset_index(drop=True)


@pytest.fixture(scope="module")
def reg_model(spark, reg_data, tabicl_reg_params):
    train, _ = reg_data
    reg = TabICLRegressor(labelCol="target", quantiles=[0.1, 0.5, 0.9], **tabicl_reg_params)
    return reg.fit(spark.createDataFrame(train))


def test_transform_schema_and_quality(spark, reg_data, reg_model):
    _, test = reg_data
    scored = reg_model.transform(spark.createDataFrame(test))
    assert scored.schema["prediction"].dataType.simpleString() == "double"
    assert scored.schema["quantiles"].dataType.simpleString() == "array<double>"

    rows = scored.collect()
    assert len(rows) == len(test)
    preds = np.array([r.prediction for r in rows])
    truth = np.array([r.target for r in rows])
    r2 = 1 - np.sum((preds - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)
    assert r2 > 0.8, f"R^2 {r2} unexpectedly low"

    for r in rows:
        q10, q50, q90 = r.quantiles
        assert q10 <= q50 <= q90


def test_matches_local_tabicl_exactly(spark, reg_data, reg_model):
    _, test = reg_data
    local = reg_model.estimator()
    expected = local.predict(test[["x1", "x2", "cat"]], output_type="mean")

    scored = reg_model.transform(spark.createDataFrame(test.reset_index()))
    rows = scored.orderBy("index").collect()
    got = np.array([r.prediction for r in rows])
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-6)


def test_without_quantiles(spark, reg_data, tabicl_reg_params):
    train, test = reg_data
    model = TabICLRegressor(labelCol="target", **tabicl_reg_params).fit(
        spark.createDataFrame(train)
    )
    scored = model.transform(spark.createDataFrame(test))
    assert "quantiles" not in scored.columns
    assert len(scored.collect()) == len(test)


def test_median_output_type(spark, reg_data, tabicl_reg_params):
    train, test = reg_data
    model = TabICLRegressor(labelCol="target", outputType="median", **tabicl_reg_params).fit(
        spark.createDataFrame(train)
    )
    local = model.estimator()
    expected = local.predict(test[["x1", "x2", "cat"]], output_type="median")
    rows = model.transform(spark.createDataFrame(test.reset_index())).orderBy("index").collect()
    np.testing.assert_allclose([r.prediction for r in rows], expected, atol=1e-6)


def test_non_numeric_label_rejected(spark, reg_data, tabicl_reg_params):
    train, _ = reg_data
    bad = train.copy()
    bad["target"] = "not-a-number"
    with pytest.raises(ValueError, match="numeric"):
        TabICLRegressor(labelCol="target", **tabicl_reg_params).fit(spark.createDataFrame(bad))


def test_invalid_params_rejected():
    with pytest.raises(ValueError, match="outputType"):
        TabICLRegressor(outputType="mode")
    with pytest.raises(ValueError, match="quantiles"):
        TabICLRegressor(quantiles=[0.5, 1.5])


def test_save_load_roundtrip(spark, reg_data, reg_model, tmp_path):
    _, test = reg_data
    path = str(tmp_path / "tabicl_reg_model")
    reg_model.write().save(path)
    loaded = TabICLRegressionModel.load(path)

    assert loaded.featureCols == reg_model.featureCols
    assert loaded.getQuantiles() == reg_model.getQuantiles()

    test_df = spark.createDataFrame(test.reset_index())
    a = reg_model.transform(test_df).orderBy("index").collect()
    b = loaded.transform(test_df).orderBy("index").collect()
    np.testing.assert_allclose([r.prediction for r in a], [r.prediction for r in b], atol=1e-6)
    np.testing.assert_allclose([r.quantiles for r in a], [r.quantiles for r in b], atol=1e-6)


def test_wrong_model_class_load_rejected(spark, reg_model, tmp_path):
    from tabicl_spark import TabICLClassificationModel

    path = str(tmp_path / "reg_as_clf")
    reg_model.write().save(path)
    with pytest.raises(ValueError, match="expected"):
        TabICLClassificationModel.load(path)
