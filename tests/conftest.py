import os
import sys

import pytest

# Spark runs Python workers with OMP_NUM_THREADS=1; match it on the driver so
# the "matches local tabicl exactly" tests don't trip over float32 noise from
# a different torch thread count (~4e-6). Must be set before torch is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")


def pytest_collection_modifyitems(items):
    """Run the Spark Connect module last: its fixture must stop the classic
    session (pyspark refuses to start a remote session while a classic one is
    active), which would kill the session for any test scheduled after it."""
    items.sort(key=lambda item: item.fspath.basename == "test_connect.py")

# Keep TabICL fast in tests: tiny ensemble, CPU.
FAST_TABICL_PARAMS = dict(n_estimators=2, device="cpu", random_state=42)


@pytest.fixture(scope="session")
def tabicl_params():
    """Classifier kwargs; TABICL_CKPT avoids the HF download."""
    params = dict(FAST_TABICL_PARAMS)
    ckpt = os.environ.get("TABICL_CKPT")
    if ckpt:
        params["model_path"] = ckpt
        params["allow_auto_download"] = False
    return params


@pytest.fixture(scope="session")
def tabicl_reg_params():
    """Regressor kwargs; TABICL_REG_CKPT avoids the HF download."""
    params = dict(FAST_TABICL_PARAMS)
    ckpt = os.environ.get("TABICL_REG_CKPT")
    if ckpt:
        params["model_path"] = ckpt
        params["allow_auto_download"] = False
    return params


@pytest.fixture(scope="session")
def spark(tmp_path_factory):
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("tabicl-spark-tests")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.memory", "3g")
        # saveAsTable (transformToTable tests) must not litter the repo
        .config("spark.sql.warehouse.dir", str(tmp_path_factory.mktemp("warehouse")))
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(scope="session")
def training_pandas():
    """Synthetic multiclass data with numeric, string-categorical and missing values."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(7)
    n = 240
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n) * 2.0
    cat = rng.choice(["red", "green", "blue"], size=n)
    cat_effect = np.select([cat == "red", cat == "green"], [1.5, -1.0], default=0.0)
    score = x1 + 0.5 * x2 + cat_effect + rng.standard_normal(n) * 0.3
    label = np.select([score < -1.0, score < 1.0], ["low", "mid"], default="high")

    pdf = pd.DataFrame({"x1": x1, "x2": x2, "color": cat, "label": label})
    # sprinkle missing values
    pdf.loc[pdf.sample(frac=0.05, random_state=1).index, "x1"] = np.nan
    pdf.loc[pdf.sample(frac=0.05, random_state=2).index, "color"] = None
    return pdf


@pytest.fixture(scope="session")
def train_test(training_pandas):
    train = training_pandas.iloc[:180].reset_index(drop=True)
    test = training_pandas.iloc[180:].reset_index(drop=True)
    return train, test
