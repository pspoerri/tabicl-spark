import os
import sys

import pytest

# Keep TabICL fast in tests: tiny ensemble, CPU.
FAST_TABICL_PARAMS = dict(n_estimators=2, device="cpu", random_state=42)


def _checkpoint_path() -> str | None:
    """Local checkpoint path so tests don't hit the network (set TABICL_CKPT)."""
    return os.environ.get("TABICL_CKPT")


@pytest.fixture(scope="session")
def tabicl_params():
    params = dict(FAST_TABICL_PARAMS)
    ckpt = _checkpoint_path()
    if ckpt:
        params["model_path"] = ckpt
        params["allow_auto_download"] = False
    return params


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.master("local[2]")
        .appName("tabicl-spark-tests")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.driver.memory", "3g")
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
