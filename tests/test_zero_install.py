"""Verify repo-clone usage: no pip install of tabicl-spark needed.

The package registers itself with cloudpickle for by-value serialization, so
executors receive the code inside the task closure. The end-to-end test is
only meaningful when tabicl-spark is NOT pip-installed (otherwise workers
could import it from site-packages anyway); CI should run the suite with
``PYTHONPATH=src`` and the package uninstalled to exercise it strictly.
"""

import os
import subprocess
import sys

import pytest


def test_module_registered_for_by_value_pickling():
    import tabicl_spark.classifier as m

    cp = pytest.importorskip("pyspark.cloudpickle")
    assert m.__name__ in cp.list_registry_pickle_by_value()


_SCRIPT = """
import sys
import numpy as np, pandas as pd
sys.path.insert(0, {src!r})
from tabicl_spark import TabICLClassifier
from pyspark.sql import SparkSession

spark = SparkSession.builder.master("local[2]").getOrCreate()
rng = np.random.default_rng(0)
n = 120
pdf = pd.DataFrame({{"a": rng.standard_normal(n), "b": rng.standard_normal(n)}})
pdf["label"] = (pdf.a + pdf.b > 0).map({{True: "pos", False: "neg"}})
model = TabICLClassifier(labelCol="label", **{tabicl_kwargs!r}).fit(spark.createDataFrame(pdf))
rows = model.transform(spark.createDataFrame(pdf.drop(columns=["label"]))).collect()
assert len(rows) == n
spark.stop()
print("ZERO_INSTALL_OK")
"""


def test_end_to_end_without_install(tabicl_params):
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        distribution("tabicl-spark")
    except PackageNotFoundError:
        pass  # not installed: this is the configuration we want to test
    else:
        pytest.skip(
            "tabicl-spark is pip-installed here; the zero-install path is only "
            "exercised strictly when it is absent (run with PYTHONPATH=src)"
        )

    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    script = _SCRIPT.format(src=src, tabicl_kwargs=dict(tabicl_params))
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # the subprocess must rely on sys.path only
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=900, env=env
    )
    assert "ZERO_INSTALL_OK" in result.stdout, result.stderr[-3000:]
