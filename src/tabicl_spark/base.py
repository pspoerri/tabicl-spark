"""Shared machinery for the TabICL Spark estimators.

See ``classifier.py`` for the architecture overview. Everything here is
Spark-Connect-safe (works on Databricks serverless): DataFrame APIs only,
model distribution via session artifacts with broadcast/closure fallbacks.
"""

from __future__ import annotations

import json
import pickle
import uuid
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from pyspark.ml import Model
from pyspark.ml.param import Param, Params, TypeConverters
from pyspark.ml.util import MLReadable, MLReader, MLWritable, MLWriter
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType

_PICKLE_CHUNK_BYTES = 16 * 1024 * 1024


def _worker_cache() -> Dict[str, Any]:
    """Executor-side cache of deserialized estimators, keyed by model id.

    Python workers are reused across tasks (spark.python.worker.reuse=true by
    default), so each executor pays the unpickle + checkpoint-load cost once.
    The cache is anchored on ``builtins`` so it survives re-deserialization of
    the task function (module globals are recreated per task when this module
    is shipped by value into the closure, see ``register_module_by_value``).
    """
    import builtins

    return builtins.__dict__.setdefault("__tabicl_spark_worker_cache__", {})


def _artifact_file_name(context_id: str) -> str:
    return f"tabicl_spark_model_{context_id}.pkl"


def _read_worker_artifact(name: str) -> bytes:
    """Locate a session artifact on an executor.

    Spark Connect runs Python workers with the session artifact directory as
    the working directory; classic Spark exposes files via SparkFiles.
    """
    import os

    candidates = [name, os.path.join(os.getcwd(), name)]
    try:
        from pyspark import SparkFiles

        candidates.append(SparkFiles.get(name))
        candidates.append(os.path.join(SparkFiles.getRootDirectory(), name))
    except Exception:
        pass
    for path in candidates:
        try:
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    return f.read()
        except Exception:
            continue
    raise RuntimeError(
        f"tabicl_spark: model artifact '{name}' not found on executor (searched {candidates})."
    )


def _load_worker_estimator(context_id: str, kind: str, ref: Any):
    """Resolve the distributed payload and return the cached fitted estimator."""
    cache = _worker_cache()
    estimator = cache.get(context_id)
    if estimator is None:
        try:
            import tabicl  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "The 'tabicl' package is not installed on the Spark executors. "
                "On Databricks, add 'tabicl' to the cluster libraries or the "
                "serverless environment (Environment side panel)."
            ) from e
        if kind == "artifact":
            blob = _read_worker_artifact(ref)
        elif kind == "broadcast":
            blob = ref.value
        else:
            blob = ref
        estimator = pickle.loads(blob)
        cache.clear()  # previous models are stale
        cache[context_id] = estimator
    return estimator


def _normalize_pandas(pdf, columns: List[str]):
    """Make an Arrow-produced pandas frame digestible for tabicl/sklearn.

    - object/string columns: replace None/pd.NA with np.nan (sklearn's
      OrdinalEncoder recognizes NaN as missing, but not None).
    - numpy bool and nullable extension dtypes: cast to float64 so they are
      treated as numeric with NaN for missing values.
    """
    import pandas as pd

    pdf = pdf.copy()
    for c in columns:
        col = pdf[c]
        if pd.api.types.is_bool_dtype(col):
            pdf[c] = col.astype("float64")
        elif pd.api.types.is_extension_array_dtype(col) and pd.api.types.is_numeric_dtype(col):
            pdf[c] = col.astype("float64")
        elif col.dtype == object or pd.api.types.is_string_dtype(col):
            pdf[c] = col.where(col.notna(), np.nan)
    return pdf


def _cast_decimals(dataset: DataFrame, columns: List[str]) -> DataFrame:
    """Decimal columns arrive in pandas as Python Decimal objects; cast to double."""
    fields = {f.name: f.dataType for f in dataset.schema.fields}
    for c in columns:
        if isinstance(fields.get(c), DecimalType):
            dataset = dataset.withColumn(c, F.col(c).cast("double"))
    return dataset


def _active_session() -> SparkSession:
    session = SparkSession.getActiveSession()
    if session is None:
        try:  # Spark Connect client (pyspark 3.5)
            from pyspark.sql.connect.session import SparkSession as ConnectSession

            session = ConnectSession.getActiveSession()
        except Exception:
            pass
    if session is None:
        raise RuntimeError("No active SparkSession found")
    return session


def register_module_by_value(module) -> None:
    """Ship a tabicl_spark module by value inside Spark task closures.

    By default cloudpickle serializes functions from installed modules by
    reference, which would require ``tabicl_spark`` to be pip-installed on
    every executor. Registering the module for by-value pickling lets the
    package be used straight from a repo clone / Databricks Git folder with
    only a driver-side ``sys.path`` entry — executors receive the code inside
    the task itself. (The ``tabicl`` package itself must still be installed on
    the cluster; it contains torch and cannot travel in a pickle.)
    """
    import importlib

    for cloudpickle_module in ("pyspark.cloudpickle", "cloudpickle"):
        try:
            cp = importlib.import_module(cloudpickle_module)
            cp.register_pickle_by_value(module)
        except Exception:
            continue


class TabICLSharedParams(Params):
    """Params shared by the TabICL estimators and their fitted models."""

    labelCol = Param(
        Params._dummy(), "labelCol", "training label column name",
        typeConverter=TypeConverters.toString,
    )
    featuresCols = Param(
        Params._dummy(), "featuresCols",
        "feature column names; empty list means all columns except the label",
        typeConverter=TypeConverters.toListString,
    )
    predictionCol = Param(
        Params._dummy(), "predictionCol", "output column with the prediction",
        typeConverter=TypeConverters.toString,
    )
    maxTrainRows = Param(
        Params._dummy(), "maxTrainRows",
        "maximum number of training rows collected to the driver; fit fails if exceeded",
        typeConverter=TypeConverters.toInt,
    )
    embedModelWeights = Param(
        Params._dummy(), "embedModelWeights",
        "embed checkpoint weights in the serialized model so executors need no "
        "checkpoint download (recommended on Databricks)",
        typeConverter=TypeConverters.toBoolean,
    )
    tabiclParamsJson = Param(
        Params._dummy(), "tabiclParamsJson",
        "JSON dict of keyword arguments passed to the tabicl estimator",
        typeConverter=TypeConverters.toString,
    )

    def getLabelCol(self) -> str:
        return self.getOrDefault(self.labelCol)

    def getFeaturesCols(self) -> List[str]:
        return self.getOrDefault(self.featuresCols)

    def getPredictionCol(self) -> str:
        return self.getOrDefault(self.predictionCol)

    def getMaxTrainRows(self) -> int:
        return self.getOrDefault(self.maxTrainRows)

    def getEmbedModelWeights(self) -> bool:
        return self.getOrDefault(self.embedModelWeights)

    def getTabiclParams(self) -> Dict[str, Any]:
        return json.loads(self.getOrDefault(self.tabiclParamsJson))

    def setLabelCol(self, value: str):
        return self._set(labelCol=value)

    def setFeaturesCols(self, value: List[str]):
        return self._set(featuresCols=value)

    def setPredictionCol(self, value: str):
        return self._set(predictionCol=value)

    def setMaxTrainRows(self, value: int):
        return self._set(maxTrainRows=value)

    def setTabiclParams(self, **tabicl_params: Any):
        return self._set(tabiclParamsJson=json.dumps(dict(tabicl_params)))


def collect_training_pandas(estimator: TabICLSharedParams, dataset: DataFrame):
    """Resolve feature columns and collect the bounded training set to the driver.

    Returns ``(pdf, feature_cols, label_type)`` with normalized pandas dtypes.
    """
    label_col = estimator.getLabelCol()
    if label_col not in dataset.columns:
        raise ValueError(f"Label column '{label_col}' not found in DataFrame columns {dataset.columns}")

    feature_cols = estimator.getFeaturesCols() or [c for c in dataset.columns if c != label_col]
    missing = [c for c in feature_cols if c not in dataset.columns]
    if missing:
        raise ValueError(f"Feature columns {missing} not found in DataFrame")
    if label_col in feature_cols:
        raise ValueError(f"Label column '{label_col}' must not be part of featuresCols")

    label_type = dataset.schema[label_col].dataType

    max_rows = estimator.getMaxTrainRows()
    selected = _cast_decimals(dataset.select(*feature_cols, label_col), feature_cols)
    selected = selected.na.drop(subset=[label_col])
    pdf = selected.limit(max_rows + 1).toPandas()
    if len(pdf) > max_rows:
        raise ValueError(
            f"Training DataFrame exceeds maxTrainRows={max_rows}. TabICL keeps the "
            f"training set in memory as its in-context learning context. Either sample "
            f"the DataFrame (df.sample(...)) or raise maxTrainRows if you know the "
            f"dataset fits (TabICL is benchmarked up to ~100K rows; larger contexts "
            f"degrade speed and may degrade accuracy)."
        )
    if len(pdf) == 0:
        raise ValueError("Training DataFrame is empty after dropping null labels")

    return _normalize_pandas(pdf, feature_cols), feature_cols, label_type


def serialize_fitted(estimator: Any, embed_weights: bool) -> bytes:
    if embed_weights:
        # Make the pickle self-contained: executors then need neither
        # internet access nor a shared checkpoint path.
        estimator._save_model_weights = True
    return pickle.dumps(estimator)


class TabICLBaseModel(Model, TabICLSharedParams, MLReadable, MLWritable):
    """Common state and behavior of the fitted TabICL Spark models."""

    def __init__(self, estimator_blob: Optional[bytes] = None, feature_cols: Optional[List[str]] = None):
        super().__init__()
        self._estimator_blob = estimator_blob
        self._feature_cols = feature_cols or []
        # Identifies this fitted context in executor-side caches and is
        # regenerated whenever the underlying estimator changes.
        self._context_id = uuid.uuid4().hex
        self._payload = None  # lazily created artifact / broadcast / closure payload

    @property
    def featureCols(self) -> List[str]:
        return list(self._feature_cols)

    def estimator(self):
        """Deserialize and return the underlying fitted tabicl estimator.

        Loads torch weights on the driver; only needed for local (non-Spark) use.
        """
        return pickle.loads(self._estimator_blob)

    def _get_payload(self, dataset: DataFrame):
        """Distribute the estimator blob to executors once per model.

        Returns a ``("artifact", file_name)``, ``("broadcast", Broadcast)`` or
        ``("inline", bytes)`` tuple that the worker function resolves.
        """
        if self._payload is not None:
            return self._payload

        session = dataset.sparkSession

        # Spark Connect (Databricks serverless): upload as a session artifact.
        # The upload happens once; every transform of this model reuses it.
        is_connect = not hasattr(session, "sparkContext")
        if is_connect and hasattr(session, "addArtifact"):
            import os
            import tempfile

            name = _artifact_file_name(self._context_id)
            tmp_dir = tempfile.mkdtemp(prefix="tabicl_spark_")
            local_path = os.path.join(tmp_dir, name)
            with open(local_path, "wb") as f:
                f.write(self._estimator_blob)
            try:
                session.addArtifact(local_path, file=True)
                self._payload = ("artifact", name)
                return self._payload
            except Exception as e:
                warnings.warn(
                    f"tabicl_spark: session artifact upload failed ({e}); "
                    f"falling back to shipping the model inside the task closure."
                )

        if not is_connect:
            try:
                self._payload = ("broadcast", session.sparkContext.broadcast(self._estimator_blob))
                return self._payload
            except Exception:
                pass

        self._payload = ("inline", self._estimator_blob)
        return self._payload

    def _validate_transform_input(self, dataset: DataFrame, output_cols: List[str]) -> DataFrame:
        missing = [c for c in self._feature_cols if c not in dataset.columns]
        if missing:
            raise ValueError(f"Feature columns {missing} not found in DataFrame")
        for c in output_cols:
            if c in dataset.columns:
                raise ValueError(f"Output column '{c}' already exists in the DataFrame")
        return _cast_decimals(dataset, self._feature_cols)

    # ---- persistence -------------------------------------------------------

    def _extra_metadata(self) -> Dict[str, Any]:
        """Model-specific metadata; override to add fields."""
        return {}

    def _restore_extra_metadata(self, extra: Dict[str, Any]) -> None:
        """Restore model-specific metadata; override to consume fields."""

    def write(self) -> MLWriter:
        return _TabICLModelWriter(self)

    @classmethod
    def read(cls) -> MLReader:
        return _TabICLModelReader(cls)

    @classmethod
    def load(cls, path: str):
        return cls.read().load(path)


class _TabICLModelWriter(MLWriter):
    """Connect-safe writer: metadata and pickle chunks are written with
    DataFrame APIs only (the stock DefaultParamsWriter needs an RDD, which
    Spark Connect / Databricks serverless does not expose)."""

    def __init__(self, instance: TabICLBaseModel):
        super().__init__()
        self.instance = instance

    def saveImpl(self, path: str) -> None:
        model = self.instance
        spark = _active_session()

        metadata = {
            "class": f"{type(model).__module__}.{type(model).__name__}",
            "uid": model.uid,
            "paramMap": {p.name: model.getOrDefault(p) for p in model.params if model.isDefined(p)},
            "featureCols": model._feature_cols,
            "extra": model._extra_metadata(),
        }
        spark.createDataFrame([(json.dumps(metadata),)], "value STRING").repartition(1).write.mode(
            "overwrite"
        ).text(path + "/metadata")

        blob = model._estimator_blob
        chunks = [
            (i, bytearray(blob[off : off + _PICKLE_CHUNK_BYTES]))
            for i, off in enumerate(range(0, len(blob), _PICKLE_CHUNK_BYTES))
        ]
        spark.createDataFrame(chunks, "chunk_id INT, data BINARY").repartition(1).write.mode(
            "overwrite"
        ).parquet(path + "/estimator")

    def save(self, path: str) -> None:  # bypass MLWriter.save's JVM plumbing
        self.saveImpl(path)


class _TabICLModelReader(MLReader):
    def __init__(self, cls):
        super().__init__()
        self._cls = cls

    def load(self, path: str) -> TabICLBaseModel:
        spark = _active_session()
        metadata = json.loads(spark.read.text(path + "/metadata").collect()[0].value)

        expected = f"{self._cls.__module__}.{self._cls.__name__}"
        if metadata["class"] != expected:
            raise ValueError(f"Path {path} contains a {metadata['class']}, expected {expected}")

        rows = spark.read.parquet(path + "/estimator").collect()
        blob = b"".join(bytes(r.data) for r in sorted(rows, key=lambda r: r.chunk_id))

        model = self._cls(estimator_blob=blob, feature_cols=list(metadata["featureCols"]))
        model._restore_extra_metadata(metadata.get("extra", {}))
        model._resetUid(metadata["uid"])
        for name, value in metadata["paramMap"].items():
            model._set(**{name: value})
        return model


import sys as _sys  # noqa: E402

register_module_by_value(_sys.modules[__name__])
