"""Spark ML Estimator/Model wrapping the TabICL tabular foundation model.

TabICL (https://github.com/soda-inria/tabicl) is an in-context learner: there
is no gradient training. ``fit`` collects the (bounded-size) training set to
the driver — the training data *is* the model context — and fits the official
``tabicl.TabICLClassifier``. ``transform`` ships the fitted estimator to the
executors once and scores partitions in parallel via ``mapInPandas``.

The package is serverless-first: it uses only DataFrame APIs that Spark
Connect supports. The fitted model is distributed to executors via, in order
of preference:

1. session artifacts (``spark.addArtifact``) — Spark Connect / Databricks
   serverless; uploaded once per session,
2. ``SparkContext.broadcast`` — classic clusters,
3. closure capture — last-resort fallback.

Because executors run the unmodified tabicl package, predictions are exactly
what scikit-learn users get locally, including ensembling, many-class support
and GPU execution.
"""

from __future__ import annotations

import json
import pickle
import uuid
import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from pyspark.ml import Estimator, Model
from pyspark.ml.param import Param, Params, TypeConverters
from pyspark.ml.util import (
    DefaultParamsReadable,
    DefaultParamsWritable,
    MLReadable,
    MLReader,
    MLWritable,
    MLWriter,
)
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    DecimalType,
    DoubleType,
    StructField,
    StructType,
    _parse_datatype_json_string,
)

__all__ = ["TabICLClassifier", "TabICLClassificationModel"]

_PICKLE_CHUNK_BYTES = 16 * 1024 * 1024


def _worker_cache() -> Dict[str, Any]:
    """Executor-side cache of deserialized estimators, keyed by model id.

    Python workers are reused across tasks (spark.python.worker.reuse=true by
    default), so each executor pays the unpickle + checkpoint-load cost once.
    The cache is anchored on ``builtins`` so it survives re-deserialization of
    the task function (module globals are recreated per task when this module
    is shipped by value into the closure, see ``_register_zero_install_pickling``).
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
        f"tabicl_spark: model artifact '{name}' not found on executor "
        f"(searched {candidates})."
    )


def _spark_type_to_numpy(spark_type) -> Optional[str]:
    """numpy dtype string for casting prediction values back to the label type."""
    mapping = {
        "double": "float64",
        "float": "float32",
        "bigint": "int64",
        "int": "int32",
        "smallint": "int16",
        "tinyint": "int8",
        "boolean": "bool",
        "string": None,  # leave as object
    }
    return mapping.get(spark_type.simpleString())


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


def _cast_decimals(dataset: DataFrame, columns: List[str]) -> DataFrame:
    """Decimal columns arrive in pandas as Python Decimal objects; cast to double."""
    fields = {f.name: f.dataType for f in dataset.schema.fields}
    for c in columns:
        if isinstance(fields.get(c), DecimalType):
            dataset = dataset.withColumn(c, F.col(c).cast("double"))
    return dataset


class _TabICLParams(Params):
    """Params shared by the estimator and the fitted model."""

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
        Params._dummy(), "predictionCol",
        "output column with the predicted label (same type as the label column)",
        typeConverter=TypeConverters.toString,
    )
    probabilityCol = Param(
        Params._dummy(), "probabilityCol",
        "output column with per-class probabilities (array<double>, ordered by classes)",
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
        "JSON dict of keyword arguments passed to tabicl.TabICLClassifier",
        typeConverter=TypeConverters.toString,
    )

    def getLabelCol(self) -> str:
        return self.getOrDefault(self.labelCol)

    def getFeaturesCols(self) -> List[str]:
        return self.getOrDefault(self.featuresCols)

    def getPredictionCol(self) -> str:
        return self.getOrDefault(self.predictionCol)

    def getProbabilityCol(self) -> str:
        return self.getOrDefault(self.probabilityCol)

    def getMaxTrainRows(self) -> int:
        return self.getOrDefault(self.maxTrainRows)

    def getEmbedModelWeights(self) -> bool:
        return self.getOrDefault(self.embedModelWeights)

    def getTabiclParams(self) -> Dict[str, Any]:
        return json.loads(self.getOrDefault(self.tabiclParamsJson))


class TabICLClassifier(Estimator, _TabICLParams, DefaultParamsReadable, DefaultParamsWritable):
    """Spark ML estimator for TabICL classification on DataFrames.

    Feature columns may be numeric, string, or boolean; strings are ordinal-
    encoded by tabicl itself, and NaN/null values are handled natively. The
    label column may be of any type (string labels are fine).

    Any keyword argument accepted by ``tabicl.TabICLClassifier`` can be passed
    through, e.g.::

        clf = TabICLClassifier(
            labelCol="churned",
            n_estimators=8,          # tabicl kwarg
            device="cuda",           # tabicl kwarg
            model_path="/Volumes/ml/models/tabicl/tabicl-classifier-v2.ckpt",
        )
        model = clf.fit(train_df)
        scored = model.transform(test_df)

    Notes
    -----
    - ``fit`` collects at most ``maxTrainRows`` rows to the driver. In-context
      learning uses the training set as the model context, so this collect is
      inherent to TabICL, not an implementation shortcut. Sample your
      DataFrame down if it is larger.
    - The first ``fit`` downloads the ~110 MB checkpoint from Hugging Face
      unless ``model_path`` points to a local/shared file.
    """

    def __init__(
        self,
        labelCol: str = "label",
        featuresCols: Optional[List[str]] = None,
        predictionCol: str = "prediction",
        probabilityCol: str = "probability",
        maxTrainRows: int = 100_000,
        embedModelWeights: bool = True,
        **tabicl_params: Any,
    ):
        super().__init__()
        self._setDefault(
            labelCol="label",
            featuresCols=[],
            predictionCol="prediction",
            probabilityCol="probability",
            maxTrainRows=100_000,
            embedModelWeights=True,
            tabiclParamsJson="{}",
        )
        self._set(
            labelCol=labelCol,
            featuresCols=featuresCols or [],
            predictionCol=predictionCol,
            probabilityCol=probabilityCol,
            maxTrainRows=maxTrainRows,
            embedModelWeights=embedModelWeights,
            tabiclParamsJson=json.dumps(dict(tabicl_params)),
        )

    def setLabelCol(self, value: str) -> "TabICLClassifier":
        return self._set(labelCol=value)

    def setFeaturesCols(self, value: List[str]) -> "TabICLClassifier":
        return self._set(featuresCols=value)

    def setPredictionCol(self, value: str) -> "TabICLClassifier":
        return self._set(predictionCol=value)

    def setProbabilityCol(self, value: str) -> "TabICLClassifier":
        return self._set(probabilityCol=value)

    def setMaxTrainRows(self, value: int) -> "TabICLClassifier":
        return self._set(maxTrainRows=value)

    def setTabiclParams(self, **tabicl_params: Any) -> "TabICLClassifier":
        return self._set(tabiclParamsJson=json.dumps(dict(tabicl_params)))

    def _fit(self, dataset: DataFrame) -> "TabICLClassificationModel":
        from tabicl import TabICLClassifier as SkTabICLClassifier

        label_col = self.getLabelCol()
        if label_col not in dataset.columns:
            raise ValueError(f"Label column '{label_col}' not found in DataFrame columns {dataset.columns}")

        feature_cols = self.getFeaturesCols() or [c for c in dataset.columns if c != label_col]
        missing = [c for c in feature_cols if c not in dataset.columns]
        if missing:
            raise ValueError(f"Feature columns {missing} not found in DataFrame")
        if label_col in feature_cols:
            raise ValueError(f"Label column '{label_col}' must not be part of featuresCols")

        label_type = dataset.schema[label_col].dataType

        max_rows = self.getMaxTrainRows()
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

        pdf = _normalize_pandas(pdf, feature_cols)
        estimator = SkTabICLClassifier(**self.getTabiclParams())
        estimator.fit(pdf[feature_cols], pdf[label_col])

        if self.getEmbedModelWeights():
            # Make the pickle self-contained: executors then need neither
            # internet access nor a shared checkpoint path.
            estimator._save_model_weights = True
        blob = pickle.dumps(estimator)

        model = TabICLClassificationModel(
            estimator_blob=blob,
            feature_cols=list(feature_cols),
            classes=[c.item() if hasattr(c, "item") else c for c in estimator.classes_],
            label_type_json=label_type.json(),
        )
        model._resetUid(self.uid)
        self._copyValues(model)
        return model


class TabICLClassificationModel(Model, _TabICLParams, MLReadable, MLWritable):
    """Fitted TabICL model. ``transform`` appends prediction and probability columns."""

    def __init__(
        self,
        estimator_blob: Optional[bytes] = None,
        feature_cols: Optional[List[str]] = None,
        classes: Optional[List[Any]] = None,
        label_type_json: Optional[str] = None,
    ):
        super().__init__()
        self._estimator_blob = estimator_blob
        self._feature_cols = feature_cols or []
        self._classes = classes or []
        self._label_type_json = label_type_json
        # Identifies this fitted context in executor-side caches and is
        # regenerated whenever the underlying estimator changes.
        self._context_id = uuid.uuid4().hex
        self._payload = None  # lazily created broadcast / closure payload

    @property
    def classes_(self) -> List[Any]:
        """Class labels in probability-column order."""
        return list(self._classes)

    @property
    def featureCols(self) -> List[str]:
        return list(self._feature_cols)

    def estimator(self):
        """Deserialize and return the underlying fitted ``tabicl.TabICLClassifier``.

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

    def _transform(self, dataset: DataFrame) -> DataFrame:
        feature_cols = self._feature_cols
        missing = [c for c in feature_cols if c not in dataset.columns]
        if missing:
            raise ValueError(f"Feature columns {missing} not found in DataFrame")

        pred_col = self.getPredictionCol()
        proba_col = self.getProbabilityCol()
        for c in (pred_col, proba_col):
            if c in dataset.columns:
                raise ValueError(f"Output column '{c}' already exists in the DataFrame")

        label_type = _parse_datatype_json_string(self._label_type_json)
        pred_np_dtype = _spark_type_to_numpy(label_type)

        dataset = _cast_decimals(dataset, feature_cols)
        out_schema = StructType(
            dataset.schema.fields
            + [
                StructField(pred_col, label_type, nullable=True),
                StructField(proba_col, ArrayType(DoubleType()), nullable=True),
            ]
        )

        payload = self._get_payload(dataset)
        context_id = self._context_id

        kind, ref = payload

        def predict_partition(iterator):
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
            classes = np.asarray(estimator.classes_)

            for pdf in iterator:
                res = pdf.copy()
                if len(pdf) == 0:
                    res[pred_col] = []
                    res[proba_col] = []
                    yield res
                    continue
                features = _normalize_pandas(pdf[feature_cols], feature_cols)
                proba = estimator.predict_proba(features)
                pred = classes[np.argmax(proba, axis=1)]
                if pred_np_dtype is not None:
                    pred = pred.astype(pred_np_dtype)
                res[pred_col] = pred
                res[proba_col] = [row.tolist() for row in proba.astype("float64")]
                yield res

        return dataset.mapInPandas(predict_partition, schema=out_schema)

    # ---- persistence -----------------------------------------------------

    def write(self) -> MLWriter:
        return _TabICLModelWriter(self)

    @classmethod
    def read(cls) -> MLReader:
        return _TabICLModelReader()

    @classmethod
    def load(cls, path: str) -> "TabICLClassificationModel":
        return cls.read().load(path)


class _TabICLModelWriter(MLWriter):
    """Connect-safe writer: metadata and pickle chunks are written with
    DataFrame APIs only (the stock DefaultParamsWriter needs an RDD, which
    Spark Connect / Databricks serverless does not expose)."""

    def __init__(self, instance: TabICLClassificationModel):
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
            "classes": model._classes,
            "labelTypeJson": model._label_type_json,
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


def _register_zero_install_pickling() -> None:
    """Ship this module by value inside Spark task closures.

    By default cloudpickle serializes functions from installed modules by
    reference, which would require ``tabicl_spark`` to be pip-installed on
    every executor. Registering the module for by-value pickling lets the
    package be used straight from a repo clone / Databricks Git folder with
    only a driver-side ``sys.path`` entry — executors receive the code inside
    the task itself. (The ``tabicl`` package itself must still be installed on
    the cluster; it contains torch and cannot travel in a pickle.)
    """
    import importlib
    import sys

    mod = sys.modules[__name__]
    for cloudpickle_module in ("pyspark.cloudpickle", "cloudpickle"):
        try:
            cp = importlib.import_module(cloudpickle_module)
            cp.register_pickle_by_value(mod)
        except Exception:
            continue


_register_zero_install_pickling()


class _TabICLModelReader(MLReader):
    def load(self, path: str) -> TabICLClassificationModel:
        spark = _active_session()
        metadata = json.loads(spark.read.text(path + "/metadata").collect()[0].value)

        rows = spark.read.parquet(path + "/estimator").collect()
        blob = b"".join(bytes(r.data) for r in sorted(rows, key=lambda r: r.chunk_id))

        model = TabICLClassificationModel(
            estimator_blob=blob,
            feature_cols=list(metadata["featureCols"]),
            classes=list(metadata["classes"]),
            label_type_json=metadata["labelTypeJson"],
        )
        model._resetUid(metadata["uid"])
        for name, value in metadata["paramMap"].items():
            model._set(**{name: value})
        return model
