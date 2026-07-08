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
import sys
from typing import Any, List, Optional

import numpy as np

from pyspark.ml import Estimator
from pyspark.ml.param import Param, Params, TypeConverters
from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable
from pyspark.sql import DataFrame
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    StructField,
    StructType,
    _parse_datatype_json_string,
)

from tabicl_spark.base import (
    TabICLBaseModel,
    TabICLSharedParams,
    _load_worker_estimator,
    _normalize_pandas,
    collect_training_pandas,
    register_module_by_value,
    serialize_fitted,
)

__all__ = ["TabICLClassifier", "TabICLClassificationModel"]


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


class _TabICLClassifierParams(TabICLSharedParams):
    probabilityCol = Param(
        Params._dummy(), "probabilityCol",
        "output column with per-class probabilities (array<double>, ordered by classes)",
        typeConverter=TypeConverters.toString,
    )

    def getProbabilityCol(self) -> str:
        return self.getOrDefault(self.probabilityCol)

    def setProbabilityCol(self, value: str):
        return self._set(probabilityCol=value)


class TabICLClassifier(Estimator, _TabICLClassifierParams, DefaultParamsReadable, DefaultParamsWritable):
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

    def _fit(self, dataset: DataFrame) -> "TabICLClassificationModel":
        from tabicl import TabICLClassifier as SkTabICLClassifier

        pdf, feature_cols, label_type = collect_training_pandas(self, dataset)

        estimator = SkTabICLClassifier(**self.getTabiclParams())
        estimator.fit(pdf[feature_cols], pdf[self.getLabelCol()])

        blob = serialize_fitted(estimator, self.getEmbedModelWeights())
        model = TabICLClassificationModel(
            estimator_blob=blob,
            feature_cols=list(feature_cols),
            classes=[c.item() if hasattr(c, "item") else c for c in estimator.classes_],
            label_type_json=label_type.json(),
        )
        model._resetUid(self.uid)
        self._copyValues(model)
        return model


class TabICLClassificationModel(TabICLBaseModel, _TabICLClassifierParams):
    """Fitted TabICL classifier. ``transform`` appends prediction and probability columns."""

    def __init__(
        self,
        estimator_blob: Optional[bytes] = None,
        feature_cols: Optional[List[str]] = None,
        classes: Optional[List[Any]] = None,
        label_type_json: Optional[str] = None,
    ):
        super().__init__(estimator_blob=estimator_blob, feature_cols=feature_cols)
        self._classes = classes or []
        self._label_type_json = label_type_json

    @property
    def classes_(self) -> List[Any]:
        """Class labels in probability-column order."""
        return list(self._classes)

    def _extra_metadata(self):
        return {"classes": self._classes, "labelTypeJson": self._label_type_json}

    def _restore_extra_metadata(self, extra):
        self._classes = list(extra["classes"])
        self._label_type_json = extra["labelTypeJson"]

    def _transform(self, dataset: DataFrame) -> DataFrame:
        pred_col = self.getPredictionCol()
        proba_col = self.getProbabilityCol()
        dataset = self._validate_transform_input(dataset, [pred_col, proba_col])

        feature_cols = self._feature_cols
        label_type = _parse_datatype_json_string(self._label_type_json)
        pred_np_dtype = _spark_type_to_numpy(label_type)

        out_schema = StructType(
            dataset.schema.fields
            + [
                StructField(pred_col, label_type, nullable=True),
                StructField(proba_col, ArrayType(DoubleType()), nullable=True),
            ]
        )

        kind, ref = self._get_payload(dataset)
        context_id = self._context_id

        def predict_partition(iterator):
            estimator = _load_worker_estimator(context_id, kind, ref)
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


register_module_by_value(sys.modules[__name__])
