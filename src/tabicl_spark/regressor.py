"""Spark ML Estimator/Model wrapping ``tabicl.TabICLRegressor``.

Same architecture as the classifier (see ``classifier.py``): ``fit`` collects
the bounded training context to the driver, ``transform`` scores partitions in
parallel via ``mapInPandas`` with the official tabicl package on the
executors. Serverless-compatible throughout.

TabICL regression predicts a full conditional distribution internally, so the
model can emit point predictions (mean or median) and, optionally, arbitrary
quantiles in one pass.
"""

from __future__ import annotations

import json
import sys
from typing import Any, List, Optional

from pyspark.ml import Estimator
from pyspark.ml.param import Param, Params, TypeConverters
from pyspark.ml.util import DefaultParamsReadable, DefaultParamsWritable
from pyspark.sql import DataFrame
from pyspark.sql.types import ArrayType, DoubleType, StructField, StructType

from tabicl_spark.base import (
    TabICLBaseModel,
    TabICLSharedParams,
    _load_worker_estimator,
    _normalize_pandas,
    collect_training_pandas,
    register_module_by_value,
    serialize_fitted,
)

__all__ = ["TabICLRegressor", "TabICLRegressionModel"]

_OUTPUT_TYPES = ("mean", "median")


class _TabICLRegressorParams(TabICLSharedParams):
    outputType = Param(
        Params._dummy(), "outputType",
        "point prediction to emit: 'mean' or 'median' of the predicted distribution",
        typeConverter=TypeConverters.toString,
    )
    quantiles = Param(
        Params._dummy(), "quantiles",
        "probability levels in (0, 1); when non-empty, transform adds quantilesCol "
        "with the predicted quantiles (array<double>, same order)",
        typeConverter=TypeConverters.toListFloat,
    )
    quantilesCol = Param(
        Params._dummy(), "quantilesCol",
        "output column for predicted quantiles (only added when quantiles is non-empty)",
        typeConverter=TypeConverters.toString,
    )

    def getOutputType(self) -> str:
        return self.getOrDefault(self.outputType)

    def getQuantiles(self) -> List[float]:
        return self.getOrDefault(self.quantiles)

    def getQuantilesCol(self) -> str:
        return self.getOrDefault(self.quantilesCol)

    def setOutputType(self, value: str):
        return self._set(outputType=value)

    def setQuantiles(self, value: List[float]):
        return self._set(quantiles=value)

    def setQuantilesCol(self, value: str):
        return self._set(quantilesCol=value)


class TabICLRegressor(Estimator, _TabICLRegressorParams, DefaultParamsReadable, DefaultParamsWritable):
    """Spark ML estimator for TabICL regression on DataFrames.

    Feature columns may be numeric, string, or boolean (handled natively by
    tabicl, including NaN/null values); the label column must be numeric.

    Any keyword argument accepted by ``tabicl.TabICLRegressor`` passes
    through, e.g.::

        reg = TabICLRegressor(
            labelCol="price",
            quantiles=[0.1, 0.5, 0.9],   # optional prediction intervals
            n_estimators=8,              # tabicl kwarg
            device="cuda",               # tabicl kwarg
        )
        model = reg.fit(train_df)
        scored = model.transform(test_df)
        # scored has 'prediction' (double) and 'quantiles' (array<double>)

    Notes
    -----
    - ``fit`` collects at most ``maxTrainRows`` rows to the driver; the
      training set is the in-context learning context.
    - The first ``fit`` downloads the ~110 MB regressor checkpoint
      (``tabicl-regressor-v2-20260212.ckpt``) from Hugging Face unless
      ``model_path`` points to a local/shared file.
    """

    def __init__(
        self,
        labelCol: str = "label",
        featuresCols: Optional[List[str]] = None,
        predictionCol: str = "prediction",
        outputType: str = "mean",
        quantiles: Optional[List[float]] = None,
        quantilesCol: str = "quantiles",
        maxTrainRows: int = 100_000,
        embedModelWeights: bool = True,
        **tabicl_params: Any,
    ):
        super().__init__()
        if outputType not in _OUTPUT_TYPES:
            raise ValueError(f"outputType must be one of {_OUTPUT_TYPES}, got '{outputType}'")
        if quantiles and not all(0.0 < q < 1.0 for q in quantiles):
            raise ValueError(f"quantiles must be probability levels in (0, 1), got {quantiles}")
        self._setDefault(
            labelCol="label",
            featuresCols=[],
            predictionCol="prediction",
            outputType="mean",
            quantiles=[],
            quantilesCol="quantiles",
            maxTrainRows=100_000,
            embedModelWeights=True,
            tabiclParamsJson="{}",
        )
        self._set(
            labelCol=labelCol,
            featuresCols=featuresCols or [],
            predictionCol=predictionCol,
            outputType=outputType,
            quantiles=list(quantiles or []),
            quantilesCol=quantilesCol,
            maxTrainRows=maxTrainRows,
            embedModelWeights=embedModelWeights,
            tabiclParamsJson=json.dumps(dict(tabicl_params)),
        )

    def _fit(self, dataset: DataFrame) -> "TabICLRegressionModel":
        import pandas as pd

        from tabicl import TabICLRegressor as SkTabICLRegressor

        pdf, feature_cols, label_type = collect_training_pandas(self, dataset)

        label = pdf[self.getLabelCol()]
        if not pd.api.types.is_numeric_dtype(label):
            raise ValueError(
                f"Label column '{self.getLabelCol()}' must be numeric for regression, "
                f"got Spark type {label_type.simpleString()}"
            )

        estimator = SkTabICLRegressor(**self.getTabiclParams())
        estimator.fit(pdf[feature_cols], label.astype("float64"))

        blob = serialize_fitted(estimator, self.getEmbedModelWeights())
        model = TabICLRegressionModel(estimator_blob=blob, feature_cols=list(feature_cols))
        model._resetUid(self.uid)
        self._copyValues(model)
        return model


class TabICLRegressionModel(TabICLBaseModel, _TabICLRegressorParams):
    """Fitted TabICL regressor.

    ``transform`` appends ``predictionCol`` (double) and, when the
    ``quantiles`` param is non-empty, ``quantilesCol`` (array<double> ordered
    like the requested levels).
    """

    def _transform(self, dataset: DataFrame) -> DataFrame:
        pred_col = self.getPredictionCol()
        output_type = self.getOutputType()
        alphas = list(self.getQuantiles())
        quant_col = self.getQuantilesCol() if alphas else None

        out_cols = [pred_col] + ([quant_col] if quant_col else [])
        dataset = self._validate_transform_input(dataset, out_cols)

        feature_cols = self._feature_cols
        new_fields = [StructField(pred_col, DoubleType(), nullable=True)]
        if quant_col:
            new_fields.append(StructField(quant_col, ArrayType(DoubleType()), nullable=True))
        out_schema = StructType(dataset.schema.fields + new_fields)

        kind, ref = self._get_payload(dataset)
        context_id = self._context_id

        def predict_partition(iterator):
            estimator = _load_worker_estimator(context_id, kind, ref)

            for pdf in iterator:
                res = pdf.copy()
                if len(pdf) == 0:
                    res[pred_col] = []
                    if quant_col:
                        res[quant_col] = []
                    yield res
                    continue
                features = _normalize_pandas(pdf[feature_cols], feature_cols)
                if quant_col:
                    out = estimator.predict(
                        features, output_type=[output_type, "quantiles"], alphas=alphas
                    )
                    point, quants = out[output_type], out["quantiles"]
                    res[quant_col] = [row.tolist() for row in quants.astype("float64")]
                else:
                    point = estimator.predict(features, output_type=output_type)
                res[pred_col] = point.astype("float64")
                yield res

        return dataset.mapInPandas(predict_partition, schema=out_schema)


register_module_by_value(sys.modules[__name__])
