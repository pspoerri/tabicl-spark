"""TabICL for (Py)Spark: DataFrame-native tabular foundation-model prediction."""

from tabicl_spark.classifier import TabICLClassificationModel, TabICLClassifier
from tabicl_spark.regressor import TabICLRegressionModel, TabICLRegressor

__all__ = [
    "TabICLClassifier",
    "TabICLClassificationModel",
    "TabICLRegressor",
    "TabICLRegressionModel",
]
__version__ = "0.2.0"
