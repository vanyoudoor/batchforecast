"""Advanced forecasting, backtesting, selection, and session APIs."""

from ._batch import EntityFailure
from ._errors import friendly_errors
from ._forecaster import (
    CacheReport,
    CalibrationMeta,
    Evaluation,
    ForecastError,
    Forecaster,
    LevelRank,
    Prediction,
    Selection,
)

__all__ = [
    "CacheReport",
    "CalibrationMeta",
    "EntityFailure",
    "Evaluation",
    "ForecastError",
    "Forecaster",
    "LevelRank",
    "Prediction",
    "Selection",
    "friendly_errors",
]
