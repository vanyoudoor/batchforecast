"""Project entry point for batch time series forecasting and selection."""

from batchforecast_baselines import CrostonClassic, CrostonSBA, Naive, SeasonalNaive, TSB, WindowAverage

from .api import (
    BacktestResult,
    ForecastResult,
    InvalidDataError,
    SelectForecastResult,
    backtest,
    forecast,
    select_forecast,
)
from ._batch import EntityFailure, SelectForecastBatchResult, select_forecast_batch
from ._session import SelectForecastSession
from ._errors import friendly_errors
from ._forecaster import Evaluation, Forecaster, ForecastError, Prediction, Selection

# Preserve the legacy star-import namespace. Import Forecaster and its types explicitly.
__all__ = [
    "BacktestResult",
    "CrostonClassic",
    "CrostonSBA",
    "EntityFailure",
    "ForecastResult",
    "InvalidDataError",
    "Naive",
    "SeasonalNaive",
    "SelectForecastBatchResult",
    "SelectForecastResult",
    "SelectForecastSession",
    "TSB",
    "WindowAverage",
    "backtest",
    "forecast",
    "select_forecast",
    "select_forecast_batch",
]


_UNAVAILABLE_MODELS = {
    "AutoARIMA": (
        "AutoARIMA is not available in this release of batchforecast "
        "(optional native extension packages are not included)."
    ),
    "AutoETS": (
        "AutoETS is not available in this release of batchforecast "
        "(optional native extension packages are not included)."
    ),
}


def __getattr__(name: str):
    if message := _UNAVAILABLE_MODELS.get(name):
        raise ImportError(message)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
