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


def __getattr__(name: str):
    if name == "AutoARIMA":
        try:
            from batchforecast_arima import AutoARIMA
        except ModuleNotFoundError as exc:
            if exc.name == "batchforecast_arima":
                raise ImportError(
                    "AutoARIMA requires optional package batchforecast-arima; install it with "
                    "`batchforecast[arima]` (local 0.5.0rc1 preparation; not published yet)."
                ) from exc
            raise
        return AutoARIMA
    if name == "AutoETS":
        try:
            from batchforecast_ets import AutoETS
        except ModuleNotFoundError as exc:
            if exc.name == "batchforecast_ets":
                raise ImportError(
                    "AutoETS requires optional package batchforecast-ets; install it with "
                    "`batchforecast[ets]` (local 0.5.0rc1 preparation; not published yet)."
                ) from exc
            raise
        return AutoETS
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
