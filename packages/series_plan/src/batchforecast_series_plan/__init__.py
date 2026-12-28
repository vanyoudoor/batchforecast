"""Module A: series preparation and horizon/backtest planning (standalone, no pandas)."""

from .prep import (
    BacktestWindow,
    EntityBacktestPlan,
    FutureHorizon,
    PreparedSeries,
    SeriesPlanError,
    WindowBounds,
    make_future_times,
    normalize_int_times,
    plan_backtest,
    plan_future,
    plan_windows,
    prepare_series,
    validate_freq,
    validate_last_time,
    window_span,
)

__all__ = [
    "BacktestWindow",
    "EntityBacktestPlan",
    "FutureHorizon",
    "PreparedSeries",
    "SeriesPlanError",
    "WindowBounds",
    "make_future_times",
    "normalize_int_times",
    "plan_backtest",
    "plan_future",
    "plan_windows",
    "prepare_series",
    "validate_freq",
    "validate_last_time",
    "window_span",
]
