"""Forecast batch prechecks, shared origin execution, evaluation and output tables."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from importlib.util import find_spec
from math import fsum
from typing import Any

import numpy as np
import pandas as pd
import batchforecast_series_plan
from batchforecast_series_plan import (
    EntityBacktestPlan,
    FutureHorizon,
    PreparedSeries,
    WindowBounds,
    plan_future,
    validate_freq,
    window_span,
)
from batchforecast_calibration import calibrate_intervals
import batchforecast_eval

from ._input import InvalidDataError, _prepare_input, _validate_unique_id
from ._models import _Candidate, _resolve_candidate

_Bounds = Mapping[int, Sequence[float] | np.ndarray]
_RESERVED_MODEL_NAMES = frozenset(
    {"unique_id", "ds", "cutoff", "step", "y", "model", "n", "mae", "selected", "y_hat"}
)


@dataclass(frozen=True)
class ForecastResult:
    """Outputs of ``forecast(..., levels=...)``: future point forecasts and native intervals."""

    future: pd.DataFrame
    future_intervals: pd.DataFrame | None = None


@dataclass(frozen=True)
class BacktestResult:
    """Outputs of ``backtest()``: per-window history, scores, and optional native intervals."""

    history: pd.DataFrame
    scores: pd.DataFrame
    history_intervals: pd.DataFrame | None = None


@dataclass(frozen=True)
class SelectForecastResult:
    """Outputs of ``select_forecast()``: history, scores, future, selected, and optional intervals."""

    history: pd.DataFrame
    scores: pd.DataFrame
    future: pd.DataFrame
    selected: pd.DataFrame
    history_intervals: pd.DataFrame | None = None
    future_intervals: pd.DataFrame | None = None
    selected_intervals: pd.DataFrame | None = None


@dataclass(frozen=True, kw_only=True)
class _Summarized(SelectForecastResult):
    summary: pd.DataFrame
    diagnostics: pd.DataFrame | None = None


class _InvalidOption(ValueError):
    code = "invalid_option"

    def __init__(self, parameter: str, message: str, **context: object):
        super().__init__(message)
        self.context = {"parameter": parameter, **context}


def _is_integer(value: object) -> bool:
    # np.timedelta64 is an np.integer, and ns durations even support int().
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))


def _validate_positive_int(value: int, name: str) -> int:
    if not _is_integer(value) or int(value) <= 0:
        raise _InvalidOption(name, f"{name} must be a positive integer")
    return int(value)


def _validate_metric(metric: str) -> str:
    if not isinstance(metric, str) or metric not in ("mae", "mse"):
        raise _InvalidOption("metric", "metric must be 'mae' or 'mse'")
    return "mse" if metric == "mse" else "mae"


def _validate_include_diagnostics(value: object) -> bool:
    if not isinstance(value, bool):
        raise _InvalidOption("include_diagnostics", "include_diagnostics must be a bool")
    return value


def _validate_levels(levels: Sequence[int] | None) -> tuple[int, ...] | None:
    if levels is None:
        return None
    if isinstance(levels, (str, bytes, bytearray)) or not (
        isinstance(levels, Sequence) or (isinstance(levels, np.ndarray) and levels.ndim == 1)
    ):
        raise _InvalidOption("levels", "levels must be a non-empty sequence of integers in 1..99")
    seen: set[int] = set()
    try:
        for lv in levels:
            if not _is_integer(lv) or not 1 <= int(lv) <= 99:
                raise _InvalidOption("levels", "each level must be an integer in 1..99")
            iv = int(lv)
            if iv in seen:
                raise _InvalidOption("levels", f"levels must not contain duplicates, got duplicate {iv}")
            seen.add(iv)
    except _InvalidOption:
        raise
    except (TypeError, ValueError, NotImplementedError, OverflowError) as exc:
        # Some sequences (e.g. multidimensional memoryviews) cannot yield scalars.
        raise _InvalidOption("levels", "levels must be a readable sequence of integers") from exc
    if not seen:
        raise _InvalidOption("levels", "levels must be non-empty")
    return tuple(sorted(seen))


def _validate_calibration_windows(
    calibration_windows: int | None,
    levels: tuple[int, ...] | None,
) -> int | None:
    if calibration_windows is None:
        return None
    if not _is_integer(calibration_windows) or int(calibration_windows) < 2:
        raise _InvalidOption("calibration_windows", "calibration_windows must be an integer >= 2")
    if levels is None:
        raise _InvalidOption("calibration_windows", "calibration_windows requires levels to be specified")
    return int(calibration_windows)


def _validate_native_support(
    model_items: tuple[_Candidate, ...],
    levels: tuple[int, ...] | None,
    calibration_windows: int | None,
) -> None:
    if levels is None or calibration_windows is not None:
        return
    for candidate in model_items:
        if not candidate.supports_native:
            raise _InvalidOption(
                "levels",
                f"model {candidate.name!r} does not support native prediction intervals; "
                "omit levels or specify calibration_windows>=2",
                model=candidate.name,
            )


def _calibration_span(horizon: int, count: int | None) -> int:
    if count is None:
        return 0
    return window_span(h=horizon, n_windows=count, step_size=horizon)


def _calibration_plan(
    length: int, horizon: int, count: int | None
) -> tuple[WindowBounds, ...] | None:
    if count is None:
        return None
    return batchforecast_series_plan.plan_windows(length, h=horizon, n_windows=count, step_size=horizon)


class _ComputationFailed(RuntimeError):
    code = "computation_failed"

    def __init__(self, entity_id, model, stage, *, cutoff=None, outer_cutoff=None, target=None):
        self.context = dict(entity_id=entity_id, model=model, stage=stage)
        message = f"{stage} failed for entity {entity_id!r}, model {model!r}"
        if cutoff is not None:
            self.context["cutoff"] = cutoff
            message += f" at {cutoff}"
        if outer_cutoff is not None:
            self.context["outer_cutoff"] = outer_cutoff
        if target is not None:
            self.context["target"] = target
            message += f" for target {target}"
        super().__init__(message)


def _time_at(times: np.ndarray, index: int) -> int | np.datetime64:
    t = times[index]
    return int(t) if isinstance(t, np.integer) else t


@contextmanager
def _computation(entity_id, model, cutoff, stage, *, outer_cutoff=None) -> Iterator[None]:
    # Check the returned values explicitly, independent of the caller's warning policy.
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            yield
    except MemoryError:
        raise
    except Exception as exc:
        raise _ComputationFailed(
            entity_id, model, stage, cutoff=cutoff, outer_cutoff=outer_cutoff
        ) from exc


def _check_finite(values: Sequence[float] | np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise FloatingPointError("non-finite computation result")


def _check_bounds(lower: _Bounds, upper: _Bounds, levels: tuple[int, ...]) -> None:
    for level in levels:
        _check_finite(lower[level])
        _check_finite(upper[level])


def _compute_calibrated_intervals(
    entity_id: Any,
    visible_times: np.ndarray,
    visible_y: np.ndarray,
    point_forecast: np.ndarray,
    candidate: _Candidate,
    horizon: int,
    levels: tuple[int, ...],
    windows: tuple[WindowBounds, ...],
) -> tuple[_Bounds, _Bounds]:
    outer = _time_at(visible_times, -1)
    abs_errors = np.empty((len(windows), horizon), dtype=np.float64)
    for row_idx, win in enumerate(windows):
        inner_y = visible_y[: win.train_end]
        inner_actual = visible_y[win.target_start : win.target_end]
        cutoff = _time_at(visible_times, win.train_end - 1)
        with _computation(entity_id, candidate.name, cutoff, "inner_point", outer_cutoff=outer):
            inner_preds, _, _ = candidate.predict(inner_y, horizon, levels=None)
            _check_finite(inner_preds)
        with _computation(entity_id, candidate.name, cutoff, "absolute_error", outer_cutoff=outer):
            abs_errors[row_idx] = np.abs(inner_actual - inner_preds)
            _check_finite(abs_errors[row_idx])
    with _computation(entity_id, candidate.name, outer, "calibration"):
        calibrated = calibrate_intervals(point_forecast, abs_errors, levels)
        _check_bounds(calibrated.lower, calibrated.upper, levels)
    return calibrated.lower, calibrated.upper


def _iter_origin(
    entity_id: Any,
    visible_times: np.ndarray,
    visible_y: np.ndarray,
    model_items: tuple[_Candidate, ...],
    horizon: int,
    levels: tuple[int, ...] | None,
    calibration_windows: int | None,
    *,
    diagnostics: list[tuple[str, str, float]] | None = None,
) -> Iterator[tuple[str, np.ndarray, _Bounds | None, _Bounds | None]]:
    """Finish one candidate at a time using only the history visible at this origin."""
    cutoff = _time_at(visible_times, -1)
    inner = _calibration_plan(len(visible_y), horizon, calibration_windows)
    native_levels = levels if inner is None else None
    stage = "native" if native_levels is not None else "point"
    for candidate in model_items:
        diag: tuple[str, float] | None = None
        with _computation(entity_id, candidate.name, cutoff, stage):
            if diagnostics is None:
                preds, lo, hi = candidate.predict(visible_y, horizon, levels=native_levels)
            else:
                preds, lo, hi, diag = candidate.predict_with_diagnostic(
                    visible_y, horizon, levels=native_levels
                )
            _check_finite(preds)
            if native_levels is not None:
                assert lo is not None and hi is not None
                _check_bounds(lo, hi, native_levels)
        if diagnostics is not None and diag is not None:
            diagnostics.append((candidate.name, diag[0], diag[1]))
        if inner is not None:
            assert levels is not None
            lo, hi = _compute_calibrated_intervals(
                entity_id, visible_times, visible_y, preds, candidate, horizon, levels, inner
            )
        yield candidate.name, preds, lo, hi


def _has_module(name: str) -> bool:
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _unsupported_spec_message(name: str, spec: Any, *, index: int | None = None) -> str:
    loc = f" at index {index}" if index is not None else ""
    spec_type = type(spec).__name__
    package = type(spec).__module__.partition(".")[0]
    if spec_type == "AutoARIMA":
        if package in ("ts_arima", "ts_ets"):
            return (
                f"unsupported model spec for {name!r}{loc}; "
                f"legacy module {package!r} is not supported; "
                "use batchforecast_arima via `batchforecast[arima]`"
            )
        if package == "batchforecast_arima" and not _has_module("batchforecast_arima"):
            return (
                f"unsupported model spec for {name!r}{loc}; "
                "AutoARIMA requires optional package batchforecast-arima "
                "(install with `batchforecast[arima]`)"
            )
        return (
            f"unsupported model spec for {name!r}{loc}; "
            "only AutoARIMA instances from the installed batchforecast-arima package are supported"
        )
    if spec_type == "AutoETS":
        if package in ("ts_ets", "ts_arima"):
            return (
                f"unsupported model spec for {name!r}{loc}; "
                f"legacy module {package!r} is not supported; "
                "use batchforecast_ets via `batchforecast[ets]`"
            )
        if package == "batchforecast_ets" and not _has_module("batchforecast_ets"):
            return (
                f"unsupported model spec for {name!r}{loc}; "
                "AutoETS requires optional package batchforecast-ets "
                "(install with `batchforecast[ets]`)"
            )
        return (
            f"unsupported model spec for {name!r}{loc}; "
            "only AutoETS instances from the installed batchforecast-ets package are supported"
        )
    if index is not None:
        return f"unsupported model spec for {name!r}{loc}; only built-in model instances are supported"
    return f"unsupported model spec for {name!r}"


def _validate_models(models: Mapping[str, Any]) -> tuple[_Candidate, ...]:
    if not isinstance(models, dict) or len(models) == 0:
        raise _InvalidOption("models", "models must be a non-empty dict")
    validated: list[_Candidate] = []
    for name, spec in models.items():
        if not isinstance(name, str) or len(name) == 0:
            raise _InvalidOption("models", "model name must be a non-empty string", model=name)
        if name in _RESERVED_MODEL_NAMES:
            raise _InvalidOption(
                "models",
                f"model name {name!r} conflicts with reserved output column; "
                f"reserved names are {sorted(_RESERVED_MODEL_NAMES)}",
                model=name,
            )
        candidate = _resolve_candidate(name, spec)
        if candidate is None:
            if isinstance(spec, type):
                raise _InvalidOption(
                    "models",
                    f"model spec for {name!r} is a class ({spec.__name__}); instantiate it (e.g. {spec.__name__}())",
                    model=name,
                )
            raise _InvalidOption("models", _unsupported_spec_message(name, spec), model=name)
        validated.append(candidate)
    return tuple(validated)


# Keep labels as lists for pandas type inference and numeric/time data as
# typed arrays. Isolated selection can now assemble tables after all entities.
_Columns = dict[str, list[Any] | np.ndarray]


def _optional_frame(columns: _Columns | None) -> pd.DataFrame | None:
    return None if columns is None else pd.DataFrame(columns)


def _diagnostics_frame(columns: _Columns | None, *, uid_dtype: Any) -> pd.DataFrame | None:
    if columns is None:
        return None
    if len(columns["unique_id"]) == 0:
        return pd.DataFrame({
            "unique_id": pd.Series([], dtype=uid_dtype),
            "model": pd.Series([], dtype="str"),
            "structure": pd.Series([], dtype="str"),
            "aicc": pd.Series([], dtype="float64"),
        })
    return pd.DataFrame(columns)


class _IntervalCollector:
    """Accumulates long-format interval rows in (point row, model order, level asc)."""

    def __init__(
        self,
        model_names: tuple[str, ...],
        levels: tuple[int, ...],
        horizon: int,
    ) -> None:
        self._model_names = model_names
        self._levels = levels
        self._horizon = horizon
        self._step_seq = np.arange(1, horizon + 1, dtype=np.int64)
        self._levels_arr = np.asarray(levels, dtype=np.int64)
        self._model_tile = [name for name in model_names for _ in range(len(levels))] * horizon
        self._entities: list[Any] = []
        self._cutoffs: list[np.ndarray] = []
        self._ds: list[np.ndarray] = []
        self._steps: list[np.ndarray] = []
        self._models: list[str] = []
        self._level_chunks: list[np.ndarray] = []
        self._lower: list[np.ndarray] = []
        self._upper: list[np.ndarray] = []

    def append_window(
        self,
        entity_id: Any,
        cutoff: Any,
        target_ds: np.ndarray,
        win_lower: Mapping[str, _Bounds],
        win_upper: Mapping[str, _Bounds],
    ) -> None:
        n_models = len(self._model_names)
        n_levels = len(self._levels)
        per_step = n_models * n_levels
        n_rows = self._horizon * per_step

        lo_cube = np.empty((self._horizon, n_models, n_levels), dtype=np.float64)
        hi_cube = np.empty((self._horizon, n_models, n_levels), dtype=np.float64)
        for m_idx, name in enumerate(self._model_names):
            lo_by_level = win_lower[name]
            hi_by_level = win_upper[name]
            for l_idx, lv in enumerate(self._levels):
                lo_cube[:, m_idx, l_idx] = lo_by_level[lv]
                hi_cube[:, m_idx, l_idx] = hi_by_level[lv]

        self._entities.extend([entity_id] * n_rows)
        self._cutoffs.append(np.repeat(cutoff, n_rows))
        self._ds.append(np.repeat(target_ds, per_step))
        self._steps.append(np.repeat(self._step_seq, per_step))
        self._models.extend(self._model_tile)
        self._level_chunks.append(np.tile(self._levels_arr, self._horizon * n_models))
        self._lower.append(lo_cube.reshape(-1))
        self._upper.append(hi_cube.reshape(-1))

    def columns(self) -> _Columns:
        return {
            "unique_id": self._entities,
            "cutoff": np.concatenate(self._cutoffs),
            "ds": np.concatenate(self._ds),
            "step": np.concatenate(self._steps),
            "model": self._models,
            "level": np.concatenate(self._level_chunks),
            "lower": np.concatenate(self._lower),
            "upper": np.concatenate(self._upper),
        }


class _InsufficientHistory(ValueError):
    code = "insufficient_history"

    def __init__(self, series: PreparedSeries, model: str, required: int, *, windowed: bool = False):
        actual = len(series.values)
        self.context = dict(entity_id=series.entity_id, model=model, required=required, actual=actual)
        try:
            minimum = str(required)
        except ValueError:  # Python's decimal digit limit; keep the exact int in context.
            minimum = "the length in context['required']"
        hint = "; reduce n_windows or add more history" if windowed else "; add more history"
        super().__init__(
            f"entity {series.entity_id!r} has length {actual}, "
            f"but model {model!r} requires at least {minimum}{hint}"
        )


def _check_history(
    prepared: tuple[PreparedSeries, ...],
    model_items: tuple[_Candidate, ...],
    *,
    horizon: int,
    calibration_windows: int | None,
    outer_span: int = 0,
    future_horizon: int | None = None,
) -> None:
    # The earliest backtest origin covers later windows, but a longer
    # future forecast may need more history for calibration.
    binding = max(model_items, key=lambda candidate: candidate.need)
    reserve = outer_span + _calibration_span(horizon, calibration_windows)
    if future_horizon is not None and future_horizon > horizon:
        reserve = max(reserve, _calibration_span(future_horizon, calibration_windows))
    required = reserve + int(binding.need)
    # Preserve batch priority: a missing outer training prefix anywhere wins
    # over an earlier entity with a nonempty but too short prefix.
    windowed = bool(outer_span)
    if outer_span:
        for series in prepared:
            if len(series.values) <= outer_span:
                raise _InsufficientHistory(series, binding.name, required, windowed=windowed)
    for series in prepared:
        if len(series.values) < required:
            raise _InsufficientHistory(series, binding.name, required, windowed=windowed)


class _NegativeObservation(ValueError):
    code = "negative_observation"

    def __init__(self, series: PreparedSeries, model: str, time: int | np.datetime64):
        self.context = dict(entity_id=series.entity_id, model=model, time=time)
        super().__init__(
            f"entity {series.entity_id!r} has negative y at {time}, "
            f"but model {model!r} requires non-negative observations"
        )


def _check_non_negative(
    prepared: tuple[PreparedSeries, ...],
    model_items: tuple[_Candidate, ...],
) -> None:
    binding = next((candidate for candidate in model_items if candidate.non_negative), None)
    if binding is None:
        return
    for series in prepared:
        neg = np.flatnonzero(series.values < 0.0)
        if len(neg):
            raise _NegativeObservation(series, binding.name, _time_at(series.times, int(neg[0])))


def _checked_backtest_plan(
    prepared: tuple[PreparedSeries, ...],
    model_items: tuple[_Candidate, ...],
    *,
    horizon: int,
    n_windows: int,
    step_size: int,
    calibration_windows: int | None,
    future_horizon: int | None = None,
) -> tuple[EntityBacktestPlan, ...]:
    _check_history(
        prepared,
        model_items,
        horizon=horizon,
        calibration_windows=calibration_windows,
        future_horizon=future_horizon,
        outer_span=window_span(h=horizon, n_windows=n_windows, step_size=step_size),
    )
    return batchforecast_series_plan.plan_backtest(prepared, h=horizon, n_windows=n_windows, step_size=step_size)


def _run_future(
    prepared: tuple[PreparedSeries, ...],
    horizons: tuple[FutureHorizon, ...],
    model_items: tuple[_Candidate, ...],
    *,
    horizon: int,
    levels: tuple[int, ...] | None = None,
    calibration_windows: int | None = None,
    winners: dict[str | int, str] | None = None,
    include_diagnostics: bool = False,
) -> tuple[_Columns, _Columns | None, _Columns | None, _Columns | None]:
    model_names = tuple(candidate.name for candidate in model_items)
    summary = None if winners is None else dict(unique_id=[], model=[], total=[])
    diag_entities: list[Any] = []
    diag_models: list[str] = []
    diag_structures: list[str] = []
    diag_aicc: list[float] = []
    entity_chunks: list[Any] = []
    ds_chunks: list[np.ndarray] = []
    pred_chunks: dict[str, list[np.ndarray]] = {name: [] for name in model_names}
    collector = _IntervalCollector(model_names, levels, horizon) if levels is not None else None

    for series, future in zip(prepared, horizons, strict=True):
        entity_chunks.extend([series.entity_id] * horizon)
        ds_chunks.append(future.future_times)
        win_lower: dict[str, _Bounds] = {}
        win_upper: dict[str, _Bounds] = {}
        entity_diags: list[tuple[str, str, float]] | None = [] if include_diagnostics else None
        for name, preds, lo, hi in _iter_origin(
            series.entity_id, series.times, series.values, model_items, horizon, levels,
            calibration_windows, diagnostics=entity_diags,
        ):
            pred_chunks[name].append(preds)
            # Finish the winner total before isolation can cache this entity.
            if winners is not None and winners[series.entity_id] == name:
                assert summary is not None
                total = _total(preds, horizon, series.entity_id, name,
                               _time_at(series.times, -1), "future_total")
                summary["unique_id"].append(series.entity_id)
                summary["model"].append(name)
                summary["total"].append(total)
            if collector is not None:
                assert lo is not None and hi is not None
                win_lower[name] = lo
                win_upper[name] = hi
        if entity_diags:
            for model_name, structure, aicc in entity_diags:
                diag_entities.append(series.entity_id)
                diag_models.append(model_name)
                diag_structures.append(structure)
                diag_aicc.append(aicc)
        if collector is not None:
            collector.append_window(
                series.entity_id,
                series.times[-1],
                future.future_times,
                win_lower,
                win_upper,
            )

    out_data: dict[str, Any] = {
        "unique_id": entity_chunks,
        "ds": np.concatenate(ds_chunks),
    }
    for name in model_names:
        out_data[name] = np.concatenate(pred_chunks[name]).astype(np.float64, copy=False)

    diagnostics: _Columns | None = None
    if include_diagnostics:
        diagnostics = {
            "unique_id": diag_entities,
            "model": diag_models,
            "structure": diag_structures,
            "aicc": np.asarray(diag_aicc, dtype=np.float64),
        }

    return out_data, collector.columns() if collector is not None else None, summary, diagnostics


def _total(values, horizon, uid, model, cutoff, stage):
    # Don't silently score a truncated forecast or let pandas skip missing data.
    if values.shape != (horizon,):
        raise ValueError("unexpected path length")
    with _computation(uid, model, cutoff, stage):
        total = fsum(values)
        if not np.isfinite(total):
            raise FloatingPointError("non-finite total")
        return total


def _evaluate_entity(
    entity_id: Any,
    sample_keys: list[Any],
    actuals: list[float],
    cand_pairs: dict[str, list[tuple[Any, float]]],
    *,
    model_names: tuple[str, ...],
    metric: str,
    window_total: bool,
) -> batchforecast_eval.SelectionResult:
    try:
        return batchforecast_eval.evaluate_and_select(
            sample_keys, actuals, cand_pairs, model_order=model_names, metric=metric
        )
    except (batchforecast_eval.NonFiniteAbsoluteError, batchforecast_eval.NonFiniteSquaredError) as exc:
        stage = ("score_squared_error" if isinstance(exc, batchforecast_eval.NonFiniteSquaredError)
                 else "score_absolute_error")
        cutoff, target = (exc.sample_key, None) if window_total else exc.sample_key
        raise _ComputationFailed(
            entity_id, exc.model, stage,
            cutoff=int(cutoff) if isinstance(cutoff, np.integer) else cutoff,
            target=int(target) if isinstance(target, np.integer) else target,
        ) from exc
    except (batchforecast_eval.MAEOverflow, batchforecast_eval.NonFiniteMAE,
            batchforecast_eval.MSEOverflow, batchforecast_eval.NonFiniteMSE) as exc:
        raise _ComputationFailed(entity_id, exc.model, f"score_{metric}") from exc


def _run_backtest(
    prepared: tuple[PreparedSeries, ...],
    plans: tuple[EntityBacktestPlan, ...],
    model_items: tuple[_Candidate, ...],
    *,
    horizon: int,
    metric: str,
    window_total: bool = False,
    levels: tuple[int, ...] | None = None,
    calibration_windows: int | None = None,
) -> tuple[_Columns, _Columns, _Columns | None]:
    model_names = tuple(candidate.name for candidate in model_items)
    step_seq = np.arange(1, horizon + 1, dtype=np.int64)
    collector = _IntervalCollector(model_names, levels, horizon) if levels is not None else None

    hist_entities: list[Any] = []
    hist_cutoffs: list[np.ndarray] = []
    hist_ds: list[np.ndarray] = []
    hist_steps: list[np.ndarray] = []
    hist_y: list[np.ndarray] = []
    hist_preds: dict[str, list[np.ndarray]] = {name: [] for name in model_names}

    score_entities: list[Any] = []
    score_models: list[str] = []
    score_n: list[int] = []
    score_values: list[float] = []
    score_selected: list[bool] = []

    for series, plan in zip(prepared, plans, strict=True):
        sample_keys: list[Any] = []
        actuals: list[float] = []
        cand_pairs: dict[str, list[tuple[Any, float]]] = {
            name: [] for name in model_names
        }

        for win in plan.windows:
            # Pass only observations visible at or before cutoff.
            visible_y = series.values[: win.train_end]
            target_y = series.values[win.target_start : win.target_end]
            target_ds = win.target_times

            hist_entities.extend([series.entity_id] * horizon)
            hist_cutoffs.append(np.repeat(win.cutoff, horizon))
            hist_ds.append(target_ds)
            hist_steps.append(step_seq)
            hist_y.append(target_y)

            if window_total:
                cutoff = _time_at(series.times, win.train_end - 1)
                sample_keys.append(cutoff)
                actuals.append(_total(target_y, horizon, series.entity_id, None, cutoff, "actual_total"))
            else:
                win_keys = [(win.cutoff, t) for t in target_ds]
                sample_keys.extend(win_keys)
                actuals.extend(target_y.tolist())

            win_lower: dict[str, _Bounds] = {}
            win_upper: dict[str, _Bounds] = {}
            for name, preds, lo, hi in _iter_origin(
                series.entity_id, series.times[: win.train_end], visible_y,
                model_items, horizon, levels, calibration_windows
            ):
                hist_preds[name].append(preds)
                if window_total:
                    total = _total(preds, horizon, series.entity_id, name, cutoff, "prediction_total")
                    cand_pairs[name].append((cutoff, total))
                else:
                    cand_pairs[name].extend(zip(win_keys, preds.tolist(), strict=True))
                if collector is not None:
                    assert lo is not None and hi is not None
                    win_lower[name] = lo
                    win_upper[name] = hi
            if collector is not None:
                collector.append_window(
                    series.entity_id,
                    win.cutoff,
                    target_ds,
                    win_lower,
                    win_upper,
                )

        selection = _evaluate_entity(
            series.entity_id, sample_keys, actuals, cand_pairs,
            model_names=model_names, metric=metric, window_total=window_total,
        )
        for item in selection.scores:
            score_entities.append(series.entity_id)
            score_models.append(item.model)
            score_n.append(item.n)
            score_values.append(getattr(item, metric))
            score_selected.append(item.selected)

    history_data: dict[str, Any] = {
        "unique_id": hist_entities,
        "cutoff": np.concatenate(hist_cutoffs),
        "ds": np.concatenate(hist_ds),
        "step": np.concatenate(hist_steps),
        "y": np.concatenate(hist_y).astype(np.float64, copy=False),
    }
    for name in model_names:
        history_data[name] = np.concatenate(hist_preds[name]).astype(np.float64, copy=False)

    scores: _Columns = {
        "unique_id": score_entities,
        "model": score_models,
        "n": np.asarray(score_n, dtype=np.int64),
        metric: np.asarray(score_values, dtype=np.float64),
        "selected": np.asarray(score_selected, dtype=bool),
    }
    return history_data, scores, collector.columns() if collector is not None else None


@dataclass(frozen=True)
class _SelectionColumns:
    history: _Columns
    scores: _Columns
    future: _Columns
    history_intervals: _Columns | None
    future_intervals: _Columns | None
    summary: _Columns | None = None
    diagnostics: _Columns | None = None


def _build_selected(future: _Columns, winners: dict[str | int, str]) -> pd.DataFrame:
    names = [winners[uid] for uid in future["unique_id"]]
    # Read the source arrays directly instead of per-cell pandas lookups.
    points = np.fromiter(
        (future[name][i] for i, name in enumerate(names)), dtype=np.float64, count=len(names)
    )
    return pd.DataFrame({
        "unique_id": future["unique_id"], "ds": future["ds"], "model": names, "y_hat": points,
    })


def _build_selected_intervals(
    intervals: pd.DataFrame, winners: dict[str | int, str],
) -> pd.DataFrame:
    mask = [
        model == winners[uid]
        for uid, model in zip(intervals["unique_id"].tolist(), intervals["model"].tolist(), strict=True)
    ]
    return intervals.loc[mask].reset_index(drop=True)


def _winners(scores: _Columns) -> dict[str | int, str]:
    # F owns tie breaking for points, intervals and totals alike.
    return {
        uid: model
        for uid, model, selected in zip(
            scores["unique_id"], scores["model"], scores["selected"], strict=True
        )
        if selected
    }


def _selection_result(data: _SelectionColumns) -> SelectForecastResult:
    winners = _winners(data.scores)
    intervals = _optional_frame(data.future_intervals)
    tables = dict(
        history=pd.DataFrame(data.history),
        scores=pd.DataFrame(data.scores),
        future=pd.DataFrame(data.future),
        selected=_build_selected(data.future, winners),
        history_intervals=_optional_frame(data.history_intervals),
        future_intervals=intervals,
        selected_intervals=_build_selected_intervals(intervals, winners) if intervals is not None else None,
    )
    if data.summary is not None:
        uid_dtype = tables["scores"]["unique_id"].dtype
        diagnostics = _diagnostics_frame(data.diagnostics, uid_dtype=uid_dtype)
        return _Summarized(**tables, summary=pd.DataFrame(data.summary), diagnostics=diagnostics)
    return SelectForecastResult(**tables)


def _calibration_spec(
    calibration_windows: int | None,
    levels: tuple[int, ...] | None,
) -> tuple[int, tuple[int, ...]] | None:
    if calibration_windows is None or levels is None:
        return None
    return (calibration_windows, levels)


def forecast(
    df: pd.DataFrame,
    *,
    models: Mapping[str, Any],
    freq: int | str,
    h: int,
    levels: Sequence[int] | None = None,
    calibration_windows: int | None = None,
) -> pd.DataFrame | ForecastResult:
    """Produce future point forecasts (and optional native or calibrated intervals) for every entity."""
    future_df, future_intervals, _, _ = _forecast(
        df, models=models, freq=freq, h=h, levels=levels,
        calibration_windows=calibration_windows, include_diagnostics=False,
    )
    if levels is None:
        return future_df
    return ForecastResult(future=future_df, future_intervals=future_intervals)


def _forecast(
    df: pd.DataFrame,
    *,
    models: Mapping[str, Any],
    freq: int | str,
    h: int,
    levels: Sequence[int] | None = None,
    calibration_windows: int | None = None,
    include_diagnostics: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, tuple[int, tuple[int, ...]] | None]:
    model_items = _validate_models(models)
    horizon = _validate_positive_int(h, "h")
    sorted_levels = _validate_levels(levels)
    cal_windows = _validate_calibration_windows(calibration_windows, sorted_levels)
    _validate_native_support(model_items, sorted_levels, cal_windows)
    norm_freq = validate_freq(freq)
    include_diag = _validate_include_diagnostics(include_diagnostics)
    prepared = _prepare_input(df, freq=norm_freq)
    horizons = plan_future(prepared, freq=norm_freq, h=horizon)
    _check_history(
        prepared,
        model_items,
        horizon=horizon,
        calibration_windows=cal_windows,
    )
    _check_non_negative(prepared, model_items)
    future, future_intervals, _, diagnostics = _run_future(
        prepared,
        horizons,
        model_items,
        horizon=horizon,
        levels=sorted_levels,
        calibration_windows=cal_windows,
        include_diagnostics=include_diag,
    )
    future_df = pd.DataFrame(future)
    diag_df = _diagnostics_frame(diagnostics, uid_dtype=future_df["unique_id"].dtype)
    return future_df, _optional_frame(future_intervals), diag_df, _calibration_spec(cal_windows, sorted_levels)


def backtest(
    df: pd.DataFrame,
    *,
    models: Mapping[str, Any],
    freq: int | str,
    h: int,
    n_windows: int,
    step_size: int = 1,
    levels: Sequence[int] | None = None,
    calibration_windows: int | None = None,
    metric: str = "mae",
) -> BacktestResult:
    """Run expanding-window historical backtest and MAE- or MSE-based model selection per entity."""
    return _backtest(df, models=models, freq=freq, h=h, n_windows=n_windows, step_size=step_size,
                     levels=levels, calibration_windows=calibration_windows, metric=metric)


def _backtest(df, *, models, freq, h, n_windows, step_size, levels, calibration_windows,
              metric, score_unit="point") -> BacktestResult:
    result, _ = _backtest_with_spec(
        df, models=models, freq=freq, h=h, n_windows=n_windows, step_size=step_size,
        levels=levels, calibration_windows=calibration_windows, metric=metric,
        score_unit=score_unit,
    )
    return result


def _backtest_with_spec(
    df, *, models, freq, h, n_windows, step_size, levels, calibration_windows,
    metric, score_unit="point",
) -> tuple[BacktestResult, tuple[int, tuple[int, ...]] | None]:
    model_items = _validate_models(models)
    horizon = _validate_positive_int(h, "h")
    metric = _validate_metric(metric)
    windows_count = _validate_positive_int(n_windows, "n_windows")
    step = _validate_positive_int(step_size, "step_size")
    sorted_levels = _validate_levels(levels)
    cal_windows = _validate_calibration_windows(calibration_windows, sorted_levels)
    _validate_native_support(model_items, sorted_levels, cal_windows)
    norm_freq = validate_freq(freq)
    prepared = _prepare_input(df, freq=norm_freq)
    plans = _checked_backtest_plan(
        prepared,
        model_items,
        horizon=horizon,
        n_windows=windows_count,
        step_size=step,
        calibration_windows=cal_windows,
    )
    _check_non_negative(prepared, model_items)
    history, scores, intervals = _run_backtest(
        prepared,
        plans,
        model_items,
        metric=metric,
        window_total=score_unit == "window_total",
        horizon=horizon,
        levels=sorted_levels,
        calibration_windows=cal_windows,
    )
    return (
        BacktestResult(pd.DataFrame(history), pd.DataFrame(scores), _optional_frame(intervals)),
        _calibration_spec(cal_windows, sorted_levels),
    )


class _CutoffMismatch(ValueError):
    code = "cutoff_mismatch"

    def __init__(self, entity_id, actual, expected):
        self.context = dict(entity_id=entity_id, actual_cutoff=actual, expected_cutoff=expected)
        super().__init__(f"entity {entity_id!r} ends at {actual}, expected {expected}")


def _validate_expected_cutoff(value, freq: int | str) -> int | pd.Timestamp | None:
    if value is None:
        return None
    if freq != 1 and (not isinstance(value, pd.Timestamp) or value.tzinfo is not None):
        if isinstance(value, str):
            raise _InvalidOption(
                "expected_cutoff",
                f"expected_cutoff must be a timezone-naive pd.Timestamp for freq={freq!r}, not str "
                "(e.g. pd.Timestamp('2026-12-27'))",
            )
        if isinstance(value, pd.Timestamp) and value.tzinfo is not None:
            raise _InvalidOption(
                "expected_cutoff",
                "expected_cutoff must be a timezone-naive pd.Timestamp (remove timezone explicitly)",
            )
        raise _InvalidOption("expected_cutoff", "expected_cutoff must be a timezone-naive pd.Timestamp")
    try:
        if freq == 1:
            if isinstance(value, (pd.Timestamp, date, np.datetime64)):
                raise _InvalidOption(
                    "expected_cutoff",
                    "freq=1 expects an integer expected_cutoff; for calendar dates use a calendar freq such as 'D'",
                )
            return batchforecast_series_plan.validate_last_time(value, freq=freq)
        batchforecast_series_plan.validate_last_time(value.asm8, freq=freq)
    except _InvalidOption:
        raise
    except (ValueError, OverflowError) as exc:
        raise _InvalidOption("expected_cutoff", f"invalid expected_cutoff for freq={freq!r}") from exc
    return value


def _cutoff_for_dtype(value: int | pd.Timestamp | None, dtype: np.dtype) -> int | np.datetime64 | None:
    if not isinstance(value, pd.Timestamp):
        return value
    # Comparing different numpy datetime units directly can silently wrap.
    unit = np.datetime_data(dtype)[0]
    try:
        return value.as_unit(unit, round_ok=False).asm8
    except (ValueError, OverflowError) as exc:
        raise _InvalidOption("expected_cutoff", f"expected_cutoff cannot be represented in {dtype}") from exc


@dataclass(frozen=True)
class _SelectionOptions:
    model_items: tuple[_Candidate, ...]
    freq: int | str
    horizon: int
    window_h: int
    metric: str
    windows_count: int
    step: int
    levels: tuple[int, ...] | None
    cal_windows: int | None
    expected_cutoff: int | pd.Timestamp | None
    expected_ids: frozenset[str | int] | None
    score_unit: str | None  # None: legacy point scoring without a future total
    include_diagnostics: bool = False


def _validate_expected_ids(values) -> frozenset[str | int] | None:
    if values is None:
        return None
    if (isinstance(values, (str, bytes, bytearray, memoryview))
            or not isinstance(values, (Sequence, pd.Index, pd.Series, np.ndarray))
            or getattr(values, "ndim", 1) != 1):
        raise _InvalidOption("expected_ids", "expected_ids must be an ordered sequence of IDs")
    # Do not let dtype inference coerce mixed IDs, booleans or int64 extremes.
    raw = list(values)
    if not raw:
        raise _InvalidOption("expected_ids", "expected_ids cannot be empty")
    try:
        ids = _validate_unique_id(pd.Series(raw, dtype=object))
    except InvalidDataError as exc:
        raise _InvalidOption("expected_ids", str(exc), position=exc.context["position"]) from exc
    roster = frozenset(ids.tolist())
    if len(roster) != len(raw):
        raise _InvalidOption("expected_ids", "expected_ids cannot contain duplicates")
    return roster


def _selection_options(
    *,
    models: Mapping[str, Any],
    freq: int | str,
    h: int,
    n_windows: int,
    step_size: int,
    levels: Sequence[int] | None,
    calibration_windows: int | None,
    backtest_h: int | None,
    metric: str,
    expected_cutoff: int | pd.Timestamp | None,
    expected_ids=None,
    score_unit=None,
    include_diagnostics: bool = False,
) -> _SelectionOptions:
    model_items = _validate_models(models)
    horizon = _validate_positive_int(h, "h")
    window_h = horizon if backtest_h is None else _validate_positive_int(backtest_h, "backtest_h")
    metric = _validate_metric(metric)
    windows_count = _validate_positive_int(n_windows, "n_windows")
    step = _validate_positive_int(step_size, "step_size")
    sorted_levels = _validate_levels(levels)
    cal_windows = _validate_calibration_windows(calibration_windows, sorted_levels)
    _validate_native_support(model_items, sorted_levels, cal_windows)
    norm_freq = validate_freq(freq)

    if score_unit == "window_total" and horizon != window_h:
        raise _InvalidOption("backtest_h", "window_total requires backtest_h == h")
    return _SelectionOptions(
        score_unit=score_unit,
        model_items=model_items, freq=norm_freq, horizon=horizon, window_h=window_h,
        metric=metric, windows_count=windows_count, step=step, levels=sorted_levels,
        cal_windows=cal_windows,
        expected_cutoff=_validate_expected_cutoff(expected_cutoff, norm_freq),
        expected_ids=_validate_expected_ids(expected_ids),
        include_diagnostics=_validate_include_diagnostics(include_diagnostics),
    )


def select_forecast(
    df: pd.DataFrame,
    *,
    models: Mapping[str, Any],
    freq: int | str,
    h: int,
    n_windows: int,
    step_size: int = 1,
    levels: Sequence[int] | None = None,
    calibration_windows: int | None = None,
    backtest_h: int | None = None,
    metric: str = "mae",
    expected_cutoff: int | pd.Timestamp | None = None,
) -> SelectForecastResult:
    """Score backtest_h steps (default h) per window and deliver h future steps."""
    options = _selection_options(
        models=models, freq=freq, h=h, n_windows=n_windows, step_size=step_size,
        levels=levels, calibration_windows=calibration_windows, backtest_h=backtest_h,
        metric=metric, expected_cutoff=expected_cutoff,
    )
    return _select_strict(df, options)


def _select_strict(df: pd.DataFrame, options: _SelectionOptions) -> SelectForecastResult:
    prepared = _prepare_input(df, freq=options.freq, expected_ids=options.expected_ids)
    cutoff = _cutoff_for_dtype(options.expected_cutoff, prepared[0].times.dtype)
    return _selection_result(_select_prepared(prepared, options, cutoff))


def _select_prepared(
    prepared: tuple[PreparedSeries, ...],
    options: _SelectionOptions,
    expected_cutoff: int | np.datetime64 | None,
) -> _SelectionColumns:
    if expected_cutoff is not None:
        for item in prepared:
            actual = _time_at(item.times, -1)
            if actual != expected_cutoff:
                raise _CutoffMismatch(item.entity_id, actual, expected_cutoff)
    # Pre-check future horizon across all entities before backtest or any model call.
    horizons = plan_future(prepared, freq=options.freq, h=options.horizon)
    plans = _checked_backtest_plan(
        prepared,
        options.model_items,
        horizon=options.window_h,
        future_horizon=options.horizon,
        n_windows=options.windows_count,
        step_size=options.step,
        calibration_windows=options.cal_windows,
    )
    _check_non_negative(prepared, options.model_items)
    history, scores, history_intervals = _run_backtest(
        prepared,
        plans,
        options.model_items,
        metric=options.metric,
        window_total=options.score_unit == "window_total",
        horizon=options.window_h,
        levels=options.levels,
        calibration_windows=options.cal_windows,
    )
    future, future_intervals, summary, diagnostics = _run_future(
        prepared,
        horizons,
        options.model_items,
        horizon=options.horizon,
        levels=options.levels,
        calibration_windows=options.cal_windows,
        winners=_winners(scores) if options.score_unit is not None else None,
        include_diagnostics=options.include_diagnostics,
    )
    return _SelectionColumns(
        history, scores, future, history_intervals, future_intervals, summary, diagnostics
    )
