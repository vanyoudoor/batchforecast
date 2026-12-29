"""Internal forecast batch prechecks, shared origin execution, evaluation and unified tables."""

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
_Columns = dict[str, list[Any] | np.ndarray]


def _level_columns(levels: tuple[int, ...] | None) -> tuple[str, ...]:
    if not levels:
        return ()
    return tuple(col for lv in levels for col in (f"lower_{lv}", f"upper_{lv}"))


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


_LEGACY_PACKAGES = (
    "ts_arima",
    "ts_ets",
    "ts_theta",
    "batchforecast_arima",
    "batchforecast_ets",
    "batchforecast_theta",
)
_OPTIONAL_SPECS = {
    "AutoARIMA": "batchforecast_models.arima",
    "AutoETS": "batchforecast_models.ets",
    "AutoTheta": "batchforecast_models.theta",
}


def _unsupported_spec_message(name: str, spec: Any, *, index: int | None = None) -> str:
    loc = f" at index {index}" if index is not None else ""
    spec_type = type(spec).__name__
    module = type(spec).__module__
    package = module.partition(".")[0]
    if spec_type in _OPTIONAL_SPECS:
        target_mod = _OPTIONAL_SPECS[spec_type]
        if package in _LEGACY_PACKAGES:
            return (
                f"unsupported model spec for {name!r}{loc}; "
                f"legacy module {package!r} is not supported; "
                f"use {target_mod} via `batchforecast[models]` (batchforecast-models)"
            )
        if (module == target_mod or module.startswith(f"{target_mod}.")) and not _has_module("batchforecast_models"):
            return (
                f"unsupported model spec for {name!r}{loc}; "
                f"{spec_type} requires optional package batchforecast-models "
                "(install with `batchforecast[models]`)"
            )
        return (
            f"unsupported model spec for {name!r}{loc}; "
            f"only {spec_type} instances from the installed batchforecast-models package ({target_mod}) are supported"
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


class _InsufficientHistory(ValueError):
    code = "insufficient_history"

    def __init__(self, series: PreparedSeries, model: str, required: int, *, windowed: bool = False):
        actual = len(series.values)
        self.context = dict(entity_id=series.entity_id, model=model, required=required, actual=actual)
        try:
            minimum = str(required)
        except ValueError:  # Python's decimal digit limit; keep the exact int in context.
            minimum = "the length in context['required']"
        hint = "; reduce windows or add more history" if windowed else "; add more history"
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
    windows: int,
    step: int,
    calibration_windows: int | None,
    future_horizon: int | None = None,
) -> tuple[EntityBacktestPlan, ...]:
    _check_history(
        prepared,
        model_items,
        horizon=horizon,
        calibration_windows=calibration_windows,
        future_horizon=future_horizon,
        outer_span=window_span(h=horizon, n_windows=windows, step_size=step),
    )
    return batchforecast_series_plan.plan_backtest(prepared, h=horizon, n_windows=windows, step_size=step)


class _OriginTableBuilder:
    """Accumulates long-by-model, wide-by-level candidate or history rows.

    Row ordering: (origin, step ascending, candidate input order).
    """

    def __init__(
        self,
        model_names: tuple[str, ...],
        levels: tuple[int, ...] | None,
        horizon: int,
        *,
        include_history: bool,
    ) -> None:
        self._model_names = model_names
        self._n_models = len(model_names)
        self._levels = levels or ()
        self._horizon = horizon
        self._include_history = include_history
        self._step_block = np.repeat(np.arange(1, horizon + 1, dtype=np.int64), self._n_models)
        self._model_block = list(model_names) * horizon
        self._rows_per_origin = horizon * self._n_models

        self._entities: list[Any] = []
        self._cutoffs: list[np.ndarray] = []
        self._ds: list[np.ndarray] = []
        self._steps: list[np.ndarray] = []
        self._y: list[np.ndarray] = []
        self._models: list[str] = []
        self._forecasts: list[np.ndarray] = []
        self._lower: dict[int, list[np.ndarray]] = {lv: [] for lv in self._levels}
        self._upper: dict[int, list[np.ndarray]] = {lv: [] for lv in self._levels}

    def append_origin(
        self,
        entity_id: Any,
        target_ds: np.ndarray,
        preds_by_model: list[np.ndarray],
        lo_by_model: list[_Bounds | None],
        hi_by_model: list[_Bounds | None],
        *,
        cutoff: Any = None,
        target_y: np.ndarray | None = None,
    ) -> None:
        h = self._horizon
        m = self._n_models
        fc_mat = np.empty((h, m), dtype=np.float64)
        for m_idx, preds in enumerate(preds_by_model):
            fc_mat[:, m_idx] = preds

        self._entities.extend([entity_id] * self._rows_per_origin)
        self._ds.append(np.repeat(target_ds, m))
        self._steps.append(self._step_block)
        self._models.extend(self._model_block)
        self._forecasts.append(fc_mat.reshape(-1))

        if self._include_history:
            assert target_y is not None
            self._cutoffs.append(np.repeat(cutoff, self._rows_per_origin))
            self._y.append(np.repeat(target_y.astype(np.float64, copy=False), m))

        for lv in self._levels:
            lo_mat = np.empty((h, m), dtype=np.float64)
            hi_mat = np.empty((h, m), dtype=np.float64)
            for m_idx in range(m):
                lo = lo_by_model[m_idx]
                hi = hi_by_model[m_idx]
                assert lo is not None and hi is not None
                lo_mat[:, m_idx] = lo[lv]
                hi_mat[:, m_idx] = hi[lv]
            self._lower[lv].append(lo_mat.reshape(-1))
            self._upper[lv].append(hi_mat.reshape(-1))

    def columns(self) -> _Columns:
        if self._include_history:
            cols: _Columns = {
                "unique_id": self._entities,
                "cutoff": np.concatenate(self._cutoffs),
                "ds": np.concatenate(self._ds),
                "step": np.concatenate(self._steps),
                "y": np.concatenate(self._y),
                "model": self._models,
                "forecast": np.concatenate(self._forecasts),
            }
        else:
            cols = {
                "unique_id": self._entities,
                "ds": np.concatenate(self._ds),
                "step": np.concatenate(self._steps),
                "model": self._models,
                "forecast": np.concatenate(self._forecasts),
            }
        for lv in self._levels:
            cols[f"lower_{lv}"] = np.concatenate(self._lower[lv])
            cols[f"upper_{lv}"] = np.concatenate(self._upper[lv])
        return cols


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
) -> tuple[_Columns, _Columns | None, _Columns | None]:
    model_names = tuple(candidate.name for candidate in model_items)
    summary = None if winners is None else dict(unique_id=[], model=[], total=[])
    diag_entities: list[Any] = []
    diag_models: list[str] = []
    diag_structures: list[str] = []
    diag_aicc: list[float] = []
    builder = _OriginTableBuilder(model_names, levels, horizon, include_history=False)

    for series, future in zip(prepared, horizons, strict=True):
        preds_list: list[np.ndarray] = []
        lo_list: list[_Bounds | None] = []
        hi_list: list[_Bounds | None] = []
        entity_diags: list[tuple[str, str, float]] | None = [] if include_diagnostics else None
        for name, preds, lo, hi in _iter_origin(
            series.entity_id, series.times, series.values, model_items, horizon, levels,
            calibration_windows, diagnostics=entity_diags,
        ):
            preds_list.append(preds)
            lo_list.append(lo)
            hi_list.append(hi)
            # Finish the winner total before isolation can cache this entity.
            if winners is not None and winners[series.entity_id] == name:
                assert summary is not None
                total = _total(preds, horizon, series.entity_id, name,
                               _time_at(series.times, -1), "future_total")
                summary["unique_id"].append(series.entity_id)
                summary["model"].append(name)
                summary["total"].append(total)
        if entity_diags:
            for model_name, structure, aicc in entity_diags:
                diag_entities.append(series.entity_id)
                diag_models.append(model_name)
                diag_structures.append(structure)
                diag_aicc.append(aicc)
        builder.append_origin(series.entity_id, future.future_times, preds_list, lo_list, hi_list)

    diagnostics: _Columns | None = None
    if include_diagnostics:
        diagnostics = {
            "unique_id": diag_entities,
            "model": diag_models,
            "structure": diag_structures,
            "aicc": np.asarray(diag_aicc, dtype=np.float64),
        }

    return builder.columns(), summary, diagnostics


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
) -> tuple[_Columns, _Columns]:
    model_names = tuple(candidate.name for candidate in model_items)
    builder = _OriginTableBuilder(model_names, levels, horizon, include_history=True)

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

            if window_total:
                cutoff = _time_at(series.times, win.train_end - 1)
                sample_keys.append(cutoff)
                actuals.append(_total(target_y, horizon, series.entity_id, None, cutoff, "actual_total"))
            else:
                win_keys = [(win.cutoff, t) for t in target_ds]
                sample_keys.extend(win_keys)
                actuals.extend(target_y.tolist())

            preds_list: list[np.ndarray] = []
            lo_list: list[_Bounds | None] = []
            hi_list: list[_Bounds | None] = []
            for name, preds, lo, hi in _iter_origin(
                series.entity_id, series.times[: win.train_end], visible_y,
                model_items, horizon, levels, calibration_windows
            ):
                preds_list.append(preds)
                lo_list.append(lo)
                hi_list.append(hi)
                if window_total:
                    total = _total(preds, horizon, series.entity_id, name, cutoff, "prediction_total")
                    cand_pairs[name].append((cutoff, total))
                else:
                    cand_pairs[name].extend(zip(win_keys, preds.tolist(), strict=True))
            builder.append_origin(
                series.entity_id, target_ds, preds_list, lo_list, hi_list,
                cutoff=win.cutoff, target_y=target_y,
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

    scores: _Columns = {
        "unique_id": score_entities,
        "model": score_models,
        "n": np.asarray(score_n, dtype=np.int64),
        metric: np.asarray(score_values, dtype=np.float64),
        "selected": np.asarray(score_selected, dtype=bool),
    }
    return builder.columns(), scores


@dataclass(frozen=True)
class _SelectionColumns:
    history: _Columns
    scores: _Columns
    candidates: _Columns
    summary: _Columns
    diagnostics: _Columns | None = None


@dataclass(frozen=True)
class _SelectionTables:
    history: pd.DataFrame
    scores: pd.DataFrame
    candidates: pd.DataFrame
    forecast: pd.DataFrame
    summary: pd.DataFrame
    diagnostics: pd.DataFrame | None = None


def _winners(scores: _Columns) -> dict[str | int, str]:
    # eval owns tie breaking for points, bounds, and totals alike.
    return {
        uid: model
        for uid, model, selected in zip(
            scores["unique_id"], scores["model"], scores["selected"], strict=True
        )
        if selected
    }


def _project_forecast(
    candidates: pd.DataFrame,
    winners: dict[str | int, str],
    entity_ids: Sequence[str | int],
    model_names: tuple[str, ...],
    levels: tuple[int, ...] | None,
    horizon: int,
) -> pd.DataFrame:
    """Project winning rows from long candidates into final forecast table schema.

    Output columns: unique_id, ds, forecast[, lower_L1, upper_L1, ...], model.
    """
    lv_cols = list(_level_columns(levels))
    cols = ["unique_id", "ds", "forecast", *lv_cols, "model"]
    if not entity_ids:
        return candidates.iloc[:0][cols].reset_index(drop=True)
    n_models = len(model_names)
    model_index = {name: idx for idx, name in enumerate(model_names)}
    step_offsets = np.arange(horizon, dtype=np.int64) * n_models
    row_chunks = []
    for ent_idx, uid in enumerate(entity_ids):
        base = ent_idx * horizon * n_models + model_index[winners[uid]]
        row_chunks.append(base + step_offsets)
    positions = np.concatenate(row_chunks)
    return candidates.iloc[positions][cols].reset_index(drop=True)


def _selection_tables(
    data: _SelectionColumns,
    *,
    model_names: tuple[str, ...],
    levels: tuple[int, ...] | None,
    horizon: int,
) -> _SelectionTables:
    winners = _winners(data.scores)
    history_df = pd.DataFrame(data.history)
    scores_df = pd.DataFrame(data.scores)
    candidates_df = pd.DataFrame(data.candidates)
    summary_df = pd.DataFrame(data.summary)
    entity_ids = summary_df["unique_id"].tolist()
    forecast_df = _project_forecast(candidates_df, winners, entity_ids, model_names, levels, horizon)
    diagnostics_df = _diagnostics_frame(data.diagnostics, uid_dtype=scores_df["unique_id"].dtype)
    return _SelectionTables(
        history=history_df,
        scores=scores_df,
        candidates=candidates_df,
        forecast=forecast_df,
        summary=summary_df,
        diagnostics=diagnostics_df,
    )


def _calibration_spec(
    calibration_windows: int | None,
    levels: tuple[int, ...] | None,
) -> tuple[int, tuple[int, ...]] | None:
    if calibration_windows is None or levels is None:
        return None
    return (calibration_windows, levels)


def _forecast(
    df: pd.DataFrame,
    *,
    models: Mapping[str, Any],
    freq: int | str,
    h: int,
    levels: Sequence[int] | None = None,
    calibration_windows: int | None = None,
    include_diagnostics: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None, tuple[int, tuple[int, ...]] | None]:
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
    candidates, _, diagnostics = _run_future(
        prepared,
        horizons,
        model_items,
        horizon=horizon,
        levels=sorted_levels,
        calibration_windows=cal_windows,
        include_diagnostics=include_diag,
    )
    candidates_df = pd.DataFrame(candidates)
    diag_df = _diagnostics_frame(diagnostics, uid_dtype=candidates_df["unique_id"].dtype)
    return candidates_df, diag_df, _calibration_spec(cal_windows, sorted_levels)


def _backtest(
    df: pd.DataFrame,
    *,
    models: Mapping[str, Any],
    freq: int | str,
    h: int,
    windows: int,
    step: int,
    levels: Sequence[int] | None,
    calibration_windows: int | None,
    metric: str,
    score_unit: str = "point",
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[int, tuple[int, ...]] | None]:
    model_items = _validate_models(models)
    horizon = _validate_positive_int(h, "h")
    metric = _validate_metric(metric)
    windows_count = _validate_positive_int(windows, "windows")
    step_val = _validate_positive_int(step, "step")
    sorted_levels = _validate_levels(levels)
    cal_windows = _validate_calibration_windows(calibration_windows, sorted_levels)
    _validate_native_support(model_items, sorted_levels, cal_windows)
    norm_freq = validate_freq(freq)
    prepared = _prepare_input(df, freq=norm_freq)
    plans = _checked_backtest_plan(
        prepared,
        model_items,
        horizon=horizon,
        windows=windows_count,
        step=step_val,
        calibration_windows=cal_windows,
    )
    _check_non_negative(prepared, model_items)
    history, scores = _run_backtest(
        prepared,
        plans,
        model_items,
        metric=metric,
        window_total=score_unit == "window_total",
        horizon=horizon,
        levels=sorted_levels,
        calibration_windows=cal_windows,
    )
    return pd.DataFrame(history), pd.DataFrame(scores), _calibration_spec(cal_windows, sorted_levels)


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
    score_unit: str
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
    windows: int,
    step: int,
    levels: Sequence[int] | None,
    calibration_windows: int | None,
    backtest_h: int | None,
    metric: str,
    expected_cutoff: int | pd.Timestamp | None,
    expected_ids=None,
    score_unit: str = "point",
    include_diagnostics: bool = False,
) -> _SelectionOptions:
    model_items = _validate_models(models)
    horizon = _validate_positive_int(h, "h")
    window_h = horizon if backtest_h is None else _validate_positive_int(backtest_h, "backtest_h")
    metric = _validate_metric(metric)
    windows_count = _validate_positive_int(windows, "windows")
    step_val = _validate_positive_int(step, "step")
    sorted_levels = _validate_levels(levels)
    cal_windows = _validate_calibration_windows(calibration_windows, sorted_levels)
    _validate_native_support(model_items, sorted_levels, cal_windows)
    norm_freq = validate_freq(freq)

    if score_unit == "window_total" and horizon != window_h:
        raise _InvalidOption("backtest_h", "window_total requires backtest_h == h")
    return _SelectionOptions(
        score_unit=score_unit,
        model_items=model_items, freq=norm_freq, horizon=horizon, window_h=window_h,
        metric=metric, windows_count=windows_count, step=step_val, levels=sorted_levels,
        cal_windows=cal_windows,
        expected_cutoff=_validate_expected_cutoff(expected_cutoff, norm_freq),
        expected_ids=_validate_expected_ids(expected_ids),
        include_diagnostics=_validate_include_diagnostics(include_diagnostics),
    )


def _select_strict(df: pd.DataFrame, options: _SelectionOptions) -> _SelectionTables:
    prepared = _prepare_input(df, freq=options.freq, expected_ids=options.expected_ids)
    cutoff = _cutoff_for_dtype(options.expected_cutoff, prepared[0].times.dtype)
    cols = _select_prepared(prepared, options, cutoff)
    return _selection_tables(
        cols,
        model_names=tuple(c.name for c in options.model_items),
        levels=options.levels,
        horizon=options.horizon,
    )


def _can_reuse_windows(options: _SelectionOptions) -> bool:
    """True only for single-step, stride-1, point-only selection without diagnostics or intervals."""
    return (
        options.horizon == 1
        and options.window_h == 1
        and options.step == 1
        and options.windows_count >= 1
        and options.levels is None
        and options.cal_windows is None
        and not options.include_diagnostics
    )


def _match_single_append_prefix(
    prev_data: tuple[str, bytes, bytes],
    new_data: tuple[str, bytes, bytes],
    times_itemsize: int,
) -> bool:
    """True iff new_data strictly appends exactly one observation to bit-identical prev_data."""
    prev_dtype, prev_times_bytes, prev_values_bytes = prev_data
    new_dtype, new_times_bytes, new_values_bytes = new_data
    if new_dtype != prev_dtype:
        return False
    prev_vlen = len(prev_values_bytes)
    if prev_vlen <= 0 or len(new_values_bytes) != prev_vlen + 8:
        return False
    prev_tlen = len(prev_times_bytes)
    if len(new_times_bytes) != prev_tlen + times_itemsize:
        return False
    if prev_tlen * 8 != prev_vlen * times_itemsize:
        return False
    # Exact bit-for-bit prefix comparison preserves signed zero, subnormals, and extreme values.
    return (
        new_times_bytes[:prev_tlen] == prev_times_bytes
        and new_values_bytes[:prev_vlen] == prev_values_bytes
    )


def _extract_reused_forecasts(
    prev_result: _SelectionColumns,
    plan: EntityBacktestPlan,
    model_names: tuple[str, ...],
) -> list[np.ndarray] | None:
    """Extract W aligned per-window candidate forecast vectors if provably identical."""
    n_models = len(model_names)
    windows = plan.windows
    n_windows = len(windows)
    prev_hist = prev_result.history
    prev_cand = prev_result.candidates
    if prev_hist is None or prev_cand is None or n_windows < 1 or n_models < 1:
        return None
    hist_fc = prev_hist.get("forecast")
    hist_cutoff = prev_hist.get("cutoff")
    hist_ds = prev_hist.get("ds")
    hist_models = prev_hist.get("model")
    hist_uids = prev_hist.get("unique_id")
    cand_fc = prev_cand.get("forecast")
    cand_ds = prev_cand.get("ds")
    cand_models = prev_cand.get("model")
    cand_uids = prev_cand.get("unique_id")
    if (
        not isinstance(hist_fc, np.ndarray)
        or not isinstance(hist_cutoff, np.ndarray)
        or not isinstance(hist_ds, np.ndarray)
        or not isinstance(hist_models, list)
        or not isinstance(hist_uids, list)
        or not isinstance(cand_fc, np.ndarray)
        or not isinstance(cand_ds, np.ndarray)
        or not isinstance(cand_models, list)
        or not isinstance(cand_uids, list)
    ):
        return None
    expected_hist_len = n_windows * n_models
    if (
        hist_fc.dtype != np.float64
        or cand_fc.dtype != np.float64
        or hist_fc.shape != (expected_hist_len,)
        or hist_cutoff.shape != (expected_hist_len,)
        or hist_ds.shape != (expected_hist_len,)
        or len(hist_models) != expected_hist_len
        or len(hist_uids) != expected_hist_len
        or cand_fc.shape != (n_models,)
        or cand_ds.shape != (n_models,)
        or len(cand_models) != n_models
        or len(cand_uids) != n_models
    ):
        return None
    target_dtype = windows[0].target_times.dtype
    if hist_cutoff.dtype != target_dtype or hist_ds.dtype != target_dtype or cand_ds.dtype != target_dtype:
        return None
    expected_model_list = list(model_names)
    if cand_models != expected_model_list or hist_models != expected_model_list * n_windows:
        return None
    uid = plan.entity_id
    if any(u != uid or type(u) is not type(uid) for u in cand_uids) or any(
        u != uid or type(u) is not type(uid) for u in hist_uids
    ):
        return None
    reused: list[np.ndarray] = []
    for w_idx in range(n_windows - 1):
        prev_start = (w_idx + 1) * n_models
        prev_stop = prev_start + n_models
        win = windows[w_idx]
        if not np.all(hist_cutoff[prev_start:prev_stop] == win.cutoff):
            return None
        if not np.all(hist_ds[prev_start:prev_stop] == win.target_times[0]):
            return None
        preds = np.array(hist_fc[prev_start:prev_stop], dtype=np.float64, copy=True)
        if not np.isfinite(preds).all():
            return None
        reused.append(preds)
    # Previous future target must equal the new last backtest target; together with the
    # byte-identical prefix of length T (and new length T+1), the previous future origin
    # matches the new last backtest training prefix.
    last_win = windows[n_windows - 1]
    if not np.all(cand_ds == last_win.target_times[0]):
        return None
    last_preds = np.array(cand_fc, dtype=np.float64, copy=True)
    if not np.isfinite(last_preds).all():
        return None
    reused.append(last_preds)
    return reused


def _run_backtest_reusing_windows(
    series: PreparedSeries,
    plan: EntityBacktestPlan,
    model_items: tuple[_Candidate, ...],
    reused_preds: list[np.ndarray],
    *,
    metric: str,
    window_total: bool,
) -> tuple[_Columns, _Columns]:
    model_names = tuple(candidate.name for candidate in model_items)
    builder = _OriginTableBuilder(model_names, None, 1, include_history=True)
    sample_keys: list[Any] = []
    actuals: list[float] = []
    cand_pairs: dict[str, list[tuple[Any, float]]] = {name: [] for name in model_names}

    for win, win_preds in zip(plan.windows, reused_preds, strict=True):
        target_y = series.values[win.target_start : win.target_end]
        target_ds = win.target_times
        if window_total:
            cutoff = _time_at(series.times, win.train_end - 1)
            sample_keys.append(cutoff)
            actuals.append(_total(target_y, 1, series.entity_id, None, cutoff, "actual_total"))
        else:
            win_keys = [(win.cutoff, t) for t in target_ds]
            sample_keys.extend(win_keys)
            actuals.extend(target_y.tolist())

        preds_list: list[np.ndarray] = []
        lo_list: list[_Bounds | None] = []
        hi_list: list[_Bounds | None] = []
        for m_idx, name in enumerate(model_names):
            preds = win_preds[m_idx : m_idx + 1]
            preds_list.append(preds)
            lo_list.append(None)
            hi_list.append(None)
            if window_total:
                total = _total(preds, 1, series.entity_id, name, cutoff, "prediction_total")
                cand_pairs[name].append((cutoff, total))
            else:
                cand_pairs[name].extend(zip(win_keys, preds.tolist(), strict=True))
        builder.append_origin(
            series.entity_id, target_ds, preds_list, lo_list, hi_list,
            cutoff=win.cutoff, target_y=target_y,
        )

    selection = _evaluate_entity(
        series.entity_id, sample_keys, actuals, cand_pairs,
        model_names=model_names, metric=metric, window_total=window_total,
    )
    scores: _Columns = {
        "unique_id": [series.entity_id] * len(selection.scores),
        "model": [item.model for item in selection.scores],
        "n": np.asarray([item.n for item in selection.scores], dtype=np.int64),
        metric: np.asarray([getattr(item, metric) for item in selection.scores], dtype=np.float64),
        "selected": np.asarray([item.selected for item in selection.scores], dtype=bool),
    }
    return builder.columns(), scores


def _select_prepared_reusing_windows(
    series: PreparedSeries,
    options: _SelectionOptions,
    expected_cutoff: int | np.datetime64 | None,
    prev_result: _SelectionColumns,
) -> tuple[_SelectionColumns, int]:
    """Run selection reusing all W overlapping single-step point predictions when provably safe."""
    if expected_cutoff is not None:
        actual = _time_at(series.times, -1)
        if actual != expected_cutoff:
            raise _CutoffMismatch(series.entity_id, actual, expected_cutoff)
    prepared = (series,)
    horizons = plan_future(prepared, freq=options.freq, h=options.horizon)
    plans = _checked_backtest_plan(
        prepared,
        options.model_items,
        horizon=options.window_h,
        future_horizon=options.horizon,
        windows=options.windows_count,
        step=options.step,
        calibration_windows=options.cal_windows,
    )
    _check_non_negative(prepared, options.model_items)
    model_names = tuple(c.name for c in options.model_items)
    reused_preds = _extract_reused_forecasts(prev_result, plans[0], model_names)
    if reused_preds is None:
        history, scores = _run_backtest(
            prepared,
            plans,
            options.model_items,
            metric=options.metric,
            window_total=options.score_unit == "window_total",
            horizon=options.window_h,
            levels=options.levels,
            calibration_windows=options.cal_windows,
        )
        reused_count = 0
    else:
        history, scores = _run_backtest_reusing_windows(
            series,
            plans[0],
            options.model_items,
            reused_preds,
            metric=options.metric,
            window_total=options.score_unit == "window_total",
        )
        reused_count = len(reused_preds)
    candidates, summary, diagnostics = _run_future(
        prepared,
        horizons,
        options.model_items,
        horizon=options.horizon,
        levels=options.levels,
        calibration_windows=options.cal_windows,
        winners=_winners(scores),
        include_diagnostics=options.include_diagnostics,
    )
    assert summary is not None
    return _SelectionColumns(history, scores, candidates, summary, diagnostics), reused_count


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
        windows=options.windows_count,
        step=options.step,
        calibration_windows=options.cal_windows,
    )
    _check_non_negative(prepared, options.model_items)
    history, scores = _run_backtest(
        prepared,
        plans,
        options.model_items,
        metric=options.metric,
        window_total=options.score_unit == "window_total",
        horizon=options.window_h,
        levels=options.levels,
        calibration_windows=options.cal_windows,
    )
    candidates, summary, diagnostics = _run_future(
        prepared,
        horizons,
        options.model_items,
        horizon=options.horizon,
        levels=options.levels,
        calibration_windows=options.cal_windows,
        winners=_winners(scores),
        include_diagnostics=options.include_diagnostics,
    )
    assert summary is not None
    return _SelectionColumns(history, scores, candidates, summary, diagnostics)
