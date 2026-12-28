"""Opt-in entity isolation around the strict selection pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from itertools import chain
import sys
from typing import Any

import numpy as np
import pandas as pd
from batchforecast_series_plan import SeriesPlanError
import batchforecast_eval

from ._input import (
    InvalidDataError,
    _prepare_columns,
    _validate_ds_column,
    _table_ids,
    _validate_y,
)
from .api import (
    SelectForecastResult,
    _Columns,
    _ComputationFailed,
    _CutoffMismatch,
    _InsufficientHistory,
    _NegativeObservation,
    _SelectionColumns,
    _SelectionOptions,
    _cutoff_for_dtype,
    _select_prepared,
    _selection_options,
    _selection_result,
)


@dataclass(frozen=True)
class EntityFailure:
    """First local failure. Positions in context refer to the original input."""

    entity_id: str | int
    stage: str
    code: str
    reason: str
    context: dict[str, Any]


@dataclass(frozen=True)
class SelectForecastBatchResult:
    """Complete successful entities only, or None if every entity failed."""

    success: SelectForecastResult | None
    failures: tuple[EntityFailure, ...]


def _take(series: pd.Series, positions: list[int]) -> pd.Series:
    # Do not infer a new dtype from local values, or use the caller's row labels.
    return pd.Series(series.array.take(positions), dtype=series.dtype)


def _join(parts: list[_Columns]) -> _Columns:
    columns = {}
    for name, first in parts[0].items():
        chunks = [part[name] for part in parts]
        if isinstance(first, list):
            columns[name] = list(chain.from_iterable(chunks))
        else:
            columns[name] = np.concatenate(chunks)
    return columns


def _combine(parts: list[_SelectionColumns]) -> SelectForecastResult | None:
    if not parts:
        return None
    if len(parts) == 1:
        return _selection_result(parts[0])
    # Optional tables are enabled for the whole request or not at all.
    tables = {}
    for field in fields(_SelectionColumns):
        chunks = [getattr(part, field.name) for part in parts]
        tables[field.name] = None if chunks[0] is None else _join(chunks)
    return _selection_result(_SelectionColumns(**tables))


# Strict mode wraps arbitrary model exceptions. Accept only expected computation
# failures here, including through the automatic models' own RuntimeError wrappers.
_EXPECTED = (
    RuntimeError, FloatingPointError, OverflowError, ZeroDivisionError, np.linalg.LinAlgError,
    batchforecast_eval.NonFiniteAbsoluteError, batchforecast_eval.NonFiniteSquaredError,
    batchforecast_eval.MAEOverflow, batchforecast_eval.MSEOverflow, batchforecast_eval.NonFiniteMAE, batchforecast_eval.NonFiniteMSE,
)


def _computation_reason(exc: _ComputationFailed, ambient: BaseException | None) -> str:
    cause = exc.__cause__
    if cause is None:
        raise exc
    current = cause
    seen = set()
    while current is not None and current is not ambient:
        # C/D fit errors include ValueError and tiny-history NotImplementedError.
        wrapped_fit = type(cause) is RuntimeError and type(current) in (ValueError, NotImplementedError)
        if type(current) not in _EXPECTED and not wrapped_fit:
            raise current
        if id(current) in seen:
            raise exc
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return f"{type(cause).__name__}: {cause}"


def select_forecast_batch(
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
) -> SelectForecastBatchResult:
    """Run strict selection independently per entity after global validation."""
    options = _selection_options(
        models=models, freq=freq, h=h, n_windows=n_windows, step_size=step_size,
        levels=levels, calibration_windows=calibration_windows, backtest_h=backtest_h,
        metric=metric, expected_cutoff=expected_cutoff,
    )
    result, _ = _run_batch(df, options)
    return result


@dataclass(frozen=True)
class _Success:
    data: tuple[str, bytes, bytes]
    result: _SelectionColumns


_Snapshot = dict[str | int, _Success]


def _run_batch(
    df: pd.DataFrame, options: _SelectionOptions, previous: _Snapshot | None = None,
) -> tuple[SelectForecastBatchResult, _Snapshot]:
    result, current, _ = _run_batch_report(df, options, previous)
    return result, current


def _run_batch_report(
    df: pd.DataFrame, options: _SelectionOptions, previous: _Snapshot | None = None,
) -> tuple[
    SelectForecastBatchResult,
    _Snapshot,
    tuple[tuple[str | int, ...], tuple[str | int, ...], tuple[str | int, ...]],
]:
    current: _Snapshot = {}
    reused: list[str | int] = []
    recomputed: list[str | int] = []
    ids = _table_ids(df, options.expected_ids)
    ds, y = df["ds"], df["y"]
    # Run the same dtype checks without letting one bad value mask a schema error.
    time_dtype = _validate_ds_column(ds.iloc[:0], options.freq).dtype
    cutoff = _cutoff_for_dtype(options.expected_cutoff, time_dtype)
    _validate_y(y.iloc[:0])

    groups: dict[str | int, list[int]] = {}
    for position, uid in enumerate(ids.tolist()):
        groups.setdefault(uid, []).append(position)

    parts = []
    failures = []
    ambient = sys.exception()
    for uid in sorted(groups):
        positions = groups[uid]
        try:
            local_ds = _take(ds, positions)
            with np.errstate(over="ignore", invalid="ignore"):
                prepared = _prepare_columns(
                    ids[positions], local_ds, _take(y, positions), freq=options.freq
                )
            if previous is None:
                parts.append(_select_prepared(prepared, options, cutoff))
                continue

            # Compare only after normal validation and chronological ordering.
            # Include the datetime unit and preserve signed zero; never hold input views.
            series, = prepared
            data = (series.times.dtype.str, series.times.tobytes(), series.values.tobytes())
            entry = previous.get(uid)
            if entry is None or entry.data != data:
                entry = _Success(data, _select_prepared(prepared, options, cutoff))
                recomputed.append(uid)
            else:
                reused.append(uid)
            current[uid] = entry
            parts.append(entry.result)
        except InvalidDataError as exc:
            if "position" not in exc.context:
                raise
            context = exc.context.copy()
            context["position"] = positions[context["position"]]
            reason = f"input row {context['position']} (within entity: {exc})"
            failures.append(EntityFailure(uid, "input", exc.code, reason, context))
        except SeriesPlanError as exc:
            if exc.code not in ("duplicate_time", "missing_time", "time_overflow"):
                raise
            stage = "future" if exc.code == "time_overflow" else "timeline"
            context = exc.context.copy()
            if exc.code == "duplicate_time":
                repeated = np.flatnonzero(local_ds.to_numpy() == context["time"])
                context["positions"] = tuple(positions[i] for i in repeated)
            failures.append(EntityFailure(uid, stage, exc.code, str(exc), context))
        except _CutoffMismatch as exc:
            failures.append(EntityFailure(uid, "cutoff", exc.code, str(exc), exc.context))
        except _InsufficientHistory as exc:
            failures.append(EntityFailure(uid, "history", exc.code, str(exc), exc.context))
        except _NegativeObservation as exc:
            failures.append(EntityFailure(uid, "history", exc.code, str(exc), exc.context))
        except _ComputationFailed as exc:
            reason = _computation_reason(exc, ambient)
            failures.append(EntityFailure(uid, exc.context["stage"], exc.code, reason, exc.context))

    if previous is None:
        report = ((), (), ())
    else:
        evicted = tuple(sorted(uid for uid in previous if uid not in current))
        report = (tuple(reused), tuple(recomputed), evicted)
    return SelectForecastBatchResult(_combine(parts), tuple(failures)), current, report
