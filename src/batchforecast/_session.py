"""Process-local full-snapshot and transactional patch updates for batch selection."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, fields, replace
import os
import sys
from types import FunctionType, ModuleType
from typing import Any

import numpy as np
import pandas as pd
from batchforecast_series_plan import (
    PreparedSeries,
    SeriesPlanError,
    make_future_times,
    plan_future,
    prepare_series,
    validate_last_time,
)

from ._batch import _BatchResult, _Snapshot, _Success, _combine, _run_batch_report
from ._core import (
    _CutoffMismatch,
    _InvalidOption,
    _SelectionOptions,
    _can_reuse_windows,
    _check_non_negative,
    _checked_backtest_plan,
    _cutoff_for_dtype,
    _match_single_append_prefix,
    _select_prepared,
    _select_prepared_reusing_windows,
    _time_at,
    _validate_expected_cutoff,
    _validate_expected_ids,
)
from ._input import (
    InvalidDataError,
    _RosterMismatch,
    _validate_ds_column,
    _validate_table_structure,
    _validate_unique_id,
    _validate_y,
)

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_DAY_SUBUNITS: dict[str, int] = {
    "D": 1,
    "h": 24,
    "m": 1440,
    "s": 86_400,
    "ms": 86_400_000,
    "us": 86_400_000_000,
    "ns": 86_400_000_000_000,
}
_WEEKLY_WEEKDAYS: dict[str, int] = {
    "W-MON": 0,
    "W-TUE": 1,
    "W-WED": 2,
    "W-THU": 3,
    "W-FRI": 4,
    "W-SAT": 5,
    "W-SUN": 6,
}
_FIRST_DAY = int(np.datetime64("0001-01-01", "D").astype(np.int64))
_DAY_LIMIT = int(np.datetime64("10000-01-01", "D").astype(np.int64))


class _UnsetType:
    def __repr__(self) -> str:
        return "<default>"


_UNSET: Any = _UnsetType()


def _resolve_turn_guards(
    options: _SelectionOptions,
    expected_ids: Any,
    expected_cutoff: Any,
) -> _SelectionOptions:
    """Resolve per-call delivery guards against the session's fixed guards.

    Omitted values inherit the session's fixed guards. Explicit ``None`` or
    conflicting values cannot bypass or alter a fixed guard. Never mutates
    the session's stored options.
    """
    if expected_ids is _UNSET:
        turn_ids = options.expected_ids
    elif expected_ids is None:
        if options.expected_ids is not None:
            raise _InvalidOption(
                "expected_ids",
                "expected_ids cannot be None when the session has a fixed expected_ids guard",
            )
        turn_ids = None
    else:
        turn_ids = _validate_expected_ids(expected_ids)
        if options.expected_ids is not None and turn_ids != options.expected_ids:
            raise _InvalidOption(
                "expected_ids",
                "expected_ids conflicts with the session's fixed expected_ids guard",
                missing=sorted(options.expected_ids - turn_ids),
                extra=sorted(turn_ids - options.expected_ids),
            )

    if expected_cutoff is _UNSET:
        turn_cutoff = options.expected_cutoff
    elif expected_cutoff is None:
        if options.expected_cutoff is not None:
            raise _InvalidOption(
                "expected_cutoff",
                "expected_cutoff cannot be None when the session has a fixed expected_cutoff guard",
            )
        turn_cutoff = None
    else:
        turn_cutoff = _validate_expected_cutoff(expected_cutoff, options.freq)
        if options.expected_cutoff is not None and turn_cutoff != options.expected_cutoff:
            raise _InvalidOption(
                "expected_cutoff",
                f"expected_cutoff {turn_cutoff!r} conflicts with the session's fixed "
                f"expected_cutoff guard {options.expected_cutoff!r}",
            )

    if turn_ids is options.expected_ids and turn_cutoff is options.expected_cutoff:
        return options
    return replace(options, expected_ids=turn_ids, expected_cutoff=turn_cutoff)


class _SessionNotReady(ValueError):
    code = "session_not_ready"

    def __init__(self, status: str, message: str, *, failure_count: int | None = None) -> None:
        super().__init__(message)
        context: dict[str, Any] = {"status": status}
        if failure_count is not None:
            context["failure_count"] = failure_count
        self.context = context


class _PatchConflict(ValueError):
    code = "patch_conflict"

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        operation: str,
        entity_id: str | int | None = None,
        time: Any = None,
        operations: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(message)
        context: dict[str, Any] = {"operation": operation, "reason": reason}
        if entity_id is not None:
            context["entity_id"] = entity_id
        if time is not None:
            context["time"] = time
        if operations is not None:
            context["operations"] = operations
        self.context = context


@dataclass(frozen=True, slots=True)
class _SessionState:
    bindings: dict[tuple[str, ...], object]
    snapshot: _Snapshot
    status: str  # "uninitialized" | "ok" | "partial" | "failed"
    failure_count: int = 0


def _model_module_root(spec: Any) -> str:
    module = type(spec).__module__
    parts = module.split(".")
    if parts[0] == "batchforecast_models" and len(parts) >= 2:
        return f"{parts[0]}.{parts[1]}"
    return parts[0]


@dataclass(frozen=True, slots=True)
class _ModuleScope:
    roots: frozenset[str]
    top_levels: frozenset[str]
    parent_attrs: tuple[tuple[str, str], ...]


def _build_module_scope(packages: set[str]) -> _ModuleScope:
    roots = frozenset(packages)
    top_levels = frozenset(root.partition(".")[0] for root in roots)
    parent_attrs = tuple(
        sorted(
            (parent, attr)
            for root in roots
            if "." in root
            for parent, _, attr in (root.rpartition("."),)
        )
    )
    return _ModuleScope(roots=roots, top_levels=top_levels, parent_attrs=parent_attrs)


def _implementation(packages: set[str] | _ModuleScope) -> dict[tuple[str, ...], object]:
    """Hold actual bindings (not versions or recyclable ids), including imported aliases."""
    scope = packages if isinstance(packages, _ModuleScope) else _build_module_scope(packages)
    roots = scope.roots
    top_levels = scope.top_levels
    bindings = {}

    def record(path, obj):
        bindings[path] = obj
        if isinstance(obj, FunctionType):
            bindings[(*path, "__code__")] = obj.__code__

    modules = sys.modules.copy()
    # Record selected subpackage attributes on their parent package without
    # sweeping sibling subpackages (e.g. loading/replacing arima during an ets session).
    for parent_name, attr_name in scope.parent_attrs:
        parent_mod = modules.get(parent_name)
        if isinstance(parent_mod, ModuleType) and attr_name in vars(parent_mod):
            record((parent_name, attr_name), vars(parent_mod)[attr_name])

    for name, module in modules.items():
        top = name.partition(".")[0]
        if top not in top_levels:
            continue
        if top not in roots and name not in roots:
            dot = len(top)
            matched = False
            while dot < len(name):
                next_dot = name.find(".", dot + 1)
                if next_dot == -1:
                    break
                if name[:next_dot] in roots:
                    matched = True
                    break
                dot = next_dot
            if not matched:
                continue
        if not isinstance(module, ModuleType):
            continue
        record((name,), module)
        for key, obj in vars(module).items():
            if callable(obj) or isinstance(obj, ModuleType):
                record((name, key), obj)
            if isinstance(obj, type) and obj.__module__ == name:
                for attr, method in vars(obj).items():
                    if isinstance(method, (classmethod, staticmethod)):
                        method = method.__func__
                    if callable(method):
                        record((name, key, attr), method)
    return bindings


def _check(previous, current):
    # New bindings are allowed: optional compiled kernels load on first use.
    for path, binding in previous.items():
        if current.get(path) is not binding:
            raise RuntimeError(f"implementation changed at {'.'.join(path)}; create a new session")


def _detach(batch: _BatchResult) -> _BatchResult:
    # Keep output ownership independent of how pandas wraps cached columns.
    # Failures are never cached. Output cells are scalars.
    if batch.success is None:
        return batch
    tables = {}
    for field in fields(batch.success):
        table = getattr(batch.success, field.name)
        if table is not None:
            out = table.copy(deep=True)
            out.columns = table.columns.copy(deep=True)
            out.index = table.index.copy(deep=True)
            tables[field.name] = out
    return _BatchResult(type(batch.success)(**tables), batch.failures)


def _cached_arrays(entry: _Success) -> tuple[np.ndarray, np.ndarray]:
    """Zero-copy read-only views over the snapshot's immutable bytes."""
    dtype_str, times_bytes, values_bytes = entry.data
    return (
        np.frombuffer(times_bytes, dtype=np.dtype(dtype_str)),
        np.frombuffer(values_bytes, dtype=np.float64),
    )


def _annotate_invalid_data(exc: InvalidDataError, op: str) -> InvalidDataError:
    if "operation" not in exc.context:
        exc.context["operation"] = op
    return exc


def _validate_ds_values(times: np.ndarray, freq: int | str, *, op: str) -> None:
    """Validate unit, NaT, calendar range, and anchor alignment without requiring continuity."""
    if freq == 1:
        return
    unit, count = np.datetime_data(times.dtype)
    if freq == "D":
        if count != 1 or unit not in _DAY_SUBUNITS:
            raise InvalidDataError(
                f"{op}: freq='D' requires datetime64 unit in {sorted(_DAY_SUBUNITS)!r} with step 1, got {times.dtype}",
                field="ds",
                operation=op,
            )
        nat_mask = np.isnat(times)
        if np.any(nat_mask):
            pos = int(np.flatnonzero(nat_mask)[0])
            raise InvalidDataError(
                f"{op}: freq='D' times cannot be NaT at position {pos}",
                field="ds",
                position=pos,
                operation=op,
            )
        subunits = _DAY_SUBUNITS[unit]
        if subunits > 1:
            non_midnight = (times.astype(np.int64) % subunits) != 0
            if np.any(non_midnight):
                pos = int(np.flatnonzero(non_midnight)[0])
                raise InvalidDataError(
                    f"{op}: freq='D' times must be at midnight; got {times[pos]!r} at position {pos}",
                    field="ds",
                    position=pos,
                    operation=op,
                )
        return

    if count != 1 or unit not in ("s", "ms", "us", "ns"):
        raise InvalidDataError(
            f"{op}: freq={freq!r} requires datetime64[s/ms/us/ns] with step 1, got {times.dtype}",
            field="ds",
            operation=op,
        )
    if freq == "QE":
        # Delegate quarter-end validation to batchforecast_series_plan (single source of truth).
        for pos in range(len(times)):
            try:
                validate_last_time(times[pos], freq=freq)
            except SeriesPlanError as exc:
                raise InvalidDataError(
                    f"{op}: {exc} at position {pos}",
                    field="ds",
                    position=pos,
                    operation=op,
                ) from exc
        return
    per_day = _DAY_SUBUNITS[unit]
    ticks = times.astype(np.int64)
    days = ticks // per_day
    valid = ~np.isnat(times) & (days >= _FIRST_DAY) & (days < _DAY_LIMIT)
    if freq == "h":
        valid &= ticks % (per_day // 24) == 0
        anchor = "whole hour"
    elif freq == "ME":
        valid &= ticks % per_day == 0
        bounded = np.where(valid, days, 0)
        months = bounded.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
        month_ends = (months + 1).astype("datetime64[M]").astype("datetime64[D]").astype(np.int64) - 1
        valid &= month_ends == bounded
        anchor = "month-end midnight"
    else:
        valid &= ticks % per_day == 0
        bounded = np.where(valid, days, 0)
        valid &= (bounded + 3) % 7 == _WEEKLY_WEEKDAYS[freq]
        anchor = f"{freq} midnight"
    if not np.all(valid):
        pos = int(np.flatnonzero(~valid)[0])
        raise InvalidDataError(
            f"{op}: freq={freq!r} requires a valid {anchor} in years 1..9999 at position {pos}",
            field="ds",
            position=pos,
            operation=op,
        )


def _convert_times_lossless(times: np.ndarray, target_dtype: np.dtype, *, op: str) -> np.ndarray:
    """Convert validated times to the session dtype, rejecting overflow and truncation."""
    if times.dtype == target_dtype:
        return times
    if target_dtype.kind != "M" or times.dtype.kind != "M":
        raise InvalidDataError(
            f"{op}: ds dtype {times.dtype} does not match session ds dtype {target_dtype}",
            field="ds",
            operation=op,
        )
    src_unit, src_step = np.datetime_data(times.dtype)
    dst_unit, dst_step = np.datetime_data(target_dtype)
    if src_step != 1 or dst_step != 1 or src_unit not in _DAY_SUBUNITS or dst_unit not in _DAY_SUBUNITS:
        raise InvalidDataError(
            f"{op}: unsupported ds datetime unit conversion from {times.dtype} to {target_dtype}",
            field="ds",
            operation=op,
        )
    src_sub = _DAY_SUBUNITS[src_unit]
    dst_sub = _DAY_SUBUNITS[dst_unit]
    ticks = times.astype(np.int64)
    if dst_sub >= src_sub:
        factor = dst_sub // src_sub
        min_ok = -((-_INT64_MIN) // factor)
        max_tick = _INT64_MAX // factor
        bad = (ticks < min_ok) | (ticks > max_tick)
        if np.any(bad):
            pos = int(np.flatnonzero(bad)[0])
            raise InvalidDataError(
                f"{op}: ds value at position {pos} overflows session dtype {target_dtype}",
                field="ds",
                position=pos,
                operation=op,
            )
        converted = (ticks * factor).astype(target_dtype)
    else:
        divisor = src_sub // dst_sub
        bad = (ticks % divisor) != 0
        if np.any(bad):
            pos = int(np.flatnonzero(bad)[0])
            raise InvalidDataError(
                f"{op}: ds value at position {pos} loses precision converting to session dtype {target_dtype}",
                field="ds",
                position=pos,
                operation=op,
            )
        converted = (ticks // divisor).astype(target_dtype)
    if converted.dtype != target_dtype:
        converted = converted.astype(target_dtype)
    return converted


def _validate_remove_ids(values: Any, *, id_kind: str) -> list[str | int]:
    if (
        isinstance(values, (str, bytes, bytearray, memoryview))
        or not isinstance(values, (Sequence, pd.Index, pd.Series, np.ndarray))
        or getattr(values, "ndim", 1) != 1
    ):
        raise _InvalidOption("remove", "remove must be a non-empty 1D sequence of entity IDs")
    raw = list(values)
    if not raw:
        raise _InvalidOption("remove", "remove cannot be empty")
    try:
        ids = _validate_unique_id(pd.Series(raw, dtype=object))
    except InvalidDataError as exc:
        raise _InvalidOption("remove", str(exc), position=exc.context.get("position")) from exc
    actual_kind = "str" if ids.dtype == object else "int"
    if actual_kind != id_kind:
        raise _InvalidOption(
            "remove",
            f"remove IDs have type {actual_kind}, expected {id_kind} to match session unique_id type",
        )
    id_list = ids.tolist()
    if len(set(id_list)) != len(id_list):
        raise _InvalidOption("remove", "remove cannot contain duplicate IDs")
    return id_list


def _parse_patch_table(
    frame: pd.DataFrame,
    *,
    op: str,
    freq: int | str,
    id_kind: str,
    time_dtype: np.dtype,
) -> dict[str | int, tuple[np.ndarray, np.ndarray]]:
    """Validate one patch DataFrame in isolation before any merging or sorting across ops."""
    try:
        _validate_table_structure(frame, allow_empty=False)
        ids = _validate_unique_id(frame["unique_id"])
    except InvalidDataError as exc:
        raise _annotate_invalid_data(exc, op) from exc

    actual_kind = "str" if ids.dtype == object else "int"
    if actual_kind != id_kind:
        raise InvalidDataError(
            f"{op}: unique_id type {actual_kind} does not match session unique_id type {id_kind}",
            field="unique_id",
            operation=op,
        )

    try:
        ds_raw = _validate_ds_column(frame["ds"], freq)
        y_vals = _validate_y(frame["y"])
    except SeriesPlanError as exc:
        if exc.code == "invalid_data":
            context = exc.context.copy()
            context["field"] = "ds"
            context["operation"] = op
            err = InvalidDataError(
                f"{op}: ds: {exc}",
                field="ds",
                position=context.get("position"),
                operation=op,
            )
            raise err from exc
        raise
    except InvalidDataError as exc:
        raise _annotate_invalid_data(exc, op) from exc

    _validate_ds_values(ds_raw, freq, op=op)
    ds_vals = _convert_times_lossless(ds_raw, time_dtype, op=op)

    id_list = ids.tolist()
    groups: dict[str | int, list[int]] = {}
    for pos, uid in enumerate(id_list):
        groups.setdefault(uid, []).append(pos)

    parsed: dict[str | int, tuple[np.ndarray, np.ndarray]] = {}
    for uid in sorted(groups):
        pos_arr = np.asarray(groups[uid], dtype=np.intp)
        ent_ds = ds_vals[pos_arr]
        ent_y = y_vals[pos_arr]
        order = np.argsort(ent_ds, kind="mergesort")
        sorted_ds = np.array(ent_ds[order], copy=True)
        sorted_y = np.array(ent_y[order], dtype=np.float64, copy=True)
        if len(sorted_ds) > 1:
            dup_mask = sorted_ds[1:] == sorted_ds[:-1]
            if np.any(dup_mask):
                dup_idx = int(np.flatnonzero(dup_mask)[0])
                dup_time = _time_at(sorted_ds, dup_idx)
                dup_positions = tuple(int(pos_arr[i]) for i in np.flatnonzero(ent_ds == sorted_ds[dup_idx]))
                raise SeriesPlanError(
                    "duplicate_time",
                    f"{op}: duplicate time {dup_time!r} for entity {uid!r}",
                    context={
                        "entity_id": uid,
                        "time": dup_time,
                        "positions": dup_positions,
                        "operation": op,
                    },
                )
        parsed[uid] = (sorted_ds, sorted_y)
    return parsed


class _SessionEngine:
    """Fixed selection options; submit full snapshots or atomic patch transactions serially."""

    __slots__ = ("_pid", "_options", "_packages", "_state")

    def __init__(self, options):
        self._pid = os.getpid()
        # Snapshot only validated specs, not the caller's mapping or bound model functions.
        candidates = tuple(replace(c, spec=deepcopy(c.spec)) for c in options.model_items)
        self._options = replace(options, model_items=candidates)
        pkgs = {
            "batchforecast",
            "batchforecast_series_plan",
            "batchforecast_baselines",
            "batchforecast_eval",
            "batchforecast_calibration",
        }
        pkgs.update(
            _model_module_root(c.spec)
            for c in self._options.model_items
        )
        self._packages = _build_module_scope(pkgs)
        self._state = _SessionState(_implementation(self._packages), {}, "uninitialized", 0)

    def __reduce__(self):
        raise TypeError("selection sessions cannot be serialized or copied")

    def _resolve_guards(self, expected_ids: Any, expected_cutoff: Any) -> _SelectionOptions:
        if os.getpid() != self._pid:
            raise RuntimeError("create a new session in this process")
        _check(self._state.bindings, _implementation(self._packages))
        return _resolve_turn_guards(self._options, expected_ids, expected_cutoff)

    def _update_view(
        self,
        df: pd.DataFrame,
        build,
        *,
        turn_options: _SelectionOptions | None = None,
    ):
        if os.getpid() != self._pid:
            raise RuntimeError("create a new session in this process")
        state = self._state
        _check(state.bindings, _implementation(self._packages))
        options = self._options if turn_options is None else turn_options
        batch, current, report = _run_batch_report(df, options, state.snapshot)
        result = _detach(batch)
        after = _implementation(self._packages)
        _check(state.bindings, after)
        built = build(result, report)
        if batch.success is None:
            new_status = "failed"
        elif batch.failures:
            new_status = "partial"
        else:
            new_status = "ok"
        self._state = _SessionState(after, current, new_status, len(batch.failures))
        return built

    def _patch_view(
        self,
        *,
        append: Any,
        correct: Any,
        add: Any,
        remove: Any,
        load_table: Callable[[Any], pd.DataFrame],
        build: Callable[[_BatchResult, tuple[tuple[str | int, ...], tuple[str | int, ...], tuple[str | int, ...], int]], Any],
        expected_ids: Any = _UNSET,
        expected_cutoff: Any = _UNSET,
    ):
        if os.getpid() != self._pid:
            raise RuntimeError("create a new session in this process")
        state = self._state
        _check(state.bindings, _implementation(self._packages))
        options = _resolve_turn_guards(self._options, expected_ids, expected_cutoff)

        if state.status != "ok" or not state.snapshot:
            if state.status == "uninitialized":
                raise _SessionNotReady(
                    "uninitialized",
                    "session must be initialized with a healthy update() before calling patch()",
                )
            raise _SessionNotReady(
                state.status,
                f"cannot patch after a {state.status} update(); submit a complete healthy snapshot with update() first",
                failure_count=state.failure_count,
            )

        if append is None and correct is None and add is None and remove is None:
            raise _InvalidOption(
                "patch",
                "patch() requires at least one of append, correct, add, or remove",
            )

        previous = state.snapshot
        sample_uid, sample_entry = next(iter(previous.items()))
        id_kind = "str" if isinstance(sample_uid, str) else "int"
        time_dtype = np.dtype(sample_entry.data[0])
        prev_ids = set(previous.keys())
        cutoff = _cutoff_for_dtype(options.expected_cutoff, time_dtype)

        # Validate remove option before opening CSV files or inspecting tables.
        remove_ids: set[str | int] = set()
        if remove is not None:
            remove_ids = set(_validate_remove_ids(remove, id_kind=id_kind))

        op_groups: dict[str, dict[str | int, tuple[np.ndarray, np.ndarray]]] = {}
        for op_name, raw in (("append", append), ("correct", correct), ("add", add)):
            if raw is None:
                continue
            frame = load_table(raw)
            op_groups[op_name] = _parse_patch_table(
                frame,
                op=op_name,
                freq=options.freq,
                id_kind=id_kind,
                time_dtype=time_dtype,
            )

        append_groups = op_groups.get("append", {})
        correct_groups = op_groups.get("correct", {})
        add_groups = op_groups.get("add", {})
        append_ids = set(append_groups)
        correct_ids = set(correct_groups)
        add_ids = set(add_groups)

        # Cross-operation conflicts (correct + append on the same entity is allowed).
        remove_overlap = sorted(remove_ids & (append_ids | correct_ids | add_ids))
        if remove_overlap:
            uid = remove_overlap[0]
            ops = tuple(
                name
                for name, group in (
                    ("append", append_ids),
                    ("correct", correct_ids),
                    ("add", add_ids),
                    ("remove", remove_ids),
                )
                if uid in group
            )
            raise _PatchConflict(
                "cross_operation_conflict",
                f"entity {uid!r} appears in conflicting patch operations {ops!r}",
                operation="remove",
                entity_id=uid,
                operations=ops,
            )
        add_overlap = sorted(add_ids & (append_ids | correct_ids))
        if add_overlap:
            uid = add_overlap[0]
            ops = tuple(
                name
                for name, group in (
                    ("append", append_ids),
                    ("correct", correct_ids),
                    ("add", add_ids),
                )
                if uid in group
            )
            raise _PatchConflict(
                "cross_operation_conflict",
                f"entity {uid!r} appears in conflicting patch operations {ops!r}",
                operation="add",
                entity_id=uid,
                operations=ops,
            )

        # Membership checks.
        for op_name, group_ids in (("append", append_ids), ("correct", correct_ids), ("remove", remove_ids)):
            unknown = sorted(group_ids - prev_ids)
            if unknown:
                uid = unknown[0]
                raise _PatchConflict(
                    "unknown_entity",
                    f"{op_name}: unknown entity {uid!r} is not in the current snapshot",
                    operation=op_name,
                    entity_id=uid,
                )
        existing_adds = sorted(add_ids & prev_ids)
        if existing_adds:
            uid = existing_adds[0]
            raise _PatchConflict(
                "entity_exists",
                f"add: entity {uid!r} already exists in the current snapshot",
                operation="add",
                entity_id=uid,
            )

        remaining_ids = (prev_ids - remove_ids) | add_ids
        if not remaining_ids:
            raise _PatchConflict(
                "remove_all_entities",
                "remove cannot delete all entities in the session",
                operation="remove",
            )

        if options.expected_ids is not None and remaining_ids != options.expected_ids:
            raise _RosterMismatch(options.expected_ids, remaining_ids)

        # Validate per-key rules for correct, append, and add before building any merged series.
        correct_positions: dict[str | int, tuple[np.ndarray, np.ndarray]] = {}
        for uid in sorted(correct_ids):
            prev_times, _ = _cached_arrays(previous[uid])
            corr_times, corr_values = correct_groups[uid]
            pos = np.searchsorted(prev_times, corr_times)
            missing = (pos >= len(prev_times)) | (prev_times[np.minimum(pos, len(prev_times) - 1)] != corr_times)
            if np.any(missing):
                first = int(np.flatnonzero(missing)[0])
                missing_t = _time_at(corr_times, first)
                raise _PatchConflict(
                    "missing_key",
                    f"correct: key ({uid!r}, {missing_t!r}) does not exist in the current snapshot",
                    operation="correct",
                    entity_id=uid,
                    time=missing_t,
                )
            correct_positions[uid] = (pos, corr_values)

        for uid in sorted(append_ids):
            prev_times, _ = _cached_arrays(previous[uid])
            app_times, _ = append_groups[uid]
            pos = np.searchsorted(prev_times, app_times)
            exists_mask = (pos < len(prev_times)) & (prev_times[np.minimum(pos, len(prev_times) - 1)] == app_times)
            if np.any(exists_mask):
                first = int(np.flatnonzero(exists_mask)[0])
                dup_t = _time_at(app_times, first)
                raise _PatchConflict(
                    "key_exists",
                    f"append: key ({uid!r}, {dup_t!r}) already exists in the current snapshot",
                    operation="append",
                    entity_id=uid,
                    time=dup_t,
                )
            before_mask = app_times < prev_times[-1]
            if np.any(before_mask):
                first = int(np.flatnonzero(before_mask)[0])
                early_t = _time_at(app_times, first)
                raise _PatchConflict(
                    "not_after_tail",
                    f"append: time {early_t!r} for entity {uid!r} is not after the current end {_time_at(prev_times, -1)!r}",
                    operation="append",
                    entity_id=uid,
                    time=early_t,
                )
            try:
                expected_grid = make_future_times(
                    _time_at(prev_times, -1),
                    freq=options.freq,
                    h=len(app_times),
                )
            except SeriesPlanError as exc:
                if exc.code == "time_overflow":
                    last_t = exc.context["last_time"]
                    raise SeriesPlanError(
                        "time_overflow",
                        f"append: horizon overflows representable range for entity {uid!r} after {last_t!r}",
                        context={"entity_id": uid, "last_time": last_t, "operation": "append"},
                    ) from exc
                raise
            mismatch = app_times != expected_grid
            if np.any(mismatch):
                first = int(np.flatnonzero(mismatch)[0])
                missing_t = _time_at(expected_grid, first)
                raise SeriesPlanError(
                    "missing_time",
                    f"append: missing time {missing_t!r} for entity {uid!r}",
                    context={"entity_id": uid, "time": missing_t, "operation": "append"},
                )

        # Build merged PreparedSeries for affected entities only; previous bytes stay immutable.
        merged_series: dict[str | int, PreparedSeries] = {}
        for uid in sorted(add_ids):
            add_times, add_values = add_groups[uid]
            try:
                (prepared,) = prepare_series(
                    np.full(len(add_times), uid, dtype=object),
                    add_times,
                    add_values,
                    freq=options.freq,
                )
            except SeriesPlanError as exc:
                context = exc.context.copy()
                context["operation"] = "add"
                raise SeriesPlanError(exc.code, f"add: {exc}", context=context) from exc
            merged_series[uid] = prepared

        for uid in sorted(correct_ids | append_ids):
            prev_times, prev_values = _cached_arrays(previous[uid])
            new_values = np.array(prev_values, dtype=np.float64, copy=True)
            if uid in correct_positions:
                pos, corr_vals = correct_positions[uid]
                new_values[pos] = corr_vals
            if uid in append_groups:
                app_times, app_vals = append_groups[uid]
                new_times = np.concatenate([prev_times, app_times])
                new_values = np.concatenate([new_values, app_vals])
            else:
                new_times = prev_times
            new_times.flags.writeable = False
            new_values.flags.writeable = False
            merged_series[uid] = PreparedSeries(entity_id=uid, times=new_times, values=new_values)

        if cutoff is not None:
            for uid in sorted(remaining_ids):
                times_arr = merged_series[uid].times if uid in merged_series else _cached_arrays(previous[uid])[0]
                actual = _time_at(times_arr, -1)
                if actual != cutoff:
                    raise _CutoffMismatch(uid, actual, cutoff)

        # Pre-check future overflow, history length, and non-negativity before any model calls.
        dirty_prepared = tuple(merged_series[uid] for uid in sorted(merged_series))
        if dirty_prepared:
            plan_future(dirty_prepared, freq=options.freq, h=options.horizon)
            _checked_backtest_plan(
                dirty_prepared,
                options.model_items,
                horizon=options.window_h,
                future_horizon=options.horizon,
                windows=options.windows_count,
                step=options.step,
                calibration_windows=options.cal_windows,
            )
            _check_non_negative(dirty_prepared, options.model_items)

        current: _Snapshot = {}
        reused: list[str | int] = []
        recomputed: list[str | int] = []
        reused_windows = 0
        can_reuse_windows = _can_reuse_windows(options)
        parts = []
        for uid in sorted(remaining_ids):
            if uid in merged_series:
                series = merged_series[uid]
                data = (series.times.dtype.str, series.times.tobytes(), series.values.tobytes())
                entry = previous.get(uid)
                if entry is None or entry.data != data:
                    with np.errstate(over="ignore", invalid="ignore"):
                        if (
                            entry is not None
                            and can_reuse_windows
                            and _match_single_append_prefix(entry.data, data, series.times.dtype.itemsize)
                        ):
                            selected, saved = _select_prepared_reusing_windows(
                                series, options, cutoff, entry.result
                            )
                        else:
                            selected = _select_prepared((series,), options, cutoff)
                            saved = 0
                    entry = _Success(data, selected)
                    recomputed.append(uid)
                    reused_windows += saved
                else:
                    reused.append(uid)
            else:
                entry = previous[uid]
                reused.append(uid)
            current[uid] = entry
            parts.append(entry.result)

        evicted = tuple(sorted(uid for uid in previous if uid not in current))
        report = (tuple(reused), tuple(recomputed), evicted, reused_windows)
        batch = _BatchResult(_combine(parts, options), ())
        result = _detach(batch)
        after = _implementation(self._packages)
        _check(state.bindings, after)
        built = build(result, report)
        self._state = _SessionState(after, current, "ok", 0)
        return built
