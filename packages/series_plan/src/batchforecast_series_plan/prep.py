"""Organize interleaved keyed time series and generate future time grids."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_UINT64_INT64_MAX = np.uint64(_INT64_MAX)
_DAY_SUBUNITS: dict[str, int] = {
    "D": 1,
    "h": 24,
    "m": 1440,
    "s": 86_400,
    "ms": 86_400_000,
    "us": 86_400_000_000,
    "ns": 86_400_000_000_000,
}


class SeriesPlanError(ValueError):
    """Structured error raised by batchforecast_series_plan with stable reason code and context."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.context: dict[str, Any] = dict(context) if context is not None else {}


@dataclass(frozen=True)
class PreparedSeries:
    """Single entity's time-ordered history (read-only arrays)."""

    entity_id: Any
    times: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class FutureHorizon:
    """Single entity's planned future time grid."""

    entity_id: Any
    future_times: np.ndarray


@dataclass(frozen=True)
class WindowBounds:
    """Train on [:train_end], then evaluate on [target_start:target_end]."""

    train_end: int
    target_start: int
    target_end: int


@dataclass(frozen=True)
class BacktestWindow:
    """Index slice and time metadata for one expanding backtest window.

    Visible training history is ``series.values[:train_end]`` (inclusive of ``cutoff``).
    Target actuals are ``series.values[target_start:target_end]`` at ``target_times``.
    """

    train_end: int
    target_start: int
    target_end: int
    cutoff: Any
    target_times: np.ndarray


@dataclass(frozen=True)
class EntityBacktestPlan:
    """Expanding backtest windows for a single entity, ordered by cutoff ascending."""

    entity_id: Any
    windows: tuple[BacktestWindow, ...]

    @property
    def min_train_len(self) -> int:
        return self.windows[0].train_end


def _is_int_scalar(value: Any) -> bool:
    return (
        not isinstance(value, (bool, np.bool_, np.timedelta64))
        and isinstance(value, (int, np.integer))
    )


def _invalid_times(
    message: str,
    *,
    field: str = "times",
    position: int | None = None,
) -> SeriesPlanError:
    context: dict[str, Any] = {"field": field}
    if position is not None:
        context["position"] = position
    return SeriesPlanError("invalid_data", message, context=context)


_WEEKLY_WEEKDAYS: dict[str, int] = {
    "W-MON": 0,
    "W-TUE": 1,
    "W-WED": 2,
    "W-THU": 3,
    "W-FRI": 4,
    "W-SAT": 5,
    "W-SUN": 6,
}
_CALENDAR_FREQS = frozenset(("h", "ME", "QE", *_WEEKLY_WEEKDAYS))
_SUPPORTED_FREQS = ("D", "h", "ME", "QE", *_WEEKLY_WEEKDAYS)


def validate_freq(freq: int | str) -> int | str:
    """Validate frequency option and normalize ``1`` / ``"1"`` to integer ``1``.

    Integer periods (``1`` or ``"1"``) are distinct from calendar dates.
    Supported calendar frequencies are ``"D"``, ``"h"``, ``"ME"``, ``"QE"``, and
    uppercase ``"W-MON"``..``"W-SUN"``.
    """
    if (_is_int_scalar(freq) and int(freq) == 1) or (isinstance(freq, str) and freq == "1"):
        return 1
    if isinstance(freq, str):
        for name in _SUPPORTED_FREQS:
            if freq == name:
                return name
    raise SeriesPlanError(
        "invalid_option",
        "unsupported freq; expected 1 or '1' (integer periods), 'D', 'h', 'ME', 'QE', "
        "or 'W-MON'..'W-SUN'. Note: integer periods are not calendar dates; use 'D' for daily dates.",
        context={"parameter": "freq"},
    )


def _validate_freq(freq: int | str) -> int | str:
    return validate_freq(freq)


def _validate_positive_int(value: int, name: str) -> int:
    if not _is_int_scalar(value) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_datetime64_dtype(dtype: np.dtype, *, field: str) -> tuple[str, int]:
    unit, count = np.datetime_data(dtype)
    if count != 1 or unit not in _DAY_SUBUNITS:
        raise _invalid_times(
            f"freq='D' requires datetime64 unit in {sorted(_DAY_SUBUNITS)!r} with step 1, got {dtype}",
            field=field,
        )
    return unit, _DAY_SUBUNITS[unit]


def _normalize_int_times(times: Sequence[Any] | np.ndarray) -> np.ndarray:
    if isinstance(times, np.ndarray):
        if times.ndim != 1:
            raise _invalid_times(f"times must be 1D, got shape {times.shape}")
        if times.dtype != object:
            if (
                times.dtype == np.bool_
                or np.issubdtype(times.dtype, np.timedelta64)
                or not np.issubdtype(times.dtype, np.integer)
            ):
                if times.dtype.kind == "M":
                    raise _invalid_times(
                        f"freq=1 (integer periods) got datetime64 dtype {times.dtype}; "
                        "use a calendar freq such as 'D', 'h', 'ME', 'QE', or 'W-MON'..'W-SUN'"
                    )
                raise _invalid_times(
                    f"freq=1 (integer periods) requires integer times, got dtype {times.dtype}"
                )
            if np.issubdtype(times.dtype, np.unsignedinteger) and times.dtype.itemsize >= 8:
                overflow = times > _UINT64_INT64_MAX
                if np.any(overflow):
                    pos = int(np.flatnonzero(overflow)[0])
                    raise _invalid_times(
                        f"freq=1 integer time out of int64 range at position {pos}, got {int(times[pos])}",
                        position=pos,
                    )
            return times.astype(np.int64, copy=False)
        raw = times
    else:
        raw = np.asarray(times, dtype=object)
        if raw.ndim != 1:
            raise _invalid_times(f"times must be 1D, got shape {raw.shape}")

    parsed: list[int] = []
    for pos, val in enumerate(raw):
        if not _is_int_scalar(val):
            kind = "boolean" if isinstance(val, (bool, np.bool_)) else type(val).__name__
            if isinstance(val, (date, np.datetime64)):
                raise _invalid_times(
                    f"freq=1 (integer periods) requires integer times; got {kind} at position {pos}. "
                    "Use a calendar freq such as 'D', 'h', 'ME', 'QE', or 'W-MON'..'W-SUN'.",
                    position=pos,
                )
            raise _invalid_times(
                f"freq=1 requires integer times; invalid {kind} at position {pos}: {val!r}",
                position=pos,
            )
        iv = int(val)
        if iv < _INT64_MIN or iv > _INT64_MAX:
            raise _invalid_times(
                f"freq=1 integer time out of int64 range at position {pos}, got {iv}",
                position=pos,
            )
        parsed.append(iv)
    return np.asarray(parsed, dtype=np.int64)


def normalize_int_times(times: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Validate integer periods in input order, without checking continuity.

    Return a read-only int64 array. It may share storage with the input:
    later changes to the source may be visible here.
    """
    result = _normalize_int_times(times).view()
    result.flags.writeable = False
    return result


def _normalize_daily_times(times: Sequence[Any] | np.ndarray) -> np.ndarray:
    arr = times if isinstance(times, np.ndarray) else np.asarray(times)
    if arr.ndim != 1:
        raise _invalid_times(f"times must be 1D, got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.datetime64):
        _, subunits = _validate_datetime64_dtype(arr.dtype, field="times")
        nat_mask = np.isnat(arr)
        if np.any(nat_mask):
            pos = int(np.flatnonzero(nat_mask)[0])
            raise _invalid_times(
                f"freq='D' times cannot be NaT at position {pos}",
                position=pos,
            )
        if subunits > 1:
            # Proleptic Gregorian unix ticks have no leap seconds, so modulo is exact even at extremes.
            # Use astype(np.int64) rather than view so non-native byte-order dtypes (e.g. >M8[ns]) decode properly.
            non_midnight = (arr.astype(np.int64) % subunits) != 0
            if np.any(non_midnight):
                pos = int(np.flatnonzero(non_midnight)[0])
                raise _invalid_times(
                    f"freq='D' times must be at midnight; got {arr[pos]!r} at position {pos}",
                    position=pos,
                )
        return arr

    if arr.dtype == object:
        for pos, val in enumerate(arr):
            if not (isinstance(val, date) and not isinstance(val, datetime)):
                raise _invalid_times(
                    f"freq='D' requires datetime64 or datetime.date times; invalid value at position {pos}: {val!r}",
                    position=pos,
                )
        return np.asarray(arr, dtype="datetime64[D]")

    if np.issubdtype(arr.dtype, np.integer):
        raise _invalid_times(
            f"freq='D' requires datetime64 or datetime.date times, got integer dtype {arr.dtype}; "
            "use freq=1 (or '1') for integer periods, or convert times to datetime64"
        )
    raise _invalid_times(
        f"freq='D' requires datetime64 or datetime.date times, got dtype {arr.dtype}"
    )


# New calendars only: bound day arithmetic before any datetime casts. In
# particular, converting a near-minimum ns timestamp directly to days can wrap.
_FIRST_DAY = int(np.datetime64("0001-01-01", "D").astype(np.int64))
_DAY_LIMIT = int(np.datetime64("10000-01-01", "D").astype(np.int64))
_MONTH_LIMIT = (10000 - 1970) * 12


def _months(days: np.ndarray) -> np.ndarray:
    return days.astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)


def _month_end_days(months: np.ndarray) -> np.ndarray:
    starts = (months + 1).astype("datetime64[M]").astype("datetime64[D]")
    return starts.astype(np.int64) - 1


def _validate_calendar(arr: np.ndarray, freq: str, *, field: str) -> None:
    unit, count = np.datetime_data(arr.dtype)
    if count != 1 or unit not in ("s", "ms", "us", "ns"):
        raise _invalid_times(
            f"freq={freq!r} requires datetime64[s/ms/us/ns] with step 1, got {arr.dtype}",
            field=field,
        )
    per_day = _DAY_SUBUNITS[unit]
    ticks = arr.astype(np.int64)
    days = ticks // per_day
    valid = ~np.isnat(arr) & (days >= _FIRST_DAY) & (days < _DAY_LIMIT)
    if freq == "h":
        valid &= ticks % (per_day // 24) == 0
    elif freq == "ME":
        valid &= ticks % per_day == 0
        # Avoid casting out-of-calendar days, including NaT.
        bounded = np.where(valid, days, 0)
        valid &= _month_end_days(_months(bounded)) == bounded
    elif freq == "QE":
        valid &= ticks % per_day == 0
        # Avoid casting out-of-calendar days, including NaT.
        bounded = np.where(valid, days, 0)
        months = _months(bounded)
        valid &= (months % 3 == 2) & (_month_end_days(months) == bounded)
    else:
        valid &= ticks % per_day == 0
        # 1970-01-01 (day 0) is Thursday (weekday 3 in Monday=0..Sunday=6).
        bounded = np.where(valid, days, 0)
        valid &= (bounded + 3) % 7 == _WEEKLY_WEEKDAYS[freq]
    if not valid.all():
        pos = int(np.flatnonzero(~valid)[0])
        if freq == "h":
            anchor = "whole hour"
        elif freq == "ME":
            anchor = "month-end midnight"
        elif freq == "QE":
            anchor = "quarter-end midnight"
        else:
            anchor = f"{freq} midnight"
        location = f" at position {pos}" if field == "times" else ""
        raise _invalid_times(
            f"freq={freq!r} requires a valid {anchor} in years 1..9999{location}",
            field=field, position=pos if field == "times" else None,
        )


def _normalize_calendar_times(times: Sequence[Any] | np.ndarray, freq: str) -> np.ndarray:
    if not isinstance(times, np.ndarray):
        # Inferring a common resolution for mixed datetime64 scalars may wrap.
        raw = tuple(times)
        if not raw or not isinstance(raw[0], np.datetime64) or not all(
            isinstance(t, np.datetime64) and t.dtype == raw[0].dtype for t in raw
        ):
            raise _invalid_times(f"freq={freq!r} requires homogeneous datetime64 times")
        times = np.asarray(raw, dtype=raw[0].dtype)
    if times.ndim != 1 or times.dtype.kind != "M":
        if times.ndim == 1 and np.issubdtype(times.dtype, np.integer):
            raise _invalid_times(
                f"freq={freq!r} requires a 1D datetime64 array, got integer dtype {times.dtype}; "
                "use freq=1 (or '1') for integer periods, or convert times to datetime64"
            )
        raise _invalid_times(f"freq={freq!r} requires a 1D datetime64 array")
    _validate_calendar(times, freq, field="times")
    return times


def _normalize_times(times: Sequence[Any] | np.ndarray, freq: int | str) -> np.ndarray:
    if freq == 1:
        return _normalize_int_times(times)
    if freq == "D":
        return _normalize_daily_times(times)
    return _normalize_calendar_times(times, freq)


def _normalize_values(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"values must be 1D, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"values must be numeric, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def _to_scalar_id(raw_id: Any) -> Any:
    if isinstance(raw_id, np.generic):
        return raw_id.item()
    return raw_id


def _to_time_scalar(value: Any, freq: int | str) -> Any:
    if freq == 1:
        return int(value)
    return value


def _check_regular_times(entity_id: Any, sorted_times: np.ndarray, freq: int | str) -> None:
    if len(sorted_times) <= 1:
        return
    dup_mask = sorted_times[1:] == sorted_times[:-1]
    if np.any(dup_mask):
        dup_pos = int(np.flatnonzero(dup_mask)[0])
        dup_time = _to_time_scalar(sorted_times[dup_pos], freq)
        raise SeriesPlanError(
            "duplicate_time",
            f"duplicate time {dup_time!r} for entity {entity_id!r}",
            context={"entity_id": entity_id, "time": dup_time},
        )
    # With duplicates rejected, the successor cannot exceed the last
    # observation: all observations are already on their calendar anchors.
    if freq == "ME":
        per_day = _DAY_SUBUNITS[np.datetime_data(sorted_times.dtype)[0]]
        days = sorted_times[:-1].astype(np.int64) // per_day
        ticks = _month_end_days(_months(days) + 1) * per_day
        expected = ticks.astype(sorted_times.dtype)
    elif freq == "QE":
        per_day = _DAY_SUBUNITS[np.datetime_data(sorted_times.dtype)[0]]
        days = sorted_times[:-1].astype(np.int64) // per_day
        ticks = _month_end_days(_months(days) + 3) * per_day
        expected = ticks.astype(sorted_times.dtype)
    elif freq in _WEEKLY_WEEKDAYS:
        per_day = _DAY_SUBUNITS[np.datetime_data(sorted_times.dtype)[0]]
        ticks = sorted_times[:-1].astype(np.int64) + 7 * per_day
        expected = ticks.astype(sorted_times.dtype)
    else:
        step = np.int64(1) if freq == 1 else np.timedelta64(1, freq)
        expected = sorted_times[:-1] + step
    gap_mask = sorted_times[1:] != expected
    if np.any(gap_mask):
        gap_pos = int(np.flatnonzero(gap_mask)[0])
        missing_time = _to_time_scalar(expected[gap_pos], freq)
        raise SeriesPlanError(
            "missing_time",
            f"missing time {missing_time!r} for entity {entity_id!r}",
            context={"entity_id": entity_id, "time": missing_time},
        )


def prepare_series(
    entity_ids: Sequence[Any] | np.ndarray,
    times: Sequence[Any] | np.ndarray,
    values: Sequence[Any] | np.ndarray,
    *,
    freq: int | str,
) -> tuple[PreparedSeries, ...]:
    """Group interleaved observations by entity and sort each entity by time.

    Returns a tuple of ``PreparedSeries`` ordered by ``entity_id`` ascending.
    Each returned ``times`` and ``values`` array is read-only.
    """
    norm_freq = _validate_freq(freq)

    ids_arr = np.asarray(entity_ids, dtype=object)
    if ids_arr.ndim != 1:
        raise ValueError(f"entity_ids must be 1D, got shape {ids_arr.shape}")
    times_arr = _normalize_times(times, norm_freq)
    values_arr = _normalize_values(values)

    n = len(ids_arr)
    if n == 0:
        raise ValueError("input series cannot be empty")
    if len(times_arr) != n or len(values_arr) != n:
        raise ValueError("entity_ids, times, and values must have the same length")

    grouped_idx: dict[Any, list[int]] = defaultdict(list)
    for idx, raw_id in enumerate(ids_arr):
        grouped_idx[_to_scalar_id(raw_id)].append(idx)

    prepared: list[PreparedSeries] = []
    for entity_id in sorted(grouped_idx):
        idxs = np.asarray(grouped_idx[entity_id], dtype=np.intp)
        entity_times = times_arr[idxs]
        entity_values = values_arr[idxs]

        order = np.argsort(entity_times, kind="mergesort")
        sorted_times = np.array(entity_times[order], copy=True)
        sorted_values = np.array(entity_values[order], dtype=np.float64, copy=True)

        _check_regular_times(entity_id, sorted_times, norm_freq)

        sorted_times.flags.writeable = False
        sorted_values.flags.writeable = False
        prepared.append(
            PreparedSeries(entity_id=entity_id, times=sorted_times, values=sorted_values)
        )

    return tuple(prepared)


def validate_last_time(last_time: Any, *, freq: int | str) -> int | np.datetime64:
    """Validate a single anchor without requiring a representable successor."""
    norm_freq = _validate_freq(freq)
    if norm_freq == 1:
        if not _is_int_scalar(last_time):
            if isinstance(last_time, (date, np.datetime64)):
                raise _invalid_times(
                    f"freq=1 (integer periods) requires integer last_time, got {type(last_time).__name__}; "
                    "use a calendar freq such as 'D', 'h', 'ME', 'QE', or 'W-MON'..'W-SUN'",
                    field="last_time",
                )
            raise _invalid_times(
                f"freq=1 requires integer last_time, got {last_time!r}",
                field="last_time",
            )
        last_int = int(last_time)
        if last_int < _INT64_MIN or last_int > _INT64_MAX:
            raise _invalid_times(
                f"freq=1 last_time out of int64 range, got {last_int}",
                field="last_time",
            )
        return last_int

    if norm_freq in _CALENDAR_FREQS:
        if not isinstance(last_time, np.datetime64):
            raise _invalid_times(f"freq={norm_freq!r} requires np.datetime64", field="last_time")
        _validate_calendar(np.asarray(last_time).reshape(1), norm_freq, field="last_time")
        return last_time

    # freq == "D"
    if isinstance(last_time, date) and not isinstance(last_time, datetime):
        base = np.datetime64(last_time, "D")
    elif isinstance(last_time, np.datetime64):
        base = last_time
    else:
        raise _invalid_times(
            f"freq='D' requires np.datetime64 or datetime.date last_time, got {last_time!r}",
            field="last_time",
        )
    _, subunits = _validate_datetime64_dtype(base.dtype, field="last_time")
    if np.isnat(base):
        raise _invalid_times("freq='D' last_time cannot be NaT", field="last_time")
    last_tick = int(base.astype(np.int64))
    if subunits > 1 and (last_tick % subunits) != 0:
        raise _invalid_times(
            f"freq='D' last_time must be at midnight, got {base!r}",
            field="last_time",
        )
    return base


def _calendar_overflow(base: np.datetime64) -> SeriesPlanError:
    return SeriesPlanError(
        "time_overflow",
        f"future horizon exceeds calendar or {base.dtype} range after {base!r}",
        context={"last_time": base},
    )


def _calendar_future(base: np.datetime64, freq: str, horizon: int) -> np.ndarray:
    per_day = _DAY_SUBUNITS[np.datetime_data(base.dtype)[0]]
    tick = int(base.astype(np.int64))
    if freq == "h":
        step = per_day // 24
        last = tick + horizon * step
        if last > _INT64_MAX or last >= _DAY_LIMIT * per_day:
            raise _calendar_overflow(base)
        start = tick // step + 1
        ticks = np.arange(start, start + horizon, dtype=np.int64) * step
    elif freq == "ME":
        start = int(_months(np.array(tick // per_day))) + 1
        if start + horizon > _MONTH_LIMIT:
            raise _calendar_overflow(base)
        last_day = int(_month_end_days(np.array(start + horizon - 1)))
        if last_day * per_day > _INT64_MAX:
            raise _calendar_overflow(base)
        ticks = _month_end_days(np.arange(start, start + horizon, dtype=np.int64)) * per_day
    elif freq == "QE":
        start = int(_months(np.array(tick // per_day))) + 3
        last_month = start + (horizon - 1) * 3
        if last_month >= _MONTH_LIMIT:
            raise _calendar_overflow(base)
        last_day = int(_month_end_days(np.array(last_month)))
        if last_day * per_day > _INT64_MAX:
            raise _calendar_overflow(base)
        ticks = _month_end_days(start + np.arange(horizon, dtype=np.int64) * 3) * per_day
    else:
        # Compute in day units first so spans >292y in ns do not overflow horizon*7*per_day.
        days = tick // per_day
        last_day = days + horizon * 7
        if last_day >= _DAY_LIMIT or last_day * per_day > _INT64_MAX:
            raise _calendar_overflow(base)
        ticks = (days + np.arange(1, horizon + 1, dtype=np.int64) * 7) * per_day
    return ticks.astype(base.dtype)


def make_future_times(last_time: Any, *, freq: int | str, h: int) -> np.ndarray:
    """Generate ``h`` future time points strictly after ``last_time``."""
    norm_freq = _validate_freq(freq)
    horizon = _validate_positive_int(h, "h")

    base = validate_last_time(last_time, freq=norm_freq)
    if norm_freq == 1:
        last_int = base
        if last_int + horizon > _INT64_MAX:
            raise SeriesPlanError(
                "time_overflow",
                f"future horizon overflows int64 range after {last_int}",
                context={"last_time": last_int},
            )
        return np.int64(last_int) + np.arange(1, horizon + 1, dtype=np.int64)

    if norm_freq in _CALENDAR_FREQS:
        return _calendar_future(base, norm_freq, horizon)

    _, subunits = _validate_datetime64_dtype(base.dtype, field="last_time")
    last_tick = int(base.astype(np.int64))
    if last_tick + horizon * subunits > _INT64_MAX:
        raise SeriesPlanError(
            "time_overflow",
            f"future horizon overflows {base.dtype} range after {base!r}",
            context={"last_time": base},
        )
    return base + np.arange(1, horizon + 1, dtype="timedelta64[D]")


def plan_future(
    series: Sequence[PreparedSeries],
    *,
    freq: int | str,
    h: int,
) -> tuple[FutureHorizon, ...]:
    """Generate per-entity future time grids from each entity's own last time."""
    norm_freq = _validate_freq(freq)
    horizon = _validate_positive_int(h, "h")

    horizons: list[FutureHorizon] = []
    for item in series:
        if len(item.times) == 0:
            raise ValueError(f"empty time history for entity {item.entity_id!r}")
        try:
            fut = make_future_times(item.times[-1], freq=norm_freq, h=horizon)
        except SeriesPlanError as exc:
            if exc.code == "time_overflow":
                last_time = exc.context["last_time"]
                raise SeriesPlanError(
                    "time_overflow",
                    "future horizon overflows representable range "
                    f"for entity {item.entity_id!r} after {last_time!r}",
                    context={"entity_id": item.entity_id, "last_time": last_time},
                ) from exc
            raise
        fut.flags.writeable = False
        horizons.append(FutureHorizon(entity_id=item.entity_id, future_times=fut))
    return tuple(horizons)


class _WindowRule:
    def __init__(self, h: int, n_windows: int, step_size: int) -> None:
        self.h = _validate_positive_int(h, "h")
        self.count = _validate_positive_int(n_windows, "n_windows")
        self.step = _validate_positive_int(step_size, "step_size")
        self.span = self.h + (self.count - 1) * self.step

    def bounds(
        self, length: int, *, series: PreparedSeries | None = None
    ) -> Iterator[WindowBounds]:
        first = length - self.span
        if first < 1:
            label = "series" if series is None else f"entity {series.entity_id!r}"
            raise ValueError(
                f"{label} has length {length}, "
                f"need at least {self.span + 1} for h={self.h}, "
                f"n_windows={self.count}, step_size={self.step}"
            )
        for j in range(self.count):
            end = first + j * self.step
            yield WindowBounds(end, end, end + self.h)


def window_span(*, h: int, n_windows: int, step_size: int = 1) -> int:
    """Return length reserved after the shortest prefix, without building windows."""
    return _WindowRule(h, n_windows, step_size).span


def plan_windows(
    length: int, *, h: int, n_windows: int, step_size: int = 1
) -> tuple[WindowBounds, ...]:
    """Return expanding windows in ascending origin order, ending at length."""
    total = _validate_positive_int(length, "length")
    return tuple(_WindowRule(h, n_windows, step_size).bounds(total))


def plan_backtest(
    series: Sequence[PreparedSeries],
    *,
    h: int,
    n_windows: int,
    step_size: int = 1,
) -> tuple[EntityBacktestPlan, ...]:
    """Plan expanding-window backtest slices from each entity's own end.

    For an entity with ``T`` observations, window ``j`` (``0 .. n_windows - 1``)
    has ``train_end = T - h - (n_windows - 1 - j) * step_size``.
    Returns index boundaries without copying history arrays.
    """
    rule = _WindowRule(h, n_windows, step_size)
    plans: list[EntityBacktestPlan] = []
    for item in series:
        windows = tuple(
            BacktestWindow(
                train_end=w.train_end,
                target_start=w.target_start,
                target_end=w.target_end,
                cutoff=item.times[w.train_end - 1],
                target_times=item.times[w.target_start : w.target_end],
            )
            for w in rule.bounds(len(item.times), series=item)
        )
        plans.append(EntityBacktestPlan(entity_id=item.entity_id, windows=windows))
    return tuple(plans)
