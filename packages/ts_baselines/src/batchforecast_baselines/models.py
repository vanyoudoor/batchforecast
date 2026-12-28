"""Pure single-series baseline forecasting rules.

This module knows nothing about tables, entity IDs, timestamps, or output columns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from statistics import NormalDist
from types import MappingProxyType

import numpy as np

_STANDARD_NORMAL = NormalDist()
_EMPTY_INTERVALS: Mapping[int, np.ndarray] = MappingProxyType({})
_CROSTON_ALPHA = 0.1
_SBA_FACTOR = 0.95


class _InvalidOption(ValueError):
    code = "invalid_option"

    def __init__(self, name: str, message: str | None = None):
        super().__init__(f"{name} must be a positive integer" if message is None else message)
        self.context = {"parameter": name}


def _is_integer(value: object) -> bool:
    # np.timedelta64 is an np.integer, and ns durations even support int().
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))


def _validate_positive_int(value: int, name: str) -> int:
    if not _is_integer(value) or int(value) <= 0:
        raise _InvalidOption(name)
    return int(value)


def _validate_alpha(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise _InvalidOption(name, f"{name} must be a finite number in [0, 1]")
    # Validate finiteness and [0, 1] bounds in the input's native precision before
    # converting to Python float, so extended-precision values just outside [0, 1]
    # (e.g. nextafter(longdouble(1), 2) or nextafter(longdouble(0), -1)) are rejected
    # rather than silently rounded onto the boundary.
    if isinstance(value, np.floating):
        if not bool(np.isfinite(value)) or value < 0 or value > 1:
            raise _InvalidOption(name, f"{name} must be a finite number in [0, 1]")
    elif isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv < 0 or iv > 1:
            raise _InvalidOption(name, f"{name} must be a finite number in [0, 1]")
    elif not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise _InvalidOption(name, f"{name} must be a finite number in [0, 1]")
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
        raise _InvalidOption(name, f"{name} must be a finite number in [0, 1]")
    return 0.0 if fv == 0.0 else fv


def _ensure_finite_scalar(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise FloatingPointError(f"{name} produced a non-finite forecast")
    return value


def _validate_levels(levels: Sequence[int] | None) -> tuple[int, ...] | None:
    if levels is None:
        return None
    if isinstance(levels, (str, bytes, bytearray)) or not (
        isinstance(levels, Sequence) or (isinstance(levels, np.ndarray) and levels.ndim == 1)
    ):
        raise ValueError(
            f"levels must be a non-empty sequence of integers in 1..99, got {levels!r}"
        )
    if len(levels) == 0:
        raise ValueError("levels must be non-empty")
    parsed: list[int] = []
    seen: set[int] = set()
    for lv in levels:
        if not _is_integer(lv):
            raise ValueError(f"each level must be an integer in 1..99, got {lv!r}")
        iv = int(lv)
        if iv < 1 or iv > 99:
            raise ValueError(f"each level must be between 1 and 99, got {iv}")
        if iv in seen:
            raise ValueError(f"levels must not contain duplicates, got duplicate {iv}")
        seen.add(iv)
        parsed.append(iv)
    return tuple(sorted(parsed))


class _BatchDataError(ValueError):
    code = "invalid_data"

    def __init__(self, message: str, *, row: int, column: int):
        super().__init__(message)
        self.context = {"row": row, "column": column}


class _BatchFloatingPointError(FloatingPointError):
    def __init__(self, message: str, *, row: int):
        super().__init__(message)
        self.context = {"row": row}


def _as_1d_float64(y: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"y must be a 1D sequence, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"y must be numeric, got dtype {arr.dtype}")
    return arr.astype(np.float64, copy=False)


def _as_2d_float64(histories: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    arr = np.asarray(histories)
    if (
        arr.dtype == np.bool_
        or np.issubdtype(arr.dtype, np.timedelta64)
        or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating))
    ):
        raise ValueError(f"histories must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(
            f"histories must be a 2D array with shape (n_series, n_time), got shape {arr.shape}"
        )
    if arr.shape[0] < 1:
        raise ValueError("histories must contain at least 1 series")
    # Extended-precision values exceeding float64 range become inf here and are
    # rejected by _validate_batch_values with exact (row, column) localization.
    with np.errstate(over="ignore"):
        return arr.astype(np.float64, copy=False)


def _locate_first_invalid(arr: np.ndarray, *, non_finite: bool) -> tuple[int, int]:
    for row_idx in range(arr.shape[0]):
        row = arr[row_idx]
        bad = np.flatnonzero(~np.isfinite(row)) if non_finite else np.flatnonzero(row < 0.0)
        if bad.size:
            return row_idx, int(bad[0])
    raise RuntimeError("expected invalid element in batch")  # pragma: no cover


def _validate_batch_values(arr: np.ndarray, name: str, *, non_negative: bool = False) -> None:
    # min/max propagate NaN and inf in NumPy float64 with O(1) extra memory.
    lo = float(arr.min())
    hi = float(arr.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        row, col = _locate_first_invalid(arr, non_finite=True)
        raise _BatchDataError(
            f"{name} requires finite observations; non-finite value at row {row}, column {col}",
            row=row,
            column=col,
        )
    if non_negative and lo < 0.0:
        row, col = _locate_first_invalid(arr, non_finite=False)
        raise _BatchDataError(
            f"{name} requires non-negative observations; negative value at row {row}, column {col}",
            row=row,
            column=col,
        )


def _window_means_exact(tail: np.ndarray) -> np.ndarray:
    n_series, window = tail.shape
    with np.errstate(over="ignore", invalid="ignore"):
        if tail.strides[1] == tail.itemsize or tail.strides[1] == -tail.itemsize:
            return tail.mean(axis=1)
        if tail.nbytes <= 8 * 1024 * 1024:
            return np.ascontiguousarray(tail).mean(axis=1)
        out = np.empty(n_series, dtype=np.float64)
        chunk = max(1, (1024 * 1024) // max(window, 1))
        for start in range(0, n_series, chunk):
            end = min(start + chunk, n_series)
            out[start:end] = np.ascontiguousarray(tail[start:end]).mean(axis=1)
        return out


@dataclass(frozen=True)
class Naive:
    """Repeat the last observed value for all future horizons."""


@dataclass(frozen=True)
class SeasonalNaive:
    """Cycle through the last ``season_length`` observed values."""

    season_length: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "season_length", _validate_positive_int(self.season_length, "season_length")
        )


@dataclass(frozen=True)
class CrostonClassic:
    """Classic Croston (1972) intermittent-demand forecast with fixed alpha=0.1.

    Point forecast only; native prediction intervals are not supported.
    Requires at least one finite non-negative observation.
    """


@dataclass(frozen=True)
class CrostonSBA:
    """Syntetos-Boylan Approximation (0.95 * CrostonClassic) intermittent-demand forecast.

    Point forecast only; native prediction intervals are not supported.
    Requires at least one finite non-negative observation.
    """


@dataclass(frozen=True)
class WindowAverage:
    """Repeat the arithmetic mean of the last ``window_size`` observations.

    Point forecast only; native prediction intervals are not supported.
    Requires at least ``window_size`` finite observations.
    """

    window_size: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "window_size", _validate_positive_int(self.window_size, "window_size")
        )


@dataclass(frozen=True)
class TSB:
    """Teunter-Syntetos-Babai (2011) intermittent-demand forecast.

    Smooths positive demand sizes with ``alpha_d`` and per-period demand
    occurrence indicators with ``alpha_p``, both in ``[0, 1]``. Point forecast
    only; native prediction intervals are not supported. Requires at least one
    finite non-negative observation.
    """

    alpha_d: float
    alpha_p: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "alpha_d", _validate_alpha(self.alpha_d, "alpha_d"))
        object.__setattr__(self, "alpha_p", _validate_alpha(self.alpha_p, "alpha_p"))


BaselineSpec = Naive | SeasonalNaive | CrostonClassic | CrostonSBA | WindowAverage | TSB


@dataclass(frozen=True)
class BaselineForecastResult:
    """Single-series baseline point forecast with optional native normal intervals."""

    mean: np.ndarray
    levels: tuple[int, ...] = ()
    lower: Mapping[int, np.ndarray] = field(default_factory=lambda: _EMPTY_INTERVALS)
    upper: Mapping[int, np.ndarray] = field(default_factory=lambda: _EMPTY_INTERVALS)


def required_history(spec: BaselineSpec) -> int:
    """Return the minimum number of observations required by ``spec``."""
    if isinstance(spec, (Naive, CrostonClassic, CrostonSBA, TSB)):
        return 1
    if isinstance(spec, SeasonalNaive):
        return spec.season_length
    if isinstance(spec, WindowAverage):
        return spec.window_size
    raise TypeError(f"unsupported baseline spec: {spec!r}")


def _ses_level(values: np.ndarray | Sequence[float], alpha: float) -> float:
    # Converting to a Python list avoids per-element NumPy scalar boxing while
    # keeping the exact sequential floating-point recurrence order.
    seq = values.tolist() if isinstance(values, np.ndarray) else values
    if len(seq) == 1:
        return float(seq[0])
    it = iter(seq)
    level = float(next(it))
    complement = 1.0 - alpha
    for value in it:
        level = alpha * value + complement * level
    return level


def _validate_non_negative_finite(
    y: Sequence[float] | np.ndarray, name: str
) -> tuple[np.ndarray, float]:
    arr = _as_1d_float64(y)
    if len(arr) < 1:
        raise ValueError(f"{name} requires at least 1 observation")
    lo = float(arr.min())
    hi = float(arr.max())
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} requires finite non-negative observations")
    if lo < 0.0:
        raise ValueError(f"{name} requires non-negative observations")
    return arr, hi


def _croston_classic_mean(arr: np.ndarray) -> float:
    positive = np.flatnonzero(arr > 0.0)
    demands = arr[positive]
    intervals = np.diff(positive, prepend=-1).astype(np.float64)
    demand_level = _ses_level(demands, _CROSTON_ALPHA)
    interval_level = _ses_level(intervals, _CROSTON_ALPHA)
    return demand_level / interval_level


def forecast_croston_classic(y: Sequence[float] | np.ndarray, h: int) -> np.ndarray:
    """Forecast ``h`` steps using classic Croston smoothing (fixed alpha=0.1).

    Positive demand sizes and inter-demand intervals (first interval counted
    from period 1 to the first positive demand) are smoothed independently;
    trailing zeros do not update either state. All-zero series forecast zero.
    """
    horizon = _validate_positive_int(h, "h")
    arr, hi = _validate_non_negative_finite(y, "CrostonClassic")
    if hi == 0.0:
        return np.zeros(horizon, dtype=np.float64)
    val = _ensure_finite_scalar(_croston_classic_mean(arr), "CrostonClassic")
    return np.full(horizon, val, dtype=np.float64)


def forecast_croston_sba(y: Sequence[float] | np.ndarray, h: int) -> np.ndarray:
    """Forecast ``h`` steps using Croston-SBA (``0.95 * CrostonClassic``).

    Matches ``CrostonClassic`` state updates, validation, and all-zero handling,
    multiplying the non-zero forecast ratio by ``0.95``.
    """
    horizon = _validate_positive_int(h, "h")
    arr, hi = _validate_non_negative_finite(y, "CrostonSBA")
    if hi == 0.0:
        return np.zeros(horizon, dtype=np.float64)
    val = _ensure_finite_scalar(_croston_classic_mean(arr) * _SBA_FACTOR, "CrostonSBA")
    return np.full(horizon, val, dtype=np.float64)


def forecast_tsb(
    y: Sequence[float] | np.ndarray,
    h: int,
    alpha_d: float,
    alpha_p: float,
) -> np.ndarray:
    """Forecast ``h`` steps using Teunter-Syntetos-Babai (TSB) smoothing.

    Positive demand sizes are smoothed with ``alpha_d`` (unchanged by zeros);
    per-period occurrence indicators ``1[y > 0]`` are smoothed over all periods
    with ``alpha_p`` (so trailing zeros decay probability). All-zero series
    forecast positive zero.
    """
    horizon = _validate_positive_int(h, "h")
    a_d = _validate_alpha(alpha_d, "alpha_d")
    a_p = _validate_alpha(alpha_p, "alpha_p")
    arr, hi = _validate_non_negative_finite(y, "TSB")
    if hi == 0.0:
        return np.zeros(horizon, dtype=np.float64)
    positive = arr > 0.0
    demands = arr[positive]
    probs = positive.astype(np.float64, copy=False)
    demand_level = _ses_level(demands, a_d)
    prob_level = _ses_level(probs, a_p)
    val = _ensure_finite_scalar(prob_level * demand_level, "TSB")
    return np.full(horizon, val, dtype=np.float64)


def forecast_window_average(
    y: Sequence[float] | np.ndarray,
    h: int,
    window_size: int,
) -> np.ndarray:
    """Forecast ``h`` steps by repeating the mean of the last ``window_size`` values."""
    horizon = _validate_positive_int(h, "h")
    window = _validate_positive_int(window_size, "window_size")
    arr = _as_1d_float64(y)
    if len(arr) < window:
        raise ValueError(
            f"WindowAverage(window_size={window}) requires at least {window} "
            f"observations, got {len(arr)}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("WindowAverage requires finite observations")
    with np.errstate(over="ignore", invalid="ignore"):
        val = float(arr[-window:].mean())
    _ensure_finite_scalar(val, "WindowAverage")
    return np.full(horizon, val, dtype=np.float64)


def _compute_baseline_sigma(arr: np.ndarray, period: int) -> float:
    n_diff = len(arr) - period
    if n_diff <= 0:
        return 0.0
    diffs = arr[period:] - arr[:-period]
    return math.sqrt(float(np.sum(diffs * diffs)) / n_diff)


def forecast_naive(y: Sequence[float] | np.ndarray, h: int) -> np.ndarray:
    """Forecast ``h`` steps by repeating the last observation of ``y``."""
    horizon = _validate_positive_int(h, "h")
    arr = _as_1d_float64(y)
    if len(arr) < 1:
        raise ValueError("Naive requires at least 1 observation")
    return np.full(horizon, float(arr[-1]), dtype=np.float64)


def forecast_seasonal_naive(
    y: Sequence[float] | np.ndarray,
    h: int,
    season_length: int,
) -> np.ndarray:
    """Forecast ``h`` steps by cycling the last ``season_length`` observations."""
    horizon = _validate_positive_int(h, "h")
    period = _validate_positive_int(season_length, "season_length")
    arr = _as_1d_float64(y)
    if len(arr) < period:
        raise ValueError(
            f"SeasonalNaive(season_length={period}) requires at least {period} "
            f"observations, got {len(arr)}"
        )
    tail = arr[-period:]
    indices = np.arange(horizon, dtype=np.intp) % period
    return np.array(tail[indices], dtype=np.float64, copy=True)


def forecast_series(
    y: Sequence[float] | np.ndarray,
    spec: BaselineSpec,
    h: int,
) -> np.ndarray:
    """Dispatch a single-series forecast using an immutable baseline spec."""
    if isinstance(spec, Naive):
        return forecast_naive(y, h)
    if isinstance(spec, SeasonalNaive):
        return forecast_seasonal_naive(y, h, spec.season_length)
    if isinstance(spec, CrostonClassic):
        return forecast_croston_classic(y, h)
    if isinstance(spec, CrostonSBA):
        return forecast_croston_sba(y, h)
    if isinstance(spec, WindowAverage):
        return forecast_window_average(y, h, spec.window_size)
    if isinstance(spec, TSB):
        return forecast_tsb(y, h, spec.alpha_d, spec.alpha_p)
    raise TypeError(f"unsupported baseline spec: {spec!r}")


def forecast_batch(
    histories: Sequence[Sequence[float]] | np.ndarray,
    spec: BaselineSpec,
    h: int,
) -> np.ndarray:
    """Forecast ``h`` point steps for equal-length 2D histories ``(n_series, n_time)``.

    Pure NumPy point-forecast batch interface (no native intervals). All baseline
    specs are accepted and match row-by-row ``forecast_series`` outputs; ``Naive``,
    ``SeasonalNaive``, and ``WindowAverage`` are vectorized, while intermittent
    demand methods (``CrostonClassic``, ``CrostonSBA``, ``TSB``) reuse the exact
    per-row sequential recurrence and do not promise speedup.

    The entire batch is validated atomically before any result is returned:
    - Rejects empty batches, non-2D/ragged/non-numeric inputs, short histories,
      and non-finite values across all specs (``ValueError``; element errors carry
      ``code="invalid_data"`` and ``context={"row": r, "column": c}``).
    - Rejects negative values for intermittent specs after finite validation.
    - Rejects non-finite computed forecasts with ``FloatingPointError`` carrying
      ``context={"row": r}`` and emits no RuntimeWarning.
    """
    need = required_history(spec)
    horizon = _validate_positive_int(h, "h")
    name = type(spec).__name__
    arr = _as_2d_float64(histories)
    n_series, n_time = arr.shape
    if n_time < need:
        raise ValueError(
            f"{name} requires at least {need} observations per series, got {n_time}"
        )

    if isinstance(spec, Naive):
        _validate_batch_values(arr, name)
        out = np.empty((n_series, horizon), dtype=np.float64, order="C")
        out[:] = arr[:, -1:]
        return out

    if isinstance(spec, SeasonalNaive):
        _validate_batch_values(arr, name)
        period = spec.season_length
        tail = arr[:, -period:]
        out = np.empty((n_series, horizon), dtype=np.float64, order="C")
        if horizon <= period:
            out[:] = tail[:, :horizon]
        else:
            out[:, :period] = tail
            filled = period
            while filled < horizon:
                step = min(filled, horizon - filled)
                out[:, filled : filled + step] = out[:, :step]
                filled += step
        return out

    if isinstance(spec, WindowAverage):
        _validate_batch_values(arr, name)
        means = _window_means_exact(arr[:, -spec.window_size :])
        if not np.all(np.isfinite(means)):
            bad_row = int(np.flatnonzero(~np.isfinite(means))[0])
            raise _BatchFloatingPointError(
                f"WindowAverage produced a non-finite forecast at row {bad_row}",
                row=bad_row,
            )
        out = np.empty((n_series, horizon), dtype=np.float64, order="C")
        out[:] = means[:, np.newaxis]
        return out

    if isinstance(spec, (CrostonClassic, CrostonSBA)):
        _validate_batch_values(arr, name, non_negative=True)
        factor = _SBA_FACTOR if isinstance(spec, CrostonSBA) else 1.0
        means = np.empty(n_series, dtype=np.float64)
        for row_idx in range(n_series):
            row = arr[row_idx]
            if float(row.max()) == 0.0:
                means[row_idx] = 0.0
            else:
                val = _croston_classic_mean(row) * factor
                if not math.isfinite(val):
                    raise _BatchFloatingPointError(
                        f"{name} produced a non-finite forecast at row {row_idx}",
                        row=row_idx,
                    )
                means[row_idx] = val
        out = np.empty((n_series, horizon), dtype=np.float64, order="C")
        out[:] = means[:, np.newaxis]
        return out

    if isinstance(spec, TSB):
        _validate_batch_values(arr, name, non_negative=True)
        a_d = spec.alpha_d
        a_p = spec.alpha_p
        means = np.empty(n_series, dtype=np.float64)
        for row_idx in range(n_series):
            row = arr[row_idx]
            if float(row.max()) == 0.0:
                means[row_idx] = 0.0
            else:
                positive = row > 0.0
                demands = row[positive]
                probs = positive.astype(np.float64, copy=False)
                demand_level = _ses_level(demands, a_d)
                prob_level = _ses_level(probs, a_p)
                val = prob_level * demand_level
                if not math.isfinite(val):
                    raise _BatchFloatingPointError(
                        f"TSB produced a non-finite forecast at row {row_idx}",
                        row=row_idx,
                    )
                means[row_idx] = val
        out = np.empty((n_series, horizon), dtype=np.float64, order="C")
        out[:] = means[:, np.newaxis]
        return out

    raise TypeError(f"unsupported baseline spec: {spec!r}")  # pragma: no cover


def forecast_with_intervals(
    y: Sequence[float] | np.ndarray,
    spec: BaselineSpec,
    h: int,
    *,
    levels: Sequence[int] | None = None,
) -> BaselineForecastResult:
    """Forecast ``h`` steps and optional native normal prediction intervals.

    Uses lag-``p`` residual RMS (``p=1`` for ``Naive``, ``p=season_length`` for
    ``SeasonalNaive``) scaled by ``sqrt(ceil(step / p))`` and standard normal
    two-sided quantiles. When history has only the minimum length ``p`` (no lag-``p``
    differences available), ``sigma`` is ``0.0`` and intervals have zero width.
    ``CrostonClassic``, ``CrostonSBA``, ``WindowAverage``, and ``TSB`` only
    support ``levels=None``.
    """
    if isinstance(spec, (CrostonClassic, CrostonSBA, WindowAverage, TSB)):
        horizon = _validate_positive_int(h, "h")
        if levels is not None:
            raise ValueError(
                f"{type(spec).__name__} does not support native prediction intervals; pass levels=None"
            )
        mean = forecast_series(y, spec, horizon)
        mean.flags.writeable = False
        return BaselineForecastResult(mean=mean)
    if isinstance(spec, Naive):
        period = 1
    elif isinstance(spec, SeasonalNaive):
        period = spec.season_length
    else:
        raise TypeError(f"unsupported baseline spec: {spec!r}")

    horizon = _validate_positive_int(h, "h")
    sorted_levels = _validate_levels(levels)
    arr = _as_1d_float64(y)
    if len(arr) < period:
        if isinstance(spec, Naive):
            raise ValueError("Naive requires at least 1 observation")
        raise ValueError(
            f"SeasonalNaive(season_length={period}) requires at least {period} "
            f"observations, got {len(arr)}"
        )

    if isinstance(spec, Naive):
        mean = np.full(horizon, float(arr[-1]), dtype=np.float64)
    else:
        tail = arr[-period:]
        indices = np.arange(horizon, dtype=np.intp) % period
        mean = np.array(tail[indices], dtype=np.float64, copy=True)
    mean.flags.writeable = False

    if sorted_levels is None:
        return BaselineForecastResult(mean=mean)

    sigma = _compute_baseline_sigma(arr, period)
    k = (np.arange(horizon, dtype=np.int64) // period) + 1
    sigmah = sigma * np.sqrt(k.astype(np.float64))

    lower_map: dict[int, np.ndarray] = {}
    upper_map: dict[int, np.ndarray] = {}
    for lv in sorted_levels:
        z = _STANDARD_NORMAL.inv_cdf(0.5 + lv / 200.0)
        lo = np.array(mean - z * sigmah, dtype=np.float64, copy=True)
        hi = np.array(mean + z * sigmah, dtype=np.float64, copy=True)
        lo.flags.writeable = False
        hi.flags.writeable = False
        lower_map[lv] = lo
        upper_map[lv] = hi

    return BaselineForecastResult(
        mean=mean,
        levels=sorted_levels,
        lower=MappingProxyType(lower_map),
        upper=MappingProxyType(upper_map),
    )
