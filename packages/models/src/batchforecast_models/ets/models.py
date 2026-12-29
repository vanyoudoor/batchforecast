"""Pure single-series AutoETS wrapper around the extracted ETS kernel.

This module knows nothing about tables, entity IDs, timestamps, or output columns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType

import numpy as np

_EMPTY_INTERVALS: Mapping[int, np.ndarray] = MappingProxyType({})


def _load_kernel():
    try:
        from ._kernel import ets as kernel_ets
    except ImportError as exc:
        if "_lib" in str(exc):
            raise ImportError(
                "batchforecast_models.ets C++ extension (_lib) is not available in this Python environment. "
                "Reinstall batchforecast-models in a clean environment with a C++20 compiler and "
                "EIGEN_INCLUDE_DIR pointing to the Eigen header root."
            ) from exc
        raise
    return kernel_ets


class _InvalidOption(ValueError):
    code = "invalid_option"

    def __init__(self, name: str):
        super().__init__(f"{name} must be a positive integer")
        self.context = {"parameter": name}


def _is_integer(value: object) -> bool:
    # np.timedelta64 is an np.integer, and ns durations even support int().
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.timedelta64))


def _validate_positive_int(value: int, name: str) -> int:
    if not _is_integer(value) or int(value) <= 0:
        raise _InvalidOption(name)
    return int(value)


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


def _as_1d_finite_float64(y: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"y must be a 1D sequence, got shape {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)
    ):
        raise ValueError(f"y must be numeric, got dtype {arr.dtype}")
    out = np.array(arr, dtype=np.float64, copy=True)
    if len(out) < 1:
        raise ValueError("AutoETS requires at least 1 observation")
    if not np.all(np.isfinite(out)):
        raise ValueError("AutoETS requires finite observations")
    return out


@dataclass(frozen=True)
class AutoETS:
    """Automatic ETS specification (default ZZZ AICc search, normal analytic intervals)."""

    season_length: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "season_length",
            _validate_positive_int(self.season_length, "season_length"),
        )


@dataclass(frozen=True)
class EtsForecastResult:
    """Single-series AutoETS forecast with optional native intervals and diagnostics."""

    mean: np.ndarray
    model: str
    components: str
    error: str
    trend: str
    season: str
    damped: bool
    season_length: int
    aicc: float
    levels: tuple[int, ...] = ()
    lower: Mapping[int, np.ndarray] = field(default_factory=lambda: _EMPTY_INTERVALS)
    upper: Mapping[int, np.ndarray] = field(default_factory=lambda: _EMPTY_INTERVALS)


def required_history(spec: AutoETS) -> int:
    """Return the minimum pre-check history length accepted by ``spec``.

    Actual fittability still depends on series length and variability (for example,
    non-constant series with ``len(y) <= 6`` fail explicitly during fitting).
    """
    if not isinstance(spec, AutoETS):
        raise TypeError(f"expected AutoETS spec, got {spec!r}")
    return 1


def fit_and_forecast(
    y: Sequence[float] | np.ndarray,
    spec: AutoETS,
    h: int,
    *,
    levels: Sequence[int] | None = None,
) -> EtsForecastResult:
    """Fit default AutoETS to a single finite series and return ``h``-step forecasts.

    When ``levels`` is provided (non-empty, unique integers in 1..99), analytic native
    two-sided normal prediction intervals are computed from the same fitted model and
    keyed by level in ascending order.

    Defaults align with upstream ``statsforecast.models.AutoETS``: ``model='ZZZ'``,
    ``damped=None``, ``phi=None``, ``distribution='normal'``, ``ic='aicc'``,
    ``restrict=True``, ``allow_multiplicative_trend=False``.
    """
    if not isinstance(spec, AutoETS):
        raise TypeError(f"expected AutoETS spec, got {spec!r}")
    horizon = _validate_positive_int(h, "h")
    sorted_levels = _validate_levels(levels)
    arr = _as_1d_finite_float64(y)
    kernel = _load_kernel()

    try:
        fitted = kernel.ets_f(
            y=arr,
            m=spec.season_length,
            model="ZZZ",
            damped=None,
            phi=None,
            ic="aicc",
            restrict=True,
            allow_multiplicative_trend=False,
            distribution="normal",
        )
        components = fitted.get("components")
        if not isinstance(components, str) or len(components) != 4 or fitted.get("fit") is None:
            raise RuntimeError("no model able to be fitted")
        fcst = kernel.forecast_ets(
            fitted,
            h=horizon,
            level=list(sorted_levels) if sorted_levels is not None else None,
        )
    except Exception as exc:
        raise RuntimeError(f"AutoETS fit/forecast failed: {exc}") from exc

    mean = np.array(fcst["mean"], dtype=np.float64, copy=True)
    if mean.ndim != 1 or len(mean) != horizon or not np.all(np.isfinite(mean)):
        raise RuntimeError(f"AutoETS produced invalid forecast array: {mean!r}")
    mean.flags.writeable = False

    lower_map: Mapping[int, np.ndarray] = _EMPTY_INTERVALS
    upper_map: Mapping[int, np.ndarray] = _EMPTY_INTERVALS
    if sorted_levels is not None:
        lo_dict: dict[int, np.ndarray] = {}
        hi_dict: dict[int, np.ndarray] = {}
        for lv in sorted_levels:
            lo_key = f"lo-{lv}"
            hi_key = f"hi-{lv}"
            if lo_key not in fcst or hi_key not in fcst:
                raise RuntimeError(f"AutoETS did not produce interval keys for level {lv}")
            lo = np.array(fcst[lo_key], dtype=np.float64, copy=True)
            hi = np.array(fcst[hi_key], dtype=np.float64, copy=True)
            if lo.ndim != 1 or len(lo) != horizon or not np.all(np.isfinite(lo)):
                raise RuntimeError(
                    f"AutoETS produced invalid lower interval for level {lv}: {lo!r}"
                )
            if hi.ndim != 1 or len(hi) != horizon or not np.all(np.isfinite(hi)):
                raise RuntimeError(
                    f"AutoETS produced invalid upper interval for level {lv}: {hi!r}"
                )
            lo.flags.writeable = False
            hi.flags.writeable = False
            lo_dict[lv] = lo
            hi_dict[lv] = hi
        lower_map = MappingProxyType(lo_dict)
        upper_map = MappingProxyType(hi_dict)

    error, trend, season, damp_flag = components[0], components[1], components[2], components[3]
    damped = damp_flag != "N"
    model_str = fitted.get("method") or f"ETS({error},{trend}{'d' if damped else ''},{season})"
    raw_aicc = fitted.get("aicc")
    aicc = float(raw_aicc) if raw_aicc is not None else math.nan

    return EtsForecastResult(
        mean=mean,
        model=model_str,
        components=components,
        error=error,
        trend=trend,
        season=season,
        damped=damped,
        season_length=int(fitted["m"]),
        aicc=aicc,
        levels=sorted_levels if sorted_levels is not None else (),
        lower=lower_map,
        upper=upper_map,
    )


def forecast_series(
    y: Sequence[float] | np.ndarray,
    spec: AutoETS,
    h: int,
) -> np.ndarray:
    """Return ``h``-step point forecasts as a fresh 1D float64 array."""
    return np.array(fit_and_forecast(y, spec, h).mean, dtype=np.float64, copy=True)
