"""Pure single-series AutoARIMA wrapper around the extracted ARIMA kernel.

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
        from ._kernel import arima as kernel_arima
    except ImportError as exc:
        if "_lib" in str(exc):
            raise ImportError(
                "batchforecast_models.arima C++ extension (_lib) is not available in this Python "
                "environment. Install a compatible batchforecast-models wheel, or build "
                "batchforecast-models from source with a C++20 compiler and EIGEN_INCLUDE_DIR "
                "pointing to the Eigen header root."
            ) from exc
        raise
    return kernel_arima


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
        raise ValueError("AutoARIMA requires at least 1 observation")
    if not np.all(np.isfinite(out)):
        raise ValueError("AutoARIMA requires finite observations")
    return out


@dataclass(frozen=True)
class AutoARIMA:
    """Automatic ARIMA specification (default stepwise AICc search, point forecast)."""

    season_length: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "season_length",
            _validate_positive_int(self.season_length, "season_length"),
        )


@dataclass(frozen=True)
class ArimaOrder:
    """Selected ARIMA(p,d,q)(P,D,Q)[m] order."""

    p: int
    d: int
    q: int
    P: int
    D: int
    Q: int
    m: int


@dataclass(frozen=True)
class ArimaForecastResult:
    """Single-series AutoARIMA forecast with optional native intervals and diagnostics."""

    mean: np.ndarray
    model: str
    order: ArimaOrder
    aicc: float
    has_drift: bool
    has_intercept: bool
    levels: tuple[int, ...] = ()
    lower: Mapping[int, np.ndarray] = field(default_factory=lambda: _EMPTY_INTERVALS)
    upper: Mapping[int, np.ndarray] = field(default_factory=lambda: _EMPTY_INTERVALS)


def required_history(spec: AutoARIMA) -> int:
    """Return the minimum number of observations accepted by ``spec``."""
    if not isinstance(spec, AutoARIMA):
        raise TypeError(f"expected AutoARIMA spec, got {spec!r}")
    return 1


def fit_and_forecast(
    y: Sequence[float] | np.ndarray,
    spec: AutoARIMA,
    h: int,
    *,
    levels: Sequence[int] | None = None,
) -> ArimaForecastResult:
    """Fit default AutoARIMA to a single finite series and return ``h``-step forecasts.

    When ``levels`` is provided (non-empty, unique integers in 1..99), native two-sided
    normal prediction intervals are computed from the same fitted model and keyed by
    level in ascending order.

    Defaults align with upstream ``statsforecast.models.AutoARIMA`` (notably
    ``approximation=False``, ``stepwise=True``, ``ic='aicc'``, ``distribution='normal'``).
    """
    if not isinstance(spec, AutoARIMA):
        raise TypeError(f"expected AutoARIMA spec, got {spec!r}")
    horizon = _validate_positive_int(h, "h")
    sorted_levels = _validate_levels(levels)
    arr = _as_1d_finite_float64(y)
    kernel = _load_kernel()

    try:
        with np.errstate(invalid="ignore"):
            fitted = kernel.auto_arima_f(
                x=arr,
                d=None,
                D=None,
                max_p=5,
                max_q=5,
                max_P=2,
                max_Q=2,
                max_order=5,
                max_d=2,
                max_D=1,
                start_p=2,
                start_q=2,
                start_P=1,
                start_Q=1,
                stationary=False,
                seasonal=True,
                ic="aicc",
                stepwise=True,
                nmodels=94,
                trace=False,
                approximation=False,
                method=None,
                truncate=None,
                xreg=None,
                test="kpss",
                test_kwargs=None,
                seasonal_test="seas",
                seasonal_test_kwargs=None,
                allowdrift=True,
                allowmean=True,
                blambda=None,
                biasadj=False,
                period=spec.season_length,
                SSinit="Gardner1980",
                distribution="normal",
            )
            fcst = kernel.forecast_arima(
                fitted,
                h=horizon,
                xreg=None,
                level=list(sorted_levels) if sorted_levels is not None else None,
            )
    except Exception as exc:
        raise RuntimeError(f"AutoARIMA fit/forecast failed: {exc}") from exc

    mean = np.array(fcst["mean"], dtype=np.float64, copy=True)
    if mean.ndim != 1 or len(mean) != horizon or not np.all(np.isfinite(mean)):
        raise RuntimeError(f"AutoARIMA produced invalid forecast array: {mean!r}")
    mean.flags.writeable = False

    lower_map: Mapping[int, np.ndarray] = _EMPTY_INTERVALS
    upper_map: Mapping[int, np.ndarray] = _EMPTY_INTERVALS
    if sorted_levels is not None:
        lower_df = fcst.get("lower")
        upper_df = fcst.get("upper")
        lo_dict: dict[int, np.ndarray] = {}
        hi_dict: dict[int, np.ndarray] = {}
        for lv in sorted_levels:
            # Pair bounds strictly by level label rather than positional column order.
            col = f"{lv}%"
            if (
                lower_df is None
                or upper_df is None
                or col not in lower_df.columns
                or col not in upper_df.columns
            ):
                raise RuntimeError(f"AutoARIMA did not produce interval column {col!r}")
            lo = np.array(lower_df[col], dtype=np.float64, copy=True)
            hi = np.array(upper_df[col], dtype=np.float64, copy=True)
            if lo.ndim != 1 or len(lo) != horizon or not np.all(np.isfinite(lo)):
                raise RuntimeError(
                    f"AutoARIMA produced invalid lower interval for level {lv}: {lo!r}"
                )
            if hi.ndim != 1 or len(hi) != horizon or not np.all(np.isfinite(hi)):
                raise RuntimeError(
                    f"AutoARIMA produced invalid upper interval for level {lv}: {hi!r}"
                )
            lo.flags.writeable = False
            hi.flags.writeable = False
            lo_dict[lv] = lo
            hi_dict[lv] = hi
        lower_map = MappingProxyType(lo_dict)
        upper_map = MappingProxyType(hi_dict)

    arma = fitted["arma"]
    order = ArimaOrder(
        p=int(arma[0]),
        d=int(arma[5]),
        q=int(arma[1]),
        P=int(arma[2]),
        D=int(arma[6]),
        Q=int(arma[3]),
        m=int(arma[4]),
    )
    raw_aicc = fitted.get("aicc")
    aicc = float(raw_aicc) if raw_aicc is not None else math.nan
    coefs = fitted.get("coef") or {}
    return ArimaForecastResult(
        mean=mean,
        model=kernel.arima_string(fitted).strip(),
        order=order,
        aicc=aicc,
        has_drift="drift" in coefs,
        has_intercept=("intercept" in coefs) or ("constant" in coefs),
        levels=sorted_levels if sorted_levels is not None else (),
        lower=lower_map,
        upper=upper_map,
    )


def forecast_series(
    y: Sequence[float] | np.ndarray,
    spec: AutoARIMA,
    h: int,
) -> np.ndarray:
    """Return ``h``-step point forecasts as a fresh 1D float64 array."""
    return np.array(fit_and_forecast(y, spec, h).mean, dtype=np.float64, copy=True)
