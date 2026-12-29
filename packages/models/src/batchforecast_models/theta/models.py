"""Pure single-series AutoTheta wrapper around the extracted Theta kernel.

This module knows nothing about tables, entity IDs, timestamps, or output columns.
"""

from __future__ import annotations

import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import datetime
import math
from types import MappingProxyType

import numpy as np

_MIN_HISTORY = 4
_MAX_SAFE_INT = 1 << 53  # 9007199254740992, exact integer bound for IEEE float64


def _load_kernel():
    try:
        from ._kernel import theta as kernel_theta
    except ImportError as exc:
        if "_lib" in str(exc):
            raise ImportError(
                "batchforecast_models.theta C++ extension (_lib) is not available in this Python environment. "
                "Reinstall batchforecast-models in a clean environment with a C++20 compiler and "
                "EIGEN_INCLUDE_DIR pointing to the Eigen header root."
            ) from exc
        raise
    return kernel_theta


class _InvalidOption(ValueError):
    code = "invalid_option"

    def __init__(self, name: str):
        super().__init__(f"{name} must be a positive integer")
        self.context = {"parameter": name}


def _is_integer(value: object) -> bool:
    # np.timedelta64 is a subclass of np.integer, and bool is a subclass of int.
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_, np.timedelta64)
    )


def _validate_positive_int(value: int, name: str) -> int:
    if not _is_integer(value) or int(value) <= 0:
        raise _InvalidOption(name)
    return int(value)


def _validate_ndarray(arr: np.ndarray) -> np.ndarray:
    if arr.ndim != 1:
        raise ValueError(f"y must be a 1D sequence, got shape {arr.shape}")
    dtype = arr.dtype
    if dtype == np.bool_:
        raise ValueError("y must be real numeric, got boolean dtype")
    if np.issubdtype(dtype, np.timedelta64) or np.issubdtype(dtype, np.datetime64):
        raise ValueError(f"y must be real numeric, got date/duration dtype {dtype}")
    if np.issubdtype(dtype, np.complexfloating):
        raise ValueError(f"y must be real numeric, got complex dtype {dtype}")
    if np.issubdtype(dtype, np.integer):
        if np.issubdtype(dtype, np.signedinteger):
            if np.any(arr > _MAX_SAFE_INT) or np.any(arr < -_MAX_SAFE_INT):
                raise ValueError(
                    f"integer values in y must lie within [-{_MAX_SAFE_INT}, {_MAX_SAFE_INT}] "
                    "for exact float64 representation"
                )
        elif np.any(arr > _MAX_SAFE_INT):
            raise ValueError(
                f"unsigned integer values in y must not exceed {_MAX_SAFE_INT} "
                "for exact float64 representation"
            )
    elif np.issubdtype(dtype, np.floating):
        if dtype.itemsize > 8:
            raise ValueError(
                f"y must use IEEE float16/float32/float64 dtype, got extended-precision {dtype}"
            )
    else:
        raise ValueError(f"y must be real numeric, got dtype {dtype}")
    return np.array(arr, dtype=np.float64, copy=True, order="C")


def _validate_sequence_elements(seq: Sequence[object]) -> np.ndarray:
    values: list[float] = []
    for idx, item in enumerate(seq):
        if isinstance(item, (bool, np.bool_)):
            raise ValueError(f"y must not contain boolean values (index {idx})")
        if isinstance(
            item, (np.timedelta64, np.datetime64, datetime.date, datetime.timedelta)
        ):
            raise ValueError(f"y must not contain date or duration values (index {idx})")
        if isinstance(item, (complex, np.complexfloating)):
            raise ValueError(f"y must be real numeric, got complex value at index {idx}")
        if isinstance(item, (int, np.integer)):
            iv = int(item)
            if iv > _MAX_SAFE_INT or iv < -_MAX_SAFE_INT:
                raise ValueError(
                    f"integer value at index {idx} exceeds exact float64 range "
                    f"[-{_MAX_SAFE_INT}, {_MAX_SAFE_INT}]"
                )
            values.append(float(iv))
        elif isinstance(item, (float, np.floating)):
            if isinstance(item, np.floating) and item.dtype.itemsize > 8:
                raise ValueError(
                    f"y must not contain extended-precision float at index {idx}: {item.dtype}"
                )
            fv = float(item)
            if not math.isfinite(fv):
                raise ValueError("AutoTheta requires finite observations")
            values.append(fv)
        elif isinstance(item, (Sequence, np.ndarray)) and not isinstance(
            item, (str, bytes, bytearray)
        ):
            raise ValueError(f"y must be a 1D sequence, got nested container at index {idx}")
        else:
            raise ValueError(
                f"y must contain only real numeric values, got {type(item).__name__} at index {idx}"
            )
    return np.array(values, dtype=np.float64, copy=True, order="C")


def _as_1d_finite_float64(y: Sequence[float] | np.ndarray) -> np.ndarray:
    if np.ma.isMaskedArray(y):
        raise ValueError("y must not be a masked array")
    if isinstance(y, (str, bytes, bytearray, Mapping, set, frozenset)) or y is None:
        raise ValueError(f"y must be a 1D real numeric sequence, got {type(y).__name__}")
    if isinstance(
        y,
        (
            bool,
            np.bool_,
            int,
            float,
            complex,
            np.generic,
            datetime.date,
            datetime.timedelta,
        ),
    ):
        raise ValueError(f"y must be a 1D sequence, got scalar {type(y).__name__}")

    if isinstance(y, range):
        if len(y) < _MIN_HISTORY:
            raise ValueError(
                f"AutoTheta requires at least {_MIN_HISTORY} observations, got {len(y)}"
            )
        lo, hi = y[0], y[-1]
        if abs(lo) > _MAX_SAFE_INT or abs(hi) > _MAX_SAFE_INT:
            raise ValueError(
                f"integer values in y must lie within [-{_MAX_SAFE_INT}, {_MAX_SAFE_INT}] "
                "for exact float64 representation"
            )
        out = np.array(y, dtype=np.float64, copy=True, order="C")
    elif isinstance(y, (np.ndarray, memoryview, array.array)):
        out = _validate_ndarray(np.asarray(y))
    elif isinstance(y, Sequence):
        out = _validate_sequence_elements(y)
    elif hasattr(y, "__array__") or hasattr(y, "__array_interface__"):
        out = _validate_ndarray(np.asarray(y))
    else:
        raise ValueError(f"y must be a 1D real numeric sequence, got {type(y).__name__}")

    if len(out) < _MIN_HISTORY:
        raise ValueError(
            f"AutoTheta requires at least {_MIN_HISTORY} observations, got {len(out)}"
        )
    if not np.all(np.isfinite(out)):
        raise ValueError("AutoTheta requires finite observations")
    return out


@dataclass(frozen=True)
class AutoTheta:
    """Automatic Theta specification (default normal STM/OTM/DSTM/DOTM search)."""

    season_length: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "season_length",
            _validate_positive_int(self.season_length, "season_length"),
        )


@dataclass(frozen=True)
class CandidateDiagnostic:
    """Per-candidate fitting record for one Theta model family.

    ``objective`` is the upstream selection criterion
    ``sum(e[3:]^2) / max(mean(|y_work|), 1e-10)`` on the working (possibly
    deseasonalized) series (NOT AICc). ``working_mse`` is ``mean(e[3:]^2)`` on
    that same working series.
    """

    model: str
    status: str
    objective: float
    working_mse: float
    nit: int
    converged: bool
    reason: str | None
    params: Mapping[str, float] | None


@dataclass(frozen=True)
class ThetaForecastResult:
    """Single-series AutoTheta point forecast with structure and optimization diagnostics.

    Note: ``objective`` is the upstream selection criterion
    ``sum(e[3:]^2) / max(mean(|y_work|), 1e-10)`` (NOT AICc). ``working_mse`` is
    ``mean(e[3:]^2)`` on the working (possibly deseasonalized) series.
    """

    mean: np.ndarray
    model: str
    season_length: int
    decompose: bool
    requested_decomposition: str
    decomposition_type: str
    fallback_reason: str | None
    seasonal_stat: float | None
    objective: float
    working_mse: float
    params: Mapping[str, float]
    candidates: tuple[CandidateDiagnostic, ...]


def required_history(spec: AutoTheta) -> int:
    """Return the minimum history length required by ``spec`` (at least 4)."""
    if not isinstance(spec, AutoTheta):
        raise TypeError(f"expected AutoTheta spec, got {spec!r}")
    return _MIN_HISTORY


def fit_and_forecast(
    y: Sequence[float] | np.ndarray,
    spec: AutoTheta,
    h: int,
) -> ThetaForecastResult:
    """Fit default AutoTheta to one finite 1D real series and return ``h``-step mean.

    Searches ``STM``, ``OTM``, ``DSTM``, and ``DOTM`` on the working (possibly
    deseasonalized) series and selects the candidate with the lowest in-sample
    ``objective``. Raises ``RuntimeError`` if no candidate fits or if the
    lowest-objective candidate fails to converge (never silently switches to a
    runner-up).
    """
    if not isinstance(spec, AutoTheta):
        raise TypeError(f"expected AutoTheta spec, got {spec!r}")
    horizon = _validate_positive_int(h, "h")
    arr = _as_1d_finite_float64(y)
    kernel = _load_kernel()

    fitted = kernel.auto_theta_normal(
        y=arr,
        m=spec.season_length,
        nmse=3,
        decomposition_type="multiplicative",
    )
    mean = kernel.forecast_theta_normal(fitted, h=horizon)
    mean = np.array(mean, dtype=np.float64, copy=True)
    if mean.ndim != 1 or len(mean) != horizon or not np.all(np.isfinite(mean)):
        raise RuntimeError(f"AutoTheta produced invalid forecast array: {mean!r}")
    mean.flags.writeable = False

    cands = tuple(
        CandidateDiagnostic(
            model=str(c["model"]),
            status=str(c["status"]),
            objective=float(c["objective"]),
            working_mse=float(c["working_mse"]),
            nit=int(c["nit"]),
            converged=bool(c["converged"]),
            reason=c["reason"],
            params=MappingProxyType(dict(c["params"])) if c["params"] is not None else None,
        )
        for c in fitted["candidates"]
    )
    return ThetaForecastResult(
        mean=mean,
        model=str(fitted["modeltype"]),
        season_length=int(fitted["m"]),
        decompose=bool(fitted["decompose"]),
        requested_decomposition=str(fitted["requested_decomposition"]),
        decomposition_type=str(fitted["decomposition_type"]),
        fallback_reason=fitted["fallback_reason"],
        seasonal_stat=fitted["seasonal_stat"],
        objective=float(fitted["objective"]),
        working_mse=float(fitted["working_mse"]),
        params=MappingProxyType(dict(fitted["par"])),
        candidates=cands,
    )


def forecast_series(
    y: Sequence[float] | np.ndarray,
    spec: AutoTheta,
    h: int,
) -> np.ndarray:
    """Return ``h``-step point forecasts as a fresh writeable 1D float64 array."""
    return np.array(fit_and_forecast(y, spec, h).mean, dtype=np.float64, copy=True)
