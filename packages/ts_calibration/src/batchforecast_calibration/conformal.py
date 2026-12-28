"""Per-step conformal distribution interval calibration.

Given a point forecast vector ``m`` of length ``h``, a ``K x h`` matrix of
non-negative historical absolute errors (``K >= 2``), and integer confidence
levels in ``1..99``, computes two-sided calibrated bounds independently for
each step ``j``.

This module uses only the Python standard library and knows nothing about
time series, timestamps, models, DataFrames, or other project packages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import numbers
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class CalibratedIntervals:
    """Two-sided calibrated intervals keyed by ascending integer level."""

    lower: Mapping[int, tuple[float, ...]]
    upper: Mapping[int, tuple[float, ...]]


def _is_bool_like(value: Any) -> bool:
    return isinstance(value, bool) or type(value).__name__ == "bool_"


def _as_finite_float(value: Any, context: str) -> float:
    if _is_bool_like(value) or not isinstance(value, numbers.Real):
        raise ValueError(f"{context} must be a finite real number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return 0.0 if num == 0.0 else num


def _to_sequence_items(obj: Any, context: str) -> list[Any]:
    if isinstance(obj, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{context} must be a sequence, got {type(obj).__name__}")
    ndim = getattr(obj, "ndim", None)
    if ndim is not None and ndim != 1:
        raise ValueError(f"{context} must be 1D, got ndim={ndim}")
    if isinstance(obj, Sequence):
        return list(obj)
    try:
        len(obj)
        return list(obj)
    except TypeError as exc:
        raise ValueError(f"{context} must be a sized sequence, got {type(obj).__name__}") from exc


def _to_2d_rows(obj: Any, context: str) -> list[list[Any]]:
    if isinstance(obj, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{context} must be a 2D sequence of rows, got {type(obj).__name__}")
    ndim = getattr(obj, "ndim", None)
    if ndim is not None and ndim != 2:
        raise ValueError(f"{context} must be 2D, got ndim={ndim}")
    try:
        len(obj)
        raw_rows = list(obj)
    except TypeError as exc:
        raise ValueError(
            f"{context} must be a 2D sequence of rows, got {type(obj).__name__}"
        ) from exc
    return [_to_sequence_items(row, f"{context} row {idx}") for idx, row in enumerate(raw_rows)]


def _validate_levels(levels: Any) -> tuple[int, ...]:
    raw_levels = _to_sequence_items(levels, "levels")
    if len(raw_levels) == 0:
        raise ValueError("levels must be non-empty")
    seen: set[int] = set()
    parsed: list[int] = []
    for lv in raw_levels:
        if _is_bool_like(lv) or not isinstance(lv, numbers.Integral):
            raise ValueError(f"each level must be an integer in 1..99, got {lv!r}")
        iv = int(lv)
        if iv < 1 or iv > 99:
            raise ValueError(f"each level must be between 1 and 99, got {iv}")
        if iv in seen:
            raise ValueError(f"levels must not contain duplicates, got duplicate {iv}")
        seen.add(iv)
        parsed.append(iv)
    return tuple(sorted(parsed))


def calibrate_intervals(
    point_forecast: Any,
    abs_errors: Any,
    levels: Any,
) -> CalibratedIntervals:
    """Calibrate two-sided prediction intervals using per-step conformal distribution.

    For each horizon step ``j``, forms the ``2K`` symmetric values
    ``m[j] - abs_errors[i][j]`` and ``m[j] + abs_errors[i][j]``, sorts them, and
    selects 1-based order statistics:

    - lower: ``clamp(floor((2K + 1) * (100 - L) / 200), 1, 2K)``
    - upper: ``clamp(ceil((2K + 1) * (100 + L) / 200), 1, 2K)``

    Exact integer division is used to avoid floating-point rank drift.
    No interpolation and no pooling across steps are performed.
    """
    raw_mean = _to_sequence_items(point_forecast, "point_forecast")
    if len(raw_mean) == 0:
        raise ValueError("point_forecast must be non-empty")
    mean = [_as_finite_float(v, f"point_forecast[{j}]") for j, v in enumerate(raw_mean)]
    horizon = len(mean)

    raw_rows = _to_2d_rows(abs_errors, "abs_errors")
    k = len(raw_rows)
    if k < 2:
        raise ValueError(f"abs_errors must have at least 2 windows (K >= 2), got {k}")

    errors: list[list[float]] = []
    for i, row in enumerate(raw_rows):
        if len(row) != horizon:
            raise ValueError(
                f"abs_errors row {i} length {len(row)} does not match point_forecast length {horizon}"
            )
        parsed_row: list[float] = []
        for j, val in enumerate(row):
            err = _as_finite_float(val, f"abs_errors[{i}][{j}]")
            if err < 0.0:
                raise ValueError(f"abs_errors[{i}][{j}] must be non-negative, got {err}")
            parsed_row.append(err)
        errors.append(parsed_row)

    sorted_levels = _validate_levels(levels)

    n_samples = 2 * k
    denom = 200
    rank_pairs: list[tuple[int, int, int]] = []
    for lv in sorted_levels:
        lo_rank = ((n_samples + 1) * (100 - lv)) // denom
        hi_rank = ((n_samples + 1) * (100 + lv) + (denom - 1)) // denom
        lo_rank = max(1, min(n_samples, lo_rank))
        hi_rank = max(1, min(n_samples, hi_rank))
        rank_pairs.append((lv, lo_rank - 1, hi_rank - 1))

    lower_lists: dict[int, list[float]] = {lv: [] for lv in sorted_levels}
    upper_lists: dict[int, list[float]] = {lv: [] for lv in sorted_levels}

    for j in range(horizon):
        m_j = mean[j]
        signed_samples: list[float] = []
        for i in range(k):
            err = errors[i][j]
            lo_val = m_j - err
            hi_val = m_j + err
            if not (math.isfinite(lo_val) and math.isfinite(hi_val)):
                raise ValueError(f"non-finite calibrated sample at step {j}")
            signed_samples.append(lo_val)
            signed_samples.append(hi_val)
        signed_samples.sort()

        for lv, lo_idx, hi_idx in rank_pairs:
            lower_lists[lv].append(signed_samples[lo_idx])
            upper_lists[lv].append(signed_samples[hi_idx])

    return CalibratedIntervals(
        lower=MappingProxyType({lv: tuple(vals) for lv, vals in lower_lists.items()}),
        upper=MappingProxyType({lv: tuple(vals) for lv, vals in upper_lists.items()}),
    )
