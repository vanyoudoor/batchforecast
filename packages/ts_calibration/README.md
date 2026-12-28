# `batchforecast_calibration`: Per-Step Historical-Error Calibration

Distribution name: `batchforecast-calibration`.

Standalone prediction-interval calibration module depending only on the Python standard library (also accepts 1D/2D `numpy.ndarray` inputs directly).

## Scope and Boundaries

- Given a point forecast vector `point_forecast` (length `h`), a nonnegative matrix of historical absolute errors `abs_errors` (shape `K × h`, `K >= 2`), and integer confidence levels `levels` (`1..99`), produces two-sided calibrated intervals independently for each horizon step using the default `conformal_distribution` rule.
- Computed step by step with no cross-step pooling, interpolation, or clipping of negative bounds.
- Does not run models, split time windows, or recognize entities or timestamps. Does not depend on `pandas`, the main project, or any sibling package.

## Calibration Rule

For horizon step `j`, form the `2K` symmetric values `m[j] ± abs_errors[i][j]` and sort them in ascending order. For level `L` (`1..99`), pick the 1-based `k_lo`-th and `k_hi`-th order statistics:

- Lower rank: `clamp(floor((2K + 1) * (100 - L) / 200), 1, 2K)`
- Upper rank: `clamp(ceil((2K + 1) * (100 + L) / 200), 1, 2K)`

Exact integer division is used throughout to avoid floating-point rank drift.

## Quick Example

```python
from batchforecast_calibration import calibrate_intervals

res = calibrate_intervals(
    [21.0, 21.0],
    [[1.0, 5.0], [2.0, 1.0], [10.0, 11.0]],
    [80, 1, 20],
)
# res.lower[20] == (19.0, 16.0), res.upper[20] == (23.0, 26.0)
# res.lower[80] == (11.0, 10.0), res.upper[80] == (31.0, 32.0)
```

## Public API

| Function / Type | Signature and return type |
|---|---|
| `calibrate_intervals` | `calibrate_intervals(point_forecast, abs_errors, levels) -> CalibratedIntervals` |

### `CalibratedIntervals` fields

- `lower`: Read-only mapping (`MappingProxyType[int, tuple[float, ...]]`) keyed by ascending `int` levels, with `h`-tuples of floats.
- `upper`: Same structure for upper bounds.

## Input Constraints

- `point_forecast`: Non-empty 1D sequence of finite real numbers (length `h`; rejects booleans, mappings, and string/bytes containers).
- `abs_errors`: 2D sequence of shape `K × h` (`K >= 2`) containing nonnegative finite real numbers; rejects negatives, non-finite values, booleans, and ragged rows.
- `levels`: Non-empty sequence of unique integers in `1..99` (returned in ascending order).
- `-0.0` normalizes to `0.0`.

## Failure Semantics

Invalid inputs (wrong dimensions, mismatched lengths, negative errors, `K < 2`, non-finite values, booleans, or invalid/duplicate levels) and non-finite symmetric sample values raise plain `ValueError` (no structured error code).

## Current Limitations

- Implements only the default `conformal_distribution` symmetric per-step empirical distribution rule; `conformal_error`, interpolated quantiles, and cross-step pooling are not supported.
- With small `K` (such as `K=2` or `K=3`), multiple confidence levels may land on identical ranks and return identical interval widths. Levels are nominal empirical levels with no coverage guarantee.
- Callers are responsible for leak-free historical prefixes, consistent inner expanding-window lengths, and prechecking all `K` calibration windows.
