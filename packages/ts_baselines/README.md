# `batchforecast_baselines`: Baseline and Intermittent-Demand Forecasting

Distribution name: `batchforecast-baselines`.

Standalone single-series and equal-length 2D batch forecasting module independent of `batchforecast` and `pandas`. Depends only on the Python standard library (including `statistics.NormalDist`) and `numpy`, with no heavy dependencies such as `scipy`.

## Scope and Boundaries

- Given a 1D numeric history, a model spec, and horizon `h`, produces `h` ordered `float64` point forecasts. `Naive` and `SeasonalNaive` can optionally also return native two-sided normal prediction intervals.
- `forecast_batch` provides pure-NumPy equal-length 2D batch point forecasting: `(n_series, n_time) -> (n_series, h)` (no native intervals).
- Knows nothing about tables, entity keys, timestamps, origin dates, or output column names; does not import the main project or any sibling package.
- All model specs are immutable and stateless; forecasting functions never mutate input arrays.

## Supported Model Specs

| Spec (with parameters and defaults) | Forecasting rule | Min history | Native intervals | Observation constraints |
|---|---|---|---|---|
| `Naive()` | Repeats the last observed value | `1` | Yes | Single-series does not reject non-finite values; batch rejects non-finite values |
| `SeasonalNaive(season_length: int)` | Cycles forward from the first point of the last `season_length` observations | `season_length` | Yes | Single-series does not reject non-finite values; batch rejects non-finite values |
| `WindowAverage(window_size: int)` | Repeats the arithmetic mean of the last `window_size` observations | `window_size` | No | Finite real numbers (negative values allowed) |
| `CrostonClassic()` | Classic Croston (1972) with fixed smoothing coefficient `0.1` | `1` | No | Finite nonnegative (`-0.0` treated as `+0.0`) |
| `CrostonSBA()` | Syntetos-Boylan Approximation: `0.95 * CrostonClassic` | `1` | No | Finite nonnegative (`-0.0` treated as `+0.0`) |
| `TSB(alpha_d: float, alpha_p: float)` | Teunter-Syntetos-Babai (2011) intermittent-demand method | `1` | No | Finite nonnegative (`-0.0` treated as `+0.0`) |

Intermittent-demand definitions:
- `CrostonClassic`: Smooths positive demand sizes and inter-demand intervals separately (the first interval counts from period 1 to the first positive demand; trailing zeros do not update state). The forecast is the ratio of smoothed size to smoothed interval; all-zero series forecast `+0.0`.
- `CrostonSBA`: Reuses `CrostonClassic` validation, state updates, and all-zero handling, multiplying non-zero forecasts by `0.95`.
- `TSB`: `alpha_d` smooths positive demand sizes (leading, interior, and trailing zeros do not update demand level), while `alpha_p` applies SES smoothing to the occurrence indicator `1[y > 0]` across all periods (trailing zeros decay demand probability). The forecast is `prob_level * demand_level`; all-zero series forecast `+0.0`. Each `alpha` lies in the closed interval `[0, 1]`: `0` freezes the initial level and `1` uses the latest value.

## Quick Example

```python
from batchforecast_baselines import (
    CrostonSBA,
    Naive,
    SeasonalNaive,
    TSB,
    WindowAverage,
    forecast_batch,
    forecast_naive,
    forecast_seasonal_naive,
    forecast_series,
    forecast_window_average,
    forecast_with_intervals,
    required_history,
)

y = [2, 8, 2, 8, 2, 8]
forecast_naive(y, h=2)                            # array([8., 8.])
forecast_seasonal_naive(y, h=2, season_length=2)  # array([2., 8.])
forecast_window_average(y, h=2, window_size=3)    # array([6., 6.])

spec = SeasonalNaive(season_length=2)
required_history(spec)                            # 2
forecast_series([2, 8, 4, 6], spec, h=5)          # array([4., 6., 4., 6., 4.])

res = forecast_with_intervals([2, 8, 4, 6], spec, h=5, levels=[95, 80])
# res.levels -> (80, 95)
# res.mean, res.lower[80], res.upper[80], res.lower[95], res.upper[95] (all read-only arrays)

# Equal-length 2D batch point forecast: (n_series, n_time) -> (n_series, h)
batch_out = forecast_batch([[2, 8, 4, 6], [1, 3, 5, 7]], SeasonalNaive(2), h=3)
# array([[4., 6., 4.], [5., 7., 5.]])

# Intermittent-demand examples
forecast_series([0, 2, 0, 0, 4, 0], CrostonSBA(), h=2)
forecast_series([0, 2, 0, 0, 4, 0], TSB(alpha_d=0.2, alpha_p=0.3), h=2)
```

## Public API

| Function / Type | Signature and return type |
|---|---|
| `forecast_naive` | `forecast_naive(y, h: int) -> np.ndarray` |
| `forecast_seasonal_naive` | `forecast_seasonal_naive(y, h: int, season_length: int) -> np.ndarray` |
| `forecast_window_average` | `forecast_window_average(y, h: int, window_size: int) -> np.ndarray` |
| `forecast_croston_classic` | `forecast_croston_classic(y, h: int) -> np.ndarray` |
| `forecast_croston_sba` | `forecast_croston_sba(y, h: int) -> np.ndarray` |
| `forecast_tsb` | `forecast_tsb(y, h: int, alpha_d: float, alpha_p: float) -> np.ndarray` |
| `forecast_series` | `forecast_series(y, spec, h: int) -> np.ndarray` |
| `forecast_batch` | `forecast_batch(histories, spec, h: int) -> np.ndarray` |
| `forecast_with_intervals` | `forecast_with_intervals(y, spec, h: int, *, levels=None) -> BaselineForecastResult` |
| `required_history` | `required_history(spec) -> int` |

### `BaselineForecastResult` fields

- `mean`: Read-only `float64` array of length `h`.
- `levels`: Ascending `tuple[int, ...]`; `()` when `levels=None`.
- `lower` / `upper`: Read-only mappings (`MappingProxyType`) keyed by integer level, holding read-only `float64` arrays of length `h`; empty mappings when intervals are not requested.

### Native interval formula

Only `Naive` (lag `p=1`) and `SeasonalNaive` (lag `p=season_length`) support native intervals: `sigma` is the root mean square of lag-`p` differences; the standard deviation at 1-based horizon `step` is `sigma * sqrt(ceil(step / p))`, multiplied by the two-sided standard normal quantile `NormalDist().inv_cdf(0.5 + level / 200)`. Negative bounds are not clipped.

### `forecast_batch` behavior

- Accepts equal-length 2D `(n_series, n_time)` input and returns a freshly allocated, C-contiguous, writeable `(n_series, h)` `float64` array (`levels` is not supported).
- Supports all 6 specs with results matching row-by-row `forecast_series`.
- `Naive`, `SeasonalNaive`, and `WindowAverage` are vectorized (`WindowAverage` chunks non-C-contiguous large panels at 8 MiB to stay bit-for-bit aligned with 1D `.mean()`). `CrostonClassic`, `CrostonSBA`, and `TSB` keep exact row-by-row recurrence; speedup is not guaranteed for all models.

## Parameter and Input Constraints

- **Positive integers**: `season_length`, `window_size`, and `h` must be positive integers. They and `levels` elements accept Python/NumPy integers and reject booleans and `np.timedelta64`.
- **`TSB` smoothing coefficients**: `alpha_d` and `alpha_p` must be finite real numbers in `[0, 1]` (accepting Python/NumPy integers and floats). Range checks run at original precision before converting to Python `float`, rejecting extended-precision out-of-range values (such as `nextafter(longdouble(1), 2)` and values slightly below zero). `-0.0` normalizes to `0.0`. Booleans, timedeltas, complex numbers, strings, `NaN`/`inf`, out-of-range values, and large integers overflowing float conversion are rejected.
- **`levels`**: `None` or a non-empty 1D sequence of unique integer percentages in `1..99` (returned in ascending order). `WindowAverage`, `CrostonClassic`, `CrostonSBA`, and `TSB` reject non-`None` `levels` after validating `h` and before reading `y`.
- **Single-series input**: `y` must be a numeric 1D sequence or array (non-boolean).
- **Batch input**: `histories` must be a non-empty, equal-length, numeric 2D input (rejects empty batches, non-2D arrays, ragged lists, booleans, strings, complex numbers, objects, and timedeltas). Mixed Python lists follow NumPy promotion rules (note that mixing `int` and `bool` promotes to integers in `np.asarray`, matching the single-series convention).

## Failure Semantics

| Scenario | Exception type | Structured fields |
|---|---|---|
| Invalid spec constructor argument (`season_length`, `window_size`, `alpha_d`, `alpha_p`) or direct-call `h` | `ValueError` subclass | `.code == "invalid_option"`, `.context == {"parameter": <name>}` |
| Any row in `forecast_batch` has a non-finite value (all specs) or negative value (intermittent specs) | `ValueError` subclass | `.code == "invalid_data"`, `.context == {"row": r, "column": c}` (first invalid position in row-major order) |
| `forecast_batch` produces a non-finite output | `FloatingPointError` subclass | `.context == {"row": r}` (silent, no warning) |
| Single-series `WindowAverage` / `CrostonClassic` / `CrostonSBA` / `TSB` produces a non-finite output | `FloatingPointError` | None (silent, no warning) |
| Insufficient history, invalid single-series `y`/`levels`, `levels` passed to a spec without native intervals, or empty/non-2D/ragged/non-numeric batch | `ValueError` | No guaranteed error code |
| Unknown spec object | `TypeError` | None |

`forecast_batch` validates the entire batch atomically: spec and `h`, dimensions and dtype, history length, full-matrix finiteness (extended-precision values overflowing `float64` are reported as non-finite), and finally nonnegativity for intermittent-demand models.

## Current Limitations

- **Zero-width intervals at minimum history**: When history length equals the exact minimum (`1` for `Naive`, `p` for `SeasonalNaive(p)`), no lag-`p` differences exist, so `sigma=0` and both bounds equal the point forecast. This does not mean the forecast has no risk.
- Native intervals are nominal two-sided normal model intervals; actual coverage is not guaranteed, negative bounds are not clipped, and historical-error calibration is not included.
- Single-series `Naive` and `SeasonalNaive` do not reject `NaN`/`inf` inputs or outputs (`forecast_batch` rejects non-finite inputs uniformly across all specs).
- `WindowAverage`, `CrostonClassic`, `CrostonSBA`, and `TSB` have no native intervals; insufficient history raises immediately with no fallback or `NaN` padding.
- `forecast_batch` supports equal-length 2D point forecasts only, and intermittent-demand methods still recur row by row; speedup is not guaranteed for all models.
