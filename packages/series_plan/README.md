# `batchforecast_series_plan`: Series Preparation and Time Planning

Distribution name: `batchforecast-series-plan`.

Standalone time-planning module independent of `batchforecast` and `pandas`. Depends only on the Python standard library and `numpy`.

## Scope and Boundaries

- Organizes interleaved, unsorted keyed observations into contiguous per-series histories sorted by entity ID ascending and timestamp ascending.
- Generates future time grids from each entity's own last observed timestamp, with overflow prechecks before allocation.
- Computes expanding backtest window bounds working backward from each entity's end (returning index bounds and read-only views without copying per-window history arrays).
- Knows nothing about forecast models or predicted values and does not import the main project or any sibling package.
- Returned `times`, `values`, `future_times`, and `target_times` arrays are all read-only `numpy.ndarray` objects.

## Quick Example

```python
from batchforecast_series_plan import plan_backtest, plan_future, prepare_series

prepared = prepare_series(
    entity_ids=["B", "A", "A", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
    times=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
    values=[1, 2, 8, 2, 2, 3, 8, 4, 2, 5, 8, 6],
    freq=1,
)
horizons = plan_future(prepared, freq=1, h=2)
# Both A and B receive future_times = array([7, 8])

plans = plan_backtest(prepared, h=2, n_windows=2, step_size=1)
# Each entity gets two windows: train_end=3 (cutoff=3, target_times=[4, 5]) and train_end=4 (cutoff=4, target_times=[5, 6])
# Pass only series.values[:win.train_end] when calling a model
```

## Public API

| Function / Type | Signature and return type | Description |
|---|---|---|
| `validate_freq` | `validate_freq(freq) -> int \| str` | Validates and returns normalized frequency; accepts only `1` / `"1"` (both normalized to `1`) or the supported strings below |
| `normalize_int_times` | `normalize_int_times(times) -> np.ndarray` | Validates 1D `int64` integer periods (preserving order, duplicates, and gaps) and returns a read-only `int64` array |
| `prepare_series` | `prepare_series(entity_ids, times, values, *, freq) -> tuple[PreparedSeries, ...]` | Groups, sorts, and checks continuity; returns a tuple of read-only series sorted by `entity_id` ascending |
| `validate_last_time` | `validate_last_time(last_time, *, freq) -> int \| np.datetime64` | Validates the type, anchor alignment, and range of a single last timestamp without requiring the next period to be representable |
| `make_future_times` | `make_future_times(last_time, *, freq, h: int) -> np.ndarray` | Advances a single last timestamp forward by `h` steps with an overflow precheck |
| `plan_future` | `plan_future(series, *, freq, h: int) -> tuple[FutureHorizon, ...]` | Advances each entity forward by `h` steps from its own last timestamp; all entities pass the range precheck first |
| `window_span` | `window_span(*, h: int, n_windows: int, step_size: int = 1) -> int` | Returns the reserved length after the shortest training prefix: `h + (n_windows - 1) * step_size` |
| `plan_windows` | `plan_windows(length: int, *, h: int, n_windows: int, step_size: int = 1) -> tuple[WindowBounds, ...]` | Computes immutable index bounds from length alone, ordered by origin ascending |
| `plan_backtest` | `plan_backtest(series, *, h: int, n_windows: int, step_size: int = 1) -> tuple[EntityBacktestPlan, ...]` | Plans expanding backtest windows backward from each entity's end; never advances future timestamps and is unaffected by future overflow |

### Return data structures

All return types are frozen dataclasses:

| Type | Fields |
|---|---|
| `PreparedSeries` | `entity_id`, `times` (read-only; preserves input `datetime64` unit), `values` (read-only `float64`) |
| `FutureHorizon` | `entity_id`, `future_times` (read-only) |
| `WindowBounds` | `train_end`, `target_start`, `target_end` (train slice `[:train_end]`, target slice `[target_start:target_end]`) |
| `BacktestWindow` | `train_end`, `target_start`, `target_end`, `cutoff`, `target_times` (read-only view) |
| `EntityBacktestPlan` | `entity_id`, `windows` (ordered by origin ascending), read-only property `min_train_len` (equals `windows[0].train_end`) |

## Supported Frequencies and Input Constraints

- **Supported frequencies**: Integer `1` or exact string `"1"` (both normalized to integer `1`; rejects `" 1"`, `"01"`, `"+1"`, `"1.0"`, `bool`, `np.bool_`, `np.timedelta64`, floats, and complex numbers), or strings `"D"`, `"h"`, `"ME"`, `"QE"`, and `"W-MON"` through `"W-SUN"` (strictly uppercase seven anchors). **Integer periods are distinct from calendar dates**: use `"D"` for daily dates; frequencies are never guessed.
- **Equal-length 1D inputs**: `prepare_series` requires non-empty, equal-length 1D sequences or arrays for `entity_ids`, `times`, and `values`; `values` must be numeric (non-boolean).
- **Integer periods (`freq=1` or `"1"`)**: Accepts signed `int64`-range integers; rejects booleans, timedeltas, out-of-range `uint64`, date types, and invalid elements (passing dates prompts switching to a calendar frequency). `normalize_int_times` does not mutate the input or its writeable flag; the returned read-only array may share memory with the input (subsequent mutations to the source array may become visible, so copy if you need a snapshot).
- **Daily (`freq="D"`)**: Accepts timezone-naive midnight `datetime64` arrays with step size 1 and unit in `D/h/m/s/ms/us/ns`, or sequences of pure `datetime.date` (not `datetime`); rejects `NaT`, non-midnight timestamps, and invalid units.
- **Hourly / month-end / quarter-end / weekly-anchor (`"h"`, `"ME"`, `"QE"`, `"W-MON"`..`"W-SUN"`)**:
  - Represent timezone-naive whole hours (1-hour steps), Gregorian month-end midnight (1-month steps), Gregorian quarter-end midnight (`3/31`, `6/30`, `9/30`, `12/31`; 3-month steps), and anchor-weekday midnight (7-day steps).
  - Accept only `datetime64` arrays with step size 1 and unit in `s/ms/us/ns`, or sequences of `np.datetime64` scalars with matching unit (no strings, Python `datetime`, or mixed units).
  - Years must be within `1..9999` and representable in the input unit; validation checks raw ticks and advances by exact hours, Gregorian months, Gregorian quarters, or 7 days (never approximating months/quarters with a fixed day count, and never rolling non-anchor dates to the next anchor).
  - Verify original timezones and ranges before converting to NumPy; lost timezones or prior wraparound cannot be detected.
- **Single last-timestamp validation**: For `"h"`, `"ME"`, `"QE"`, and `"W-MON"`..`"W-SUN"`, `validate_last_time` accepts only `np.datetime64`.
- **Window parameters**: `length`, `h`, `n_windows`, and `step_size` in `window_span`, `plan_windows`, and `plan_backtest` must be positive integers (no booleans or timedeltas). `plan_windows(8, h=2, n_windows=3, step_size=2)` yields training ends `2, 4, 6` and final target `[6:8]`.
- **Window formula**: For a series of length `T`, window `j` (`0..n_windows-1`) in `plan_backtest` has training end `T - h - (n_windows - 1 - j) * step_size`.

## Failure Semantics

Structured exception `SeriesPlanError(ValueError)` exposes stable `.code` and `.context` attributes:

| `code` | `context` fields | Trigger |
|---|---|---|
| `invalid_option` | `{"parameter": "freq"}` | Invalid `freq` |
| `invalid_data` | `field` (`"times"` or `"last_time"`), plus 0-based `position` (`int`) when an element is locatable | Invalid dimension, dtype, `NaT`, non-anchor timestamp, or out-of-range value |
| `duplicate_time` | `{"entity_id": ..., "time": ...}` | Duplicate timestamp within an entity |
| `missing_time` | `{"entity_id": ..., "time": ...}` | First missing timestamp within an entity |
| `time_overflow` | `entity_id` and `last_time` for `plan_future`; `last_time` only for `make_future_times` | Advancing into the future exceeds unit or calendar range |

- Time field types: Python `int` for `freq=1`, or `np.datetime64` preserving the input unit for calendar frequencies.
- Even when `h` exceeds Python's integer-to-decimal string limit, `time_overflow` retains location context.
- Empty inputs, mismatched dimensions or lengths, non-numeric `values`, non-positive integer window parameters, or fewer than 1 training point raise plain `ValueError`.

## Current Limitations

- Supports only the twelve canonical frequencies listed above (`1` / `"1"`, `"D"`, `"h"`, `"ME"`, `"QE"`, and uppercase `"W-MON"`..`"W-SUN"`); other aliases such as `"W"`, `"Q"`, `"QS"`, `"QE-DEC"`, `"Q-DEC"`, lowercase anchors, or multiplied frequencies are not supported. `PeriodIndex` and fiscal-quarter aliases are not accepted.
- Backtesting supports only expanding windows anchored backward from each entity's end; shared business cutoffs and rolling windows are not included.
- `plan_backtest` guarantees only at least 1 training point per window; callers must compare `EntityBacktestPlan.min_train_len` against model-specific requirements.
- Does not check non-finite or out-of-`±2^53` observation values, mixed entity-key types, or model insufficient-history codes (those belong to the higher-level table API).
