# `batchforecast`: Batch Time Series Forecasting and Automatic Model Selection

Table-oriented forecasting entry point for `pandas.DataFrame` panels, coordinating the four base modules: `batchforecast_series_plan`, `batchforecast_baselines`, `batchforecast_calibration`, and `batchforecast_eval`.

- **Base exports**: `Naive`, `SeasonalNaive`, `WindowAverage`, `CrostonClassic`, `CrostonSBA`, and `TSB`. The last four support point forecasts or explicit historical-error calibrated intervals only (no native intervals); the last three require nonnegative observations.
- **Optional `AutoETS` (`ets` extra) and `AutoARIMA` (`arima` extra)**: Require the separate standalone packages `batchforecast-ets==0.5.0rc1` and `batchforecast-arima==0.5.0rc1` (in the repository source tree, not in the five base distributions; local preparation only, not published, no cross-platform guarantee yet). The five base distributions remain pure Python, require no extension build, and keep `__all__` unchanged. Both optional models are loaded lazily only when explicitly imported (`from batchforecast import AutoETS` / `AutoARIMA`) or when a genuine instance from `batchforecast_ets` / `batchforecast_arima` is passed; legacy `ts_ets` / `ts_arima` and impostor classes are rejected, and broken optional installs or missing transitive dependencies propagate their original error instead of reporting the extra as missing. Both can be installed independently or together via `batchforecast[ets,arima]`.
- **Stateless and compatible**: Star imports preserve the legacy function entry points; `Forecaster`, `ForecastError`, `Prediction`, `Evaluation`, `Selection`, and `friendly_errors` must be imported explicitly.

## Quick Examples

### Model selection with `Forecaster` (built-in data)

```python
from batchforecast import Forecaster, Naive, SeasonalNaive, WindowAverage
from batchforecast.datasets import sales

df = sales.copy()  # Copy before mutating in repeated experiments to avoid modifying the built-in table in place
fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
sel = fc.select_forecast(df, h=7)
# Default: 4 non-overlapping windows (step_size=7), per-point MAE
# sel.status  -> "ok"
# sel.summary -> 3 rows (unique_id, model, total): A=WindowAverage (140.0), B=SeasonalNaive (121.0), C=Naive (455.0)
# sel.points  -> 21 rows (unique_id, ds, model, y_hat)
```

`from batchforecast.datasets import sales` loads only when the submodule is imported explicitly. It does not pollute the top-level `batchforecast` namespace, access the network, read user files, or depend on randomness. It contains 56 consecutive daily sales observations (`2026-01-05` through `2026-03-01`) for three stores (`"A"`, `"B"`, `"C"`), with `unique_id` as `str`, `ds` as `datetime64[us]`, and `y` as `float64`. To compare multiple models with calibrated intervals, pass `levels` together with `calibration_windows>=2` (for example, `levels=[90], calibration_windows=2` uses all 56 days).

Also available: `from batchforecast.datasets import weekly_sales`, containing 7 weeks of synthetic sales for two products with `freq="W-MON"`.

### Function entry point: `select_forecast`

```python
import pandas as pd
from batchforecast import Naive, SeasonalNaive, select_forecast

df = pd.DataFrame({
    "unique_id": ["A", "B"] * 6,
    "ds": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
    "y": [2, 1, 8, 2, 2, 3, 8, 4, 2, 5, 8, 6],
})
models = {"last": Naive(), "cycle": SeasonalNaive(season_length=2)}

res = select_forecast(df, models=models, freq=1, h=2, n_windows=2, step_size=1, levels=[95, 80])
# res.history            -> 8 rows (unique_id, cutoff, ds, step, y, last, cycle)
# res.scores             -> 4 rows (unique_id, model, n, mae, selected): A selects cycle (0.0), B selects last (1.5)
# res.future             -> 4 rows (unique_id, ds, last, cycle)
# res.selected           -> 4 rows (unique_id, ds, model, y_hat)
# res.history_intervals  -> 32-row long table
# res.future_intervals   -> 16-row long table (future cutoff is each series' last observed time, 6)
# res.selected_intervals -> 8-row long table
```

## Recommended Entry Point: `Forecaster`

`Forecaster(*, models, freq)` stores a read-only configuration snapshot with no fitted state and retains no data across calls:

- `models`: A non-empty `dict`, a `list` of `(name, spec)` 2-tuples, or a `list` of built-in model instances (for example, `[Naive(), SeasonalNaive(7), WindowAverage(14)]`, or `[AutoARIMA(4), AutoETS(4)]` when `batchforecast-arima` and `batchforecast-ets` are installed). Instance lists derive names from class names; duplicate class names raise an error prompting explicit aliases (via a `dict` or tuple list). Mixed styles, empty containers, model classes, legacy `ts_arima` / `ts_ets` or impostor classes, and non-built-in objects are rejected. Specs are copied in input order (first listed wins ties). Base models never import or probe optional packages; candidates from the `batchforecast_arima` or `batchforecast_ets` namespace trigger a lazy import to verify their type, and `SelectForecastSession` tracks their implementation bindings whenever they are included. Duplicate keys already overwritten in a `dict` before the call cannot be detected.
- `freq`: Normalized frequency (`1` and `"1"` both normalize to integer `1`; calendar frequencies are `"D"`, `"h"`, `"ME"`, and `"W-MON"`..`"W-SUN"`). Integer periods are distinct from calendar dates; floats, booleans, surrounding whitespace, and leading zeros are rejected, and frequencies are never guessed.
- `.models` property: Detached read-only mapping (mutating the returned object does not affect `Forecaster`).

### Method signatures

| Method | Signature (all arguments keyword-only except `df` / `path`) | Return type |
|---|---|---|
| `read_csv` | `read_csv(path)` | `pd.DataFrame` (standard three columns) |
| `forecast` | `forecast(df, *, h, levels=None, calibration_windows=None, include_diagnostics=False)` | `Prediction` |
| `backtest` | `backtest(df, *, h, n_windows=<default>, step_size=<default>, metric="mae", levels=None, calibration_windows=None, score_unit="point")` | `Evaluation` |
| `select_forecast` | `select_forecast(df, *, h, n_windows=<default>, step_size=<default>, backtest_h=None, metric="mae", levels=None, calibration_windows=None, expected_cutoff=None, errors="raise", expected_ids=None, score_unit="point", include_diagnostics=False)` | `Selection` |
| `session` | `session(*, h, n_windows=<default>, step_size=<default>, backtest_h=None, metric="mae", levels=None, calibration_windows=None, expected_cutoff=None, expected_ids=None, score_unit="point", include_diagnostics=False)` | Fixed isolated session (`update(df) -> Selection`) |

Default rules for `n_windows` and `step_size` (for `Forecaster.backtest`, `select_forecast`, and `session`):
- **Both omitted**: Defaults to `n_windows=4` and `step_size=backtest_h` (`backtest_h` defaults to `h`)—non-overlapping windows scored by per-point `MAE`.
- **Only `n_windows` omitted, `step_size` passed**: `n_windows=4`, using the caller's `step_size`.
- **Compatibility**: When `n_windows` is passed explicitly and `step_size` is omitted, `step_size` remains `1` (may overlap).
- **Invalid explicit values**: Explicit `None`, booleans, or non-positive values still raise `invalid_option`; insufficient history never shrinks windows silently and instead reports an actionable hint to reduce `n_windows` or add more history.

### `fc.read_csv(path)` (local three-column CSV reader)

Reads a local UTF-8 CSV file (with optional BOM) into the standard three-column table according to `fc.freq`. Accepts `str`, `pathlib.Path`, and `~`:

- The header must contain exact unique columns `unique_id`, `ds`, and `y` (in any order) with at least one data row; returns columns ordered as `unique_id, ds, y`.
- `unique_id` is preserved verbatim as strings (including `"001"`, `"NA"`, `"null"`, `"None"`, etc.) without converting to numbers or missing values; empty strings are rejected.
- `ds`: Integer frequencies (`1` / `"1"`) require strict base-10 `int64` integers. Calendar frequencies parse timezone-naive ISO dates or datetimes (`YYYY-MM-DD` or `YYYY-MM-DD[T ]HH:MM(:SS(.frac)?)?`) into `datetime64[us]` (years `1..9999`). Timezone suffixes, invalid dates, and non-zero sub-microsecond digits are rejected (never silently rounded).
- `y`: Strict finite real numbers (rejects blanks, spaces, `NaN`, `inf`, text, booleans, integers outside `±2^53`, and values that overflow or underflow `float64` to `0.0`).
- Never discards extra fields, skips blank lines, fills zeros, or rounds values. Missing files, permission errors, directory paths (including `PermissionError` on directories on Windows, classified as `invalid_path` with original `__cause__` preserved), IO errors, encoding errors, and malformed rows raise `ForecastError` (reporting `file`, `field`, `record`, and `position` where available, without echoing raw rows or private parent directories).
- **Separation from table validation**: `read_csv` handles only file access, encoding, CSV structure, and cell-level parsing. It **does not** check missing periods, duplicate periods, anchor alignment, cutoffs, rosters, or history lengths. Those checks remain in `forecast` / `backtest` / `select_forecast` / `session` so per-entity isolation (`errors="isolate"`) and `expected_ids` roster contracts are never bypassed.

### `friendly_errors()` (concise script errors)

```python
from batchforecast import Forecaster, Naive, friendly_errors

with friendly_errors():
    fc = Forecaster(models={"last": Naive()}, freq="D")
    df = fc.read_csv("sales.csv")
    res = fc.select_forecast(df, h=7, n_windows=4, step_size=7)
```

- Only inside an explicit `with friendly_errors():` block is `ForecastError` converted into a single concise, actionable non-zero `SystemExit` message without a traceback. Large `roster_mismatch` errors are summarized (showing the first 5 items plus remaining count) without altering the full `e.context` available to library callers.
- Installs no global `sys.excepthook` and does not intercept arbitrary pandas or unknown exceptions. Normal library calls still raise structured `ForecastError` with `code`, `stage`, `context`, and `__cause__`.

### Return object fields

| Type | Primary fields |
|---|---|
| `Prediction` | `mode` (`"single"` for one model, `"candidates"` for multiple), `points`, `intervals`, `future`, `future_intervals`, `status` (`"ok"`), `failures` (`()`), `diagnostics` (`None` unless `include_diagnostics=True`), and read-only property `calibration_meta` (`CalibrationMeta` when `calibration_windows` is set, `None` otherwise). For single-model runs, `points` has columns `unique_id, ds, model, y_hat` and `intervals` matches `future_intervals`; for multi-model runs, both `points` and `intervals` are `None` |
| `Evaluation` | `status`, `failures`, `history`, `history_intervals`, `scores`, `metric`, `score_unit`, `backtest_h`, `n_windows`, `step_size`, read-only property `overlap` (`n_windows > 1 and step_size < backtest_h`), and read-only property `calibration_meta` (`CalibrationMeta` when `calibration_windows` is set, `None` otherwise) |
| `Selection` | Inherits all fields and properties of `Evaluation` (including `overlap` and `calibration_meta`), plus `mode="selected"`, `points` (same as `selected`), `intervals` (same as `selected_intervals`), `future`, `future_intervals`, `summary` (`unique_id, model, total`, one row per succeeded entity sorted by ID ascending, where `total` is the `float64` sum of the selected future `h` points; excludes total intervals), `diagnostics` (`None` unless `include_diagnostics=True`), `.reselect(*, score_unit=..., metric=...)`, and read-only property `cache_report` (`CacheReport` for session updates, `None` otherwise) |

- `status`: `"ok"` on full success (`failures == ()`). Only explicit isolation (`errors="isolate"`) or `session` may return `"partial"` or `"failed"` (`failures` is a tuple of `EntityFailure` sorted by entity ID ascending). When all entities fail, every requested table keeps its column names and dtypes with zero rows. Unrequested interval tables are always `None`.
- Treat returned tables as read-only; mutating outputs does not affect subsequent calls.

### `expected_ids` (expected entity roster)

Supported only by `Forecaster.select_forecast` and `Forecaster.session` (default `None`, which does not detect entirely missing entities):

- Must be a non-empty 1D ordered sequence (`list`, `tuple`, 1D `ndarray`, `Index`, or `Series`; rejects bare strings, bytes containers, `memoryview`, and sets).
- Elements must be all non-empty `str` or all `int64`-range integers; rejects duplicates, booleans, missing values, floats, and mixed types. Invalid arguments raise `invalid_option` (`parameter="expected_ids"`).
- Configuration, table schema, and input IDs are validated before set comparison; different types (such as int vs. str) are never considered equal.
- Any mismatch always raises globally: `ForecastError(code="roster_mismatch", stage="roster")`, with `context` containing sorted `missing` and `extra` lists. A zero-row table with all three columns reports all expected IDs as missing (without `expected_ids`, empty tables are still rejected). Roster checks do not depend on `expected_cutoff`.

### `score_unit` (scoring rule) and totals

Supported only by `Forecaster.backtest`, `select_forecast`, and `session`:

- `"point"` (default): Scores each entity and model by `(cutoff, ds)`, with sample count `n = backtest_h * n_windows`.
- `"window_total"`: For each window, forecasts from the origin prefix, sums each model's forecasts and the actuals separately, and scores by `cutoff`, with sample count `n = n_windows`. For selection, `backtest_h` must equal `h` (the default); otherwise `invalid_option` (`parameter="backtest_h"`) is raised.
- Overlapping windows are not deduplicated and are never auto-aligned to calendar weeks. Both units keep raw per-point history and intervals; scoring does not change interval calibration.
- All totals sum `float64` values in chronological order with `math.fsum` (reducing cancellation error, though exact real arithmetic is not guaranteed); forecast and actual totals are rounded separately before differencing. Intermediate overflow is also rejected (for example, `[1e308, 1e308, -1e308]`). Only the winning model's future total is computed, checked before isolation commits.

### `Selection.reselect(*, score_unit=..., metric=...)` (zero-refit re-selection)

`Selection` objects returned by `Forecaster.select_forecast` and `Forecaster.session().update` expose `.reselect(*, score_unit=..., metric=...)` to switch scoring rules or metrics on the already-computed backtest and future forecasts without calling any forecast, fit, or calibration routine:

```python
daily = fc.select_forecast(df, h=7, n_windows=4, step_size=7)
order = daily.reselect(score_unit="window_total")
order_mse = order.reselect(metric="mse")
```

- **Parameters**: Both arguments are keyword-only and optional; omitting one keeps the current `score_unit` or `metric`. Explicit `None`, booleans, or invalid values raise `ForecastError(code="invalid_option", stage="options")`. Option validation order matches `Forecaster.select_forecast` (`score_unit`, then `metric`, then `window_total` requiring `backtest_h == h`).
- **Alignment with cold run**: Uses the original candidate order for exact tie-breaking, identical `math.fsum` totals, sample counts (`n`), column names, dtypes, row ordering, and `points` / `intervals` / `summary` selection semantics. `history`, `history_intervals`, `future`, and `future_intervals` stay unchanged in content.
- **Scope and failure semantics**: Preserves the original `status` (`"ok"`, `"partial"`, or `"failed"`) and `failures` without retrying previously failed entities. On `"failed"` (zero succeeded entities), options are still validated and empty tables keep matching column names and dtypes (with the requested metric column). If rescoring or the new winner's `future_total` fails (for example, overflow when switching `point -> window_total` or `mae -> mse`), `reselect` raises `ForecastError(code="computation_failed")` and never silently drops entities.
- **Isolation and memory trade-off**: Holds one shared, read-only column snapshot (without retaining the input table, `Forecaster`, model instances, session state, or derived tables). Mutating public DataFrames or `failures` contexts on the original or returned `Selection` does not affect other results or subsequent `reselect()` calls, and chained calls reuse the same snapshot without accumulating copies. The trade-off is storing a detached read-only copy of `history`, `future`, and any requested `history_intervals` / `future_intervals` arrays on each `Forecaster.select_forecast` / `session().update` result. Calling `.reselect()` on a manually constructed `Selection` without backing state raises `RuntimeError`.
- Legacy `SelectForecastResult` objects and standalone functions (`forecast`, `backtest`, `select_forecast`, `select_forecast_batch`, `SelectForecastSession`) are unchanged.

### `include_diagnostics=False` (future-fit audit table)

`Forecaster.forecast`, `Forecaster.select_forecast`, and `Forecaster.session` accept the keyword-only strict boolean `include_diagnostics=False`. Invalid values (including `None`, `0`, `1`, strings, or `np.bool_`) raise `ForecastError(code="invalid_option", stage="options")`.

When `True`, `Prediction.diagnostics` or `Selection.diagnostics` is a `DataFrame` with columns `unique_id, model, structure, aicc`:

- **Future fits only**: Captures only the final full-history future fit for each succeeded entity's `AutoETS` and `AutoARIMA` candidates—never backtest window fits or inner calibration fits, and never used to compare or select models across candidates.
- **Zero extra fits**: Extracts diagnostics from the existing point, native-interval, or outer calibrated point call (for point mode, calling `fit_and_forecast` once directly instead of discarding diagnostics through `forecast_series`). No fitted result objects are retained.
- **Ordering and schema**: Rows are ordered by `unique_id` ascending, then original candidate configuration order, using the configured alias in `model`. `structure` is stable English text: ETS formats `<model> components=<4-char components> m=<season_length>` (e.g. `ETS(A,A,A) components=AAAN m=4`), and ARIMA always includes full non-seasonal/seasonal orders, period, drift, and intercept (e.g. `ARIMA(0,0,0)(0,1,1)[4] drift=true intercept=false`). `aicc` is `float64` and preserves `NaN`, `+inf`, and `-inf` verbatim.
- **Empty and isolated cases**: Baseline-only models or all-failed isolated batches return an empty 4-column DataFrame with matching dtypes (`unique_id` matches output ID dtype, `model`/`structure` are `str`, `aicc` is `float64`). Failed entities never leak rows into `diagnostics`.
- **Sessions, reselection, and isolation**: `Forecaster.session` freezes `include_diagnostics`; cache hits reuse stored diagnostics with zero refits. `Selection.reselect()` preserves a fresh detached copy of `diagnostics` without refitting. Mutating returned `diagnostics` tables never affects cached session state or subsequent `reselect()` calls. Legacy functions, `SelectForecastResult`, and `Forecaster.backtest` are unchanged.

### `.calibration_meta` (conformal rank-resolution metadata)

`Prediction`, `Evaluation`, and `Selection` returned by `Forecaster.forecast`, `backtest`, `select_forecast`, and `session().update` expose a read-only `.calibration_meta` property (`None` when uncalibrated or using native intervals):

- Returns an immutable `CalibrationMeta` with `calibration_windows` (`K`), `sample_count` (`2K`), `level_ranks` (tuple of frozen `LevelRank(level, lower_rank, upper_rank)` sorted by `level` ascending, 1-based), `shared_rank_groups` (tuple of ascending level tuples sharing the same `(lower_rank, upper_rank)` pair, ordered by smallest level ascending; `()` when distinct), and boolean property `has_shared_ranks`.
- Computed solely from the already-normalized `calibration_windows` and sorted unique `levels` (without re-iterating caller inputs) using the exact integer rank formula documented by `batchforecast_calibration.calibrate_intervals`. Does not alter bounds, model call counts, tables, signatures, caching, or error semantics.
- **Rank identity vs. bound equality**: Collision grouping compares exact `(lower_rank, upper_rank)` order-statistic pairs, never numeric bound values (a constant series with distinct ranks at `K=20` reports no shared ranks even if bounds coincide).
- **Coverage boundary**: Nominal levels and rank metadata do not claim empirical coverage or guarantee maximum coverage.
- **Sessions, reselection, failures, and `repr`**: Preserved across `Selection.reselect()` and session cache hits, and populated for configured `"partial"` / `"failed"` isolated batches. When `shared_rank_groups` is non-empty, `repr()` appends a short note pointing to `.calibration_meta` without emitting Python warnings. Legacy functions and result dataclasses are unchanged.

### `ForecastError`

`Forecaster` and its sessions wrap expected business rejections into `ForecastError` (preserving `__cause__`), exposing `.code`, `.stage`, and `.context`. Common `stage` mappings:

| `code` | `stage` |
|---|---|
| `invalid_option` | `"options"` |
| `invalid_data` | `"input"` |
| `file_not_found` / `permission_denied` / `invalid_path` / `io_error` / `encoding_error` | `"input"` (`read_csv`) |
| `roster_mismatch` | `"roster"` |
| `cutoff_mismatch` | `"cutoff"` |
| `duplicate_time` / `missing_time` | `"timeline"` |
| `time_overflow` | `"future"` |
| `insufficient_history` / `negative_observation` | `"history"` |
| `computation_failed` | Specific computation stage name (see "Failure semantics" below) |

An invalid `errors` option raises `invalid_option` (`parameter="errors"`). `ForecastError` applies the same cause-chain filter as per-entity isolation: only expected computation failures are captured, and unexpected program exceptions propagate untouched.

## Function Entry Points

Three strict legacy entry points are preserved (any error rejects the whole batch; all use per-point scoring only, do not compute totals, and do not accept `expected_ids` or `score_unit`):

| Function | Signature | Return value |
|---|---|---|
| `forecast` | `forecast(df, *, models, freq, h, levels=None, calibration_windows=None)` | `future` DataFrame when `levels` is omitted; `ForecastResult(future, future_intervals)` when `levels` is provided |
| `backtest` | `backtest(df, *, models, freq, h, n_windows, step_size=1, levels=None, calibration_windows=None, metric="mae")` | `BacktestResult(history, scores, history_intervals)` |
| `select_forecast` | `select_forecast(df, *, models, freq, h, n_windows, step_size=1, levels=None, calibration_windows=None, backtest_h=None, metric="mae", expected_cutoff=None)` | `SelectForecastResult(history, scores, future, selected, history_intervals, future_intervals, selected_intervals)` |

- `select_forecast` reuses a single preprocessing pass and runs backtesting and future forecasting once each without duplicate work. Before calling any model, it performs a batch-wide future time overflow check (standalone `backtest` does not plan future timestamps and is unaffected by future overflow).
- `backtest_h` defaults to `None` (follows `h`; may be shorter or longer). Standalone `backtest` always uses `h` as the window length.
- Unrequested interval table fields are `None`.

## Shared Input Contract and Output Tables

### Input table `df`

- Must be a non-empty `pandas.DataFrame` (a zero-row table with all three columns is allowed when `expected_ids` is declared so all entities report as missing). The row index is ignored and the original table is never modified.
- Column names must be unique and exactly `unique_id`, `ds`, and `y` (in any order; missing, extra, or duplicate columns are rejected).
- `unique_id`: All non-empty strings (Unicode code-point order, preserved verbatim) or all `int64`-range integers (numeric order). Nullable integer columns without missing values are accepted; mixed types, booleans, categoricals, missing values, and out-of-range integers are rejected.
- `ds`:
  - `freq=1` (or `"1"`): Signed `int64`-range integers (including non-null nullable integer columns and pure-integer `object` columns). Passing strings or date columns prompts you to parse dates and use a calendar frequency (such as `freq='D'`).
  - `freq="D"`: Timezone-naive midnight `datetime64`, step size 1, units `D/h/m/s/ms/us/ns`; input unit is preserved.
  - `freq="h"` (whole hour), `"ME"` (month-end midnight), `"W-MON"`..`"W-SUN"` (strictly uppercase seven anchors, anchor-day midnight, every 7 days): Timezone-naive `datetime64`, step size 1, units `s/ms/us/ns`, Gregorian years `1..9999`; both input and future target times must fit within the input unit.
  - Rejects `NaT`, non-anchor timestamps (wrong day or non-midnight/non-hour), timezone-aware columns, strings, `datetime.date` object columns, `period`, `timedelta64`, booleans, categoricals, floats, missing values, and out-of-range integers.
  - The representation of `ds` is checked before `y`: integer columns report missing values before range; `object` columns report the first invalid element in row order (with a missing-value hint if missing). Date anchors, `NaT`, duplicates, and gaps are checked after `y`.
- `y`: Finite real numbers (integers or floats, including non-null nullable integer/float columns). Rejects booleans, missing values, `NaN`, `±inf`, categoricals, strings, integers outside `±2^53` (exact `±2^53` is allowed), and extended-precision floats that overflow `float64`.

### Option constraints

- **Candidate names**: Function entry points accept only a non-empty `dict`. Rejects non-strings, empty strings, and names colliding with fixed output columns: `unique_id`, `ds`, `cutoff`, `step`, `y`, `model`, `n`, `mae`, `selected`, `y_hat` (`mse` is allowed because it lives in a different column/table schema).
- **Integer options**: `h`, `backtest_h`, `n_windows`, and `step_size` must be positive integers (accepting Python and NumPy integers; rejecting booleans, timedeltas, and `NaT`).
- **`metric`**: `"mae"` (default, equal-weighted mean absolute error) or `"mse"` (equal-weighted mean squared error). Lowest unrounded value wins; exact ties pick the first model in input order. `scores` contains only the column matching the selected metric.
- **`levels`**: `None` or a non-empty 1D sequence of unique integer percentages in `1..99`.
- **`calibration_windows`**: `None` (default native intervals) or integer `K >= 2` (non-boolean, requires `levels`). When enabled, all candidates and origins switch uniformly to `conformal_distribution` historical-error calibration: for an origin with visible length `T` and forecast length `L`, `K` inner windows ending at `T-KL, …, T-L` are run for point forecasts only, and their absolute errors are passed to `batchforecast_calibration` to produce intervals. Native paths are not called, outer actuals never leak, and windows are never shrunk.
- **`expected_cutoff`**: Default `None` (each entity ends at its own last timestamp). For `freq=1`, must be an `int64`-range Python/NumPy integer (no booleans or timedeltas). For calendar frequencies, accepts only a timezone-naive `pd.Timestamp` (rejects strings, Python `datetime`, `np.datetime64`, and `NaT`) aligned to the anchor and losslessly convertible to the input column unit. Never inferred, padded, or truncated.
- **Validation order**: `models` (in order) → `h` → `backtest_h` → `metric` → `n_windows` → `step_size` → `levels` → `calibration_windows` → candidate native-interval support (including `WindowAverage`/`CrostonClassic`/`CrostonSBA`/`TSB` when `levels` is set without `calibration_windows`) → `freq` → `expected_cutoff` → `expected_ids` (when applicable) → input table. Only the first error is reported.

### Output table column order and sorting

| Table | Column order | Notes |
|---|---|---|
| `history` | `unique_id, cutoff, ds, step, y, <candidate1>, <candidate2>, ...` | Sorted by entity, cutoff, target |
| `scores` | `unique_id, model, n, mae` (or `mse`), `selected` | Sorted by entity, candidate input order |
| `future` | `unique_id, ds, <candidate1>, <candidate2>, ...` | Sorted by entity, target |
| `selected` (`points`) | `unique_id, ds, model, y_hat` | Winning future path per entity |
| `summary` (`Forecaster` only) | `unique_id, model, total` | One row per succeeded entity; sum of future `h` points |
| `*_intervals` | `unique_id, cutoff, ds, step, model, level, lower, upper` | Ordered by point-forecast row order, candidate input order, level ascending; overlapping origins are kept distinct; future `cutoff` is each entity's last observed time; negative values are not clipped |

## Failure Semantics

Function entry points raise the underlying exceptions below (`Forecaster` wraps them uniformly in `ForecastError`):

| `code` | Base exception | `context` fields | Description |
|---|---|---|---|
| `invalid_option` | `ValueError` | `parameter`; candidate or native-interval errors also include the original key `model` | Model constructors set only `parameter`; covers invalid `freq`, `levels`, `expected_cutoff`, `expected_ids`, `errors`, etc. |
| `invalid_data` (`InvalidDataError`) | `ValueError` | `field` (`"df"`, `"unique_id"`, `"ds"`, or `"y"`), plus 0-based `position` when locatable | `position` is the positional row offset (not the index label) |
| `duplicate_time` | `ValueError` | `entity_id`, `time` (isolation mode also adds `positions`) | Time value is `int` for `freq=1`, or input-unit `np.datetime64` for calendar frequencies |
| `missing_time` | `ValueError` | `entity_id`, `time` | First missing timestamp |
| `cutoff_mismatch` | `ValueError` | `entity_id`, `actual_cutoff`, `expected_cutoff` | Any present entity's last timestamp does not equal `expected_cutoff` |
| `time_overflow` | `ValueError` | `entity_id`, `last_time` | Checked batch-wide before model calls in `forecast` / `select_forecast` |
| `insufficient_history` | `ValueError` | `entity_id`, `model`, `required`, `actual` (total points) | `model` is the candidate with the highest minimum-history requirement (first on tie). Checks first whether even a 1-point initial window is impossible, then checks the full threshold |
| `negative_observation` | `ValueError` | `entity_id`, `model`, `time` | Enabled only when `CrostonClassic`/`CrostonSBA`/`TSB` is present; checks the entire entity history before model calls (including final backtest actuals and inner windows; `-0.0` counts as nonnegative) |
| `roster_mismatch` | `ForecastError` | `missing`, `extra` (sorted lists) | Raised only when `expected_ids` is declared in `Forecaster.select_forecast` / `session` |
| `computation_failed` | `RuntimeError` | `entity_id`, `model`, `stage`, and applicable time fields (see below) | Model, interval, total, or scoring failure; `__cause__` preserves the original exception (`FloatingPointError` when non-finite output is detected) |

History threshold formula: Let `M` be the highest minimum training requirement among candidates, `K` the number of calibration windows (`0` when disabled), `B` the backtest horizon, `W` the number of windows, and `S` the step size. Future forecasting reserves `K * h`; backtesting reserves `B + (W - 1) * S + K * B`; selection takes the larger of the two and adds `M`. Meeting the threshold does not guarantee that an automatic model will fit successfully.

### `stage` and time fields for `computation_failed`

| `stage` | Time fields | Trigger |
|---|---|---|
| `point` | `cutoff` | Outer point forecast only (including prior to calibration) |
| `native` | `cutoff` | Outer joint native point + interval call |
| `calibration` | `cutoff` | Aggregating inner errors to produce calibrated bounds |
| `inner_point` | `cutoff`, `outer_cutoff` | Inner calibration point forecast (for example, `1..12`, `h=3`, `K=2` first inner window reports `cutoff=6, outer_cutoff=12`) |
| `absolute_error` | `cutoff`, `outer_cutoff` | Inner calibration absolute-error computation |
| `actual_total` / `prediction_total` / `future_total` | `cutoff` (`model=None` for `actual_total`) | Non-finite value or intermediate overflow in `Forecaster` totals |
| `score_absolute_error` / `score_squared_error` | `cutoff`; per-point scoring also adds `target` | Non-finite single-sample error or squared error (from `batchforecast_eval`) |
| `score_mae` / `score_mse` | None | Summation overflow or non-finite mean (from `batchforecast_eval`) |

## Per-Entity Isolation

Per-entity isolation is enabled only via explicit `select_forecast_batch` (same parameters as `select_forecast`) or `Forecaster.select_forecast(..., errors="isolate")`. Default strict entry points are unchanged.

`select_forecast_batch` returns `SelectForecastBatchResult(success, failures)`:
- `success`: `SelectForecastResult` for succeeded entities (`None` if all failed).
- `failures`: Tuple of `EntityFailure(entity_id, stage, code, reason, context)` sorted by entity ID ascending, with only the first failure per entity (`()` if all succeeded). `entity_id` preserves the original Python `int` or `str`.
- Succeeded and failed ID sets are disjoint and exhaustive. Even if an entity fails on the last candidate in the future step, none of its rows are retained, no fallback model is chosen, and windows are never shrunk. Re-running after fixing the data recomputes cleanly with no stale state retained.
- Global checks (options and candidates, table schema, full ID column, `ds` and `y` column dtypes, empty table, mixed ID types, and `expected_ids` roster) still raise directly. Allowed `object` columns are validated per value (for example, a single string row in an integer-period `object` column isolates only its entity).
- Data validation is not guaranteed to finish across all entities before fitting starts on another entity.

| `stage` | `code` | `context` location |
|---|---|---|
| `input` | `invalid_data` | `field`, `position` (0-based row offset, not index label) |
| `timeline` | `duplicate_time` / `missing_time` | `time`; for duplicates, `positions` lists all row offsets at that timestamp |
| `cutoff` | `cutoff_mismatch` | `actual_cutoff`, `expected_cutoff` |
| `future` | `time_overflow` | `last_time` |
| `history` | `insufficient_history` / `negative_observation` | `model`, `required`, `actual` or `model`, `time` |
| Same as strict computation stages | `computation_failed` | `model` and applicable time fields; `reason` gives the direct cause |

**Known computation-error boundary**: Only known expected computation failures are isolated—scoring recognizes only the 6 computation exceptions exported by `batchforecast_eval`; model and interval computation recognizes `RuntimeError` (fit failure), `FloatingPointError`, `OverflowError`, `ZeroDivisionError`, `np.linalg.LinAlgError`, plus `ValueError` and short-history `NotImplementedError` wrapped inside an automatic model's `RuntimeError`. Unexpected errors such as `KeyError`, `AssertionError`, or `MemoryError` abort immediately and propagate without returning a partial batch. When lower-level code raises a plain `RuntimeError` with no underlying cause, internal defects of the same exception type cannot be distinguished.

## Full-Snapshot Sessions

`SelectForecastSession` accepts all keyword parameters of `select_forecast_batch` except `df`; `Forecaster.session` likewise freezes all options (including candidate order, `levels`, `expected_cutoff`, `expected_ids`, and `score_unit`). Each `session.update(df)` call must pass the full latest table and returns results matching a cold run with the same parameters (`SelectForecastBatchResult` or `Selection`).

- **Reuse granularity**: Only entities with the same ID that succeeded in the previous batch are eligible. Comparison checks the normalized time dtype (including date unit), all timestamps, and `float64` observation bytes (row reordering and index changes still hit; `-0.0` and `+0.0` differ). A hit reuses all output columns for that entity without calling models; added, revised, appended, or time-shifted entities are recomputed as a whole (individual windows or fits are not reused).
- **Atomic replacement and isolation**: Each update validates, groups, and merges the full table sorted by ID, copies outputs, constructs the return view and `cache_report` (for `Forecaster.session`), and only then replaces the previous state in one step. Mutating input tables, option containers, returned tables, or failure contexts after a call does not affect future updates. Omitted or failed entities are evicted immediately (including all-failed updates). Global rejections (including `roster_mismatch`) and unexpected exceptions—including failures while building the returned `Selection` or `cache_report`—leave the previous state unchanged.
- **`Selection.cache_report` (session updates only)**: `Forecaster.session().update(df)` attaches a read-only `CacheReport(reused, recomputed, evicted)` whose fields are immutable tuples sorted by entity ID ascending (retaining no reference to the session or result objects):
  ```python
  r1 = s.update(two)        # CacheReport(reused=(), recomputed=('A', 'B'), evicted=())
  r2 = s.update(revised_b)  # CacheReport(reused=('A',), recomputed=('B',), evicted=())
  r3 = s.update(bad_a)      # CacheReport(reused=('B',), recomputed=(), evicted=('A',))
  ```
  - `reused` and `recomputed` partition the current update's succeeded entities. A succeeded entity whose data changed appears in `recomputed`, not in `evicted`.
  - `evicted` lists only entities that succeeded in the previous snapshot but did not succeed in this update (absent or failed). A previously failed entity that fails again or disappears is not listed in `evicted`.
  - Current failures are reported in `Selection.failures`; a failed entity may still have attempted fitting before failing.
  - Non-session results (`Forecaster.select_forecast`) have `cache_report is None`. Calling `Selection.reselect()` preserves the originating `cache_report` (it is not another session update). Legacy `SelectForecastSession` and standalone functions are unchanged.
- **Usage restrictions**: Single-process, sequential, non-reentrant, and not copyable or serializable. The runtime environment and implementation must remain fixed—each update checks loaded module and function bindings before and after execution and raises `RuntimeError` if any binding is replaced or disappears.
- This check does not monitor files on disk, third-party library internals, global data, closure state, or numeric environment settings. Create a new session whenever configuration changes (including advancing `expected_cutoff` or changing `score_unit`); restart the process and create a new session after upgrading dependencies or implementations. Deployment and rollback remain the caller's responsibility.

## Current Limitations

- Supports the six base models listed above and optional [`AutoETS(season_length=1)`](../packages/ts_ets/README.md) and [`AutoARIMA(season_length=1)`](../packages/ts_arima/README.md). Custom search parameters, exogenous variables, Box-Cox transforms, `conformal_error`, coverage scoring, and persistent caching are not included.
- **Zero-width intervals at minimum history**: With only 1 point for `Naive` or `p` points for `SeasonalNaive(p)`, native intervals have no lag differences and therefore return zero width; this does not mean the forecast has no risk.
- **No calibration fallback**: When `calibration_windows=K` is enabled, insufficient history at any origin or failure in any inner fit raises an error directly (or isolates the entity) without shrinking windows or falling back to native intervals. With small `K`, multiple confidence levels may share identical widths; actual coverage is not guaranteed.
- Intervals are two-sided nominal levels and negative bounds are not clipped.
