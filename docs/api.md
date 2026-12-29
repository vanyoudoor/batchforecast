# `batchforecast` API Reference

Two-tier forecasting library for three-column panels (`unique_id`, `ds`, `y`), backed by the standalone packages `batchforecast_series_plan`, `batchforecast_baselines`, `batchforecast_calibration`, and `batchforecast_eval` (plus optional `batchforecast-models` providing `batchforecast_models.ets`, `batchforecast_models.arima`, and `batchforecast_models.theta`).

- **Top-level default entry point**: `from batchforecast import forecast` (`__all__ = ["forecast"]`).
- **Advanced API**: `from batchforecast.pro import Forecaster, ForecastError, friendly_errors, Prediction, Evaluation, Selection, Combination, EntityFailure, CacheReport, LevelRank, CalibrationMeta`.
- **Models**: `from batchforecast.models import Naive, SeasonalNaive, WindowAverage, CrostonClassic, CrostonSBA, TSB` (plus lazy optional `AutoETS`, `AutoARIMA`, `AutoTheta`).
- **Synthetic datasets**: `from batchforecast.datasets import sales, weekly_sales` (unchanged; loaded only when imported explicitly).

This reference describes the [unreleased development tree](install.md). For the published 0.5.1 API, see [the tagged reference](https://github.com/vanyoudoor/batchforecast/blob/v0.5.1/docs/api.md). Earlier trial interfaces are not supported. For runnable examples, see the [guide](../GUIDE.md).

---

## 1. Quick Entry Point: `batchforecast.forecast`

```python
import batchforecast as bf

pred = bf.forecast("sales.csv", h=7)
pred_iv = bf.forecast("sales.csv", h=7, levels=[90])
```

### Signature

```text
batchforecast.forecast(
    data: str | os.PathLike[str] | pd.DataFrame,
    *,
    h: int,
    freq: int | str = "D",
    levels: Sequence[int] | None = None,
    mode: str = "fast",
) -> pd.DataFrame
```

### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `data` | `str \| PathLike \| pd.DataFrame` | required | Local UTF-8 CSV file path (with optional BOM) or a `pandas.DataFrame` with exact columns `unique_id`, `ds`, `y`. |
| `h` | `int` | required | Positive forecast horizon (keyword-only). |
| `freq` | `1 \| "1" \| "D" \| "h" \| "ME" \| "QE" \| "W-MON".."W-SUN"` | `"D"` | Explicit observation frequency (never inferred). `"1"` normalizes to integer `1`. |
| `levels` | `Sequence[int] \| None` | `None` | Distinct nominal interval percentages in `1..99` (native intervals). Omitting produces no interval columns. |
| `mode` | `"fast" \| "accurate"` | `"fast"` | Fixed candidate-pool preset (see table below). `accurate` expands search only; it does not guarantee better accuracy. |

### Default candidate pools and minimum history

`forecast()` delegates directly to `Forecaster(models=..., freq=freq).select(data, h=h, levels=levels).forecast`, using **4 non-overlapping backtest windows** (`windows=4`, `step=h`), per-point **MAE**, per-entity winner selection, tie-breaking by candidate order, strict batch validation (any invalid entity rejects the entire batch), and native intervals.

| `freq` | Preset period `p` | `mode="fast"` candidates | `mode="accurate"` candidates | Required history (`4*h + M`) | Example (`h=7`) |
|---|---|---|---|---|---|
| `"D"` | `7` | `[Naive(), SeasonalNaive(7)]` | `[Naive(), SeasonalNaive(7), AutoETS(7), AutoARIMA(7)]` | `4*h + 7` | `35` days |
| `"h"` | `24` | `[Naive(), SeasonalNaive(24)]` | `[Naive(), SeasonalNaive(24), AutoETS(24), AutoARIMA(24)]` | `4*h + 24` | `52` hours |
| `"ME"` | `12` | `[Naive(), SeasonalNaive(12)]` | `[Naive(), SeasonalNaive(12), AutoETS(12), AutoARIMA(12)]` | `4*h + 12` | `40` months |
| `"QE"` | none | `[Naive()]` | `[Naive(), AutoETS(1), AutoARIMA(1)]` | `4*h + 1` | `29` quarters |
| `"W-MON"`..`"W-SUN"` | none | `[Naive()]` | `[Naive(), AutoETS(1), AutoARIMA(1)]` | `4*h + 1` | `29` weeks |
| `1` / `"1"` | none | `[Naive()]` | `[Naive(), AutoETS(1), AutoARIMA(1)]` | `4*h + 1` | `29` periods |

- **Optional-package isolation**: `mode="fast"` never imports or probes `batchforecast_models` (`batchforecast_models.ets`, `batchforecast_models.arima`, or `batchforecast_models.theta`).
- **No fallback in `mode="accurate"`**: Requires `batchforecast-models` (providing both `AutoETS` and `AutoARIMA`). `AutoTheta` is never included in `mode="fast"` or `mode="accurate"` (it is explicit-only via `batchforecast.pro.Forecaster`). If `batchforecast-models` is missing, raises `ImportError` pointing to `batchforecast[models]`. Broken installs and missing transitive dependencies propagate their original errors untouched.
- **Validation order**: `mode` -> `freq` -> `h` -> `levels` -> optional imports (when `mode="accurate"`) -> data loading -> timeline/history checks.
- **Short history**: Windows are never shrunk automatically. Insufficient history raises `ForecastError(code="insufficient_history")` with actual and required lengths. These are length prechecks, not guarantees of a successful fit. For example, AutoETS cannot fit a non-constant training prefix of six or fewer observations. With quarter-end, weekly, or integer periods and accurate mode, allow at least `4*h + 7` observations for that case.

### Output table

Returns a `pandas.DataFrame` with `h` rows per entity, sorted by `(unique_id, ds)` ascending, with levels ascending:

| `levels` | Column order |
|---|---|
| `None` | `unique_id, ds, forecast, model` |
| e.g. `[95, 80]` | `unique_id, ds, forecast, lower_80, upper_80, lower_95, upper_95, model` |

`model` traces the winning candidate for each entity. When no intervals are requested, no empty bound columns are created.

---

## 2. Models: `batchforecast.models`

| Model | Extra | Native intervals | Non-negative `y` required | Minimum training history |
|---|---|---|---|---|
| `Naive()` | base | yes | no | `1` |
| `SeasonalNaive(season_length)` | base | yes | no | `season_length` |
| `WindowAverage(window_size)` | base | no (requires `calibration_windows>=2`) | no | `window_size` |
| `CrostonClassic(...)` | base | no (requires `calibration_windows>=2`) | yes (`-0.0` allowed) | `1` |
| `CrostonSBA(...)` | base | no (requires `calibration_windows>=2`) | yes (`-0.0` allowed) | `1` |
| `TSB(alpha_d, alpha_p)` | base | no (requires `calibration_windows>=2`) | yes (`-0.0` allowed) | `1` |
| `AutoETS(season_length=1)` | `models` (compat alias `ets`, lazy) | yes | no | 1 for precheck; see fit caveat above |
| `AutoARIMA(season_length=1)` | `models` (compat alias `arima`, lazy) | yes | no | 1 for precheck |
| `AutoTheta(season_length=1)` | `models` (compat alias `theta`, lazy) | no (requires `calibration_windows>=2`) | no | `4` |

- `batchforecast[models]` is the primary extra (exact dependency `batchforecast-models==0.5.1`). Compatibility aliases `batchforecast[ets]`, `batchforecast[arima]`, and `batchforecast[theta]` each resolve to the full `batchforecast-models==0.5.1` package (no legacy per-model distributions).
- The six base models are in `batchforecast.models.__all__`. `AutoETS`, `AutoARIMA`, and `AutoTheta` are resolved lazily via `__getattr__` and included in `dir(batchforecast.models)` so `from batchforecast.models import *` works in base-only installations.
- Optional subpackages are imported only when `AutoETS` / `AutoARIMA` / `AutoTheta` is explicitly imported, when `mode="accurate"` is used (`batchforecast_models.ets` / `batchforecast_models.arima` only), or when a genuine instance from `batchforecast_models.ets` / `batchforecast_models.arima` / `batchforecast_models.theta` is passed to `Forecaster`.
- `AutoTheta` is explicit-only (never part of `mode="fast"` or `mode="accurate"`), performs default `STM`/`OTM`/`DSTM`/`DOTM` point-forecast selection, accepts negative observations, has no native prediction intervals (pass `calibration_windows>=2` with `levels`), and is omitted from `.diagnostics`. Obtain Theta structure, decomposition, and optimization metrics (`objective`, `working_mse`, `candidates`; not AICc) directly from `batchforecast_models.theta.fit_and_forecast`.
- Legacy modules (`ts_ets`, `ts_arima`, `ts_theta`, `batchforecast_ets`, `batchforecast_arima`, `batchforecast_theta`) and impostor classes are rejected with `ForecastError(code="invalid_option")` pointing to `batchforecast_models.{ets,arima,theta}` via `batchforecast[models]`.
- Missing transitive dependencies inside installed optional packages propagate their original `ModuleNotFoundError`.

---

## 3. Advanced API: `batchforecast.pro`

Exports (`__all__`):
- `Forecaster`
- `ForecastError`
- `friendly_errors`
- `Prediction`, `Evaluation`, `Selection`, `Combination`
- `EntityFailure`, `CacheReport`, `LevelRank`, `CalibrationMeta`

### `Forecaster(*, models, freq)`

Stores a read-only configuration snapshot with no data and no fitted state across calls.

- **`models`**: Non-empty `list` of built-in model instances or non-empty ordered `dict` mapping `name -> spec`.
  - Instance lists auto-name each model by class name (`[Naive(), SeasonalNaive(7)]`). Duplicate class names raise `invalid_option` instructing you to pass a `dict`.
  - Ordered `dict` accepts any non-empty `str` keys (model names live in the `model` column, never as column names, so names like `"forecast"` or `"lower_80"` cause no collisions).
  - `(name, spec)` tuple lists, non-`dict` mappings (e.g. `MappingProxyType`), empty containers, classes, and non-built-in objects are rejected.
  - Specs are deep-copied in input order. Exact score ties favor earlier entries.
- **`freq`**: `1`, `"1"` (normalized to `1`), `"D"`, `"h"`, `"ME"`, `"QE"`, or `"W-MON"`..`"W-SUN"`.
- **`.models`**: Detached read-only `MappingProxyType` in candidate order.

### Method signatures

All parameters after `data` are keyword-only.

| Method | Signature | Return type |
|---|---|---|
| `forecast` | `forecast(data, *, h, levels=None, calibration_windows=None, include_diagnostics=False)` | `Prediction` |
| `backtest` | `backtest(data, *, h, windows=4, step=<h>, metric="mae", score_unit="point", levels=None, calibration_windows=None)` | `Evaluation` |
| `select` | `select(data, *, h, windows=4, step=<backtest_h or h>, backtest_h=None, metric="mae", score_unit="point", levels=None, calibration_windows=None, include_diagnostics=False, expected_ids=None, expected_cutoff=None, errors="raise")` | `Selection` |
| `session` | `session(*, h, windows=4, step=<backtest_h or h>, backtest_h=None, metric="mae", score_unit="point", levels=None, calibration_windows=None, include_diagnostics=False, expected_ids=None, expected_cutoff=None)` | session (`update(data, *, expected_ids=..., expected_cutoff=...) -> Selection`, `patch(*, append=None, correct=None, add=None, remove=None, expected_ids=..., expected_cutoff=...) -> Selection`) |

**Window defaults**:
- `windows` defaults to `4`.
- `step` always defaults to `backtest_h` (which defaults to `h`), regardless of whether `windows` is passed explicitly. Passing `windows=2` yields 2 non-overlapping windows (`step=h`), not `step=1`.
- Explicit `None`, booleans, floats, strings, timedeltas, or non-positive values raise `ForecastError(code="invalid_option")`.

### Return types and fields

No duplicate aliases (no `.points`, `.intervals`, `.future`, `.selected`, or `.to_frame()`).

| Type | Fields and read-only properties |
|---|---|
| `Prediction` | `candidates`, `diagnostics` (`DataFrame \| None`), read-only property `calibration_meta` (`CalibrationMeta \| None`) |
| `Evaluation` | `history`, `scores`, `metric`, `score_unit`, `backtest_h`, `windows`, `step`, read-only property `overlap` (`windows > 1 and step < backtest_h`), read-only property `calibration_meta` (`CalibrationMeta \| None`) |
| `Selection(Evaluation)` | Inherits all `Evaluation` fields/properties, plus `status` (`"ok" \| "partial" \| "failed"`), `failures` (`tuple[EntityFailure, ...]`), `forecast`, `candidates`, `summary`, `diagnostics` (`DataFrame \| None`), read-only property `cache_report` (`CacheReport \| None`), `.reselect(*, score_unit=..., metric=...)`, and `.combine()` |
| `Combination` | `forecast`, `history`, `scores`, `summary`, `model_names` (`tuple[str, ...]`), `metric`, `score_unit`, `backtest_h`, `windows`, `step`, `status`, `failures` (`tuple[EntityFailure, ...]`), `cache_report` (`CacheReport \| None`). Not a `Selection` or `Evaluation`; no `candidates`, `model` column, `selected` column, intervals, `calibration_meta`, `diagnostics`, `.reselect()`, or `.combine()` |

### Unified output tables

All tables store models long-by-row (`model` column) and prediction intervals wide-by-column (`lower_L, upper_L` with `L` ascending). No bound columns are emitted when `levels is None`.

| Table | Exact column order | Row ordering | Dtypes |
|---|---|---|---|
| `forecast` | `unique_id, ds, forecast[, lower_L1, upper_L1, ...], model` | `unique_id` asc, `ds` asc | `unique_id` (`str`/`int64`), `ds` (input unit or `int64`), `forecast`/`lower_*`/`upper_*` (`float64`), `model` (`str`) |
| `candidates` | `unique_id, ds, step, model, forecast[, lower_L1, upper_L1, ...]` | `unique_id` asc, `ds` asc, candidate order | as above, plus `step` (`int64`, `1..h`) |
| `history` | `unique_id, cutoff, ds, step, y, model, forecast[, lower_L1, upper_L1, ...]` | `unique_id` asc, `cutoff` asc, `ds` asc, candidate order | as above, plus `cutoff` (same as `ds`), `y` (`float64`) |
| `scores` | `unique_id, model, n, mae` (or `mse`), `selected` | `unique_id` asc, candidate order | `n` (`int64`), metric (`float64`), `selected` (`bool`) |
| `summary` | `unique_id, model, total` | `unique_id` asc | `total` (`float64`, `math.fsum` of the winner's `h` future points; no total interval) |
| `diagnostics` | `unique_id, model, structure, aicc` | `unique_id` asc, candidate order | `structure` (`str`), `aicc` (`float64`) |

- Overlapping windows are kept distinct by `cutoff` (never deduplicated).
- `.forecast` is projected directly from `.candidates` using each entity's winning model index—never merging across models or windows.
- On `status == "failed"` (all entities failed in `errors="isolate"` or `session`), every requested table preserves its exact columns and dtypes with zero rows.

---

## 4. Shared Input Contract (CSV Paths and DataFrames)

All entry points accept either a `pandas.DataFrame` or a local UTF-8 CSV path (`str` or `pathlib.Path`, supporting `~`). Option validation always runs before opening files or inspecting rows.

### CSV loading rules

- UTF-8 encoding with optional BOM; CRLF or LF line endings.
- Header must contain exact unique columns `unique_id`, `ds`, `y` (in any order) with at least one data row.
- `unique_id` is preserved verbatim as strings (e.g. `"001"`, `"01"`, `"NA"`, `"null"`, `"None"`). Empty strings are rejected.
- `ds`: strict base-10 `int64` integers for `freq=1`; timezone-naive ISO dates/datetimes (`YYYY-MM-DD` or `YYYY-MM-DD[T ]HH:MM(:SS(.frac)?)?`) parsed as `datetime64[us]` (years `1..9999`) for calendar frequencies. Timezone suffixes, invalid dates, and non-zero sub-microsecond digits are rejected.
- `y`: strict finite real numbers (rejects blanks, spaces, `NaN`, `inf`, text, booleans, integers outside `±2^53`, overflow, and underflow to `0.0`).
- Malformed rows, blank lines, extra/missing fields, missing files, directories, permission errors, and encoding errors raise `ForecastError` without echoing raw row contents or private parent directories (error `context["file"]` contains the basename only).
- Timeline checks (missing/duplicate periods, cutoff, roster, history length, negative values) run **after** loading so per-entity isolation and `expected_ids` roster checks are never bypassed.

### DataFrame rules

- Must be non-empty (zero rows with exact three columns are allowed only when `expected_ids` is set, reporting all expected IDs as missing). Input index is ignored and input tables are never mutated.
- Exact unique columns `unique_id`, `ds`, `y` (any order).
- `unique_id`: all non-empty strings (Unicode code-point order) or all `int64`-range integers (numeric order). Non-null nullable integer columns allowed; mixed types, booleans, categoricals, missing values, and out-of-range integers are rejected.
- `ds`:
  - `freq=1` / `"1"`: signed `int64`-range integers (including non-null nullable integers and pure-integer `object` columns).
  - `freq="D"`: timezone-naive midnight `datetime64`, units `D/h/m/s/ms/us/ns` (unit preserved).
  - `freq="h"` (whole hour), `"ME"` (month-end midnight), `"QE"` (strict uppercase Gregorian quarter-end midnight: `3/31`, `6/30`, `9/30`, `12/31`), `"W-MON"`..`"W-SUN"` (strictly uppercase, anchor-day midnight, 7-day cadence): timezone-naive `datetime64`, units `s/ms/us/ns`, Gregorian years `1..9999`; both input and future timestamps must fit within the input unit. Non-anchor dates are rejected (never rolled to the next anchor); `PeriodIndex` and fiscal-quarter aliases (`"Q"`, `"QS"`, `"QE-DEC"`, `"Q-DEC"`, etc.) are rejected. Frequency does not infer or change `season_length` (pass explicit seasonal models such as `SeasonalNaive(4)` via `batchforecast.pro.Forecaster` when desired).
  - Rejects `NaT`, non-anchor times, timezone-aware columns, strings, `datetime.date`, `period`, `timedelta64`, booleans, categoricals, floats, and missing values.
- `y`: finite real numbers (including non-null nullable numeric columns). Rejects booleans, missing values, `NaN`, `±inf`, strings, categoricals, integers outside `±2^53`, and floats overflowing `float64`.

---

## 5. Selection Options and Metadata

### `score_unit` and `metric`

- `metric`: `"mae"` (default) or `"mse"`. Lowest unrounded value wins; exact ties follow candidate input order. `scores` contains only the requested metric column.
- `score_unit`:
  - `"point"` (default): scores each `(cutoff, ds)` pair; `n = backtest_h * windows`.
  - `"window_total"`: sums each model's predictions and actuals per window with `math.fsum` and scores by `cutoff`; `n = windows`. Requires `backtest_h == h` for selection/session.
- Overlapping origins are never deduplicated. Scoring does not alter interval calibration.
- Intermediate or final overflow in any total fails with `ForecastError(code="computation_failed")`.

### `calibration_windows` and `.calibration_meta`

- When `calibration_windows=None` (default), native intervals are used.
- When `calibration_windows=K` (`K >= 2`, requires `levels`), all candidates and origins switch to `conformal_distribution` historical-error calibration: for visible length `T` and horizon `L`, `K` inner windows ending at `T - KL, ..., T - L` are run for point forecasts only and passed to `batchforecast_calibration.calibrate_intervals`. Outer actuals never leak, native paths are not called, and windows are never shrunk.
- Read-only `.calibration_meta` on `Prediction`, `Evaluation`, and `Selection` returns `None` when uncalibrated/native, or frozen `CalibrationMeta(calibration_windows, sample_count, level_ranks, shared_rank_groups)` (with `has_shared_ranks` property).
- `level_ranks` holds frozen `LevelRank(level, lower_rank, upper_rank)` tuples sorted by `level` ascending (1-based exact integer formula from `batchforecast_calibration.calibrate_intervals`).
- `shared_rank_groups` groups levels sharing the exact same `(lower_rank, upper_rank)` pair (independent of numeric bound equality). When non-empty, `repr()` appends a short note pointing to `.calibration_meta` without emitting warnings.
- Preserved across `.reselect()`, session cache hits, and `"partial"` / `"failed"` isolated results.

### `expected_ids` and `expected_cutoff`

Available on `Forecaster.select` and `Forecaster.session` (as fixed session guards), and per call on `session.update()` and `session.patch()`:

- `expected_ids`: non-empty 1D ordered sequence (`list`, `tuple`, 1D `ndarray`, `Index`, `Series`) of unique non-empty strings or `int64` integers (no mixed types, booleans, missing values, sets, bare strings, or `memoryview`). Any mismatch raises globally: `ForecastError(code="roster_mismatch", stage="roster", context={"missing": [...], "extra": [...]})`.
- `expected_cutoff`: `int64` integer for `freq=1`, or timezone-naive anchor-aligned `pd.Timestamp` losslessly convertible to the input datetime unit for calendar frequencies.
- On `session.update()` and `session.patch()`, omitting either argument inherits the session's fixed guard; explicit `None` or a conflicting value cannot bypass a fixed guard (raises `invalid_option`). Equivalent per-call values (same ID set regardless of order, or same timestamp across datetime units) are allowed. Per-call guards apply only to that call and do not persist to later calls.

### `Selection.reselect(*, score_unit=..., metric=...)`

Re-scores and re-selects from an immutable detached snapshot of `history`, `candidates`, and optional `diagnostics` with zero calls to any forecasting, fitting, calibration, or planning routine.

- Omitting an argument keeps the current value; explicit `None` or invalid values raise `ForecastError(code="invalid_option")`.
- Validation order: `score_unit` -> `metric` -> `window_total` requires `backtest_h == h`.
- Produces identical results to a cold `select()` call, preserves `status`, `failures`, `cache_report`, `calibration_meta`, and `diagnostics`, and isolates mutations on public DataFrames and failure contexts.
- Rescoring or winner `future_total` overflow raises `ForecastError(code="computation_failed")` without silently dropping entities.
- Calling `.reselect()` on a manually constructed `Selection` raises `RuntimeError`.

### `Selection.combine() -> Combination`

Explicitly computes a zero-refit equal-weight point forecast combination across all named candidates in the immutable snapshot captured when the `Selection` was created (one vote per candidate name, so two distinct aliases of the same model receive two votes; a single model is an identity).

- Takes no parameters. Uses the source `Selection`'s `score_unit` and `metric`; switch scoring options with `selection.reselect(...).combine()`.
- Averages point predictions independently at each `(unique_id, cutoff, ds)` backtest point and each `(unique_id, ds)` future point. Never selects winners first, mixes across origins, averages `scores`, merges timestamps first, or averages interval endpoints.
- Supports interval-bearing `Selection` inputs as explicit point-only extraction: returns no intervals, no `calibration_meta`, and no `diagnostics`.
- Leaves the source `Selection`, its default winners, and any originating session untouched. Ignores mutations on public DataFrames and `failures` contexts.
- Returns `batchforecast.pro.Combination` (not a `Selection` or `Evaluation`; no `.reselect()` or `.combine()`) with exact columns, dtypes, and sorting matching the main package (and no `model` or `selected` column):
  - `forecast`: `unique_id, ds, forecast`
  - `history`: `unique_id, cutoff, ds, step, y, forecast`
  - `scores`: `unique_id, n, mae` (or `mse`)
  - `summary`: `unique_id, total`
  - Metadata: `model_names` (ordered tuple), `metric`, `score_unit`, `backtest_h`, `windows`, `step`, `status`, independent `failures`, and originating `cache_report`.
- In `window_total` mode, combines points at each step within a window before summing with `math.fsum` and scoring (`summary.total` likewise sums the combined future points with `math.fsum`).
- Partial results preserve failed entities in `failures` and combine all candidates equally for succeeded entities; all-failed results return empty tables with matching columns and dtypes.
- Uses `math.fsum(values) / len(values)` (preserving subnormals and avoiding catastrophic cancellation), falling back to exact rational division via `fractions.Fraction` when `math.fsum` overflows while the true mean remains finite in `float64`. Non-finite values are never skipped or reweighted; totals and scoring follow the standard `ForecastError(code="computation_failed")` rules with `model=None`.
- Calling `.combine()` on a manually constructed `Selection` raises `RuntimeError`.

### `include_diagnostics=False`

Available on `Forecaster.forecast`, `select`, and `session` (strict Python `bool` only; `None`, `0`, `1`, `np.bool_` raise `invalid_option`).

When `True`, `.diagnostics` is a `DataFrame(unique_id, model, structure, aicc)` containing only the final full-history future fit for succeeded entities' `AutoETS` and `AutoARIMA` candidates (zero extra fits, never backtest or inner calibration fits, never used for selection). `AutoTheta` candidates are omitted rather than populated with synthetic AICc values; call `batchforecast_models.theta.fit_and_forecast` directly for Theta structure and optimization metrics (`objective`, `working_mse`, `candidates`). `aicc` preserves `NaN`, `+inf`, and `-inf`. Baseline-only, Theta-only, or all-failed isolated batches return an empty 4-column table with matching dtypes.

---

## 6. Errors, `friendly_errors()`, Isolation, and Sessions

### `ForecastError`

Wraps expected refusals with `.code`, `.stage`, `.context`, and `__cause__`.

| `code` | `stage` | Typical `context` |
|---|---|---|
| `invalid_option` | `"options"` | `parameter` (plus `model` for candidate/native-interval errors; `patch` / `remove` for invalid patch arguments) |
| `invalid_data` | `"input"` | `field` (`"df"`, `"data"`, `"unique_id"`, `"ds"`, `"y"`, `"header"`, `"csv"`), optional `operation` (for `session.patch()`), optional zero-based `position`, one-based CSV `record` (header is 1), and `file` |
| `session_not_ready` | `"session"` | `status` (`"uninitialized"`, `"partial"`, or `"failed"`), optional `failure_count` |
| `patch_conflict` | `"patch"` | `operation`, `reason` (`"unknown_entity"`, `"entity_exists"`, `"key_exists"`, `"not_after_tail"`, `"missing_key"`, `"remove_all_entities"`, `"cross_operation_conflict"`), optional `entity_id`, `time`, `operations` |
| `file_not_found` / `permission_denied` / `invalid_path` / `io_error` / `encoding_error` | `"input"` | `file` (basename only) |
| `roster_mismatch` | `"roster"` | `missing`, `extra` (sorted lists) |
| `cutoff_mismatch` | `"cutoff"` | `entity_id`, `actual_cutoff`, `expected_cutoff` |
| `duplicate_time` / `missing_time` | `"timeline"` | `entity_id`, `time` (plus `positions` for isolated duplicates) |
| `time_overflow` | `"future"` | `entity_id`, `last_time` |
| `insufficient_history` | `"history"` | `entity_id`, `model`, `required`, `actual` |
| `negative_observation` | `"history"` | `entity_id`, `model`, `time` |
| `computation_failed` | `point` / `native` / `inner_point` / `absolute_error` / `calibration` / `actual_total` / `prediction_total` / `future_total` / `score_absolute_error` / `score_squared_error` / `score_mae` / `score_mse` | `entity_id`, `model`, `stage`, and applicable `cutoff` / `outer_cutoff` / `target` |

### `friendly_errors()`

```python
from batchforecast import forecast
from batchforecast.pro import friendly_errors

with friendly_errors():
    out = forecast("sales.csv", h=7)
```

Converts `ForecastError` inside the `with` block into one concise non-zero `SystemExit` line without a traceback (summarizing large `roster_mismatch` lists). Installs no global `sys.excepthook` and lets all other exceptions (including `ImportError` and unexpected bugs) propagate untouched.

### Per-entity isolation (`errors="isolate"`)

- Available on `Forecaster.select(..., errors="isolate")` and mandatory on `Forecaster.session()`.
- Global errors (options, CSV I/O/parsing, schema, column dtypes, mixed ID types, `expected_ids` mismatch) still raise immediately.
- Expected per-entity errors are collected in `Selection.failures` as `EntityFailure(entity_id, stage, code, reason, context)` sorted by `entity_id` ascending (first failure per entity only).
- Only known expected computation failures are isolated (`RuntimeError`, `FloatingPointError`, `OverflowError`, `ZeroDivisionError`, `np.linalg.LinAlgError`, the 6 computation exceptions from `batchforecast_eval`, wrapped `ValueError`/`NotImplementedError` fit errors, and the specific non-finite calibrated sample `ValueError`). Unexpected bugs (`KeyError`, `AssertionError`, `MemoryError`, etc.) abort immediately.

### Full-snapshot sessions, incremental patches, and `CacheReport`

`fc.session(...)` provides two serial mutation methods over the same fixed configuration:

- **`session.update(data, *, expected_ids=..., expected_cutoff=...) -> Selection`**: Replaces the full snapshot from a complete latest table or CSV path, with per-entity isolation. Its result tables match a cold `fc.select(..., errors="isolate")` run with the same effective guards; only the session reports cache use.
  - **Reuse**:
    - *Whole-entity reuse*: Entities that succeeded in the previous snapshot with byte-identical normalized time dtype, timestamps, and `float64` `y` values (including signed zero `-0.0` vs `+0.0`) are reused with zero model calls and listed in `CacheReport.reused`. Row reordering and index changes still hit. The effective `expected_cutoff` is checked before cache reuse, so unchanged entities that miss the cutoff are isolated rather than silently returned.
    - *Window-level reuse*: For single-step, stride-1, point-only configurations (`h=1`, `backtest_h=1`, `step=1`, `levels=None`, `calibration_windows=None`, `include_diagnostics=False`), when a previously succeeded entity strictly appends **one** contiguous observation on a byte-identical prefix (same datetime unit / dtype, bit-identical timestamps and `float64` `y` values including signed zero) and passes cutoff, timeline, and non-negativity prechecks, `update()` and `patch()` reuse all `windows` overlapping candidate point predictions from the previous snapshot (the surviving `windows - 1` backtest windows plus the previous future origin becoming the new last backtest window). Only the new single future origin is fitted (`1` origin call per model instead of `windows + 1`). Actual values, cutoffs, errors, totals, scores, ties, and winners are always recomputed fresh from the new series—never carried over. Any other configuration or mutation (different `h`/`backtest_h`/`step`, intervals, calibration, diagnostics, multi-row append, prefix/middle edits, signed-zero changes in the prefix, dtype/unit changes, shortening, or delete-and-readd) falls back to cold computation. Window-reusing entities appear in `CacheReport.recomputed`, and their saved origin count is reported in `CacheReport.reused_windows`.
  - **Per-call guards**: Omitting `expected_ids` or `expected_cutoff` inherits the session's fixed guard. Explicit `None` cannot bypass a fixed guard (raises `invalid_option`); when no fixed guard is set, explicit `None` disables that guard for the call. Equivalent values (same ID set regardless of order, or same instant across datetime units) are accepted; conflicting values raise `invalid_option`. Guards are validated before opening files, apply to the full batch, and do not carry over to subsequent calls. `roster_mismatch` remains global (leaving the previous snapshot intact); `cutoff_mismatch` is isolated per entity (leaving the session `partial`/`failed` if any entity misses, which requires a healthy `update()` before calling `patch()`).
  - **Atomicity**: Global rejections (including CSV errors, invalid/conflicting guard options, and `roster_mismatch`), unexpected exceptions, and view/report build failures leave the previous snapshot completely intact.
- **`session.patch(*, append=None, correct=None, add=None, remove=None, expected_ids=..., expected_cutoff=...) -> Selection`**: Applies one atomic incremental transaction on top of the last healthy (`status == "ok"`) snapshot or patch.
  - **Arguments**: `append`, `correct`, and `add` each accept a three-column DataFrame or local UTF-8 CSV path; `remove` accepts a non-empty 1D sequence of unique existing entity IDs matching the session ID type. At least one argument must be provided. Omitted entities are preserved and reused unchanged (missing stores are never deleted).
  - **Precondition**: Uninitialized sessions and sessions whose previous `update()` was `"partial"` or `"failed"` raise `ForecastError(code="session_not_ready", stage="session")` so failed entities are never silently dropped from cache; submit a complete healthy `update()` first. Guard option validation runs before checking session readiness and before opening CSV files.
  - **Operation rules**:
    - `append`: contiguous new tail strictly after each existing entity's current last observation (no inferred gaps or silent zero-filling). Replaying existing keys or supplying keys before the current end raises `patch_conflict`; gaps raise `missing_time`.
    - `correct`: modifies existing `(unique_id, ds)` keys only. It is an **explicit overwrite** without historical version comparison, so it does not automatically detect stale writes. `correct` and `append` may target the same entity in one transaction (`correct` keys must already exist in the previous snapshot; `append` keys must be strictly after its tail).
    - `add`: complete contiguous history for new entities only (existing entities raise `patch_conflict`).
    - `remove`: removes existing entities only; removing all entities raises `patch_conflict`. Cross-operation conflicts (`remove` with any other op on the same entity, or `add` with `append`/`correct` on the same entity) raise `patch_conflict`.
  - **Strict validation and guards**: Each patch table is validated independently before merging (no pandas type promotion can mask bad values). Duplicate keys, unknown IDs, mixed or mismatched ID types, non-finite `y`, invalid `ds` anchors/units, and lossy or overflowing datetime unit conversions are rejected. Fixed `expected_ids` and `expected_cutoff` from `fc.session(...)` are enforced on the merged snapshot and cannot be bypassed (including via explicit `None`). Optional per-call `expected_ids` / `expected_cutoff` follow the same inheritance, equivalence, conflict, and non-persistence rules as `update()`, and are checked against **every** entity in the merged snapshot (including unmodified and cache-hit entities). Any guard violation rejects the entire transaction atomically.
  - **Atomicity and rollback**: Any failure (validation, conflict, guard, history, model, unexpected exception, or view build failure) rejects the entire transaction without returning partial results, leaving the previous snapshot intact for subsequent `patch()` or `update()` calls. Successful outputs are deep-copied and detached from session state, and no unbounded edit log is retained.
- **`CacheReport(reused, recomputed, evicted, reused_windows=0)`**: Read-only property on session results (immutable entity tuples sorted by entity ID ascending, holding no back-references). `reused` and `recomputed` partition current succeeded entities; `evicted` lists previously succeeded entities that are absent or failed now. `reused_windows` is a non-negative `int` counting overlapping backtest origins served from the previous snapshot for succeeded entities in `recomputed`, **per entity-window (not multiplied by model count)**; whole-entity hits in `reused` and failed entities in `Selection.failures` are excluded. For single-step point-only updates across succeeded entities, each candidate model skips `reused_windows` backtest origin calls and executes `len(recomputed) * (windows + 1) - reused_windows` origin calls. Non-session results have `cache_report is None`. `.reselect()` preserves the originating report.
- **Restrictions**: Single-process, sequential, non-copyable, non-picklable. Checks loaded module/function bindings before and after each `update()` or `patch()` and raises `RuntimeError` if any implementation binding changed. For `batchforecast_models`, monitoring is scoped strictly to each selected model subpackage (e.g., `batchforecast_models.ets`) and its descendants, so loading or replacing an unselected sibling subpackage does not invalidate the session.

---

## 7. Known Limitations

- **Zero-width intervals at minimum history**: With only `1` point for `Naive` or `p` points for `SeasonalNaive(p)`, native intervals have zero lag differences and return zero width. Zero width does not imply zero forecast risk.
- **No calibration fallback**: With `calibration_windows=K`, insufficient history or inner fit failures fail directly (or isolate the entity). With small `K`, multiple nominal levels may share identical ranks and widths (inspect `.calibration_meta`); empirical coverage is not guaranteed.
- **Two-sided unclipped intervals**: Negative lower bounds are not clipped to zero.
- **Scope**: No parallel execution, persistent cache, exogenous variables, Box-Cox transforms, or custom AutoETS/AutoARIMA search spaces.
