# From Historical Sales to Next-Period Plan · BatchForecast

**`Forecaster`** is the recommended entry point for new code. Sections 2–5 demonstrate the legacy function API, swapping in your own data, and troubleshooting. Older preview scripts should update the main package import from `forecast` to `batchforecast`; function and method names are unchanged.

## 1. Check, Install, and Run

Follow the [installation instructions](README.md#installation) to install the base edition in a fresh environment. Run the example scripts from the source root directory.

## Recommended Entry Point: `Forecaster`

Use a single model configuration for forecasting, backtesting, and model selection. The nine Python snippets in this section run sequentially: place them in order into a single `plan.py` and run `python -I plan.py`. Check method signatures anytime with `help(Forecaster)`.

### Forecast first, then add intervals

```python
import pandas as pd
from batchforecast import Forecaster, Naive

one = pd.DataFrame({"unique_id": ["A"]*6, "ds": [1,2,3,4,5,6], "y": [2,8,2,8,2,8]})
solo = Forecaster(models={"last": Naive()}, freq=1)
p = solo.forecast(one, h=2)
print(p.points)                        # Periods 7 and 8 are both 8
q = solo.forecast(one, h=2, levels=[90])
assert p.points.equals(q.points)
print(q.intervals)                     # None when levels is omitted
```

| Check | Requirement |
|---|---|
| Input | Exactly three columns: homogeneous `unique_id` (strings or integers), consecutive `ds`, and finite numeric `y`. Extra columns such as price are never used automatically. |
| Frequency | Use `1` or `"1"` for integer periods (not calendar dates). Use `"D"`, `"h"`, `"ME"`, and `"W-MON"` through `"W-SUN"` for timezone-naive daily, hourly, month-end, and weekly-anchor dates. |
| CSV | Configure `freq` first, then call `fc.read_csv(path)`. Supports UTF-8 (with optional BOM), `~`, and `Path`, preserving string IDs such as `"001"` and `"NA"`. Bad rows are never skipped; continuity, duplicates, cutoffs, and rosters are checked when calling forecast or backtest methods. |
| Data | Built-in synthetic example: `from batchforecast.datasets import sales` (3 stores × 56 days of daily sales; call `sales.copy()` before mutating in repeated experiments). Does not pollute top-level `batchforecast`, access the network, read files, or depend on randomness. |
| Errors | Import `from batchforecast import friendly_errors` explicitly and wrap setup, reading, and forecasting in `with friendly_errors():`. `ForecastError` prints a single-line hint and exits non-zero; other exceptions propagate normally. |
| Intervals | Levels are unique integers in `1–99`; native bounds may be negative. Models without native intervals (such as `CrostonClassic`) require both `levels` and `calibration_windows>=2`, along with sufficient history. |

### Select a separate path for each store

```python
from batchforecast import ForecastError, SeasonalNaive

two = pd.concat([one, one.assign(unique_id="B", y=[1,2,3,4,5,6])], ignore_index=True)
fc = Forecaster(models=[("last", Naive()), ("cycle", SeasonalNaive(2))], freq=1)
candidates = fc.forecast(two, h=2)
assert candidates.points is None       # Not selected yet; never treat the first column as the winner
print(candidates.future)
plan = dict(h=2, n_windows=2, step_size=2)
print(fc.backtest(two, **plan).scores) # Useful when inspecting backtests only; not required before the next line
r = fc.select_forecast(two, **plan, expected_cutoff=6, levels=[90])
print(r)
assert r.status == "ok"
assert r.points.model.tolist() == ["cycle", "cycle", "last", "last"]
print(r.points)
print(r.intervals)
```

Two-step forecasts are produced from history visible at the ends of periods 2 and 4. Each store and model is scored by 4-point MAE (or pass `metric="mse"`), with exact ties going to the earlier candidate in the configuration. **Per-point error is the default.** If the future horizon differs from each backtest window length, pass `backtest_h`. In `Forecaster.select_forecast`, `backtest`, and `session`, both `n_windows` and `step_size` may be omitted: when both are omitted, the default is **4 non-overlapping windows** (`step_size=backtest_h`, where `backtest_h` defaults to `h`); when only `step_size` is passed, `n_windows` remains `4` with the caller's stride; for backward compatibility, **passing `n_windows` while omitting `step_size` keeps `step_size=1`** (windows may overlap, and different origins predicting the same target date are scored separately). Passing `None` or booleans explicitly still raises an error; insufficient history never shrinks windows silently and instead prompts you to reduce `n_windows` or add more data. `r.history` holds actuals and candidate forecasts, `r.scores` marks the winner with `selected`, `r.points` carries the adopted `y_hat`, and point intervals align by `unique_id`, `ds`, and `model`. Calling `forecast` with multiple candidates returns only `future` and optional `future_intervals`, with no selected path.

Regular calls retain only models and frequency, never the previous batch. Candidates support three forms: an ordered `dict`, a list of 2-tuples `[("last", Naive()), ("cycle", SeasonalNaive(2))]`, or a list of built-in model instances `[Naive(), SeasonalNaive(7), WindowAverage(14)]` (named automatically after each class). Duplicate class names raise an error prompting explicit aliases; mixed styles, empty containers, model classes, and non-built-in objects are rejected. Use a `dict` or tuple list for dynamic configs (note that duplicate keys overwritten before constructing a `dict` cannot be detected by the library). Aliases must be unique non-empty strings that do not collide with reserved output column names (such as `ds`, `y`, `model`, or `selected`).

### Daily staffing or window-total replenishment?

For the exact same forecasts, the method closest at each individual period is not necessarily the most accurate on the horizon total. To evaluate both views from one fit, call `.reselect(...)` on the returned `Selection`—or pass `score_unit="window_total"` directly when you only need totals:

```python
x = pd.DataFrame(dict(unique_id="A", ds=[1,2,3,4,5], y=[0,6,4,3,3]))
shop = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1)
daily = shop.select_forecast(x, h=2, n_windows=1)
order = daily.reselect(score_unit="window_total")
assert daily.scores.mae.tolist() == [1., 3.] and daily.scores.n.tolist() == [2, 2]
assert order.scores.mae.tolist() == [2., 0.] and order.scores.n.tolist() == [1, 1]
assert daily.summary.model.item() == "last" and daily.summary.total.item() == 6.
assert order.summary.model.item() == "cycle" and order.summary.total.item() == 7.
assert order.points.y_hat.tolist() == [4., 3.]
print(order.summary)  # One row per store: unique_id, model, total
```

`reselect(*, score_unit=..., metric=...)` works on `Selection` objects from both `Forecaster.select_forecast` and `Forecaster.session().update` without calling any forecast, fit, or calibration routine. Omitted arguments keep their current values (`"point"` / `"window_total"`, `"mae"` / `"mse"`); explicit `None` or invalid values raise `ForecastError`. `window_total` still requires `backtest_h == h`. Previously failed entities are preserved as-is without retrying, and rescoring or `future_total` overflows raise `ForecastError` instead of silently dropping entities. Each returned `Selection` is independent of the original and can be reselected again while sharing one read-only snapshot of the stored forecast tables (mutating public DataFrames on either result does not affect the other). See [docs/api.md](docs/api.md#selectionreselect-score_unit-metric-zero-refit-re-selection) for full boundaries and memory trade-offs.

At the end of period 3, actuals are not yet visible: `last` predicts `[4, 4]` and `cycle` predicts `[0, 6]`. Against actuals `[3, 3]`, per-point MAE is `1` vs. `3`; against the total `6`, absolute total error is `2` vs. `0` because `cycle`'s under- and over-predictions cancel out. **`summary.total` is the sum of the future `h` points forecast from the full history**, not a backtest sum or score. Both scoring rules retain the winning path `points` and optional per-point `intervals`; there are no total intervals, and lower/upper bounds must not be summed separately.

- `backtest`, `select_forecast`, and `session` all accept `score_unit`. For each store and model, `"point"` (default) scores every target at every origin (`n = n_windows * backtest_h`); `"window_total"` sums forecasts and actuals separately per window and scores the paired totals with MAE or MSE (`n = n_windows`). Inspect `scores.n`, `score_unit`, `backtest_h`, `n_windows`, `step_size`, and `overlap`; `history` stays per-point. Selection by total requires `backtest_h == h` (simply omit `backtest_h`).
- With daily data, `h=7, n_windows=4, step_size=7` partitions the last 28 consecutive days into 4 windows without auto-aligning to calendar weeks. If `step_size=1`, the four windows overlap and the same day participates in multiple origin totals. Create a new session to change `score_unit`.
- Totals sum `float64` values chronologically with `math.fsum` without pre-rounding (floating-point rounding still applies). Even when the exact mathematical sum is finite, intermediate overflow can fail that entity. Both selection modes check the winner's future total; on failure inspect `computation_failed` (`stage` is `actual_total`, `prediction_total`, or `future_total`), entity, origin, and applicable model, verify source data and units, and resubmit. Legacy functions do not support `score_unit` or total checks.

### Block a missing row first, then fix and resubmit

```python
bad = two.drop(index=3)
try:
    fc.select_forecast(bad, **plan, expected_cutoff=6)
except ForecastError as e:
    assert (e.code, e.context["entity_id"], e.context["time"]) == ("missing_time", "A", 4)
    print(e.stage, e.code, e.context)
else:
    raise AssertionError("Missing report was not blocked")

part = fc.select_forecast(bad, **plan, expected_cutoff=6, errors="isolate")
print(part)
assert part.status == "partial" and part.points.unique_id.tolist() == ["B", "B"]
print(part.failures[0].code, part.failures[0].context)
# Verify store A period 4 equals 8 in source records and resubmit the full table; do not impute silently
fixed = fc.select_forecast(two, **plan, expected_cutoff=6)
assert fixed.status == "ok" and fixed.points.equals(r.points)
```

The default `errors="raise"` rejects strictly. Among stateless calls, only `select_forecast` supports explicit isolation; inspect each item in `failures` (`entity_id`, `stage`, `code`, `context`). `partial` contains only succeeded entities; `failed` means every entity failed and result tables are empty. Global option, schema, or ID errors still raise `ForecastError`, and unexpected program errors should never be treated as normal missing reports. For lagging end periods, inspect `cutoff_mismatch` (`actual_cutoff`, `expected_cutoff`). Pass a timezone-naive `pd.Timestamp` for calendar cutoffs, and advance by passing the new cutoff with the new full table.

### Guard against missing stores with a roster

**Cutoff checks inspect only received stores—never omitted ones.** Always pull the authoritative roster from your scheduling system rather than deriving it from the incoming batch. Pass `expected_ids` during selection; it is verified even when `expected_cutoff` is omitted. The snippet below reuses `two`, `one`, and `plan`: expected stores are `A` and `B`, while `one` omits `B`.

```python
roster = ["A", "B"]
rostered = fc.select_forecast(two, **plan, expected_ids=roster)
assert rostered.status == "ok"
try:
    fc.select_forecast(one, **plan, expected_ids=roster, errors="isolate")
except ForecastError as e:
    assert e.code == "roster_mismatch"
    assert e.context == {"missing": ["B"], "extra": []}
    print(e.code, e.context)
else:
    raise AssertionError("Must not publish a batch with missing stores")
```

The roster must be a non-empty ordered sequence (such as a list) of all non-empty strings or all `int64`-range integers, with no duplicates, mixed types, or booleans masquerading as integers. Do not coerce types ahead of time: `"01"` is not equal to `1`. Invalid roster arguments raise `invalid_option`; mismatches raise global `roster_mismatch` with sorted `missing` and `extra` lists. A well-formed empty table reports all expected IDs as missing. Roster mismatches must never be ignored under any delivery mode.

### Use a session only for repeated revisions

Submit a **full snapshot** every time. A session always uses per-entity isolation and returns the same `Selection` type as `select_forecast(..., errors="isolate")`. It reuses only unchanged entities that succeeded in the previous batch. The example dashboard below clears stale output before each attempt; in production, your application must manage transactions, batch IDs, and concurrency instead of publishing from cache. If you require every store to succeed, change the publish condition below to `result.status == "ok"`.

```python
s = fc.session(**plan, expected_ids=roster, expected_cutoff=6)
board = {}

def submit(session, frame):
    board.clear()
    result = session.update(frame)
    if result.status != "failed":
        board.update({k: g.y_hat.tolist() for k, g in result.points.groupby("unique_id")})
    return result

published = submit(s, two)
assert published.status == "ok"
assert published.cache_report.recomputed == ("A", "B") and published.cache_report.reused == ()
try:
    submit(s, one)                     # Global rejection; cache is not updated
except ForecastError as e:
    assert e.code == "roster_mismatch" and not board
else:
    raise AssertionError("Missing store")
part = submit(s, bad)                  # A misses period 4; B succeeds
assert part.status == "partial" and set(board) == {"B"}
assert part.cache_report.reused == ("B",) and part.cache_report.evicted == ("A",)
print(part.failures[0].entity_id, part.failures[0].code, part.failures[0].context)
published = submit(s, two)             # Resubmit after fixing
assert published.status == "ok"
assert published.cache_report.reused == ("B",) and published.cache_report.recomputed == ("A",)
revised = two.copy()
revised.loc[11, "y"] = 10              # Revise store B period 6
published = submit(s, revised)
assert published.status == "ok"
assert published.cache_report.reused == ("A",) and published.cache_report.recomputed == ("B",)
assert published.cache_report.evicted == ()
later = pd.concat([revised, revised.loc[[5, 11]].assign(ds=7, y=1)])
next_session = fc.session(**plan, expected_ids=roster, expected_cutoff=7)
published = submit(next_session, later)
assert published.points.ds.min() == 8
```

`Forecaster.session().update(df)` exposes a read-only `Selection.cache_report` with three sorted immutable tuples—`reused`, `recomputed`, and `evicted` (`None` on non-session results). `reused` and `recomputed` partition succeeded entities; `evicted` holds entities that succeeded in the previous snapshot but are now absent or failed (a recomputed winner stays in `recomputed`, never `evicted`). Current failures remain in `failures` and may still have attempted fitting before failing. Calling `.reselect()` keeps the source `cache_report` rather than recording a new update.

Failed entities are removed from both the returned success tables and the session cache; an all-failed update still commits. Inspect `failures` and fix source data. On global rejection or an unexpected abort (including view or report construction failure), the session keeps its previous cache, **and nothing is delivered for that batch**. When `expected_ids=None`, an entity omitted from a non-empty full snapshot is treated as removed and does not trigger a missing-store error. Models, frequency, roster, cutoff, windows, metric, and interval settings are fixed; create a new session to change any of them. Sessions are single-process and sequential only—never copy, persist, or share across processes, and restart the process after upgrading implementations or dependencies.

### Audit future fits with `include_diagnostics=True`

`Forecaster.forecast`, `Forecaster.select_forecast`, and `Forecaster.session` accept `include_diagnostics=False` (strict `bool`) to audit the actual **future** fitted structure and in-sample `aicc` of `AutoETS` and `AutoARIMA` candidates without any extra fit:

```python
diag_sel = fc.select_forecast(two, **plan, include_diagnostics=True)
assert list(diag_sel.diagnostics.columns) == ["unique_id", "model", "structure", "aicc"]
assert diag_sel.diagnostics.empty  # baseline models only; AutoETS/AutoARIMA add rows
```

When disabled (default), `.diagnostics` is `None`. When enabled, only succeeded entities' `AutoETS`/`AutoARIMA` future fits are listed in entity and candidate order (`Naive` and other baselines return a zero-row table with the same columns and dtypes; all-failed isolated batches do the same). `structure` records ETS `components` and period (for example, `ETS(A,A,A) components=AAAN m=4`) or full ARIMA non-seasonal/seasonal orders, period, drift, and intercept (for example, `ARIMA(0,0,0)(0,1,1)[4] drift=true intercept=false`), and `aicc` preserves `NaN`/`inf` verbatim. Diagnostics are **not** backtest or calibration-inner fits and are never used to select models; cache hits in `session` reuse stored diagnostics with zero refits, `reselect()` preserves a detached copy, and mutating the returned DataFrame does not affect subsequent calls. See [docs/api.md](docs/api.md#include_diagnosticsfalse-future-fit-audit-table).

### Check calibrated interval rank resolution with `.calibration_meta`

With small `calibration_windows` (`K`), distinct nominal levels can map to the exact same pair of conformal order statistics. Every `Forecaster` result (`forecast`, `backtest`, `select_forecast`, and `session().update`) exposes a read-only `.calibration_meta` property (`None` for point-only or native intervals):

```python
cal_pred = Forecaster(models=[Naive()], freq=1).forecast(
    two[two["unique_id"] == "A"], h=1, levels=[95, 80], calibration_windows=3
)
assert cal_pred.calibration_meta.shared_rank_groups == ((80, 95),)
assert [(r.level, r.lower_rank, r.upper_rank) for r in cal_pred.calibration_meta.level_ranks] == [
    (80, 1, 6), (95, 1, 6),
]
```

With `K=3` (`2K=6`), both 80% and 95% pick `(1, 6)` and `repr()` prints a short note pointing to `.calibration_meta` (no Python warning is emitted); with `K=20`, they separate to `(4, 37)` and `(1, 40)`. Grouping compares exact 1-based rank pairs rather than numeric bound equality (constant series can share numeric bounds at distinct ranks). Nominal levels and rank metadata do **not** claim empirical coverage or guarantee maximum coverage. See [docs/api.md](docs/api.md#calibration_meta-conformal-rank-resolution-metadata).

### Migrating from legacy code (legacy functions still work as-is)

```python
from batchforecast import forecast, select_forecast

old = forecast(one, models={"last": Naive()}, freq=1, h=2)
old90 = forecast(one, models={"last": Naive()}, freq=1, h=2, levels=[90])
assert old["last"].equals(p.points.y_hat)
assert old90.future["last"].equals(q.points.y_hat)
legacy = select_forecast(two, models=dict(fc.models), freq=1, **plan, levels=[90])
assert legacy.selected.equals(r.points)
assert legacy.selected_intervals.equals(r.intervals)
```

Import the new entry points explicitly; legacy star imports are unchanged. Where legacy isolated calls check whether `success is None`, the new API checks `status` and `failures` directly. Catch `ForecastError` instead of depending on legacy exception subclasses; standalone model constructors still validate parameters with their original rules. Legacy functions and sessions do not accept `expected_ids` or `score_unit`. `Forecaster.backtest` returns `Evaluation` with `history`, `history_intervals`, `scores`, and evaluation metadata (no future paths). `Selection` carries those fields plus all candidate futures and the selected output. Unrequested interval tables are `None`; on total failure, every requested table (including `summary`) keeps its columns with zero rows. Treat returned tables as read-only and fetch fresh outputs on subsequent calls.

On expected rejections, inspect `ForecastError.code`, `stage`, `context`, and `__cause__`; check `parameter` first for `invalid_option`. Isolated failures report only the first error per entity, sorted by `entity_id` ascending; global errors still reject the whole batch. The error clues in Section 5 apply equally to the new API. Computation failures are not always bad input data: record the reason and versions, and inspect model suitability and the runtime environment. Never catch all exceptions just to republish stale results.

## Legacy API Walkthrough

Sections 2–5 below use the legacy functions and `SelectForecastSession`. The `submit` helper in `examples/updates.py` belongs to that script alone; do not apply legacy `success` / `selected` access patterns to `Forecaster` results.

## 2. First Batch: Why Do Two Stores Pick Different Models?

```bash
python -I examples/first.py
```

The [first-batch script](examples/first.py) creates synthetic data for two stores over eight periods and calls the strict `select_forecast` entry point. It prints only and reads or writes no business files. Inspect each table:

1. **`history`**: Makes two-step forecasts from cutoffs 4 and 6 using only history visible then. `ds` is the target period, `step` is the lead time from origin, and `y` is the actual value. `last` repeats the latest value; `cycle` repeats the last two periods. `history_intervals` adds bounds aligned by entity, cutoff, target, step, model, and level.
2. **`scores`**: Four predictions per store per model (`n=4`). Store A alternates `2, 8`: `last` has absolute errors `6, 0, 6, 0` (mean `3`), while `cycle` is exact (`0`). Store B increases from `1` to `8`: `last` errs by `1, 2` each window (mean `1.5`), while `cycle` errs by `2` every time. The lowest score per store gets `selected=True`; comparison is unrounded, with exact ties going to the earlier key in the dict.
3. **`future` / `future_intervals`**: Refits each model on all eight periods to forecast periods 9–11. **Adopt `selected` (points) and `selected_intervals` (bounds)** rather than treating the boolean `selected` column in `scores` as forecasts. Both tables align by `unique_id`, `ds`, and `model` across each `level`. Each store takes its entire path and bounds from a single winner—never cherry-picked step by step.

| Store | Winner | Three-period `y_hat` | Nominal 90% `lower` to `upper` at period 9 |
|---|---|---|---|
| A | `cycle` | `2, 8, 2` | `2` to `2` |
| B | `last` | `8, 8, 8` | approx. `6.355` to `9.645` |

These are native two-sided normal baseline intervals. For `last` on store B, every lag-1 difference is `1`, so step 1 is `8 ± ~1.645`. For `cycle` on store A, lag-2 differences are zero; zero width **does not mean zero risk**. Bounds can be negative and are not clipped to zero. Nominal levels are not empirical coverage guarantees, and the lowest historical error does not guarantee future superiority. With only four error points and no backtest at step 3, do not commit inventory directly from this toy run.

## 3. Next Batch: What If One Store Misses a Report?

```bash
python -I examples/updates.py
```

The [updates script](examples/updates.py) reuses a single `SelectForecastSession` (`expected_cutoff=8`) sequentially for the first four calls, then creates a new session (`expected_cutoff=9`) for the fifth call when advancing the shared cutoff. Inspect the five outputs:

- Step 1 matches Section 2. Step 2 intentionally removes period 3 from store B, reporting `B timeline missing_time` with `time: 3`. Only store A remains; **store B is paused and stale B values must never be reused**. Here the script calls `check_and_update` (wrapping `session.update`) to inspect `partial.failures` and `partial.success` for fault verification only—not as a complete batch.
- Step 3 restores that row from verified source records and uses `submit` to resume whole-batch delivery for both stores. Step 4 changes only store B period 8 to `9` while still submitting both full histories: A is unchanged and reused, while B's three future values become `9, 9, 9`.
- Step 5 shows how to **advance the shared cutoff to period 9**: append period 9 actuals for both stores, create a new session with `expected_cutoff=9`, and call `submit` with the full table. The old session is fixed at `8` and cannot accept `9`.
- Check the store set against an independent scheduling roster before every submission. Dropping an entire store will not trigger an in-series `missing_time` error, and the library does not know your roster. Never infer the roster from the incoming batch; pause and investigate missing or unexpected stores first.

**Two delivery modes**: Without global errors or unexpected exceptions, `session.update(snapshot)` returns `batch` (with `batch.success` and `batch.failures`; global errors and unexpected exceptions still raise directly without updating session state). The script's `submit` helper raises `RuntimeError` whenever `batch.failures` is non-empty, **for all-or-nothing delivery only** (it does not roll back the session update). To deliver valid stores individually, call `check_and_update` (or check the roster before `session.update`) and handle `batch.failures` separately from non-`None` `batch.success`.

**State boundaries**: Always pass a non-empty full snapshot, never deltas. Only entities that succeeded in the previous batch and have identical normalized history can be reused. Added or modified entities are recomputed; failed or omitted entities are evicted immediately (all-failed updates still commit with `batch.success=None`). Global exceptions do not commit and must never be replaced by the prior batch. Sessions are non-persistent and cannot be used concurrently or across processes. Options are frozen, including candidate order, windows, levels, and shared cutoff; advancing the cutoff requires a new session and a new full table. Restart the process and open a new session after upgrading code or dependencies.

## 4. Using Your Own History

Create your own script in your working directory (for example, copy `examples/first.py` to `my_first.py`, choosing another name if it already exists). Keep the imports, selection call, and printing, and replace the synthetic `history` construction with something like:

```python
history = pd.read_csv("/absolute/path/to/history.csv", dtype={"unique_id": "str"},
                      keep_default_na=False)
```

The CSV header is `unique_id,ds,y` (for example, data row `A,1,2`), opened read-only. Verify against the checklist below, update roster, cutoff, cycles, and windows, and run `python -I my_first.py`. For ongoing updates, copy `examples/updates.py`, adjust `ROSTER` and session options, and replace the demo block in `main` (from constructing `complete` onward, **including fault injection, edits, and cutoff advancement**) with loading full snapshots, checking the roster, and submitting:

- **All-or-nothing delivery**: Call `result = submit(session, snapshot)` and read `result.selected` and `result.selected_intervals`. Any entity failure raises `RuntimeError` instead of returning partial results.
- **Per-store delivery (allow partial success)**: Use `batch = check_and_update(session, snapshot)` instead of `submit` (checks roster, then calls `session.update`). Log every item in `batch.failures` and pause those stores; read `batch.success.selected` and `batch.success.selected_intervals` (`None` if no `levels`) only when `batch.success is not None`. Resubmit a full snapshot after fixing failures, and open a new session with the new `expected_cutoff` when advancing all stores.

Never fill real tables with synthetic example values.

- Non-empty pandas DataFrame with exactly those three unique column names (rows may be interleaved). IDs must be all non-empty strings or all signed 64-bit integers with no mixing; roster types must match (watch leading zeros). `y` values must be finite numbers with integer magnitude at most `2^53`; reject nulls, booleans, and numeric strings. Confirm consistent units—missing reports are not zero sales.
- Exactly one consecutive row per entity per period. `freq=1` expects `int64`-range integer periods (not floats). For dates, parse first, e.g. `history["ds"] = pd.to_datetime(history["ds"], format="%Y-%m-%d", errors="raise")`, using timezone-naive supported units such as `datetime64[ns]`. Use `"D"` for midnight daily, `"ME"` for Gregorian month-end midnight, `"h"` for whole hours, and uppercase `"W-MON"`..`"W-SUN"` for anchor-weekday midnight every 7 days (adjust the parse format accordingly). Both input and future horizons must be representable. Pass a `pd.Timestamp` (e.g. `pd.Timestamp("2026-01-31")`) for calendar cutoffs, or an integer for integer periods. `expected_cutoff` requires every entity's final timestamp to match exactly (never padded or truncated); omitting it lets each entity end at its own last timestamp.
- `h` is the future horizon, `backtest_h` is the backtest window length `B` (defaults to `h`), `n_windows` is the window count `W`, and `step_size` is the stride `S`—all positive integers. Without calibration, the example needs at least the longest candidate's minimum history plus `B + (W - 1) * S`, i.e. `2 + 2 + 2 = 6` periods. With overlapping windows, different origins predicting the same target are scored separately. `metric="mae"` is equal-weighted mean absolute error (same units as sales); `"mse"` is mean squared error (penalizes large errors more heavily). `levels` takes unique integers in `1–99` (e.g. `[80, 90]`); omitting it sets interval tables to `None`.

### Intermittent demand: `CrostonClassic` (included in base)

Designed for nonnegative histories with many zeros and occasional positive sales (parameterless, fixed smoothing coefficient `0.1`, constant point forecast, `+0.0` on all-zero series, trailing zeros do not update state, minimum history `1`). Requires no compiler and is exported directly in **`base`**:

```python
import pandas as pd
from batchforecast import CrostonClassic, Naive, select_forecast

df = pd.DataFrame({
    "unique_id": ["I"] * 8,
    "ds": range(1, 9),
    "y": [0, 0, 5, 0, 0, 5, 0, 0],
})
res = select_forecast(
    df, models={"croston": CrostonClassic(), "last": Naive()},
    freq=1, h=2, n_windows=1, metric="mae",
)
print(res.scores.to_string(index=False))
print(res.selected.to_string(index=False))
```

In this example, `croston` wins at origin 6 (MAE `1.6667` vs. `last` at `5.0`), forecasting approximately `1.6667` for both future periods.

**Limitations and rejections**:
- **No native intervals**: Whenever `CrostonClassic` is among candidates, passing `levels` without `calibration_windows` raises `invalid_option` (`context={"parameter": "levels", "model": "<candidate_key>"}`) before input validation and fitting across legacy functions, legacy sessions, and `Forecaster`. For intervals, pass `calibration_windows>=2` explicitly (historical-error calibration requires more history; for example, this 8-period example runs with `levels=[80], calibration_windows=2`).
- **Nonnegative history only**: Any negative value in an entity's history (including final backtest actuals and inner calibration windows) is rejected before model calls with `negative_observation` (`entity_id`, `model`, `time`). Strict entry points raise; `select_forecast_batch` / `session.update` isolate only that entity. Older models keep accepting negative values.
- **Fixed parameter, no win guarantee**: Tuning is not supported, and `CrostonClassic` is not guaranteed to beat `Naive` or `SeasonalNaive`; rely on backtesting and domain checks.

### Additional built-in baselines: `WindowAverage`, `CrostonSBA`, `TSB`

All three are exported from both `batchforecast_baselines` and top-level `batchforecast` (point forecasts or explicit `calibration_windows>=2` only; no native intervals):

| Model | Rule | Observations and min history |
|---|---|---|
| `WindowAverage(window_size)` | Repeats the arithmetic mean of the last `window_size` periods | Finite real numbers (negatives allowed); min `window_size` (raises `insufficient_history`, never `NaN`) |
| `CrostonSBA()` | `0.95 * CrostonClassic()`; trailing zeros do not update state; all-zero forecasts `+0.0` | Nonnegative finite; min `1` |
| `TSB(alpha_d, alpha_p)` | `alpha_d` smooths positive demand size; `alpha_p` smooths occurrence `1[y > 0]` (trailing zeros decay probability); both in `[0, 1]`; all-zero forecasts `+0.0` | Nonnegative finite; min `1` |

All three follow the same native-interval rejection rule across `forecast`, `backtest`, `select_forecast`, `select_forecast_batch`, `SelectForecastSession`, and `Forecaster` (`levels` without `calibration_windows` raises `invalid_option`); negative observations in histories using `CrostonSBA` or `TSB` trigger `negative_observation`.

## 5. Stop Delivery First When Something Fails

Strict entry points and the `submit` helper above withhold the entire batch if any single entity fails. For per-store delivery, use `select_forecast_batch` or `session.update` (after checking the roster): inspect `failures` (first error per failed entity) and `success` (succeeded entities only; `None` if all failed). Treat a batch as complete only when the roster matches and `failures` is empty. Partial delivery must explicitly exclude failed stores and preserve the failure list. Look up by `entity_id`, `stage`, `code`, and `context`:

| Clue | Action |
|---|---|
| `file_not_found` / `permission_denied` / `invalid_path` / `io_error` / `encoding_error` | `fc.read_csv` failure: check path, permissions, and confirm it is a regular UTF-8 (optional BOM) CSV file |
| `invalid_data` | Check `field` and `position` (0-based row offset, not index label; `read_csv` also reports 1-based `record`); verify types, column counts, frequency, and nulls at the source |
| `negative_observation` | An entity using `CrostonClassic` or another nonnegative model has negative values (including backtest tail or inner windows); inspect `entity_id`, `model`, and `time` at source (returns vs. data errors) without clipping to zero |
| `duplicate_time` / `missing_time` | Check `time` (and `positions` for duplicates); verify true records without summing or imputing silently |
| `cutoff_mismatch` | Compare `actual_cutoff` with `expected_cutoff`; check for lagging reports or unexpected future rows |
| `insufficient_history` / `time_overflow` | Check `actual` vs. `required` total periods and add verified history; inspect date bounds and forecast horizon |
| `computation_failed` | Record the reason, model, and origin; inspect outliers and model suitability without silently dropping candidates |

After fixing issues, resubmit the full table containing complete histories for every entity in the roster. Advancing the shared cutoff requires a new session with the new `expected_cutoff`. When changing parameters, re-run comparisons under the new configuration. Global errors (invalid options, schema, IDs, column dtypes) and unexpected exceptions still raise directly—preserve the error and versions and never treat an exception as zero failures. For setup issues, verify your environment using the [installation instructions](README.md#installation).
