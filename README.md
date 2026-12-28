# BatchForecast

**Batch time series forecasting and automatic model selection in Python.**

Forecast many time series from a single table, or test candidate models on past data to automatically pick the best one for each series. [Chinese](zh.md)

## Installation

0.5.0rc1 is not on PyPI. Use a fresh standard CPython 3.12–3.14 virtual environment. Do not mix builds with the same version number. Choose one route:

**AutoARIMA on Intel Mac:** first [install the OpenBLAS builds of NumPy and SciPy](docs/compatibility.md#intel-mac) in the empty environment. The default Accelerate builds can produce different fits on repeated calls with identical input.

**Already have a matching wheel kit?** From the kit directory, run this in Bash. The `wheels/` folder should contain only the seven project wheels for your platform and Python version. This installs the base package and both optional models without a compiler or Eigen. Third-party dependencies still need an index or local cache. Installation stops if a compatible wheel is missing.

```bash
python -m pip install --only-binary=:all: wheels/*.whl
```

**Source only?** From the source root, install the table API, six baseline models and four standalone modules. No extension build is needed for this base install.

```bash
python -m pip install ./packages/series_plan ./packages/ts_baselines ./packages/ts_calibration ./packages/ts_eval .
```

**Optional: AutoETS and AutoARIMA** (not part of the base install). See [platform checks](docs/compatibility.md) before building.

After installing the base packages above, build and install either (or both) optional packages from the local source tree. Supply an external Eigen 3.4.1 header directory containing `Eigen/Dense` via `EIGEN_INCLUDE_DIR` (the build never downloads Eigen automatically; requires a C++20 compiler):

```bash
export EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.1
python -m pip install ./packages/ts_ets ./packages/ts_arima
```

When installing from a local wheel directory or index containing the optional wheels, use `batchforecast[ets]`, `batchforecast[arima]`, or `batchforecast[ets,arima]`.

## Quick Start

Forecast the next 7 days for three stores using the built-in synthetic sales data. No files needed.

```python
from batchforecast import Forecaster, SeasonalNaive
from batchforecast.datasets import sales

fc = Forecaster(models=[SeasonalNaive(7)], freq="D")
print(fc.forecast(sales, h=7).future)
```

The result has 21 rows. With daily data (`freq="D"`), repeat the sales from the same weekday last week (`SeasonalNaive(7)`) for the next 7 days (`h=7`).

**Unsure which model to use?** Compare the latest value, the same weekday last week and a 14-day average, then pick a model per store:

```python
from batchforecast import Forecaster, Naive, SeasonalNaive, WindowAverage
from batchforecast.datasets import sales

fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
daily = fc.select_forecast(sales, h=7)
weekly = daily.reselect(score_unit="window_total")
print(daily.summary, weekly.summary, sep="\n")
```

Both tables show one model and a seven-day forecast total per store. Over four non-overlapping seven-day windows, `daily` compares daily errors and `weekly` compares errors in weekly totals. Both use the same forecasts, without refitting.

**Use your data:** replace `sales` with `fc.read_csv("history.csv")`. Supply just `unique_id,ds,y` (ID, date, observation). IDs such as `001` and `NA` stay intact.

[Guide](GUIDE.md) · [API reference](docs/api.md): check reuse with `session.update(df).cache_report` on repeated full uploads. Pass `include_diagnostics=True` at selection to read automatic model structures and AICc from `.diagnostics`. For calibrated intervals, `.calibration_meta.shared_rank_groups` lists nominal levels that use the same lower and upper ranks.

## Why BatchForecast?

BatchForecast grew out of work on [StatsForecast](https://github.com/Nixtla/statsforecast) as an independent project. The five base distributions exclude the native packages adapted from upstream and do not depend on StatsForecast; optional `batchforecast-ets` (`AutoETS`) and `batchforecast-arima` (`AutoARIMA`) are separate local preparation packages.

**Use the full workflow from backtesting and per-series model selection to batch forecasting, or integrate just the modules you need into an existing project.**

| Feature | BatchForecast | StatsForecast 2.1.1 |
|---|---|---|
| Design focus | Batch forecasting, per-series selection and reusable modules | A broad range of statistical models and large-scale forecasting |
| Installation | Install modules independently as needed | Install the full forecasting library |
| Usage | Forecast from a table or pass arrays directly to individual algorithms | Primarily a table-based forecasting API |
| Auto model selection | Backtest models for each series and use the winner to forecast | No |
| ID and cutoff checks | Flag missing or unexpected IDs and mismatched end dates | No |
| Session cache | Reuse forecasts for unchanged series on resubmission | No |

In the last three rows, “No” means no equivalent built-in workflow.

## Features and examples

Click any example to expand the code. Each example runs independently.

### 1. Forecasting dozens of products one by one? Predict all of them from one table with intervals—and keep going if one series has a gap

<details>
<summary>Forecast daily sales with 90% calibrated intervals and export CSV for Excel</summary>

Runs standalone after installing base (`base`). Predict the next 2 days with a 3-day moving average and estimate 90% intervals from past errors (even though `WindowAverage` has no analytic interval formula).

```python
import pandas as pd
from batchforecast import Forecaster, WindowAverage, friendly_errors

dates = pd.date_range("2026-02-01", periods=7, freq="D")
sales = pd.DataFrame({
    "unique_id": ["A"] * 7 + ["B"] * 7,
    "ds": list(dates) * 2,
    "y": [10, 12, 11, 14, 13, 15, 14,  4, 5, 4, 6, 5, 7, 6],
})
# freq="D" means daily; WindowAverage(3) averages the last 3 days
with friendly_errors():
    model = Forecaster(models={"avg3": WindowAverage(3)}, freq="D")
    # For your CSV, set the correct frequency and uncomment the next line
    # sales = model.read_csv("sales.csv")
    # levels=[90] requests 90% intervals; calibration_windows=2 estimates bounds from 2 past windows
    res = model.forecast(sales, h=2, levels=[90], calibration_windows=2)
# Change the output filename; mode="x" prevents overwriting an existing file
res.points.to_csv("daily_forecast.csv", index=False, encoding="utf-8-sig", mode="x")
print(res.points)
print(res.intervals)
```

Only three columns are needed: product ID `unique_id`, date `ds`, and value `y`. The exported `daily_forecast.csv` opens directly in Excel.

</details>

<details>
<summary>One product is missing a week. Keep the other forecasts.</summary>

Remove one week from A’s history. Set `errors="isolate"` to get B’s forecast and a separate failure report for A.

```python
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
result = fc.select_forecast(
    df.drop(index=3), h=2, n_windows=2, step_size=2, errors="isolate"
)
print(result.status)
print([(e.entity_id, e.code) for e in result.failures])
print(result.summary)
```

The status is `partial`: A reports `missing_time`, and B’s two-week forecast totals **4**. The default is to stop on error.

</details>

### 2. Not sure which model fits each product? Automatically backtest on past data and pick a winner per series

<details>
<summary>Pick by weekly accuracy or by 2-week total accuracy with one parameter</summary>

Staffing cares about each week individually, while replenishment cares about total demand over 2 weeks. Backtesting evaluates every model on past windows and picks the winner for your goal.

```python
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq="W-MON")
# h=2 forecasts 2 weeks; n_windows=2 tests 2 past windows; step_size=2 keeps them non-overlapping
plan = dict(h=2, n_windows=2, step_size=2)
# Default scores each week; score_unit="window_total" scores the 2-week sum instead
weekly = fc.select_forecast(df, **plan)
order = fc.select_forecast(df, **plan, score_unit="window_total")
print(weekly.summary)
print(order.summary)
print(order.points)
```

| Selection rule for Product A | last avg error | cycle avg error | Winner → next 2 weeks |
|---|---:|---:|---|
| Weekly error | 1.25 | 2.50 | last → 5 + 5 = **10** |
| 2-week total error | 1.50 | 0 | cycle → 3 + 2 = **5** |

Product B picks `last` under both rules (total 4). Check `order.scores` for full model scores and `order.history` for past forecasts vs. actuals. (Forecast demand is not an order quantity by itself.)

</details>

<details>
<summary>Compare three methods built for slow-moving items with zero-sales weeks</summary>

Standard models can struggle when many weeks have zero sales. Compare `CrostonClassic`, `CrostonSBA`, and `TSB`—three methods designed specifically for intermittent demand.

```python
from batchforecast import Forecaster, CrostonClassic, CrostonSBA, TSB
from batchforecast.datasets import weekly_sales as df

# Demo data with frequent zeros; use slow_sales = df for your own nonnegative sales
slow_sales = df.assign(y=[0, 6, 0, 0, 3, 0, 0,  0, 0, 2, 0, 0, 0, 2])
# Set frequency; TSB's alpha_d smooths demand size and alpha_p smooths demand probability
sparse = Forecaster(models={
    "classic": CrostonClassic(),
    "sba": CrostonSBA(),
    "tsb": TSB(alpha_d=0.2, alpha_p=0.1),
}, freq="W-MON")
# Scored by MAE by default (or pass metric="mse"); selected=True marks the winner
result = sparse.select_forecast(slow_sales, h=2, n_windows=2, step_size=2)
print(result.scores)
print(result.points)
```

These models require nonnegative values. Avoid filling missing reports or stockouts with zeros.

</details>

### 3. Missing products or outdated sales? Check IDs and cutoff dates

<details>
<summary>Catch an entire product missing from the file</summary>

A gap check cannot detect a product with no rows. Pass the expected IDs from a separate product list.

```python
from batchforecast import Forecaster, ForecastError, Naive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive()], freq="W-MON")
only_a = df[df.unique_id == "A"]
try:
    fc.select_forecast(only_a, h=2, n_windows=2, expected_ids=["A", "B"])
except ForecastError as exc:
    if exc.code != "roster_mismatch":
        raise
    print(exc.context)
```

The check reports `{"missing": ["B"], "extra": []}`. A roster mismatch stops the whole batch, even in isolation mode.

</details>

<details>
<summary>Find a product whose sales are a week out of date</summary>

Both IDs are present, but B’s history ends on February 9. Require every history to end on February 16.

```python
import pandas as pd
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
late = df.drop(df[df.unique_id == "B"].index[-1])
result = fc.select_forecast(
    late, h=2, n_windows=2, step_size=2,
    expected_cutoff=pd.Timestamp("2026-02-16"), errors="isolate",
)
for error in result.failures:
    print(error.entity_id, error.code, error.context.get("actual_cutoff"))
print(result.summary)
```

B reports `cutoff_mismatch`. Only A appears in the forecast, so you don’t mix forecasts that start a week apart.

</details>

### 4. Corrected one product’s sales history? Do you have to rerun every forecast?

No. Resubmit the full table in the same session. BatchForecast detects which products changed and recomputes only those forecasts. It reuses the last successful results for unchanged products from the previous update. Start a new session if you change the models or the required cutoff.

<details>
<summary>Revise B and reuse A’s forecast without tracking changed rows</summary>

Correct B’s final weekly sales from 2 to 4 and resubmit both products.

```python
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
session = fc.session(h=2, n_windows=2, step_size=2)
print(session.update(df).summary)

revised = df.copy()
revised.loc[(revised.unique_id == "B") & (revised.ds == "2026-02-16"), "y"] = 4
updated = session.update(revised)
print(updated.summary, updated.cache_report)
```

B’s two-week forecast changes from **4 to 8**. A’s cached total stays at **10**.

</details>

<details>
<summary>What happens to the cached forecast if a week goes missing?</summary>

Start with two valid histories, then remove one week from A.

```python
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
session = fc.session(h=2, n_windows=2, step_size=2)
session.update(df)
broken = session.update(df.drop(index=3))
print(broken.status, broken.summary)
print([(e.entity_id, e.code) for e in broken.failures])

fixed = session.update(df)
print(fixed.status, fixed.summary)
```

The failed update for A removes its cached result. Only B is returned. Once you restore the missing week, A is recomputed and both products are back.

</details>

## Installable modules

Install the full table-oriented project or pick any standalone module on its own. Click a module name for its full API documentation and edge-case details.

| Module (API docs) | Scope | What it does | Direct dependencies |
|---|---|---|---|
| [`batchforecast`](docs/api.md) | Full project (`base` entry) | Table batch forecasting, auto-selection, intervals, isolation & sessions | NumPy, pandas, and the 4 standalone modules in `base` |
| [`batchforecast_baselines`](packages/ts_baselines/README.md) | Standalone module (in `base`) | 6 baseline models, single series (with native intervals) or 2D batch | NumPy |
| [`batchforecast_eval`](packages/ts_eval/README.md) | Standalone module (in `base`) | Align forecasts with actuals, score errors, and pick the winner | Standard library |
| [`batchforecast_calibration`](packages/ts_calibration/README.md) | Standalone module (in `base`) | Estimate per-step prediction intervals from past errors | Standard library |
| [`batchforecast_series_plan`](packages/series_plan/README.md) | Standalone module (in `base`) | Validate time axes, build future grids, and split backtest windows | NumPy |
| [`batchforecast_ets`](packages/ts_ets/README.md) | Standalone module (outside `base`) | Single-series AutoETS forecasts, native intervals and diagnostics | NumPy, SciPy, statsmodels |
| [`batchforecast_arima`](packages/ts_arima/README.md) | Standalone module (outside `base`) | Single-series AutoARIMA forecasts, native intervals and diagnostics | NumPy, SciPy, statsmodels, pandas, coreforecast |

## Models

| Model | Best for | Install profile | Point forecast | Native intervals |
|---|---|---|---|---|
| `Naive` | Simple baseline that repeats the last observed value | `base` | ✓ | ✓ |
| `SeasonalNaive` | Data with a repeating cycle (weekly, yearly, etc.) | `base` | ✓ | ✓ |
| `WindowAverage` | Noisy series where a recent rolling mean is steadier | `base` | ✓ | — |
| `CrostonClassic`, `CrostonSBA`, `TSB` | Slow-moving items with many zero-sales periods | `base` | ✓ | — |
| `AutoETS` | Automatic error-trend-season selection | `ets` extra (`batchforecast-ets==0.5.0rc1`) | ✓ | ✓ |
| `AutoARIMA` | Automatic differencing and stepwise AICc ARIMA selection | `arima` extra (`batchforecast-arima==0.5.0rc1`) | ✓ | ✓ |

The five base distributions exclude `AutoETS` and `AutoARIMA`. Both live in standalone optional packages (`batchforecast-ets` and `batchforecast-arima`) present in this source tree and loaded lazily only when explicitly imported or passed as genuine instances from their own packages. They can be installed independently or together:

```python
import numpy as np
import pandas as pd
from batchforecast import AutoARIMA, AutoETS, Forecaster, SeasonalNaive

t = np.arange(64)
y = (
    40
    + t * 0.15
    + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
    + np.random.default_rng(17).normal(size=len(t))
)
df = pd.DataFrame({"unique_id": ["S1"] * 64, "ds": np.arange(1, 65), "y": y})

fc = Forecaster(models=[SeasonalNaive(4), AutoARIMA(4), AutoETS(4)], freq=1)
res = fc.select_forecast(df, h=4, n_windows=2, step_size=4, levels=[80])
print(res.summary)
```

Prediction intervals show a plausible range around each forecast. For models without native intervals, pass `levels=[90], calibration_windows=2` in the table API to estimate per-step intervals from historical errors (requires sufficient history).

## Guides and reference

### Examples and guides

- [User Guide (`GUIDE.md`)](GUIDE.md): End-to-end walkthrough from installation and selection to roster checks and sessions

### Technical reference

| Item | Details |
|---|---|
| Input table | Exactly three columns: `unique_id` (ID), `ds` (time), `y` (value); consecutive periods with no missing or infinite values |
| Frequencies | Hourly `h`, daily `D`, weekly `W-MON` through `W-SUN`, month-end `ME`, or integer periods `"1"` (also accepts `1`) |
| Scoring | `MAE` or `MSE` (first listed model wins ties). Keep a separate holdout period to verify final accuracy |
| Environment | CPython 3.12–3.14. [Hosted checks](docs/compatibility.md): Linux and Windows x64, macOS arm64 and Intel (see BLAS note) |

Unreleased. [Apache-2.0](LICENSE) · [NOTICE](NOTICE). Not an official StatsForecast release or a drop-in replacement.

### Contributing

Found a bug or have an idea? Please include your version, OS, install profile, a minimal example (using synthetic data), and expected results.

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
