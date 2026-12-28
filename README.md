# BatchForecast

**Batch time series forecasting and automatic model selection in Python.**

Forecast many time series from a single table, or test candidate models on past data to automatically pick the best one for each series. [中文](zh.md)

## Installation

0.5.0rc1 is not on PyPI. From the source root, install in a fresh CPython 3.12–3.14 virtual environment. Includes the table API, six baseline models and four standalone modules. No extension build required.

```bash
python -m pip install ./packages/series_plan ./packages/ts_baselines ./packages/ts_calibration ./packages/ts_eval .
```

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
print(fc.select_forecast(sales, h=7).summary)
```

Each row shows one store’s selected model and forecast total for the next 7 days. By default, selection uses daily errors across four non-overlapping 7-day windows. To compare errors in weekly totals, add `score_unit="window_total"`.

## Why BatchForecast?

BatchForecast grew out of work on [StatsForecast](https://github.com/Nixtla/statsforecast) as an independent project. This release excludes the native packages adapted from upstream and does not depend on StatsForecast.

**Use the full workflow from backtesting and per-series model selection to batch forecasting, or integrate just the modules you need into an existing project.**

| Feature | BatchForecast | StatsForecast 2.1.1 |
|---|---|---|
| Design focus | Batch forecasting, per-series selection and reusable modules | A broad range of statistical models and large-scale forecasting |
| Installation | Install modules independently as needed | Install the full forecasting library |
| Usage | Forecast from a table or pass arrays directly to individual algorithms | Primarily a table-based forecasting API |
| Automatically select a candidate per series from backtests and return its forecast | Select by per-step or horizon-total error | No |
| Check the expected series list and a shared cutoff before forecasting | Identify missing, unexpected or lagging series | No |
| Automatically reuse results for unchanged series on batch resubmission | Recompute only changed series within a session | No |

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
<summary>Check rosters and cutoffs, isolate gaps, and recompute only revised series</summary>

Open a session with `fc.session(...)` to verify expected product IDs and a shared cutoff date, isolate any product with a missing week, and reuse unchanged series when you later revise a single product.

```python
import pandas as pd
from batchforecast import Forecaster, Naive, SeasonalNaive
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq="W-MON")
# expected_ids catches missing products; expected_cutoff ensures every series ends on the same date
session = fc.session(
    h=2, n_windows=2, step_size=2,
    expected_ids=["A", "B"],
    expected_cutoff=pd.Timestamp("2026-02-16"),
)
# 1) Simulate a missing week for A: flag the gap while still forecasting B
partial = session.update(df.drop(index=3))
print(partial.status, [(e.entity_id, e.code) for e in partial.failures])
print(partial.points)

# 2) Submit the fixed table; later revise only B and A is reused without recomputing
fixed = session.update(df)
revised = df.copy()
revised.loc[(revised.unique_id == "B") & (revised.ds == "2026-02-16"), "y"] = 4
updated = session.update(revised)
print(updated.status)
print(updated.points)
```

Always submit the full latest table—no need to track changed rows yourself. Create a new session when changing models or the cutoff date.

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

### 3. Already have a Python pipeline and don't want to rewrite it? Call standalone array functions directly—no pandas needed

<details>
<summary>Pass a single list of numbers and get both point forecasts and 90% native intervals</summary>

Works with base or standalone `batchforecast_baselines`. Keep dates, IDs, and scoring in your own code—pass historical values and get point forecasts plus prediction bounds back.

```python
from batchforecast_baselines import SeasonalNaive, forecast_with_intervals

# Replace 2 with your cycle length; pass multiple levels like [80, 95] if needed
def predict_range(history, horizon):
    return forecast_with_intervals(history, SeasonalNaive(2), h=horizon, levels=[90])

# Pass past values in chronological order and the horizon; print points, 90% lower and upper bounds
res = predict_range([2, 8, 4, 6], 3)
print(res.mean.tolist())
print(res.lower[90].round(2).tolist())
print(res.upper[90].round(2).tolist())
```

</details>

<details>
<summary>Forecast a 2D array of equal-length series in one call</summary>

Works with base or standalone `batchforecast_baselines`. Put one series per row and get all forecasts back in one vectorized call.

```python
from batchforecast_baselines import WindowAverage, forecast_batch

# Replace with equal-length histories: one series per row, oldest first
sales = [[2, 3, 6, 9], [1, 2, 4, 6]]
# WindowAverage(3) averages the last 3 steps; h=2 forecasts 2 steps ahead
print(forecast_batch(sales, WindowAverage(3), h=2).tolist())  # [[6.0, 6.0], [4.0, 4.0]]
```

For series of different lengths, call `forecast_series` on each one.

</details>

### 4. Only need forecasts or scores? Install modules individually or combine them

<details>
<summary>Install just batchforecast_baselines—no main package or pandas</summary>

In a fresh environment, from the source root run `python -m pip install ./packages/ts_baselines`.

```python
from batchforecast_baselines import TSB, forecast_batch

# Replace with equal-length nonnegative histories: one series per row, oldest first
sales = [[0, 4, 0, 0], [0, 0, 0, 4]]
# Adjust smoothing parameters and horizon h as needed
print(forecast_batch(sales, TSB(alpha_d=0.2, alpha_p=0.5), h=2).tolist())
# [[0.5, 0.5], [2.0, 2.0]]
```

</details>

<details>
<summary>Install just forecasting + scoring modules to benchmark your own model</summary>

Use the base package or install just two modules from the source root: `python -m pip install ./packages/ts_baselines ./packages/ts_eval`.

```python
from batchforecast_baselines import SeasonalNaive, forecast_series
from batchforecast_eval import evaluate_and_select

# Replace with your past history, later actual values, and your model's forecast
history = [2, 8, 4, 6]
actual = [4, 7]
custom = [5, 5]
# Set the cycle length (here 2); forecast the same number of steps as actual
baseline = forecast_series(history, SeasonalNaive(2), h=len(actual))
keys = [(len(history), len(history) + i + 1) for i in range(len(actual))]
scores = evaluate_and_select(keys, actual, {
    "seasonal": list(zip(keys, baseline, strict=True)),
    "custom": list(zip(keys, custom, strict=True)),
})
print(scores.winner)  # seasonal
```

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

## Models

| Model | Best for | Install profile | Point forecast | Native intervals |
|---|---|---|---|---|
| `Naive` | Simple baseline that repeats the last observed value | `base` | ✓ | ✓ |
| `SeasonalNaive` | Data with a repeating cycle (weekly, yearly, etc.) | `base` | ✓ | ✓ |
| `WindowAverage` | Noisy series where a recent rolling mean is steadier | `base` | ✓ | — |
| `CrostonClassic`, `CrostonSBA`, `TSB` | Slow-moving items with many zero-sales periods | `base` | ✓ | — |

This release does not include AutoARIMA or AutoETS.

Prediction intervals show a plausible range around each forecast. For models without native intervals, pass `levels=[90], calibration_windows=2` in the table API to estimate per-step intervals from historical errors (requires sufficient history).

## Guides and reference

### Examples and guides

- [User Guide (`GUIDE.md`)](GUIDE.md) (Chinese): End-to-end walkthrough from installation and selection to roster checks and sessions

### Technical reference

| Item | Details |
|---|---|
| Input table | Exactly three columns: `unique_id` (ID), `ds` (time), `y` (value); consecutive periods with no missing or infinite values |
| Frequencies | Hourly `h`, daily `D`, weekly `W-MON` through `W-SUN`, month-end `ME`, or integer periods `"1"` (also accepts `1`) |
| Scoring | `MAE` or `MSE` (first listed model wins ties). Keep a separate holdout period to verify final accuracy |
| Environment | CPython 3.12–3.14. Tested on Linux x86_64; Windows and macOS pending validation |

Unreleased. [Apache-2.0](LICENSE) · [NOTICE](NOTICE). Not an official StatsForecast release or a drop-in replacement.

### Contributing

Found a bug or have an idea? Please include your version, OS, install profile, a minimal example (using synthetic data), and expected results.

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
