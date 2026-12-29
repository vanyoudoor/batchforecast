# BatchForecast

**Batch time series forecasting and automatic model selection in Python.**

Forecast many time series from one table, or backtest candidate models to automatically pick the best one for each series.

[v0.5.1](https://github.com/vanyoudoor/batchforecast/releases/tag/v0.5.1) · [PyPI](https://pypi.org/project/batchforecast/) · CPython 3.12–3.14 · [Apache-2.0](LICENSE) · [中文](zh.md)

## Quick start

### Forecast in one call

```python
import batchforecast as bf
from batchforecast.datasets import sales

result = bf.forecast(sales, h=7, levels=[90])
print(result.head())
```

Returns a single DataFrame with `unique_id, ds, forecast, lower_90, upper_90, model` (omit `levels` for point forecasts only; save with `result.to_csv("forecast.csv", index=False)`). Pass a local three-column CSV (`unique_id,ds,y`) via `bf.forecast("sales.csv", h=7)`, or pass `mode="accurate"` when `batchforecast-models` is installed to also test `AutoETS` and `AutoARIMA`. See the [User Guide](GUIDE.md) for data requirements, frequencies, and mode details.

### Professional API: choose models and scoring rules

```python
from batchforecast.datasets import sales
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import Forecaster

fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
daily = fc.select(sales, h=7)
weekly = daily.reselect(score_unit="window_total")
print(daily.forecast)
print(weekly.summary)
```

Pick your own candidate models, switch between daily dispatch and weekly purchasing criteria without refitting (`reselect`), validate inputs, or run incremental sessions. Both interfaces share the same calculations. See the [API reference](docs/api.md).

## Installation

In a fresh standard CPython 3.12–3.14 virtual environment, note that installing from PyPI gives the **historical published `v0.5.1` release**, **not** this six-package development tree:

```bash
# Historical published v0.5.1 release on PyPI (not the current development tree)
python -m pip install batchforecast
```

<details>
<summary>Current development tree (unreleased local wheels: base five or full six)</summary>

In the current six-package development tree (same internal version `0.5.1`, **not yet published to PyPI**), optional native models are consolidated into `batchforecast-models` (`batchforecast_models.{ets,arima,theta}`). Pass explicit local `.whl` file paths from a clean `./wheels` directory holding **one** target platform/CPython set (do **not** use `--find-links`, which does not prefer local files over same-version PyPI wheels). Third-party dependencies still resolve from your package index:

```bash
# Full install (POSIX shell expands the single model wheel; list the exact filename
# manually on PowerShell, cmd, or when multiple Python wheels are present)
python -m pip install --only-binary=:all: \
  ./wheels/batchforecast-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_series_plan-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_baselines-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_calibration-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_eval-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_models-0.5.1-*.whl
```

Omit the `batchforecast_models` wheel for the pure-Python five-package base install. Compatibility aliases `batchforecast[ets]`, `batchforecast[arima]`, and `batchforecast[theta]` each resolve to the full `batchforecast-models==0.5.1` package (see [verification commands and source builds](docs/install.md)).

</details>

Pure-Python base modules from the historical `v0.5.1` release can also be installed from PyPI (for example, `python -m pip install batchforecast-baselines`). For source builds of `batchforecast-models` (C++20 + `EIGEN_INCLUDE_DIR`) or the archived `v0.5.1` release bundle, see the [installation guide](docs/install.md). Read the [platform notes](docs/compatibility.md) before installing AutoARIMA on Intel Mac.

## Why BatchForecast?

BatchForecast is an independent project derived from [StatsForecast](https://github.com/Nixtla/statsforecast). Its five base packages are pure Python/NumPy/pandas with no StatsForecast dependency, while `AutoETS`, `AutoARIMA`, and `AutoTheta` live in the single optional package `batchforecast-models` (unreleased development tree).

Use the full table workflow from backtesting and per-series model selection to batch forecasting, or install only the standalone modules you need.

| Feature | BatchForecast | StatsForecast 2.1.1 |
|---|---|---|
| Design focus | Batch forecasting, per-series selection, and reusable modules | Broad statistical model collection and large-scale forecasting |
| Installation | Install modules independently as needed | Install the full forecasting library |
| Usage | Forecast from a table or pass arrays directly to individual modules | Primarily a table-based forecasting API |
| Auto model selection | Backtest models per series and forecast with the winner | No |
| ID and cutoff checks | Flag missing/unexpected IDs and mismatched end dates | No |
| Session cache | Reuse forecasts for unchanged series on resubmission | No |

In the last three rows, “No” means no equivalent built-in workflow.

## Highlights

Click any example below to expand runnable code. Each example runs standalone with the base install.

### 1. Batch forecasting, calibrated intervals & error isolation

Forecast an entire table with calibrated prediction intervals—even for models without analytic bounds—or set `errors="isolate"` so one series with missing dates never blocks the rest.

<details>
<summary>Forecast daily sales with 90% calibrated intervals and export CSV for Excel</summary>

Predict the next 2 days with a 3-day moving average and estimate 90% intervals from past errors (even though `WindowAverage` has no analytic interval formula).

```python
import pandas as pd
from batchforecast.models import WindowAverage
from batchforecast.pro import Forecaster, friendly_errors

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
    # sales = "sales.csv"
    # levels=[90] requests 90% intervals; calibration_windows=2 estimates bounds from 2 past windows
    res = model.forecast(sales, h=2, levels=[90], calibration_windows=2)
# Change the output filename; mode="x" prevents overwriting an existing file
res.candidates.to_csv("daily_forecast.csv", index=False, encoding="utf-8-sig", mode="x")
print(res.candidates)
```

Only three columns are needed: `unique_id`, `ds`, and `y`. The exported `daily_forecast.csv` opens directly in Excel.

</details>

<details>
<summary>Isolate a product missing a week while keeping other forecasts</summary>

Remove one week from A’s history. Set `errors="isolate"` to get B’s forecast and a separate failure report for A.

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
result = fc.select(
    df.drop(index=3), h=2, windows=2, step=2, errors="isolate"
)
print(result.status)
print([(e.entity_id, e.code) for e in result.failures])
print(result.summary)
```

The status is `partial`: A reports `missing_time`, and B’s two-week forecast totals **4**. By default, errors stop the batch.

</details>

### 2. Per-series backtest selection & instant re-scoring

Backtest candidate models on historical windows to choose the best model per series, switch between per-period and window-total error without refitting, or compare models built for intermittent demand.

<details>
<summary>Compare weekly accuracy vs. 2-week total accuracy with reselect()</summary>

Staffing cares about each week individually, while replenishment cares about total demand over 2 weeks.

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq="W-MON")
# h=2 forecasts 2 weeks; windows=2 tests 2 past windows; step=2 keeps them non-overlapping
plan = dict(h=2, windows=2, step=2)
# Default scores each week; score_unit="window_total" scores the 2-week sum instead
weekly = fc.select(df, **plan)
order = weekly.reselect(score_unit="window_total")
print(weekly.summary)
print(order.summary)
print(order.forecast)
```

| Selection rule for Product A | last avg error | cycle avg error | Winner → next 2 weeks |
|---|---:|---:|---|
| Weekly error | 1.25 | 2.50 | last → 5 + 5 = **10** |
| 2-week total error | 1.50 | 0 | cycle → 3 + 2 = **5** |

Product B picks `last` under both rules (total 4). Check `order.scores` for full model scores and `order.history` for past forecasts vs. actuals.

</details>

<details>
<summary>Compare three intermittent-demand models for zero-sales weeks</summary>

Compare `CrostonClassic`, `CrostonSBA`, and `TSB`—three methods designed for slow-moving items with frequent zero-sales periods.

```python
from batchforecast.models import CrostonClassic, CrostonSBA, TSB
from batchforecast.pro import Forecaster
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
result = sparse.select(slow_sales, h=2, windows=2, step=2)
print(result.scores)
print(result.forecast)
```

These models require nonnegative values. Avoid filling missing reports or stockouts with zeros.

</details>

### 3. Delivery guardrails: roster & cutoff checks

Catch a missing series (`expected_ids`) or stale history (`expected_cutoff`) before misaligned forecasts reach downstream systems.

<details>
<summary>Catch an entire product missing from the table</summary>

A gap check cannot detect a product with no rows. Pass expected IDs from a separate roster.

```python
from batchforecast.models import Naive
from batchforecast.pro import Forecaster, ForecastError
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive()], freq="W-MON")
only_a = df[df.unique_id == "A"]
try:
    fc.select(only_a, h=2, windows=2, expected_ids=["A", "B"])
except ForecastError as exc:
    if exc.code != "roster_mismatch":
        raise
    print(exc.context)
```

Reports `{"missing": ["B"], "extra": []}`. A roster mismatch stops the batch even in isolation mode.

</details>

<details>
<summary>Flag a product whose history is a week out of date</summary>

Both IDs are present, but B’s history ends on February 9. Require every series to close on February 16.

```python
import pandas as pd
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
late = df.drop(df[df.unique_id == "B"].index[-1])
result = fc.select(
    late, h=2, windows=2, step=2,
    expected_cutoff=pd.Timestamp("2026-02-16"), errors="isolate",
)
for error in result.failures:
    print(error.entity_id, error.code, error.context.get("actual_cutoff"))
print(result.summary)
```

B reports `cutoff_mismatch`. Only A appears in the output so forecasts starting a week apart are never mixed.

</details>

### 4. Incremental sessions with automatic cache reuse

Resubmit the full table after correcting one series: BatchForecast recomputes only changed series, reuses cached forecasts for unchanged ones, and evicts stale results if a series breaks.

<details>
<summary>Revise one product and reuse unchanged forecasts</summary>

Correct B’s final weekly sales from 2 to 4 and resubmit both products.

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
session = fc.session(h=2, windows=2, expected_ids=["A", "B"])
print(session.update(df).summary)

revised = df.copy()
revised.loc[(revised.unique_id == "B") & (revised.ds == "2026-02-16"), "y"] = 4
updated = session.update(revised)
print(updated.summary, updated.cache_report)
```

B’s two-week forecast updates from **4 to 8**, while A’s cached total (**10**) is reused without refitting.

</details>

<details>
<summary>Evict cached results automatically when a series breaks</summary>

Start with two valid histories, remove one week from A, then restore it.

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster
from batchforecast.datasets import weekly_sales as df

fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
session = fc.session(h=2, windows=2, expected_ids=["A", "B"])
session.update(df)
broken = session.update(df.drop(index=3))
print(broken.status, broken.summary, broken.cache_report)
print([(e.entity_id, e.code) for e in broken.failures])

fixed = session.update(df)
print(fixed.status, fixed.summary, fixed.cache_report)
```

A’s failed update removes its cached forecast so only B is returned. Restoring the missing week recomputes A and brings both products back.

</details>

## Installable modules

Install the full table-oriented project or pick any standalone module on its own. Click a module name for its API documentation and edge-case details.

| Module (API docs) | Scope | What it does | Direct dependencies |
|---|---|---|---|
| [`batchforecast`](docs/api.md) | Full project (`base`) | Table batch forecasting, auto-selection, intervals, isolation & sessions | NumPy, pandas, and the 4 standalone modules in `base` |
| [`batchforecast_baselines`](packages/ts_baselines/README.md) | Standalone (`base`) | 6 baseline models, single series (with native intervals) or 2D batch | NumPy |
| [`batchforecast_eval`](packages/ts_eval/README.md) | Standalone (`base`) | Align forecasts with actuals, score errors, and pick the winner | Standard library |
| [`batchforecast_calibration`](packages/ts_calibration/README.md) | Standalone (`base`) | Estimate per-step prediction intervals from past errors | Standard library |
| [`batchforecast_series_plan`](packages/series_plan/README.md) | Standalone (`base`) | Validate time axes, build future grids, and split backtest windows | NumPy |
| [`batchforecast_models`](packages/models/README.md) | Optional (`models` extra; compat aliases `ets`/`arima`/`theta`) | Independent `ets` (`AutoETS`), `arima` (`AutoARIMA`), and `theta` (`AutoTheta`, point-only) subpackages | NumPy, SciPy, statsmodels, pandas, coreforecast (union; only `arima` directly imports `pandas` and `coreforecast`) |

## Models

| Model | Best for | Install profile | Point forecast | Native intervals |
|---|---|---|---|---|
| `Naive` | Repeating the last observed value | `base` | ✓ | ✓ |
| `SeasonalNaive` | Data with a repeating cycle (weekly, yearly, etc.) | `base` | ✓ | ✓ |
| `WindowAverage` | Noisy series where a recent rolling mean is steadier | `base` | ✓ | — |
| `CrostonClassic`, `CrostonSBA`, `TSB` | Slow-moving items with many zero-sales periods | `base` | ✓ | — |
| `AutoETS` | Automatic error-trend-season selection | `models` extra | ✓ | ✓ |
| `AutoARIMA` | Automatic differencing and stepwise AICc ARIMA selection | `models` extra | ✓ | ✓ |
| `AutoTheta` | Automatic Theta point forecasting (explicit-only via `Forecaster`) | `models` extra | ✓ | — |

For models without native intervals, pass `levels=[90], calibration_windows=2` in the table API to estimate per-step bounds from historical errors.

<details>
<summary>Example: combining AutoETS, AutoARIMA, and baselines (requires optional extras)</summary>

```python
import numpy as np
import pandas as pd
from batchforecast.models import AutoARIMA, AutoETS, SeasonalNaive
from batchforecast.pro import Forecaster

t = np.arange(64)
y = (
    40
    + t * 0.15
    + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
    + np.random.default_rng(17).normal(size=len(t))
)
df = pd.DataFrame({"unique_id": ["S1"] * 64, "ds": np.arange(1, 65), "y": y})

fc = Forecaster(models=[SeasonalNaive(4), AutoARIMA(4), AutoETS(4)], freq=1)
res = fc.select(df, h=4, windows=2, step=4, levels=[80])
print(res.summary)
```

</details>

## Documentation

- [User Guide (`GUIDE.md`)](GUIDE.md): End-to-end walkthrough covering CSV rules, frequencies, scoring, calibration, sessions, and automatic models
- [Installation Guide (`docs/install.md`)](docs/install.md): Prebuilt wheels, source builds with Eigen/C++20, extras, and Intel Mac notes
- [API Reference (`docs/api.md`)](docs/api.md): Full signatures, return types, error codes, and edge cases
- [Platform Checks (`docs/compatibility.md`)](docs/compatibility.md): Tested OS/Python matrix, Intel Mac OpenBLAS instructions, and numerical reproducibility
- Runnable scripts: [examples/first.py](examples/first.py) (one-call quickstart) · [examples/updates.py](examples/updates.py) (incremental session workflow)

## License & Contributing

[Release notes](CHANGELOG.md) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE). Not an official StatsForecast release or a drop-in replacement.

Found a bug or have an idea? Open an issue with your version, OS, install profile, a minimal example using synthetic data, and expected output.

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
