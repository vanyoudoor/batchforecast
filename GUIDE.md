# From one forecast to a repeatable decision

[Install](docs/install.md) · [API reference](docs/api.md) · [Run the session example](examples/updates.py)

Use the sections in order in a Python session. Everything through the snapshot example runs with the five base packages. No downloads or business data are needed.

## 1. Get a table, not a model object

```python
import batchforecast as bf
from batchforecast.datasets import sales

out = bf.forecast(sales, h=7, levels=[90])
assert len(out) == 21
print(out.head())
```

One row per store and day. The winning model appears alongside its forecast and both bounds. To request more levels use `levels=[80, 95]`; there is still only one row per store and day. Omit levels to get just the point forecast and its model.

Replace `sales` with a file path, for example `bf.forecast("sales.csv", h=7)`. A local UTF-8 CSV must have exactly three columns. For example, the **first few rows** might look like this:

```csv
unique_id,ds,y
001,2026-01-05,17
001,2026-01-06,23
001,2026-01-07,18
```

IDs like `001` and `NA` stay strings when the library reads the CSV. A DataFrame must already contain the intended IDs and typed dates or integer periods. It cannot recover leading zeros that another reader discarded. Supply one finite observation per period per series. Missing dates are not zero sales.

**Why does seven days ahead require 35 days of data?** With daily defaults, four past weeks are reserved for testing, and the earliest training prefix needs a full week for the seasonal baseline. Each store is tested against its own past. Future dates start after its own last observation. If a shared closing date is essential, use section 5.

| Frequency | Set `freq` to | Cycle in fast mode | Minimum observations per series in fast mode |
|---|---|---|---|
| Daily (default) | `"D"` | 7 days | 4 × h + 7 |
| Hourly | `"h"` | 24 hours | 4 × h + 24 |
| Month end | `"ME"` | 12 months | 4 × h + 12 |
| Calendar quarter end | `"QE"` | None | 4 × h + 1 |
| Weekly, anchored | `"W-MON"` through `"W-SUN"` | None | 4 × h + 1 |
| Integer periods | `1` | None | 4 × h + 1 |

Fast mode compares the last value with a seasonal repeat when a cycle is listed. Otherwise only the last value is used, still with four validation windows. A tie goes to the first model. For a different cycle or less history, specify the models and windows yourself. No silent reductions are made.

## 2. Choose your own models

```python
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Forecaster

fc = Forecaster(models=[Naive(), SeasonalNaive(7)], freq="D")
daily = fc.select(sales, h=7, levels=[90])
assert daily.forecast.equals(out)
print(daily.scores)
print(daily.summary)
```

This reproduces the first table. The configuration keeps no fitted state. Each method accepts a CSV path or DataFrame. Pick the shortest route to the table you need:

| Goal | Call | Read |
|---|---|---|
| Compare future paths without a contest | `fc.forecast(sales, h=7)` | `.candidates` |
| Evaluate past forecasts only | `fc.backtest(sales, h=7)` | `.history`, `.scores` |
| Select per store and predict | `fc.select(sales, h=7)` | `.forecast`, `.summary` plus the tables above |
| Average all candidates without refitting | `daily.combine()` | Point forecasts and scores, not interval bounds |
| Process full replacement snapshots | `fc.session(h=7).update(sales)` | Same as selection, plus `.cache_report` |

A direct forecast does **not** choose a winner. Candidate tables have one row per store, time and model. History also identifies the cutoff and actual value: do not drop the cutoff when windows overlap. You can assign names with a mapping, e.g. `models={"week": SeasonalNaive(7), "fortnight": SeasonalNaive(14)}`.

## 3. Dispatch by day, purchase by week

```python
from batchforecast.models import WindowAverage

pool = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
dispatch = pool.select(sales, h=7, windows=4)
purchase = dispatch.reselect(score_unit="window_total")
print(dispatch.summary)
print(purchase.summary)
```

Store B has a strong weekday pattern. For dispatch, a mistake on Tuesday cannot cancel out a mistake on Friday. For purchasing, the total is what matters. The first score averages 28 daily absolute errors; the second averages four absolute differences between predicted and actual weekly sums. Compare the two winners for B. No model runs a second time. Use the **purchase** summary to order by week, not the sum of the dispatch winner by habit.

The default step is the validation horizon, even if you set only `windows`. Use `step=1` deliberately for overlapping origins. Keep a separate holdout period if you want to assess the winners on unseen data.

## 4. Include bounds without joining tables

```python
risk = pool.forecast(sales, h=7, levels=[80, 95], calibration_windows=3)
print(risk.candidates.head())
print(risk.calibration_meta.shared_rank_groups)
```

A moving average has no native interval. Here all models use the same historical-error method. Each step has only three past errors, so the 80% and 95% ranks coincide. The labels do not prove distinct coverage. Use more representative history and check observed coverage. Native intervals can also collapse when there is no variation. Do not add daily bounds to get a weekly interval.

## 5. Protect the delivery

```python
import pandas as pd
from batchforecast.pro import ForecastError

roster = ["A", "B", "C"]  # From a separate source.
close = pd.Timestamp("2026-03-01")
session = fc.session(h=7, expected_ids=roster, expected_cutoff=close)
first = session.update(sales)
try:
    session.update(sales[sales.unique_id != "B"])
except ForecastError as exc:
    if exc.code != "roster_mismatch":
        raise
    print(exc.context)
again = session.update(sales.iloc[::-1])
assert again.cache_report.reused == ("A", "B", "C")
```

Missing a whole store rejects the batch without replacing its cache. A missing day within a store is different: the session isolates that store and evicts its previous result. Read `.status` and `.failures` before publishing. Never combine a stale forecast with fresh predictions. For a single stateless run, `fc.select(..., errors="isolate")` also isolates eligible per-store errors; ordinary calls stop on error.

Send **all** rows to `update`, not just edits. After a healthy update, use `session.patch` for partial changes (`append`, `correct`, `add`, `remove`). An omitted store is unchanged in a patch. A rejected patch leaves the previous snapshot intact.

The session is in memory, not a disk cache. A cutoff fixed at session creation cannot be overridden. For rolling dates, leave it unset at creation and pass `expected_cutoff` on each call instead. The same rule applies to `expected_ids`. For eligible one-step point forecasts, appending one period can reuse overlapping windows; see the [session rules](docs/api.md). [updates.py](examples/updates.py) demonstrates rejection, reuse, a broken history and repair.

## 6. Optional: fit automatic models

With `batchforecast-models` installed (local development build via `batchforecast[models]`; see [installation notes](docs/install.md)), use `bf.forecast(data, h=7, mode="accurate")` to add AutoETS and AutoARIMA (`AutoTheta` is explicit-only via `Forecaster` and has no native intervals). The cycle is the one in section 1 (period 1 where no cycle is listed). This costs more and may need longer histories. It is a larger search, not a guarantee of lower error. To inspect individual fits:

```python
from batchforecast.models import AutoARIMA, AutoETS

auto = Forecaster(models=[AutoETS(7), AutoARIMA(7)], freq="D")
one = sales[sales.unique_id == "B"]
fit = auto.forecast(one, h=7, include_diagnostics=True)
print(fit.diagnostics)
```

Diagnostics describe final fits, not each backtest window. Use held-out errors, not a cross-family comparison of training AICc, to choose a forecasting model. See [platform notes](docs/compatibility.md) before comparing fits on different machines.
