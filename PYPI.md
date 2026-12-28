# BatchForecast

Forecast multiple time series from one pandas table. Compare models on historical windows, select a model per series, and forecast the next horizon. Use per-period errors or errors on the full horizon total.

Requires CPython 3.12–3.14. The main package installs four standalone modules and six baseline models. No native model extensions are included.

## Quick start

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

## Standalone packages

- `batchforecast-baselines`: single-series forecasts and vectorized batch points.
- `batchforecast-series-plan`: time axes and backtest windows.
- `batchforecast-eval`: paired scoring and model selection.
- `batchforecast-calibration`: prediction intervals from historical errors.

Apache-2.0. Independent of the official StatsForecast distribution.

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
