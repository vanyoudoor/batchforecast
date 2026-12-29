# BatchForecast

Forecast many time series from one table. Each series gets the model with the lowest backtest error among the candidates. You get a pandas DataFrame, ready to save.

## Install

```bash
python -m pip install batchforecast
```

For AutoETS, AutoARIMA and AutoTheta on Linux x86-64 (glibc 2.34+, GLIBCXX_3.4.29), install `python -m pip install --only-binary=:all: "batchforecast[models]==0.6.0"`. Other platforms can use the base package or [build the optional models from source](https://github.com/vanyoudoor/batchforecast/blob/v0.6.0/docs/install.md). The older extras now install all three models.

## One call

```python
import batchforecast as bf
from batchforecast.datasets import sales

result = bf.forecast(sales, h=7, levels=[90])
print(result.head())
```

This forecasts seven days for three stores. Replace `sales` with a local CSV path or a DataFrame containing exactly `unique_id`, `ds` and `y`. The default is daily data. Provide at least 35 consecutive days per store for this example. Each output row contains the store, date, forecast, bounds and winning model.

## Choose the candidates and the scoring rule

```python
from batchforecast.datasets import sales
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import Forecaster

fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
daily = fc.select(sales, h=7)
print(daily.forecast)
print(daily.reselect(score_unit="window_total").summary)
```

The second result selects by errors in weekly totals, without fitting again.

Standard CPython 3.12–3.14. The main package uses four standalone packages: series planning, baselines, calibration and evaluation. No native models are required by either example. The optional accurate mode needs both AutoETS and AutoARIMA.

Apache-2.0. Independent of the official StatsForecast distribution.

![Built with Consensus](https://img.shields.io/badge/Built_with-Consensus-52796F?style=flat)
