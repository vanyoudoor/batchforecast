# BatchForecast

Forecast many time series from one table. Each series gets the model with the lowest backtest error among the candidates. You get a pandas DataFrame, ready to save.

## Install

```bash
python -m pip install batchforecast
```

In the current development tree (unreleased; same internal version `0.5.1`), optional native models (`AutoETS`, `AutoARIMA`, `AutoTheta`) are consolidated into `batchforecast-models` (`batchforecast[models]`). Install all six matching local wheels in a fresh virtual environment, or see the [installation guide](https://github.com/vanyoudoor/batchforecast/blob/main/docs/install.md) for source builds and historical `v0.5.1` release notes. Do not mix local development wheels with same-version published wheels.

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
