# Criteria for `test_selection.py`

Requires only `batchforecast-arima`, its declared runtime dependencies, and `pytest`. The offline reference steps below are not executed during tests.

- Upstream test design reference: [Nixtla/statsforecast tests/test_arima.py](https://github.com/Nixtla/statsforecast/blob/16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d/tests/test_arima.py) (Apache-2.0; see `LICENSE` and `NOTICE.md`). Draws on the single-value and `almost_constant_x` constructions from `test_AutoARIMA_edge_cases` and the two-point intercept idea from `test_auto_arima_simple_cases`, with original assertions through the public API. The single-value test additionally uses `m=12` and checks zero-width bounds; the two-point and near-constant tests verify the final mean-only model, no drift, and per-step normal bounds (using period 12 following `test_issue_649`, without locking floating-point-sensitive candidate traces). No upstream test code or external datasets were copied. Specified-order, exogenous, and refit-fallback fixtures are outside this default automatic search.
- The non-seasonal input comes from a local Cp probe; the generating process does not determine the selected order on this sample. In a separate reference environment with `statsforecast 2.1.1` (whose `models.py` and `arima.py` match the pinned commit byte-for-byte; compiled extension parity was not assumed from version number), `models.AutoARIMA(season_length=1).fit(y)` reports `arma` in `(p, q, P, Q, m, d, D)` order as `(2, 1, 0, 0, 1, 1, 0)` with no drift/intercept; `aicc`, `coef`, `sigma2`, and `predict(h=4, level=[1, 99])` were recorded. Separately, in an environment without `statsforecast`, conditional forecasts and standard errors were computed with `statsmodels`:

  ```python
  from statsmodels.tsa.arima.model import ARIMA

  params = [0.6101606940634805, 0.1961014902775218, -0.9806305120577531, 1.07509454952037]
  p = ARIMA(y, order=(2, 1, 1)).filter(params).get_forecast(4)
  print(p.predicted_mean, p.se_mean)
  ```

  The point forecasts and standard errors are stored to 10 decimal places, and the 1% and 99% bounds are derived analytically from two-sided normal quantiles. This verifies filtering and forecasting rather than independently proving search optimality. Environment: Linux x86_64, Python 3.13, single-threaded, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, pandas 3.1.2, coreforecast 0.0.20. The stored reference matches local output to display precision; absolute tolerance `1e-6` accommodates rounding and optimizer tail differences without permitting an order switch. Cross-platform stability is untested.
- The extreme-value case genuinely fails to find a usable model locally (inner cause `ValueError`); only the expected overflow warning is locally suppressed, and the test requires a raised `RuntimeError` with no fallback point forecast. Exhaustive search failure causes, non-finite bound rejection, and higher-order seasonal models are not covered.
