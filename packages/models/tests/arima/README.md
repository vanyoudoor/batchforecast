# Criteria for `test_selection.py`

Requires only `batchforecast-models`, its declared runtime dependencies, and `pytest`. The offline reference steps below are not executed during tests.

- Upstream test design reference: [Nixtla/statsforecast tests/test_arima.py](https://github.com/Nixtla/statsforecast/blob/16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d/tests/test_arima.py) (Apache-2.0; see `LICENSE` and `NOTICE.md`). Draws on the single-value and `almost_constant_x` constructions from `test_AutoARIMA_edge_cases` and the two-point intercept idea from `test_auto_arima_simple_cases`, with original assertions through the public API. The single-value test additionally uses `m=12` and checks zero-width bounds; the two-point and near-constant tests verify the final mean-only model, no drift, and per-step normal bounds (using period 12 following `test_issue_649`, without locking floating-point-sensitive candidate traces). No upstream test code or external datasets were copied. Specified-order, exogenous, and refit-fallback fixtures are outside this default automatic search.
- The non-seasonal input comes from a local Cp probe; the generating process does not determine the selected order on this sample. In a separate reference environment with `statsforecast 2.1.1` (whose `models.py` and `arima.py` match the pinned commit byte-for-byte; compiled extension parity was not assumed from version number), `models.AutoARIMA(season_length=1).fit(y)` reports `arma` in `(p, q, P, Q, m, d, D)` order as `(2, 1, 0, 0, 1, 1, 0)` with no drift/intercept; `aicc`, `coef`, `sigma2`, and `predict(h=4, level=[1, 99])` were recorded. Separately, in an environment without `statsforecast`, conditional forecasts and standard errors were computed with `statsmodels`:

  ```python
  from statsmodels.tsa.arima.model import ARIMA

  params = [0.6101606940634805, 0.1961014902775218, -0.9806305120577531, 1.07509454952037]
  p = ARIMA(y, order=(2, 1, 1)).filter(params).get_forecast(4)
  print(p.predicted_mean, p.se_mean)
  ```

  The point forecasts and standard errors are stored to 10 decimal places, and the 1% and 99% bounds are derived analytically from two-sided normal quantiles. This verifies filtering and forecasting rather than independently proving search optimality. Environment: Linux x86_64, Python 3.13, single-threaded, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, pandas 3.1.2, coreforecast 0.0.20. The stored reference matches local output to display precision; absolute tolerance `1e-6` accommodates rounding and optimizer tail differences without permitting an order switch. The first fixture was reproduced with glibc 2.43. Other systems may differ.
- The extreme-value case genuinely fails to find a usable model locally (inner cause `ValueError`); only the expected overflow warning is locally suppressed, and the test requires a raised `RuntimeError` with no fallback point forecast. Exhaustive search failure causes, non-finite bound rejection, and higher-order seasonal models are not covered.


## Second non-seasonal reference (glibc 2.36)

The same input and pinned StatsForecast Python sources, with the Linux x86_64
CPython 3.13 extension from the StatsForecast 2.1.1 wheel, gave different
optimizer tails under Debian 12 runtime libraries (glibc 2.36, libstdc++.so.6.0.30).
The same extension and Python sources reproduced the first fit under glibc 2.43.
Do not substitute the wheel's Python files for the pinned sources.

The model order and terms are unchanged. AICc is 469.07033540136234.
For the second independent filter use the code above with
`params = [0.6101514018826145, 0.19610263285689905, -0.9806296394319781, 1.0750945323330818]`.
The test selects the closer complete reference by maximum point difference
and checks every point and bound against that one fit at the original 1e-6
absolute tolerance. Mixing steps or interval widths across fixtures is invalid.

## Hosted platform references

Floating-point differences in the numerical optimizer can affect the fitted
parameters. In particular, do not compare an Apple Silicon fit against just
the Linux x86-64 parameter estimates. The repository's manual
`.github/scripts/reference.py` probe runs outside the project installation:
it uses the pinned upstream Python sources, the matching platform's
StatsForecast 2.1.1 CPython 3.13 binary extension (both archives checked by
SHA-256), and a separate statsmodels filter of the selected order with those
coefficients. It checks the point forecasts and standard errors independently
to 1e-6 absolute precision. This checks filtering, not search optimality.

`platform_refs.py` records the probe's upstream means and standard errors for
the 56/60/64-observation seasonal series and the 160-observation nonseasonal
series. The 58/62 entries are the first two means for calibration. These
are static fixtures, selected by system and CPU, not by inspecting the model
under test. All intervals are derived from the same fit: normal quantiles for
native intervals, or sorted absolute errors for three two-step calibration
windows. Both standalone and table API tests use the same fixtures. The
default Linux fixtures remain in the original test files. Do not update
fixtures from the package under test or automatically accept new orders.

**CPU dispatch is part of the numerical environment.** Two hosts with the
same OS and wheel versions may take different optimization paths, occasionally
even selecting different orders. On the Linux and Windows x64 hosted runners,
CI checks both of the following:

- Default BLAS dispatch: on the same machine, run the independent upstream
  probe in a separate environment and compare the installed package's exact
  orders and terms, AICc, four point forecasts and four interval levels.
  A disagreement fails CI. No project code runs in the reference process.
- Static regression: run the full installed suites using one BLAS thread
  and `OPENBLAS_CORETYPE=Haswell` for environments with ARIMA. This is a
  test-only reproducibility setting on AVX2/FMA3-capable x64 runners. Never
  force an unsupported kernel. BatchForecast does not set CPU flags or
  modify BLAS dispatch. Reproducing a frozen fixture on a different numerical
  stack is not guaranteed.

The default-dispatch check supplements the fixed expectations; it does not
overwrite them. Neither path adjusts the 1e-6 absolute tolerance.

On Intel Macs the macOS 14 Accelerate wheels gave different results on
identical inputs, even within one process. The Intel Mac fixture instead
comes from the independent probe with the macOS 10.x OpenBLAS wheels.
Intel Mac static ARIMA jobs use the Nehalem OpenBLAS kernel on SSE4.2 hosts.
Do not apply this to Apple Silicon or to production processes globally.
