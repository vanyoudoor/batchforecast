# Release notes

## Unreleased

These changes are available from the [source tree](docs/install.md), not
the published 0.5.1 wheels. Use a fresh environment for local builds.

- Apply atomic session patches for new observations, corrections, additions
  and removals. Set a roster and cutoff per call or keep them fixed.
- Reuse overlapping prediction windows on eligible one-step updates.
  Inspect `cache_report.reused_windows` separately from whole-series hits.
- Support calendar quarter ends (`QE`) and equal-weight point forecasts
  with `Selection.combine()` without refitting.
- Add explicit AutoTheta point forecasts and optimize AutoARIMA fitting.
- Consolidate optional native models in `batchforecast-models`. The
  `models` extra and compatibility aliases `ets`, `arima` and `theta`
  all install the full optional distribution. Import model classes from
  `batchforecast.models`; instances from the old distributions are not
  accepted. The five-package base install remains independent.

## 0.5.1

Compatibility release across all seven distributions so BatchForecast installs
cleanly into existing Python environments (including Google Colab and Jupyter)
without forcing exact single-version pins on numerical libraries.

- Relax third-party runtime dependency pins to tested version ranges:
  `numpy>=2.0,<3`, `pandas>=2.2,<4`, `scipy>=1.14,<2`,
  `statsmodels>=0.14.4,<1`, and `coreforecast>=0.0.16,<1`. Internal
  sibling dependencies remain locked to `0.5.1`.
- Handle pandas 2.2+ default `object`-backed all-string columns identically to
  pandas 3.x `StringDtype` columns during table schema validation and
  `errors="isolate"` batch checks.

## 0.5.0

First release line. All seven distributions use the same version. See the
[installation guide](docs/install.md) for installation profiles.

- Forecast multiple series from a three-column CSV or DataFrame with
  `batchforecast.forecast`. The default mode uses baselines only.
- Choose candidate models in `batchforecast.models` and run backtests,
  select by series, change the scoring rule without refitting, or reuse
  previous calculations in a session with `batchforecast.pro.Forecaster`.
- Use series planning, baseline models, interval calibration and evaluation
  independently. The main package installs these four modules.
- Add AutoETS and AutoARIMA separately or together. The one-call
  `mode="accurate"` requires both; more candidates do not guarantee better
  accuracy on unseen data.

### Moving from previews

Create a new environment. The old top-level professional API and
`batchforecast.api` are not compatibility aliases. Import `Forecaster` and
`ForecastError` from `batchforecast.pro` and model classes from
`batchforecast.models`. The one-call function returns a single DataFrame;
when requested, interval columns are in the forecast table. See the
[API reference](docs/api.md) for the current contracts.

### Platform notes

Use standard CPython 3.12–3.14. Native wheel targets are Linux x86-64
(glibc 2.34+ with a compatible C++ runtime); other platforms require
native source builds for the optional models. Intel Mac AutoARIMA requires
the [OpenBLAS setup](docs/compatibility.md#intel-mac). Numerical results
can vary with CPU and numerical libraries. Keep the environment fixed for
reproducibility.
