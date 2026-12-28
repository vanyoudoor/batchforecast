# Release notes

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
