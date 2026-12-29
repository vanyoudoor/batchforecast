# `batchforecast_models`: Optional Standalone Forecasting Models

Distribution name: `batchforecast-models` (optional native extension package, `0.5.1`).

Single distribution bundling three independent, standalone single-series forecasting subpackages:

- `batchforecast_models.ets` — AutoETS point forecasts, analytic normal native intervals, and diagnostics (`_kernel._lib`).
- `batchforecast_models.arima` — AutoARIMA point forecasts, analytic normal native intervals, and order diagnostics (`_kernel._lib`).
- `batchforecast_models.theta` — AutoTheta point forecasts and decomposition/optimization diagnostics (`_kernel._lib`; no intervals or simulation).

Each subpackage preserves its own Python API, private kernel, compiled C++20 extension, and standalone tests. The top-level `batchforecast_models` package does not eagerly import any model subpackage, and subpackages do not import each other, `batchforecast`, sibling core packages, or `statsforecast`.

## Source and Licensing

This package extracts and adapts ETS, ARIMA, and Theta code from `Nixtla/statsforecast` (Apache License 2.0, commit `16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d`) and compiles against external **Eigen 3.4.1** headers (`EIGEN_MPL2_ONLY`) and **pybind11 3.1.0** headers at build time. Eigen and pybind11 source trees are not bundled in the sdist, though header templates and inline definitions are compiled into the binary extensions inside wheels.

See [NOTICE.md](NOTICE.md), [LICENSE](LICENSE), and `licenses/` for full provenance, Eigen source-retrieval links, third-party header notices (including Eigen `AlignedBox.h`, `InverseSize4.h`, `Half.h`, and pybind11 `function_ref.h`), and the per-file modification log. The notices document provenance and do not constitute legal advice.

## Building from Source and Installing

Building from source requires CPython `>=3.12,<3.15`, a C++20 compiler, `uv` (or another PEP 517 build frontend), and an external Eigen header directory containing `Eigen/Dense`. The release process pins **Eigen 3.4.1**; `setup.py` validates only that `EIGEN_INCLUDE_DIR` is an existing directory containing `Eigen/Dense` (it does **not** verify the Eigen version automatically). The build script never downloads Eigen from the network and fails immediately if `EIGEN_INCLUDE_DIR` is missing or invalid.

```sh
py=/path/to/python3.13  # target CPython interpreter (>=3.12,<3.15)
wheels=$(mktemp -d)
EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.1 uv build --python "$py" --wheel --out-dir "$wheels" .
uv pip install --python "$py" "$wheels"/*.whl
```

Build isolation installs `setuptools==84.2.1` and `pybind11==3.1.0`. Direct runtime dependencies declared in `pyproject.toml` are the union across the three subpackages: `numpy>=2.0,<3`, `scipy>=1.14,<2`, `statsmodels>=0.14.4,<1`, `pandas>=2.2,<4`, and `coreforecast>=0.0.16,<1` (only `batchforecast_models.arima` directly imports `pandas` and `coreforecast`; `ets` and `theta` do not import them directly, though indirect imports via `statsmodels` cannot be ruled out when `pandas` is installed).

Each extension lives in its own `cpp/<model>/` directory so parallel builds (`build_ext -j`) never collide on same-named sources (`module.cpp`) or differing headers (`cpp/ets/nelder_mead.h` vs. `cpp/theta/nelder_mead.h`). The build uses portable C++20 flags with `EIGEN_MPL2_ONLY`, preserves IEEE-754 floating-point semantics (no `-ffast-math` or `/fp:fast`), keeps assertions enabled (`-UNDEBUG` / `/UNDEBUG`), avoids machine-specific ISA flags (no `-march=native`), and remaps host header/source prefixes to neutral relative prefixes (`eigen`, `pybind11/include`, `python/include`, `batchforecast-models`) via `-ffile-prefix-map` on GCC/Clang and `/experimental:deterministic` + `/pathmap:` with MSVC on Windows. Verify paths in any release binary separately.

An sdist can be built without `EIGEN_INCLUDE_DIR` and includes all `cpp/` sources, headers, license texts, docs, and standalone tests needed for an isolated rebuild. Wheels contain `batchforecast_models` with its three compiled `_kernel._lib` extensions, package metadata, and license texts.

## Subpackage APIs

### `batchforecast_models.ets` (AutoETS)

```python
from batchforecast_models.ets import AutoETS, fit_and_forecast, forecast_series, required_history
```

- `AutoETS(season_length: int = 1)` — default automatic component selection (`ZZZ`, `damped=None`, `phi=None`, `ic="aicc"`, `restrict=True`, `allow_multiplicative_trend=False`, `distribution="normal"`).
- `fit_and_forecast(y, spec, h, *, levels=None) -> EtsForecastResult` — point forecasts, optional analytic two-sided normal native intervals (Classes 1–3; out-of-scope Class 4/5 combinations raise explicitly with no Monte Carlo callback), and component diagnostics (`model`, `components`, `error`, `trend`, `season`, `damped`, `season_length`, `aicc`, `levels`, `lower`, `upper`).
- `forecast_series(y, spec, h) -> np.ndarray` — fresh writeable `float64` array of length `h`.
- `required_history(spec) -> int` — pre-check minimum (`1`); does not guarantee fittability or finite intervals.
- In-sample `aicc` is a diagnostic only, not out-of-sample accuracy. Finite point forecasts do not guarantee finite `aicc` or intervals.

### `batchforecast_models.arima` (AutoARIMA)

```python
from batchforecast_models.arima import ArimaOrder, AutoARIMA, fit_and_forecast, forecast_series, required_history
```

- `AutoARIMA(season_length: int = 1)` — default automatic differencing and stepwise AICc order search (`approximation=False`, `stepwise=True`, `ic="aicc"`, `distribution="normal"`, `SSinit="Gardner1980"`).
- `fit_and_forecast(y, spec, h, *, levels=None) -> ArimaForecastResult` — point forecasts, optional analytic two-sided normal native intervals, and order diagnostics (`model`, `order: ArimaOrder(p, d, q, P, D, Q, m)`, `aicc`, `has_drift`, `has_intercept`, `levels`, `lower`, `upper`).
- `forecast_series(y, spec, h) -> np.ndarray` — fresh writeable `float64` array of length `h`.
- `required_history(spec) -> int` — pre-check minimum (`1`); does not guarantee fittability.
- For repeatable ARIMA fits, record the numerical library builds and CPU dispatch alongside package versions. On Intel Mac, use OpenBLAS NumPy/SciPy wheels rather than macOS 14 Accelerate wheels.

### `batchforecast_models.theta` (AutoTheta)

```python
from batchforecast_models.theta import AutoTheta, CandidateDiagnostic, fit_and_forecast, forecast_series, required_history
```

- `AutoTheta(season_length: int = 1)` — default automatic seasonal check/decomposition and selection among `STM`, `OTM`, `DSTM`, and `DOTM` using the upstream MSE-based selection criterion.
- `fit_and_forecast(y, spec, h) -> ThetaForecastResult` — point forecasts only (no `levels`, no prediction intervals, no simulation paths) plus decomposition, optimization, and per-candidate diagnostics (`model`, `season_length`, `decompose`, `requested_decomposition`, `decomposition_type`, `fallback_reason`, `seasonal_stat`, `objective`, `working_mse`, `params`, `candidates`).
- `forecast_series(y, spec, h) -> np.ndarray` — fresh writeable `float64` array of length `h`.
- `required_history(spec) -> int` — minimum history length (`4`).
- `objective` is the upstream selection criterion `sum(e[3:]^2) / max(mean(|y_work|), 1e-10)` on the working series (not AICc); `working_mse` is `mean(e[3:]^2)`. Constant series return fixed `STM` with `fallback_reason="constant_series"`. Non-converged best candidates (`nit > MAX_ITER`) are rejected with `RuntimeError`.
- Rejects `np.ma.MaskedArray`, `datetime64`/`timedelta64`/date/duration values, booleans and mixed bool/numeric lists, integers outside `[-2**53, 2**53]`, complex numbers, extended floats wider than 64 bits, non-1D inputs, strings/bytes, `object` arrays, `None`, and non-finite values.

## Standalone Tests

Each subpackage's tests live under its own directory and run independently without importing the other models or the main `batchforecast` package:

```sh
pytest tests/ets
pytest tests/arima
pytest tests/theta
```

See `tests/ets/README.md` and `tests/arima/README.md` for reference fixture details and reproducibility notes.

## Failure Semantics

- Invalid `season_length` or `h` raise a `ValueError` subclass with `.code == "invalid_option"` and `.context == {"parameter": <name>}`.
- Invalid `y` or `levels` raise `ValueError`.
- Wrong `spec` type raises `TypeError`.
- Missing compiled C++ extension raises `ImportError` pointing to `batchforecast-models`.
- Unfittable series, out-of-scope ETS classes, non-converged Theta candidates, or non-finite forecasts/bounds raise `RuntimeError` with no fallback to a baseline method.
