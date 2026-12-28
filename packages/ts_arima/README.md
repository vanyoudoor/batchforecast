# `batchforecast_arima`: Standalone AutoARIMA Forecasting

Distribution name: `batchforecast-arima` (optional native extension package, `0.5.1`).

Standalone single-series AutoARIMA package independent of `batchforecast`, `batchforecast-series-plan`, `batchforecast-baselines`, `batchforecast-ets`, `batchforecast-calibration`, `batchforecast-eval`, and `statsforecast`. At runtime it executes its own compiled C++20 extension and does not require `statsforecast` or any upstream source tree.

## Scope and Boundaries

- Given a single finite 1D numeric history, an `AutoARIMA(season_length=...)` specification, and horizon `h`, performs default automatic differencing and stepwise AICc order search (`approximation=False`, `stepwise=True`, `ic="aicc"`, `distribution="normal"`, `SSinit="Gardner1980"`).
- Returns `h`-step point forecasts, optional analytic two-sided normal native prediction intervals (reusing the same fitted model), and selected order / AICc diagnostics.
- In-sample `aicc` is a single-package diagnostic only and does not represent out-of-sample backtest accuracy.
- When fitting or forecasting fails (for example, finite extreme values causing overflow or non-finite forecasts/bounds), raises an explicit error with no fallback to a baseline method.
- Knows nothing about tables, entity keys, timestamps, or output column names; does not import `batchforecast` or sibling packages.

## Source and Licensing

This package extracts and adapts ARIMA code from `Nixtla/statsforecast` (Apache License 2.0, commit `16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d`) and compiles against external **Eigen 3.4.1** headers (`EIGEN_MPL2_ONLY`) and **pybind11 3.1.0** headers at build time. Eigen and pybind11 source trees are not bundled in the sdist, though header templates and inline definitions are compiled into the binary extension inside wheels.

See [NOTICE.md](https://github.com/vanyoudoor/batchforecast/blob/main/packages/ts_arima/NOTICE.md), [LICENSE](https://github.com/vanyoudoor/batchforecast/blob/main/packages/ts_arima/LICENSE), and `licenses/` for full provenance, Eigen source-retrieval links, third-party header notices (including Eigen `AlignedBox.h`, `InverseSize4.h`, and pybind11 `function_ref.h`), and the per-file modification log. The notices document provenance and do not constitute legal advice.

## Building from Source and Installing

Building from source requires CPython `>=3.12,<3.15`, a C++20 compiler, `uv` (or another PEP 517 build frontend), and an external Eigen header directory containing `Eigen/Dense`. The release process pins **Eigen 3.4.1**; `setup.py` validates only that `EIGEN_INCLUDE_DIR` is an existing directory containing `Eigen/Dense` (it does **not** verify the Eigen version automatically). The build script never downloads Eigen from the network and fails immediately if `EIGEN_INCLUDE_DIR` is missing or invalid.

```sh
py=/path/to/python3.13  # target CPython interpreter (>=3.12,<3.15)
wheels=$(mktemp -d)
EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.1 uv build --python "$py" --wheel --out-dir "$wheels" .
uv pip install --python "$py" "$wheels"/*.whl
```

Build isolation installs `setuptools==84.2.1` and `pybind11==3.1.0`. Runtime dependencies are declared in `pyproject.toml` (`numpy>=2.0,<3`, `scipy>=1.14,<2`, `statsmodels>=0.14.4,<1`, `pandas>=2.2,<4`, `coreforecast>=0.0.16,<1`). The build uses portable C++20 flags with `EIGEN_MPL2_ONLY`, preserves IEEE-754 floating-point semantics (no `-ffast-math` or `/fp:fast`), keeps assertions enabled (`-UNDEBUG` / `/UNDEBUG`), and avoids machine-specific ISA flags (no `-march=native`).

To avoid embedding build-host paths from assertion `__FILE__` strings into the compiled extension, `setup.py` remaps the Eigen, pybind11, CPython header roots and the package build root to neutral relative prefixes (`eigen`, `pybind11/include`, `python/include`, `batchforecast-arima`) via `-ffile-prefix-map` on GCC/Clang and `/experimental:deterministic` + `/pathmap:` with MSVC on Windows. Verify paths in any release binary separately.

An sdist can be created without `EIGEN_INCLUDE_DIR` (since no compilation occurs during sdist generation) and includes all `cpp/` sources, license texts, docs, and tests needed for an isolated rebuild. Wheels contain only the `batchforecast_arima` package, its compiled `_kernel._lib` extension, package metadata, and license texts.

## Quick Example

```python
import numpy as np
from batchforecast_arima import AutoARIMA, fit_and_forecast, forecast_series

t = np.arange(64)
y = (
    40
    + t * 0.15
    + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
    + np.random.default_rng(17).normal(size=len(t))
)

spec = AutoARIMA(season_length=4)
res = fit_and_forecast(y, spec, h=4, levels=[95, 80])
print(res.model, res.order, res.aicc, res.mean)
print(res.levels, res.lower[80], res.upper[80], res.lower[95], res.upper[95])

# Point forecasts only (returns a fresh writeable float64 array)
mean = forecast_series(y, spec, h=4)
```

## Public API

| Function / Type | Signature and return type | Description |
|---|---|---|
| `AutoARIMA` | `AutoARIMA(season_length: int = 1)` | Immutable spec using default stepwise AICc search |
| `fit_and_forecast` | `fit_and_forecast(y, spec: AutoARIMA, h: int, *, levels=None) -> ArimaForecastResult` | Single fit returning point forecasts, optional analytic native intervals, and diagnostics |
| `forecast_series` | `forecast_series(y, spec: AutoARIMA, h: int) -> np.ndarray` | Returns a fresh writeable `float64` point forecast array of length `h` |
| `required_history` | `required_history(spec: AutoARIMA) -> int` | Returns pre-check minimum length (`1`); does not guarantee fittability |

### `ArimaForecastResult` and `ArimaOrder` Fields

| Field | Type / Description |
|---|---|
| `mean` | Read-only `float64` array of length `h` |
| `model` | Trimmed model description string (for example, `"ARIMA(0,0,0)(0,1,1)[4] with drift"`) |
| `order` | `ArimaOrder(p, d, q, P, D, Q, m)` with `int` fields |
| `aicc` | In-sample `AICc` (`float`, `NaN` when unavailable) |
| `has_drift` / `has_intercept` | `bool` flags for drift term / intercept term (`"intercept"` or `"constant"`) |
| `levels` | Ascending `tuple[int, ...]`; `()` when `levels=None` |
| `lower` / `upper` | Read-only mappings keyed by level (not column position) holding read-only `float64` arrays of length `h`; empty when intervals are not requested |

## Parameter and Input Constraints

- `season_length` and `h` must be positive integers; they and `levels` elements accept Python/NumPy integers and reject booleans and `np.timedelta64` durations.
- `y` must be a non-empty, finite, numeric 1D sequence or array (non-boolean).
- `levels` must be `None` or a non-empty 1D sequence of unique integer percentages in `1..99`.

## Failure Semantics

| Scenario | Exception type | Structured fields |
|---|---|---|
| Invalid `season_length` in `AutoARIMA(...)` or invalid `h` in `fit_and_forecast` / `forecast_series` | `ValueError` subclass | `.code == "invalid_option"`, `.context == {"parameter": <name>}` |
| Invalid `y` or `levels` (empty, non-1D, non-numeric, non-finite, out-of-range, or duplicate level) | `ValueError` | No guaranteed code |
| Non-`AutoARIMA` `spec` | `TypeError` | None |
| Compiled C++ extension missing | `ImportError` | None |
| Unfittable series, or non-finite/missing forecasts or bounds | `RuntimeError` | `__cause__` preserves underlying error; no guaranteed code |

## Current Limitations

- Exposes only `AutoARIMA(season_length=...)` with default automatic search, point forecasts, and default normal analytic native intervals.
- Does not expose custom search parameters, exogenous regressors `X`, Box-Cox transforms, non-normal distributions, simulation paths, fit caching, or model serialization.
- Native intervals are nominal two-sided normal model bounds (constant series return zero-width intervals). Actual coverage is not guaranteed, negative bounds are not clipped, and historical-error calibration is not included.
- Runtime dependencies include `numpy`, `scipy`, `statsmodels`, `pandas` (used internally for seasonal decomposition helpers), `coreforecast` (imported by the extracted ARIMA kernel module), and the compiled native extension.
- The manual compatibility workflow builds and tests local wheels on Linux x64, Windows x64 (MSVC) and macOS (Apple Silicon and Intel) with standard CPython 3.12–3.14. This does not certify redistributable wheels.
- For repeatable fits, record the numerical library builds and CPU dispatch as well as package versions. On Intel Mac use the OpenBLAS NumPy and SciPy wheels (macOS 10.x tags) instead of the macOS 14 Accelerate wheels; the latter showed run-to-run differences on the same series.
