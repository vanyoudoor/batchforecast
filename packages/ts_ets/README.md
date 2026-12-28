# `batchforecast_ets`: Standalone AutoETS Forecasting

Distribution name: `batchforecast-ets` (optional native extension package, `0.5.1`).

Standalone single-series AutoETS package independent of `batchforecast`, `batchforecast-series-plan`, `batchforecast-baselines`, `batchforecast-calibration`, `batchforecast-eval`, and `statsforecast`. At runtime it executes its own compiled C++20 extension and does not require `statsforecast` or any upstream source tree.

## Scope and Boundaries

- Given a single finite 1D numeric history, an `AutoETS(season_length=...)` specification, and horizon `h`, performs default automatic component selection (`ZZZ`, `damped=None`, `phi=None`, `ic="aicc"`, `restrict=True`, `allow_multiplicative_trend=False`, `distribution="normal"`) and AICc model selection.
- Returns `h`-step point forecasts, optional analytic two-sided normal native prediction intervals (reusing the same fitted model), and component diagnostics.
- In-sample `aicc` is a single-package diagnostic only and does not represent out-of-sample backtest accuracy.
- When no model can be fitted (for example, non-constant series with `len(y) <= 6`), raises an explicit error with no fallback to a baseline method.
- Knows nothing about tables, entity keys, timestamps, or output column names; does not import `batchforecast` or sibling packages.

## Source and Licensing

This package extracts and adapts ETS code from `Nixtla/statsforecast` (Apache License 2.0, commit `16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d`) and compiles against external **Eigen 3.4.1** headers (`EIGEN_MPL2_ONLY`) and **pybind11 3.1.0** headers at build time. Eigen and pybind11 source trees are not bundled in the sdist, though header templates and inline definitions are compiled into the binary extension inside wheels.

See [NOTICE.md](https://github.com/vanyoudoor/batchforecast/blob/main/packages/ts_ets/NOTICE.md), [LICENSE](https://github.com/vanyoudoor/batchforecast/blob/main/packages/ts_ets/LICENSE), and `licenses/` for full provenance, Eigen source-retrieval links, third-party notices, and the per-file modification log. The notices document provenance and do not constitute legal advice.

## Building from Source and Installing

Building from source requires CPython `>=3.12,<3.15`, a C++20 compiler, `uv` (or another PEP 517 build frontend), and an external Eigen header directory containing `Eigen/Dense`. The release process pins **Eigen 3.4.1**; `setup.py` validates only that `EIGEN_INCLUDE_DIR` is an existing directory containing `Eigen/Dense` (it does **not** verify the Eigen version automatically). The build script never downloads Eigen from the network and fails immediately if `EIGEN_INCLUDE_DIR` is missing or invalid.

```sh
py=/path/to/python3.13  # target CPython interpreter (>=3.12,<3.15)
wheels=$(mktemp -d)
EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.1 uv build --python "$py" --wheel --out-dir "$wheels" .
uv pip install --python "$py" "$wheels"/*.whl
```

Build isolation installs `setuptools==84.2.1` and `pybind11==3.1.0`. Runtime dependencies are declared in `pyproject.toml` (`numpy>=2.0,<3`, `scipy>=1.14,<2`, `statsmodels>=0.14.4,<1`). The build uses portable C++20 flags with `EIGEN_MPL2_ONLY`, preserves IEEE-754 floating-point semantics (no `-ffast-math` or `/fp:fast`), keeps assertions enabled (`-UNDEBUG` / `/UNDEBUG`), and avoids machine-specific ISA flags (no `-march=native`).

To avoid embedding build-host paths from assertion `__FILE__` strings into the compiled extension, `setup.py` remaps the Eigen, pybind11, CPython header roots and the package build root to neutral relative prefixes (`eigen`, `pybind11/include`, `python/include`, `batchforecast-ets`) via `-ffile-prefix-map` on GCC/Clang and `/experimental:deterministic` + `/pathmap:` with MSVC on Windows. Verify paths in any release binary separately.

An sdist can be created without `EIGEN_INCLUDE_DIR` (since no compilation occurs during sdist generation) and includes all `cpp/` sources, headers, license texts, docs, and tests needed for an isolated rebuild. Wheels contain only the `batchforecast_ets` package, its compiled `_kernel._lib` extension, package metadata, and license texts.

## Quick Example

```python
import numpy as np
from batchforecast_ets import AutoETS, fit_and_forecast, forecast_series

t = np.arange(64)
y = (
    40
    + t * 0.15
    + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
    + np.random.default_rng(17).normal(size=len(t))
)

spec = AutoETS(season_length=4)
res = fit_and_forecast(y, spec, h=4, levels=[95, 80])
print(res.components, res.model, res.aicc, res.mean)
print(res.levels, res.lower[80], res.upper[80], res.lower[95], res.upper[95])

# Point forecasts only (returns a fresh writeable float64 array)
mean = forecast_series(y, spec, h=4)
```

## Public API

| Function / Type | Signature and return type | Description |
|---|---|---|
| `AutoETS` | `AutoETS(season_length: int = 1)` | Immutable spec using default `ZZZ` AICc search |
| `fit_and_forecast` | `fit_and_forecast(y, spec: AutoETS, h: int, *, levels=None) -> EtsForecastResult` | Single fit returning point forecasts, optional analytic native intervals, and diagnostics |
| `forecast_series` | `forecast_series(y, spec: AutoETS, h: int) -> np.ndarray` | Returns a fresh writeable `float64` point forecast array of length `h` |
| `required_history` | `required_history(spec: AutoETS) -> int` | Returns pre-check minimum length (`1`); does not guarantee fittability or finite intervals |

### `EtsForecastResult` Fields

| Field | Type / Description |
|---|---|
| `mean` | Read-only `float64` array of length `h` |
| `model` | Model description string (for example, `"ETS(A,A,A)"`) |
| `components` | 4-character component string (for example, `"MAMN"`, `"AAAN"`) |
| `error` / `trend` / `season` | Individual component characters (`components[0..2]`) |
| `damped` | `bool` (`components[3] != "N"`) |
| `season_length` | Fitted seasonal period (`int`) |
| `aicc` | In-sample `AICc` (`float`, `NaN` when unavailable) |
| `levels` | Ascending `tuple[int, ...]`; `()` when `levels=None` |
| `lower` / `upper` | Read-only mappings keyed by level holding read-only `float64` arrays of length `h`; empty when intervals are not requested |

## Parameter and Input Constraints

- `season_length` and `h` must be positive integers; they and `levels` elements accept Python/NumPy integers and reject booleans and `np.timedelta64` durations.
- `y` must be a non-empty, finite, numeric 1D sequence or array (non-boolean).
- `levels` must be `None` or a non-empty 1D sequence of unique integer percentages in `1..99`.

## Failure Semantics

| Scenario | Exception type | Structured fields |
|---|---|---|
| Invalid `season_length` in `AutoETS(...)` or invalid `h` in `fit_and_forecast` / `forecast_series` | `ValueError` subclass | `.code == "invalid_option"`, `.context == {"parameter": <name>}` |
| Invalid `y` or `levels` (empty, non-1D, non-numeric, non-finite, out-of-range, or duplicate level) | `ValueError` | No guaranteed code |
| Non-`AutoETS` `spec` | `TypeError` | None |
| Compiled C++ extension missing | `ImportError` | None |
| Unfittable series (for example, short series), out-of-scope model class, or non-finite/missing forecasts or bounds | `RuntimeError` | `__cause__` preserves underlying error (including `ValueError` for disabled classes); no guaranteed code |

## Current Limitations

- Exposes only `AutoETS(season_length=...)` with default automatic search, point forecasts, and default normal analytic native intervals (Classes 1-3, including multiplicative error/season analytic formulas).
- Does not expose manual `model`/`damped`/`phi`, multiplicative trend, non-normal distributions, simulation paths, fit caching, or model serialization. Out-of-scope Class 4/5 combinations raise explicitly (`ValueError` wrapped in `RuntimeError`) with no Monte Carlo callback.
- **Finite point forecasts do not guarantee finite diagnostics or intervals**: for example, `[0, 0, 0]` with `AutoETS(season_length=4)` and `h=2` yields finite point values with `aicc=inf`, while requesting `levels=[80]` fails because the interval bounds are non-finite.
- Native intervals are nominal two-sided normal model bounds (constant series may produce zero-width or near-zero-width intervals). Actual coverage is not guaranteed, negative bounds are not clipped, and historical-error calibration is not included.
- Runtime dependencies include `numpy`, `scipy`, `statsmodels`, and the compiled native extension.
- The manual compatibility workflow builds and tests local wheels on Linux x64, Windows x64 (MSVC) and macOS (Apple Silicon and Intel) with standard CPython 3.12–3.14. This does not certify redistributable wheels.
