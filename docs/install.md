# Installation Guide

Use standard CPython 3.12, 3.13, or 3.14 in a fresh virtual environment.

> **Historical release vs. current development tree:** The published PyPI release `0.5.1` (tag `v0.5.1`) shipped the legacy per-model packages (`batchforecast-ets`, `batchforecast-arima`). The current development tree retains the internal version number `0.5.1` while consolidating `AutoETS`, `AutoARIMA`, and `AutoTheta` into a single optional distribution: **`batchforecast-models`** (`batchforecast_models.{ets,arima,theta}`). That consolidated package is **not yet published to PyPI**—do not mix local development wheels with same-version published wheels.

All six projects in this source tree use version `0.5.1` and declare tested runtime dependency ranges (`numpy>=2.0,<3`, `pandas>=2.2,<4`; `batchforecast-models` declares the union `numpy>=2.0,<3`, `scipy>=1.14,<2`, `statsmodels>=0.14.4,<1`, `pandas>=2.2,<4`, and `coreforecast>=0.0.16,<1`).

## 1. Local development wheels (six-package tree, unreleased)

In a **fresh** virtual environment, pass the explicit local `.whl` file paths from a clean `./wheels` directory that holds **one** matching set of development wheels (only one platform/CPython wheel for `batchforecast-models`). Do **not** use `--find-links`: pip does not prefer local files over same-version packages on PyPI and may silently pick the historical published `0.5.1` main or base wheels instead. Passing local wheel paths pins those exact builds while still resolving third-party dependencies (`numpy`, `pandas`, `scipy`, `statsmodels`, `coreforecast`) from the configured index (add `--no-index --find-links=./deps` only if you also mirror third-party wheels offline).

```bash
# Base install: five pure-Python development wheels (no C++ compiler required)
python -m pip install --only-binary=:all: \
  ./wheels/batchforecast-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_series_plan-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_baselines-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_calibration-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_eval-0.5.1-py3-none-any.whl

# Full install: all six matching development wheels (POSIX shell expands the single model wheel;
# on PowerShell, cmd, or when ./wheels holds multiple Python versions, replace the wildcard
# with the exact batchforecast_models-0.5.1-*.whl filename)
python -m pip install --only-binary=:all: \
  ./wheels/batchforecast-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_series_plan-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_baselines-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_calibration-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_eval-0.5.1-py3-none-any.whl \
  ./wheels/batchforecast_models-0.5.1-*.whl
```

Use only trusted wheels, and never mix development wheels with PyPI `0.5.1` packages or residual `batchforecast-ets` / `batchforecast-arima` / `batchforecast-theta` installations. The wheel metadata defines `batchforecast[models]` as the primary extra, and compatibility aliases `batchforecast[ets]`, `batchforecast[arima]`, and `batchforecast[theta]` each resolve to the **full** `batchforecast-models==0.5.1` package (no legacy per-model dependencies).

Verify the **base** development-tree installation (checks capabilities added after the published `v0.5.1` release: `freq="QE"`, `Selection.combine()`, and `session.patch()`):

```bash
python -m pip check
python -I -c "
import batchforecast as bf
import pandas as pd
from batchforecast.datasets import sales
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import Combination, Forecaster

q = pd.DataFrame({
    'unique_id': ['Q1'] * 12,
    'ds': pd.date_range('2022-03-31', periods=12, freq='QE').as_unit('us'),
    'y': [float(i + 1) for i in range(12)],
})
fc = Forecaster(models=[Naive(), SeasonalNaive(4)], freq='QE')
sel = fc.select(q, h=2, windows=2, step=2)
comb = sel.combine()
assert isinstance(comb, Combination) and len(comb.forecast) == 2

sess = fc.session(h=2, windows=2, step=2)
sess.update(q)
nxt = pd.DataFrame({
    'unique_id': ['Q1'],
    'ds': [pd.Timestamp('2025-03-31').as_unit('us')],
    'y': [13.0],
})
patched = sess.patch(append=nxt)
assert patched.status == 'ok' and len(patched.forecast) == 2
assert len(bf.forecast(sales, h=7)) == 21
print('DEV_BASE_OK')
"
```

For the **full** installation, additionally verify that all three public optional model classes resolve from the new `batchforecast_models.{ets,arima,theta}` namespace and that `mode="accurate"` succeeds:

```bash
python -I -c "
import batchforecast as bf
from batchforecast.datasets import sales
from batchforecast.models import AutoARIMA, AutoETS, AutoTheta

assert AutoETS.__module__.startswith('batchforecast_models.ets.')
assert AutoARIMA.__module__.startswith('batchforecast_models.arima.')
assert AutoTheta.__module__.startswith('batchforecast_models.theta.')
assert len(bf.forecast(sales, h=7, mode='accurate')) == 21
print('DEV_FULL_OK')
"
```

## 2. Base package from source (pure Python)

From the repository root, install the table API, six baseline models, and four standalone modules. No C++ compiler or extension build is required.

```bash
python -m pip install ./packages/series_plan ./packages/ts_baselines ./packages/ts_calibration ./packages/ts_eval .
```

## 3. Optional native models from source (`batchforecast-models`)

`batchforecast-models` bundles three independent subpackages—`batchforecast_models.ets` (`AutoETS`), `batchforecast_models.arima` (`AutoARIMA`), and `batchforecast_models.theta` (`AutoTheta`)—and is not part of the base install. See [Platform Checks](compatibility.md) before building.

**Intel Mac (`AutoARIMA`):** Before installing `batchforecast-models` on Intel Mac, first [install the OpenBLAS builds of NumPy and SciPy](compatibility.md#intel-mac) in the empty virtual environment. The default Accelerate builds can produce different ARIMA fits on repeated calls with identical input.

After installing the five base packages above, build and install `batchforecast-models` from the local source tree. This requires a C++20 compiler and an external Eigen 3.4.1 header directory containing `Eigen/Dense`, passed via `EIGEN_INCLUDE_DIR` (the build never downloads Eigen automatically):

```bash
export EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.1
python -m pip install ./packages/models
```

## 4. Historical published release (`v0.5.1` only)

For reproducing the archived `v0.5.1` release (not this development tree), download [BatchForecast-0.5.1-wheels.zip](https://github.com/vanyoudoor/batchforecast/releases/download/v0.5.1/BatchForecast-0.5.1-wheels.zip), verify its SHA-256 against the release notes, extract it, and run `python -m pip install --only-binary=:all: -r base.txt` (or `-r linux.txt` on Linux x86-64, glibc 2.34+, `GLIBCXX_3.4.29`). That historical bundle uses the legacy per-model `batchforecast-ets` and `batchforecast-arima` distributions.

## 5. Standalone modules

Each standalone package can be installed from local source under `packages/`:

- Pure-Python base modules (also published on PyPI as `0.5.1`): `./packages/series_plan` (`batchforecast-series-plan`), `./packages/ts_baselines` (`batchforecast-baselines`), `./packages/ts_calibration` (`batchforecast-calibration`), `./packages/ts_eval` (`batchforecast-eval`).
- Optional native models (unreleased development tree only): `./packages/models` (`batchforecast-models`, exposing `batchforecast_models.{ets,arima,theta}`).

See [Installable modules](../README.md#installable-modules) for dependencies and API links.
