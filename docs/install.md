# Installation Guide

Use standard CPython 3.12, 3.13, or 3.14 in a fresh virtual environment.

## 1. Install 0.6.0

Choose one profile. The base project needs no C++ build. The optional models wheel requires Linux x86-64, glibc 2.34+ and GLIBCXX_3.4.29. See [platform notes](compatibility.md) before building elsewhere.

```bash
python -m pip install "batchforecast==0.6.0"
# Or, with all three native models:
python -m pip install --only-binary=:all: "batchforecast[models]==0.6.0"
```

**Upgrading from 0.5.1:** Prefer a new environment. The `ets`, `arima` and `theta` extras all install `batchforecast-models`, including its full dependency set. Keep importing classes from `batchforecast.models`. Replace direct imports from `batchforecast_ets` or `batchforecast_arima` with `batchforecast_models.ets` or `batchforecast_models.arima`. Old model instances are not accepted. Restart any notebook kernel after installation.

Alternatively, download [BatchForecast-0.6.0-wheels.zip](https://github.com/vanyoudoor/batchforecast/releases/download/v0.6.0/BatchForecast-0.6.0-wheels.zip), verify SHA-256 against the release notes, extract it and run `python -m pip install --only-binary=:all: -r base.txt` or, on supported Linux hosts, `python -m pip install --only-binary=:all: -r linux.txt` from the extracted directory. Third-party wheels still require an index or cache.

Verify the **base** installation:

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
print('BASE_OK')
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
print('FULL_OK')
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

## 4. Standalone modules

Each standalone package can be installed from local source under `packages/`:

- Pure-Python base modules (also published on PyPI as `0.6.0`): `./packages/series_plan` (`batchforecast-series-plan`), `./packages/ts_baselines` (`batchforecast-baselines`), `./packages/ts_calibration` (`batchforecast-calibration`), `./packages/ts_eval` (`batchforecast-eval`).
- Optional native models: `./packages/models` (`batchforecast-models`, exposing `batchforecast_models.{ets,arima,theta}`).

See [Installable modules](../README.md#installable-modules) for dependencies and API links.
