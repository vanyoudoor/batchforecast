# Installation Guide

BatchForecast `0.5.0rc2` is a pre-release and is not yet published on PyPI. The main package is at `0.5.0rc2`; the six standalone packages remain at `0.5.0rc1`.

Use a fresh standard CPython 3.12, 3.13, or 3.14 virtual environment. Do not mix builds that share the same version number.

## 1. Prebuilt wheel kit (Linux x86-64)

The prebuilt kits target Linux x86-64 with glibc 2.34+, a compatible C++ runtime, and standard CPython 3.12, 3.13, or 3.14. Pick the kit that matches your interpreter.

From the kit directory, run the following commands in Bash. The `wheels/` folder should contain only the seven project wheels for your platform and Python version. This installs the base package and both optional models (`AutoETS` and `AutoARIMA`) without a compiler or Eigen. Third-party dependencies still need a package index or local cache, and installation stops if a compatible wheel is missing.

```bash
sha256sum -c SHA256SUMS
python -m pip install --only-binary=:all: wheels/*.whl
python -m pip check
python -I examples/first.py
```

## 2. Base package from source (pure Python)

From the repository root, install the table API, six baseline models, and four standalone modules. No C++ compiler or extension build is required.

```bash
python -m pip install ./packages/series_plan ./packages/ts_baselines ./packages/ts_calibration ./packages/ts_eval .
```

## 3. Optional native models (`AutoETS` and `AutoARIMA`)

`AutoETS` (`batchforecast-ets`) and `AutoARIMA` (`batchforecast-arima`) are optional standalone packages and are not part of the base install. See [Platform Checks](compatibility.md) before building.

**Intel Mac (`AutoARIMA`):** Before installing `batchforecast-arima` on Intel Mac, first [install the OpenBLAS builds of NumPy and SciPy](compatibility.md#intel-mac) in the empty virtual environment. The default Accelerate builds can produce different fits on repeated calls with identical input.

### Build from source

After installing the base packages above, build and install either or both optional packages from the local source tree. This requires a C++20 compiler and an external Eigen 3.4.1 header directory containing `Eigen/Dense`, passed via `EIGEN_INCLUDE_DIR` (the build never downloads Eigen automatically):

```bash
export EIGEN_INCLUDE_DIR=/path/to/eigen-3.4.1
python -m pip install ./packages/ts_ets ./packages/ts_arima
```

### Install with extras from a local wheel directory or index

When installing from a local wheel directory or package index that includes the optional wheels, use extras:

```bash
python -m pip install "batchforecast[ets]"
python -m pip install "batchforecast[arima]"
python -m pip install "batchforecast[ets,arima]"
```

## 4. Standalone modules

Each standalone package under `packages/` can also be installed on its own (for example, `python -m pip install ./packages/ts_baselines`). See [Installable modules](../README.md#installable-modules) for dependencies and API links.
