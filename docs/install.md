# Installation Guide

Use standard CPython 3.12, 3.13, or 3.14 (a fresh virtual environment is recommended, though `0.5.1` also installs cleanly into shared environments such as Google Colab). All seven projects use version `0.5.1` and declare tested runtime dependency ranges (`numpy>=2.0,<3`, `pandas>=2.2,<4`; optional native models also use `scipy>=1.14,<2`, `statsmodels>=0.14.4,<1`, and `coreforecast>=0.0.16,<1`).

## 1. Install from PyPI

Choose **one** profile:

```bash
# Base package and its four standalone modules (pure Python)
python -m pip install batchforecast

# Base plus AutoETS and/or AutoARIMA prebuilt wheels (Linux x86-64)
python -m pip install --only-binary=:all: "batchforecast[ets]"
python -m pip install --only-binary=:all: "batchforecast[arima]"
python -m pip install --only-binary=:all: "batchforecast[ets,arima]"
```

The five base wheels are pure Python. The optional native wheels target Linux x86-64, glibc 2.34+ and a compatible C++ runtime (`GLIBCXX_3.4.29`). For other platforms, see source builds below. The binary-only flag prevents accidental local compilation. Both optional packages are needed for `mode="accurate"`.

Verify the installation:

```bash
python -m pip check
python -I -c "import batchforecast as bf; from batchforecast.datasets import sales; print(bf.forecast(sales, h=7).head())"
```

### Alternative: GitHub Releases wheel bundle or local wheel directory

If you prefer the release archive, download [BatchForecast-0.5.1-wheels.zip](https://github.com/vanyoudoor/batchforecast/releases/download/v0.5.1/BatchForecast-0.5.1-wheels.zip), compare its SHA-256 with the release notes, extract it, and run **one** of the following from the directory containing `base.txt`:

```bash
# Base package and its four modules
python -m pip install --only-binary=:all: -r base.txt

# Alternatively, base plus AutoETS and AutoARIMA on Linux x86-64
python -m pip install --only-binary=:all: -r linux.txt
```

The requirements files select local project wheels; third-party dependencies still require an index or cache. The included `SHA256SUMS` covers the extracted files (run `sha256sum -c SHA256SUMS` on Linux).

With matching project wheels in a local directory, add `--find-links=./wheels` and pin the requested version, for example:

```bash
python -m pip install --only-binary=:all: --find-links=./wheels "batchforecast[ets,arima]==0.5.1"
```

Use only trusted wheels. Third-party dependencies still require an index unless also supplied locally; for a complete offline directory add `--no-index`. Do not mix builds with the same version number.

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

## 4. Standalone modules

Each standalone package can be installed on its own from PyPI (`batchforecast-series-plan`, `batchforecast-baselines`, `batchforecast-calibration`, `batchforecast-eval`, `batchforecast-ets`, `batchforecast-arima`), for example `python -m pip install batchforecast-baselines`, or from local source under `packages/` (for example, `python -m pip install ./packages/ts_baselines`). See [Installable modules](../README.md#installable-modules) for dependencies and API links.
