# Platform checks

This is the test matrix, not a record of completed checks for every build. The historical published `0.5.1` prebuilt native wheels target Linux x86-64, glibc 2.34 or newer and standard CPython 3.12–3.14 only (legacy per-model packages). The current development tree consolidates `AutoETS`, `AutoARIMA`, and `AutoTheta` into `batchforecast-models` (not yet published). Use a matching interpreter and a compatible C++ runtime. See the [installation guide](install.md).

Run **Native compatibility** in GitHub Actions manually. Select a runner
and a standard CPython version. The `all` platform option covers Ubuntu,
Windows and Apple Silicon. Select `macos-15-intel` separately for an
optional diagnostic; Intel Mac is not a release requirement or supported
target. The workflow builds the six local wheels from source distributions and runs the tests in two clean
environments: `base` (five pure-Python packages) and `full` (all six packages including `batchforecast-models`). Tests import the
installed packages, not the checkout. The job audits all three compiled extensions (`ets`, `arima`, `theta`), checks dependencies, native
license files and examples, enforces zero skips in `full`, and prints dynamic library dependencies.
It neither uploads nor publishes distributions.

| Runner | Architecture | Standard CPython | Numerical environment |
|---|---|---|---|
| Ubuntu 24.04 | x86-64 | 3.12, 3.13, 3.14 | Default and fixed BLAS checks |
| Windows Server 2025 | x86-64 | 3.12, 3.13, 3.14 | Default and fixed BLAS checks |
| macOS 15 | Apple Silicon | 3.12, 3.13, 3.14 | Default dependency wheels |
| macOS 15 | Intel (opt-in) | 3.12, 3.13, 3.14 | Use OpenBLAS for AutoARIMA |

These are runner checks, not a claim that wheels are available for download
or portable to older systems. They do not cover free-threaded Python, Linux
ARM, Windows ARM, or other OS releases.

## Intel Mac

With the Accelerate builds of NumPy and SciPy, an Intel Mac runner produced
different ARIMA fits on repeated calls with identical inputs. Use the
OpenBLAS wheels of the **same versions** instead. Before installing the project
in a fresh standard x86-64 Python environment, run the following in a shell
with a new, empty destination directory:

```bash
python -m pip download --only-binary=:all: --no-deps --platform macosx_10_15_x86_64 --dest math-wheels numpy==2.5.5 scipy==1.18.1
python -m pip install --only-binary=:all: math-wheels/*.whl
```

Intel Mac CI runs the ARIMA regression fixtures with the Nehalem OpenBLAS
kernel on SSE4.2-capable hardware. This pins one numerical environment for
the tests only. It is not a library setting or a recommendation to change
your machine's CPU configuration.

The platform selector requests the older deployment-target wheels, not a
different version of Python or macOS. It does not establish support for
macOS 10.15. Do not use these Intel wheels on Apple Silicon. Then follow the
[installation guide](install.md).

## Numerical reproducibility

Record the OS, CPU, exact wheel files, BLAS and thread settings in addition
to the model configuration. An optimizer can take a different path across
systems, even choosing a different ARIMA order. For repeatable comparisons,
keep these settings fixed. To change scoring rules for the same forecasts,
use `Selection.reselect()` rather than fitting again.

On Linux and Windows x64, the job separately checks six fits under normal
CPU dispatch against pinned upstream code in a different environment on the
same runner. It verifies the upstream conditional forecasts with statsmodels
and compares order, terms, AICc, point forecasts and bounds. Static ARIMA
regression tests use a fixed OpenBLAS kernel on capable Linux and Windows x64 runners. No such
instruction-set setting is applied by the library. See the
[reference procedure](../packages/models/tests/arima/README.md).
