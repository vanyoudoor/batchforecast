# Provenance, Licensing, and Modification Log

This document records the upstream sources, build-time header dependencies, bundled license texts, and per-file modifications for `batchforecast-models` (`import batchforecast_models.{ets,arima,theta}`, `0.6.0`).

> This notice identifies source archives, modifications, and third-party terms. For wheels, the unmodified Eigen source corresponding to the compiled headers is available at the archive URL below under MPL-2.0; see the included license texts.

## Upstream Sources and Build-Time Header Dependencies

### 1. Nixtla/statsforecast (adapted Python and C++ sources)

- License: Apache License, Version 2.0 (see [LICENSE](LICENSE), `Copyright 2022 Nixtla`).
- Pinned commit: `16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d`
- Repository URL: `https://github.com/Nixtla/statsforecast/tree/16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d`
- Source archive SHA-256: `16b6a4e5e3808ac6f17aa0230c6ae767cfdd0435894743465bf6c17e419eb166`
- Referenced upstream file SHA-256 checksums recorded from the Theta extraction:
  - `LICENSE`: `801dc3c84e5d4bee31962f29132c112d127de8ed7536f4194a4397516a8e05b9`
  - `include/statsforecast/nelder_mead.h`: `e1f8a264079cc225b14ebfe26add829640d428a230a58f95fb5f1fc1b99717e8`
  - `src/theta.cpp`: `cd215f17e7262c91bebf06bff996eb59be80dc112cf336c720b1cf569d79ea3a`
  - `python/statsforecast/theta.py`: `745b98fbc57ec2340e5871726d83d122ba7bb601380fba84440e939913e11750`
- Runtime independence: `batchforecast-models` does not depend on installing `statsforecast` or keeping the upstream source tree at runtime.

### 2. Eigen 3.4.1 (build-time C++ header-only dependency)

- Source tree is **not** bundled in the sdist or wheel; it must be supplied explicitly via `EIGEN_INCLUDE_DIR` when building from source.
- Version pinning: **Eigen 3.4.1** is pinned by the release process (commit and archive hash below); `setup.py` checks only that `EIGEN_INCLUDE_DIR` exists and contains `Eigen/Dense`, and does **not** automatically verify the Eigen version.
- **Binary wheel notice:** Because Eigen is a C++ template library, code and inline definitions from Eigen headers are compiled into the three binary extensions (`batchforecast_models.ets._kernel._lib`, `batchforecast_models.arima._kernel._lib`, and `batchforecast_models.theta._kernel._lib`) distributed in wheels.
- Pinned version: **Eigen 3.4.1** (`EIGEN_WORLD_VERSION 3`, `EIGEN_MAJOR_VERSION 4`, `EIGEN_MINOR_VERSION 1` in `Eigen/src/Core/util/Macros.h`).
- Pinned commit: `9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0`
- Corresponding source URL: `https://gitlab.com/libeigen/eigen/-/tree/9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0`
- Corresponding source archive URL: `https://gitlab.com/libeigen/eigen/-/archive/9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0/eigen-9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0.tar.gz`
- Source archive SHA-256: `a6f56b13dcbdfebaa995a80acf92ece024e3932e614afbd0b196036509a3f8b0`
- License constraint: Compiled with `EIGEN_MPL2_ONLY` defined (per Eigen `COPYING.README`) so the compiler rejects any LGPL- or GPL-licensed Eigen header.
- Bundled license texts:
  - `licenses/eigen/COPYING.MPL2` (Mozilla Public License 2.0, primary Eigen license; SHA-256 `fab3dd6bdab226f1c08630b1dd917e11fcb4ec5e1e020e2c16f83a0a13863e85`)
  - `licenses/eigen/COPYING.BSD` (Intel Corporation BSD-3-Clause text; SHA-256 `51928dce36213c5333ba3172e847d735d4c6e9b7ff2722a326c49067155b82eb`)
- Additional header-level notices observed across the Linux CPython 3.13 compile header audits (ETS: 161 unique Eigen headers; ARIMA: 183 unique Eigen headers; Theta: 156 unique Eigen headers; zero GPL/LGPL headers):
  - `Eigen/src/Core/util/MKL_support.h`: BSD-3-Clause (`Copyright (c) 2011, Intel Corporation. All rights reserved.`), matching `licenses/eigen/COPYING.BSD`.
  - `Eigen/src/Core/arch/Default/BFloat16.h`: Apache-2.0 (`Copyright 2017 The TensorFlow Authors. All Rights Reserved.`), covered by `LICENSE` (Apache-2.0).
  - `Eigen/src/Core/arch/Default/Half.h`: MPL-2.0 with an embedded permissive notice for conversion routines (`Copyright (c) Fabian Giesen, 2016. All rights reserved. Redistribution and use in source and binary forms, with or without modification, are permitted.`).
  - `Eigen/src/Core/MathFunctions.h`: MPL-2.0 (`Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.`, alongside Eigen author notices).
  - `Eigen/src/Core/util/ConfigureVectorization.h` and `Eigen/src/Core/util/Constants.h`: MPL-2.0 (`Copyright (C) 2020, Arm Limited and Contributors`, alongside Eigen author notices).
  - `Eigen/src/Geometry/AlignedBox.h` (included in ARIMA): MPL-2.0 with an embedded BSD-3-Clause notice for `Eigen::AlignedBox::transform(const Transform& transform)` (`Copyright (c) 2011-2014, Willow Garage, Inc.`; `Copyright (c) 2014-2015, Open Source Robotics Foundation`).
  - `Eigen/src/LU/arch/InverseSize4.h` (included in ARIMA): MPL-2.0 referencing the following Intel permissive notice from the former `Inverse_SSE.h` library (reproduced verbatim because it asks for the notice and statement to appear in all copies):
    > `Copyright (c) 2001 Intel Corporation.`
    > `Permition is granted to use, copy, distribute and prepare derivative works of this library for any purpose and without fee, provided, that the above copyright notice and this statement appear in all copies. Intel makes no representations about the suitability of this software for any purpose, and specifically disclaims all warranties. See LEGAL.TXT for all the legal information.`
- Note: The exact set of included Eigen headers may vary across compilers, standard libraries, architectures, and operating systems; re-audit headers on each build target before external distribution.

### 3. pybind11 3.1.0 (build-time C++ header-only dependency)

- Source tree is **not** bundled in the sdist or wheel; PEP 517 build isolation installs `pybind11==3.1.0`.
- **Binary wheel notice:** pybind11 is a header-only C++ library whose templates and inline binding definitions are compiled into all three binary extensions (`batchforecast_models.{ets,arima,theta}._kernel._lib`) distributed in wheels.
- Package-level license: BSD-3-Clause (`License-Expression: BSD-3-Clause`; see `licenses/pybind11/LICENSE`, `Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.`; SHA-256 `83965b843b98f670d3a85bd041ed4b372c8ec50d7b4a5995a83ac697ba675dcb`).
- Header-level notices observed in the Linux CPython 3.13 compile header audits (ARIMA: 34 unique pybind11 headers; Theta: 37 unique pybind11 headers):
  - Contributor copyright notices referencing the pybind11 `LICENSE` file include `Wenzel Jakob`, `Jason Rhinelander`, `Dustin Spicuzza`, `The Pybind Development Team`, `The pybind Community`, `Hudson River Trading LLC`, and `Meta Platforms, Inc. and affiliates`.
  - `pybind11/detail/function_ref.h`: carries both Meta's BSD-style notice (`Copyright (c) Meta Platforms, Inc. and affiliates.`) and an upstream LLVM header notice stating `Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.` (`SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception`). This header is included in the compilation closure, and the exception is reproduced below.
- Upstream project: `https://github.com/pybind/pybind11` (PyPI `pybind11==3.1.0`).

### 4. Other Build/Runtime Components (Not Bundled)

- `setuptools==84.2.1` (MIT): PEP 517 build backend only; not compiled into or bundled in wheels.
- `numpy>=2.0,<3`, `scipy>=1.14,<2`, `statsmodels>=0.14.4,<1`, `pandas>=2.2,<4`, `coreforecast>=0.0.16,<1`: external runtime dependencies installed separately; not bundled in the sdist or wheel. Note that `coreforecast` (`coreforecast.scalers.{boxcox, boxcox_lambda, inv_boxcox}`) and `pandas` (internal seasonal decomposition helpers) are used only by `batchforecast_models.arima`.
- Platform C/C++ runtime libraries (for example, `libstdc++`, `libc++`, or MSVC runtime libraries) may be dynamically linked depending on the target toolchain and OS.

## Per-File Source and Modification Log

### Shared Packaging, Licenses, and Docs

| Package file | Upstream source | Modifications |
|---|---|---|
| `LICENSE` | `Nixtla/statsforecast` `LICENSE` | Retained verbatim (Apache-2.0, `Copyright 2022 Nixtla`) |
| `licenses/eigen/COPYING.MPL2` | Eigen 3.4.1 `COPYING.MPL2` | Copied verbatim |
| `licenses/eigen/COPYING.BSD` | Eigen 3.4.1 `COPYING.BSD` | Copied verbatim |
| `licenses/pybind11/LICENSE` | `pybind11==3.1.0` `LICENSE` | Copied verbatim |
| `src/batchforecast_models/__init__.py` | New file | Lightweight package docstring and `__version__`; does not eagerly import any model subpackage |
| `pyproject.toml`, `setup.py`, `MANIFEST.in` | New files (consolidated from `packages/ts_{ets,arima,theta}`) | PEP 517/621/639 packaging metadata (`batchforecast-models` `0.6.0`, `>=3.12,<3.15`, union of runtime dependencies), three isolated C++20 `Extension` targets under separate `cpp/<model>/` directories, explicit `EIGEN_INCLUDE_DIR` path/header check (version pinned by release process), `EIGEN_MPL2_ONLY`, portable C++20 flags with neutral path-prefix remapping (`-ffile-prefix-map` on GCC/Clang; `/experimental:deterministic` + `/pathmap:` on MSVC) |
| `README.md`, `NOTICE.md` | Consolidated from `packages/ts_{ets,arima,theta}` | Unified English documentation, provenance, header audit notes, and modification log |

### ETS (`batchforecast_models.ets`)

| Package file | Upstream source | Modifications |
|---|---|---|
| `cpp/ets/distributions.h` | `include/statsforecast/distributions.h` | Added top provenance comment only; code unchanged |
| `cpp/ets/nelder_mead.h` | `include/statsforecast/nelder_mead.h` | Added top provenance comment only; code unchanged (kept separate from `cpp/theta/nelder_mead.h`) |
| `cpp/ets/ets.cpp` | `src/ets.cpp` | 1) Added top provenance/modification comment; 2) Added `py::module_local()` to `py::enum_<Component>`, `py::enum_<Criterion>`, and `py::enum_<dist::Distribution>` to isolate pybind11 type registration from other extensions; numerical algorithm unchanged |
| `cpp/ets/module.cpp` | `src/statsforecast.cpp` (rewritten) | Registers only `ets::init(m)` and removes all non-ETS model families; comment updated for `packages/models` |
| `src/batchforecast_models/ets/_kernel/ets.py` | `python/statsforecast/ets.py` | 1) Added top provenance/modification comment; 2) Removed `etssimulate()` and `simulate_ets()` (and updated `__all__`) to drop `statsforecast.simulation.sample_errors` callbacks; 3) Replaced the Classes 4/5 Monte Carlo simulation fallback in `_compute_pred_intervals()` with an explicit `ValueError`; 4) Imported `_calculate_intervals`, `_VALID_DISTRIBUTIONS`, and `results` from sibling `.distributions` instead of `.utils`; 5) Rewrote the Class 2 variance recurrence in algebraically equivalent form to avoid cancellation |
| `src/batchforecast_models/ets/_kernel/distributions.py` | `python/statsforecast/distributions.py` + `python/statsforecast/utils.py` (excerpt) | Trimmed comments and docstrings; inlined the 5 ETS-required definitions from `utils.py` (`results`, `Distribution`, `_VALID_DISTRIBUTIONS`, `_quantiles`, `_calculate_intervals`) to remove `utils.py` and `utilsforecast` dependencies; kept strictly private inside `batchforecast_models.ets`; updated docstring to reflect package renaming |
| `src/batchforecast_models/ets/_kernel/__init__.py` | New file | One-line package docstring |
| `src/batchforecast_models/ets/__init__.py` | New file | Re-exports public ETS API |
| `src/batchforecast_models/ets/models.py` | New file | Standalone single-series `AutoETS` wrapper; updated missing-extension error text to `batchforecast-models` / `batchforecast_models.ets` |
| `tests/ets/test_ts_ets.py`, `tests/ets/test_long_horizon.py`, `tests/ets/README.md` | New files | Standalone ETS unit tests (imports updated to `batchforecast_models.ets`) and English test criteria documentation |

### ARIMA (`batchforecast_models.arima`)

| Package file | Upstream source | Modifications |
|---|---|---|
| `cpp/arima/arima.cpp` | `src/arima.cpp` | Added top provenance comment; optimized `arima_like()` (thread-local scratch buffers, sparse `phi`/`theta`/`delta` traversal, unit-stride column-major `mm`/`Pnew`/`P` updates, preserving exact IEEE-754 evaluation order) and `getQ0()` (sparse Givens elimination and reverse back-substitution over thread-local scratch buffers with dense fallback for non-finite rotation factors); pybind11 signatures unchanged (free functions inside submodule `arima`) |
| `cpp/arima/module.cpp` | `src/statsforecast.cpp` (rewritten) | Registers only `arima::init(m)` and removes all non-ARIMA model families; comment updated for `packages/models` |
| `src/batchforecast_models/arima/_kernel/arima.py` | `python/statsforecast/arima.py` | 1) Added top provenance/modification comment (updated package reference to `batchforecast_models.arima._kernel`); 2) Removed `simulate_arima()` (and its `__all__` entry) which imported `statsforecast.simulation.sample_errors`; 3) Resolves sibling `_lib`, `mstl`, and `distributions` via relative imports; 4) Hot-path buffer reuse in `arima_like()`/`upARIMA()`/`armafn()` (shared empty residual array, pre-flattened `P`/`Pn` views, cached `q0_flat` buffer, skip `x.copy()` when `ncxreg == 0`, slice `par[narma:]` instead of fancy indexing); remaining algorithm code unchanged |
| `src/batchforecast_models/arima/_kernel/distributions.py` | `python/statsforecast/distributions.py` + `python/statsforecast/utils.py` (excerpt) | Trimmed comments and docstrings; inlined the 5 ARIMA-required definitions from `utils.py` (`Distribution`, `ArimaMethod`, `_VALID_DISTRIBUTIONS`, `_quantiles`, `_calculate_intervals`) to remove `utils.py` and `utilsforecast` dependencies; kept strictly private inside `batchforecast_models.arima` |
| `src/batchforecast_models/arima/_kernel/mstl.py` | `python/statsforecast/mstl.py` | Added top provenance comment only; code unchanged (used by `seas_heuristic` / `nsdiffs`) |
| `src/batchforecast_models/arima/_kernel/__init__.py` | New file | One-line package docstring |
| `src/batchforecast_models/arima/__init__.py` | New file | Re-exports public ARIMA API |
| `src/batchforecast_models/arima/models.py` | New file | Standalone single-series `AutoARIMA` wrapper; updated missing-extension error text to `batchforecast-models` / `batchforecast_models.arima` |
| `tests/arima/test_ts_arima.py`, `tests/arima/test_selection.py`, `tests/arima/test_kernel_equivalence.py`, `tests/arima/platform_refs.py`, `tests/arima/README.md` | New files | Standalone ARIMA unit tests (imports updated to `batchforecast_models.arima`; no assertions weakened), kernel exact-equivalence and thread-isolation tests for optimized `getQ0`/`arima_like`, and English test criteria documentation |

### Theta (`batchforecast_models.theta`)

| Package file | Upstream source | Modifications |
|---|---|---|
| `cpp/theta/nelder_mead.h` | `include/statsforecast/nelder_mead.h` | 1) Added provenance header; 2) Added `#include <algorithm>`; 3) Guarded `ArgSort` comparator so NaN sorts last (strict weak ordering); 4) Added dimension and `max_iter` validation at entry (kept separate from `cpp/ets/nelder_mead.h`) |
| `cpp/theta/theta.cpp` | `src/theta.cpp` | 1) Added provenance header; 2) Removed `#include "distributions.h"`, `target_fn_dist`, `optimize_dist`, and `ets.Distribution` alias; 3) Added `py::module_local()` on `ModelType`; 4) Exposed only validated `optimize`, `pegels_resid`, and `forecast` (dropped raw-buffer `init_state`, `calc`, `update`); 5) Added shape, state column/index, capacity, finiteness, parameter domain, `nmse` bound (`1..30`), flag-to-`x0` dimension matching, and floating-point index arithmetic in `init_state`; 6) Fixed `target_fn` to return `+inf` (not `-inf`) on non-finite objective values; 7) Removed legacy `-99999.0` sentinel check; 8) Exposed `TOL`, `MAX_ITER`, and `MAX_NMSE` |
| `cpp/theta/module.cpp` | `src/statsforecast.cpp` (rewritten) | Registers only `theta::init(m)` and removes all non-Theta model families; comment updated for `packages/models` |
| `src/batchforecast_models/theta/_kernel/theta.py` | `python/statsforecast/theta.py` (+ tiny helpers from `arima.py` and `utils.py`) | 1) Added provenance header; 2) Retained normal-path point forecasting only (no non-normal distributions, intervals, simulation, or `forward_theta`); 3) Removed all `statsforecast`, `utilsforecast`, `arima`, `distributions`, and `simulation` imports; inlined `_is_constant`, `_results`, `_repeat_val_seas`, and `_seasonal_naive_tail`; 4) Fixed missing `return` on constant-series fast path (`fallback_reason="constant_series"`); 5) Isolated `RuntimeWarning` around `acf`, added finiteness guards and structured candidate diagnostics separating `objective` from `working_mse`; 6) Rejected non-converged best candidates instead of falling back; narrowed candidate exception handling to `(RuntimeError, ValueError, FloatingPointError, OverflowError)` |
| `src/batchforecast_models/theta/_kernel/__init__.py` | New file | One-line package docstring |
| `src/batchforecast_models/theta/__init__.py` | New file | Re-exports public Theta API |
| `src/batchforecast_models/theta/models.py` | New file | Standalone single-series `AutoTheta` API, strict input validation (rejecting masked arrays, date/duration types, mixed bools, out-of-range integers outside `±2**53`, complex, extended floats, non-1D, non-finite), parameter pseudo-integer validation with `code="invalid_option"` / `context={"parameter": name}`; updated missing-extension error text to `batchforecast-models` / `batchforecast_models.theta` |
| `tests/theta/test_ts_theta.py` | New file | Standalone Theta unit tests (imports updated to `batchforecast_models.theta`) covering public API, bad inputs, parameter validation, immutability/RNG, decomposition branches, convergence rejection, error propagation, and C++ boundary validation |

## Additional Notices for Included Headers

Eigen `Eigen/src/Core/arch/Default/Half.h` conversion routines:

```
// Copyright (c) Fabian Giesen, 2016
// All rights reserved.
// Redistribution and use in source and binary forms, with or without
// modification, are permitted.
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
// A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
// LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
// DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
// THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

From Eigen 3.4.1, `Eigen/src/Geometry/AlignedBox.h` (included in ARIMA):

```
// Copyright (c) 2011-2014, Willow Garage, Inc.
// Copyright (c) 2014-2015, Open Source Robotics Foundation
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above
//    copyright notice, this list of conditions and the following
//    disclaimer in the documentation and/or other materials provided
//    with the distribution.
//  * Neither the name of Open Source Robotics Foundation nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
// FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
// BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
// LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
// ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
```

Copyright lines from pybind11 3.1.0 headers included in the Linux CPython 3.13
builds (see `licenses/pybind11/LICENSE` for the BSD terms):

```
Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>
Copyright (c) 2016-2024 The Pybind Development Team.
Copyright (c) 2016-2025 The Pybind Development Team.
Copyright (c) 2017 Jason Rhinelander <jason@imaginary.ca>
Copyright (c) 2017 Wenzel Jakob <wenzel.jakob@epfl.ch>
Copyright (c) 2020-2024 The Pybind Development Team.
Copyright (c) 2021 The Pybind Development Team.
Copyright (c) 2022-2025 The pybind Community.
Copyright (c) 2023 Dustin Spicuzza <dustin@virtualroadside.com>
Copyright (c) 2023 The pybind Community.
Copyright (c) 2024 The Pybind Development Team.
Copyright (c) 2024 The pybind Community.
Copyright (c) 2024-2025 The Pybind Development Team.
Copyright (c) 2025 Hudson River Trading LLC <opensource@hudson-trading.com>
Copyright (c) Meta Platforms, Inc. and affiliates.
```

The pybind11 3.1.0 header `pybind11/detail/function_ref.h` carries a BSD-style
notice (`Copyright (c) Meta Platforms, Inc. and affiliates.`) and references the
LLVM Project (`Apache-2.0 WITH LLVM-exception`). See `licenses/pybind11/LICENSE`
and the Apache License in `LICENSE`.
Exception text: https://spdx.org/licenses/LLVM-exception.html

```
---- LLVM Exceptions to the Apache 2.0 License ----

   As an exception, if, as a result of your compiling your source code, portions
   of this Software are embedded into an Object form of such source code, you
   may redistribute such embedded portions in such Object form without complying
   with the conditions of Sections 4(a), 4(b) and 4(d) of the License.

   In addition, if you combine or link compiled forms of this Software with
   software that is licensed under the GPLv2 ("Combined Software") and if a
   court of competent jurisdiction determines that the patent provision (Section
   3), the indemnity provision (Section 9) or other Section of the License
   conflicts with the conditions of the GPLv2, you may retroactively and
   prospectively choose to deem waived or otherwise exclude such Section(s) of
   the License, but only in their entirety and only with respect to the Combined
   Software.
```
