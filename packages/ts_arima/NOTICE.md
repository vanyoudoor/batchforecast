# Provenance, Licensing, and Modification Log

This document records the upstream sources, build-time header dependencies, bundled license texts, and per-file modifications for `batchforecast-arima` (`import batchforecast_arima`, `0.5.1`).

> This notice identifies source archives, modifications and third-party terms. For wheels, the unmodified Eigen source corresponding to the compiled headers is available at the archive URL below under MPL-2.0; see the included license texts.

## Upstream Sources and Build-Time Header Dependencies

### 1. Nixtla/statsforecast (adapted Python and C++ sources)

- License: Apache License, Version 2.0 (see [LICENSE](LICENSE), `Copyright 2022 Nixtla`).
- Pinned commit: `16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d`
- Repository URL: `https://github.com/Nixtla/statsforecast/tree/16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d`
- Source archive SHA-256: `16b6a4e5e3808ac6f17aa0230c6ae767cfdd0435894743465bf6c17e419eb166`
- Runtime independence: `batchforecast-arima` does not depend on installing `statsforecast` or keeping the upstream source tree at runtime.

### 2. Eigen 3.4.1 (build-time C++ header-only dependency)

- Source tree is **not** bundled in the sdist or wheel; it must be supplied explicitly via `EIGEN_INCLUDE_DIR` when building from source.
- Version pinning: **Eigen 3.4.1** is pinned by the release process (commit and archive hash below); `setup.py` checks only that `EIGEN_INCLUDE_DIR` exists and contains `Eigen/Dense`, and does **not** automatically verify the Eigen version.
- **Binary wheel notice:** Because Eigen is a C++ template library, code and inline definitions from Eigen headers are compiled into the binary extension (`batchforecast_arima._kernel._lib`) distributed in wheels.
- Pinned version: **Eigen 3.4.1** (`EIGEN_WORLD_VERSION 3`, `EIGEN_MAJOR_VERSION 4`, `EIGEN_MINOR_VERSION 1` in `Eigen/src/Core/util/Macros.h`).
- Pinned commit: `9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0`
- Corresponding source URL: `https://gitlab.com/libeigen/eigen/-/tree/9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0`
- Corresponding source archive URL: `https://gitlab.com/libeigen/eigen/-/archive/9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0/eigen-9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0.tar.gz`
- Source archive SHA-256: `a6f56b13dcbdfebaa995a80acf92ece024e3932e614afbd0b196036509a3f8b0`
- License constraint: Compiled with `EIGEN_MPL2_ONLY` defined (per Eigen `COPYING.README`) so the compiler rejects any LGPL- or GPL-licensed Eigen header.
- Bundled license texts:
  - `licenses/eigen/COPYING.MPL2` (Mozilla Public License 2.0, primary Eigen license)
  - `licenses/eigen/COPYING.BSD` (Intel Corporation BSD-3-Clause text)
- Additional header-level notices independently observed in the Linux CPython 3.13 compile header audit for `cpp/module.cpp` and `cpp/arima.cpp` (183 unique Eigen headers via `<Eigen/Dense>` and `g++ -M`; no LGPL/GPL headers were included):
  - `Eigen/src/Core/util/MKL_support.h`: BSD-3-Clause (`Copyright (c) 2011, Intel Corporation. All rights reserved.`), matching `licenses/eigen/COPYING.BSD`.
  - `Eigen/src/Core/arch/Default/BFloat16.h`: Apache-2.0 (`Copyright 2017 The TensorFlow Authors. All Rights Reserved.`), covered by `LICENSE` (Apache-2.0).
  - `Eigen/src/Core/arch/Default/Half.h`: MPL-2.0 with an embedded permissive notice for conversion routines (`Copyright (c) Fabian Giesen, 2016. All rights reserved. Redistribution and use in source and binary forms, with or without modification, are permitted.`).
  - `Eigen/src/Core/MathFunctions.h`: MPL-2.0 (`Copyright (c) 2021, NVIDIA CORPORATION. All rights reserved.`, alongside Eigen author notices).
  - `Eigen/src/Core/util/ConfigureVectorization.h` and `Eigen/src/Core/util/Constants.h`: MPL-2.0 (`Copyright (C) 2020, Arm Limited and Contributors`, alongside Eigen author notices).
  - `Eigen/src/Geometry/AlignedBox.h`: MPL-2.0 with an embedded BSD-3-Clause notice for `Eigen::AlignedBox::transform(const Transform& transform)` (`Copyright (c) 2011-2014, Willow Garage, Inc.`; `Copyright (c) 2014-2015, Open Source Robotics Foundation`).
  - `Eigen/src/LU/arch/InverseSize4.h`: MPL-2.0 referencing the following Intel permissive notice from the former `Inverse_SSE.h` library (reproduced verbatim because it asks for the notice and statement to appear in all copies):
    > `Copyright (c) 2001 Intel Corporation.`
    > `Permition is granted to use, copy, distribute and prepare derivative works of this library for any purpose and without fee, provided, that the above copyright notice and this statement appear in all copies. Intel makes no representations about the suitability of this software for any purpose, and specifically disclaims all warranties. See LEGAL.TXT for all the legal information.`
- Note: The exact set of included Eigen headers may vary across compilers, standard libraries, architectures, and operating systems; re-audit headers on each build target before external distribution.

### 3. pybind11 3.1.0 (build-time C++ header-only dependency)

- Source tree is **not** bundled in the sdist or wheel; PEP 517 build isolation installs `pybind11==3.1.0`.
- **Binary wheel notice:** pybind11 is a header-only C++ library whose templates and inline binding definitions are compiled into the binary extension (`batchforecast_arima._kernel._lib`) distributed in wheels.
- Package-level license: BSD-3-Clause (`License-Expression: BSD-3-Clause`; see `licenses/pybind11/LICENSE`, `Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>, All rights reserved.`).
- Header-level notices independently observed in the Linux CPython 3.13 compile header audit (34 unique pybind11 headers via `g++ -M`):
  - Contributor copyright notices referencing the pybind11 `LICENSE` file include `Wenzel Jakob`, `Jason Rhinelander`, `Dustin Spicuzza`, `The Pybind Development Team`, `The pybind Community`, `Hudson River Trading LLC`, and `Meta Platforms, Inc. and affiliates`.
  - `pybind11/detail/function_ref.h`: carries both Meta's BSD-style notice (`Copyright (c) Meta Platforms, Inc. and affiliates.`) and an upstream LLVM header notice stating `Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.` (`SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception`). This header is included in the compilation closure, and the exception is reproduced below.
- Upstream project: `https://github.com/pybind/pybind11` (PyPI `pybind11==3.1.0`).

### 4. Other Build/Runtime Components (Not Bundled)

- `setuptools==84.2.1` (MIT): PEP 517 build backend only; not compiled into or bundled in wheels.
- `numpy>=2.0,<3`, `scipy>=1.14,<2`, `statsmodels>=0.14.4,<1`, `pandas>=2.2,<4`, `coreforecast>=0.0.16,<1`: external runtime dependencies installed separately; not bundled in the sdist or wheel. Note that `coreforecast` is retained because `batchforecast_arima._kernel.arima` imports `coreforecast.scalers.{boxcox, boxcox_lambda, inv_boxcox}` and `pandas` is retained because `_kernel.arima` and `_kernel.mstl` use `pandas` internally.
- Platform C/C++ runtime libraries (for example, `libstdc++`, `libc++`, or MSVC runtime libraries) may be dynamically linked depending on the target toolchain and OS.

## Per-File Source and Modification Log

| Package file | Upstream source | Modifications |
|---|---|---|
| `LICENSE` | `Nixtla/statsforecast` `LICENSE` | Retained verbatim (Apache-2.0, `Copyright 2022 Nixtla`) |
| `licenses/eigen/COPYING.MPL2` | Eigen 3.4.1 `COPYING.MPL2` | Copied verbatim |
| `licenses/eigen/COPYING.BSD` | Eigen 3.4.1 `COPYING.BSD` | Copied verbatim |
| `licenses/pybind11/LICENSE` | `pybind11==3.1.0` `LICENSE` | Copied verbatim |
| `cpp/arima.cpp` | `src/arima.cpp` | Added top provenance comment only; numerical and binding code unchanged (registers only free functions inside submodule `arima`; no `py::enum_` or `py::class_` types requiring `py::module_local()`) |
| `cpp/module.cpp` | `src/statsforecast.cpp` (rewritten) | Registers only `arima::init(m)` and removes all non-ARIMA model families |
| `src/batchforecast_arima/_kernel/arima.py` | `python/statsforecast/arima.py` | 1) Added top provenance/modification comment (updated package reference to `batchforecast_arima._kernel`); 2) Removed `simulate_arima()` (and its `__all__` entry) which imported `statsforecast.simulation.sample_errors`; 3) Resolves sibling `_lib`, `mstl`, and `distributions` via relative imports; remaining algorithm code unchanged |
| `src/batchforecast_arima/_kernel/distributions.py` | `python/statsforecast/distributions.py` + `python/statsforecast/utils.py` (excerpt) | Trimmed comments and docstrings; inlined the 5 ARIMA-required definitions from `utils.py` (`Distribution`, `ArimaMethod`, `_VALID_DISTRIBUTIONS`, `_quantiles`, `_calculate_intervals`) to remove `utils.py` and `utilsforecast` dependencies; kept strictly private inside `batchforecast-arima` |
| `src/batchforecast_arima/_kernel/mstl.py` | `python/statsforecast/mstl.py` | Added top provenance comment only; code unchanged (used by `seas_heuristic` / `nsdiffs`) |
| `src/batchforecast_arima/_kernel/__init__.py` | New file | One-line package docstring |
| `src/batchforecast_arima/__init__.py` | New file | Re-exports public API |
| `src/batchforecast_arima/models.py` | New file | Standalone single-series `AutoARIMA` wrapper; updated missing-extension error text to `batchforecast-arima` / `batchforecast_arima` |
| `pyproject.toml`, `setup.py`, `MANIFEST.in` | New files | PEP 517/621/639 packaging metadata (`batchforecast-arima` `0.5.1`, `>=3.12,<3.15`, tested runtime dependency ranges including `pandas` and `coreforecast`), explicit `EIGEN_INCLUDE_DIR` path/header check (version pinned by release process), `EIGEN_MPL2_ONLY`, portable C++20 flags with neutral path-prefix remapping (`-ffile-prefix-map` on GCC/Clang; `/experimental:deterministic` + `/pathmap:` on MSVC). Removed the development build entrypoint `build_ext.py` |
| `tests/test_ts_arima.py`, `tests/test_selection.py`, `tests/platform_refs.py`, `tests/README.md` | New files | Standalone unit tests (imports updated to `batchforecast_arima`; no assertions weakened) and English test criteria documentation |
| `README.md`, `NOTICE.md` | New files | English package documentation, provenance, independent header audit notes, and modification log |

## Additional notices for included headers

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

Copyright lines from pybind11 headers in the Linux build (see
`licenses/pybind11/LICENSE` for the BSD terms):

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
notice (Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.)
and references the LLVM Project (`Apache-2.0 WITH LLVM-exception`).
See `licenses/pybind11/LICENSE` and the Apache License in `LICENSE`.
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

From Eigen 3.4.1, `Eigen/src/Geometry/AlignedBox.h`:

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
