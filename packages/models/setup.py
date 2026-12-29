"""PEP 517 setuptools build script for batchforecast-models C++20 extensions."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import sysconfig

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext


def _require_eigen_include_dir() -> tuple[str, str]:
    """Validate EIGEN_INCLUDE_DIR presence and Eigen/Dense existence (does not check version)."""
    eigen_raw = os.environ.get("EIGEN_INCLUDE_DIR", "").strip()
    if not eigen_raw:
        raise SystemExit(
            "EIGEN_INCLUDE_DIR is required to build batchforecast-models from source. "
            "Set EIGEN_INCLUDE_DIR to the path of an Eigen header root containing Eigen/Dense "
            "(release builds pin Eigen 3.4.1; setup.py checks only the directory and header "
            "path, not the version). This build does not download Eigen automatically."
        )
    eigen_dir = Path(eigen_raw)
    eigen_header = eigen_dir / "Eigen" / "Dense"
    if not eigen_dir.is_dir() or not eigen_header.is_file():
        raise SystemExit(
            f"Invalid EIGEN_INCLUDE_DIR={eigen_raw!r}: missing {eigen_header}. "
            "Set EIGEN_INCLUDE_DIR to an Eigen header root containing Eigen/Dense "
            "(release builds pin Eigen 3.4.1; setup.py checks only the path, not the version)."
        )
    return eigen_raw, str(eigen_dir.resolve())


def _collect_prefix_maps(
    *,
    eigen_raw: str,
    eigen_resolved: str,
    pybind11_inc: str,
    extra_python_includes: list[str],
    project_root: Path,
) -> list[tuple[str, str]]:
    """Build deduplicated (host_prefix, neutral_prefix) pairs, longest host prefix first."""
    candidates: list[tuple[str, str]] = []

    def add(raw: str | None, neutral: str) -> None:
        if not raw:
            return
        text = str(raw).strip()
        if not text:
            return
        for variant in (text, str(Path(text).resolve())):
            if variant:
                candidates.append((variant, neutral))

    add(eigen_raw, "eigen")
    add(eigen_resolved, "eigen")
    add(pybind11_inc, "pybind11/include")

    python_roots: list[str | None] = [
        sysconfig.get_path("include"),
        sysconfig.get_path("platinclude"),
        sysconfig.get_config_var("INCLUDEPY"),
        sysconfig.get_config_var("CONFINCLUDEPY"),
        str(Path(sys.prefix) / "include"),
        str(Path(sys.base_prefix) / "include"),
        *extra_python_includes,
    ]
    for root in python_roots:
        add(root, "python/include")

    add(str(project_root), "batchforecast-models")
    add(str(Path.cwd()), "batchforecast-models")

    # Prefer longest prefix first so more specific roots (e.g. pybind11/include or eigen)
    # win over broader parent directories.
    mapping: dict[str, str] = {}
    for host, neutral in sorted(candidates, key=lambda item: (-len(item[0]), item[0])):
        mapping.setdefault(host, neutral)
    return list(mapping.items())


class BuildExt(_build_ext):
    """Validate explicit Eigen header path and apply portable C++20 + prefix-map flags."""

    def build_extensions(self) -> None:
        import pybind11

        eigen_raw, eigen_dir = _require_eigen_include_dir()
        pybind11_inc = pybind11.get_include()
        project_root = Path(__file__).resolve().parent
        is_msvc = self.compiler.compiler_type == "msvc"

        extra_py_incs = [str(p) for p in (getattr(self, "include_dirs", None) or []) if p]
        extra_py_incs.extend(
            str(p) for p in (getattr(self.compiler, "include_dirs", None) or []) if p
        )
        prefix_maps = _collect_prefix_maps(
            eigen_raw=eigen_raw,
            eigen_resolved=eigen_dir,
            pybind11_inc=pybind11_inc,
            extra_python_includes=extra_py_incs,
            project_root=project_root,
        )

        if is_msvc:
            # Preserve IEEE-754 floating-point semantics; avoid arch-specific ISA flags.
            # Note: MSVC build and /pathmap remapping are untested in this Linux stage.
            compile_args = [
                "/std:c++20",
                "/O2",
                "/EHsc",
                "/fp:precise",
                "/UNDEBUG",
                "/experimental:deterministic",
            ]
            if prefix_maps:
                # Filter out paths containing commas since MSVC /pathmap splits pairs on ','.
                msvc_pairs = [
                    f"{host}={neutral}"
                    for host, neutral in prefix_maps
                    if "," not in host and "=" not in host
                ]
                if msvc_pairs:
                    compile_args.append("/pathmap:" + ",".join(msvc_pairs))
        else:
            # Portable C++20 flags for Linux/macOS (GCC/Clang); no -ffast-math or -march=native.
            # -ffile-prefix-map remaps __FILE__ assertion strings and debug paths to neutral
            # relative prefixes without disabling assertions (-UNDEBUG remains enabled).
            compile_args = ["-std=c++20", "-O3", "-g0", "-UNDEBUG", "-fvisibility=hidden"]
            for host, neutral in prefix_maps:
                compile_args.append(f"-ffile-prefix-map={host}={neutral}")

        for ext in self.extensions:
            ext_incs = [d for d in ext.include_dirs if d]
            for inc in (pybind11_inc, eigen_dir):
                if inc not in ext_incs:
                    ext_incs.append(inc)
            ext.include_dirs = ext_incs
            ext.extra_compile_args = list(compile_args)
            ext.define_macros = [("EIGEN_MPL2_ONLY", None)]

        super().build_extensions()


# Keep each model's C++ sources and headers in its own directory (cpp/<model>/)
# so parallel builds never collide on module.cpp or differing nelder_mead.h headers.
EXT_MODULES = [
    Extension(
        "batchforecast_models.ets._kernel._lib",
        sources=["cpp/ets/module.cpp", "cpp/ets/ets.cpp"],
        depends=["cpp/ets/distributions.h", "cpp/ets/nelder_mead.h"],
        include_dirs=["cpp/ets"],
        define_macros=[("EIGEN_MPL2_ONLY", None)],
        language="c++",
    ),
    Extension(
        "batchforecast_models.arima._kernel._lib",
        sources=["cpp/arima/module.cpp", "cpp/arima/arima.cpp"],
        include_dirs=["cpp/arima"],
        define_macros=[("EIGEN_MPL2_ONLY", None)],
        language="c++",
    ),
    Extension(
        "batchforecast_models.theta._kernel._lib",
        sources=["cpp/theta/module.cpp", "cpp/theta/theta.cpp"],
        depends=["cpp/theta/nelder_mead.h"],
        include_dirs=["cpp/theta"],
        define_macros=[("EIGEN_MPL2_ONLY", None)],
        language="c++",
    ),
]


setup(
    cmdclass={"build_ext": BuildExt},
    ext_modules=EXT_MODULES,
)
