"""Manual runner checks only. No release artifacts or uploads."""

import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import venv
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ["RUNNER_TEMP"]) / "compat"
DIST = WORK / "dist"
INTEL_MAC = sys.platform == "darwin" and platform.machine() == "x86_64"
BASE = ("series_plan", "ts_baselines", "ts_calibration", "ts_eval")
MODELS = ("ets", "arima", "theta")
REV = "9df21dc8b4b576a7aa5c0094daa8d7e8b8be60f0"  # Eigen 3.4.1
DIGEST = "a6f56b13dcbdfebaa995a80acf92ece024e3932e614afbd0b196036509a3f8b0"


def run(*args):
    print("+", *args, flush=True)
    subprocess.run(args, check=True, cwd=ROOT)


def eigen():
    url = f"https://gitlab.com/libeigen/eigen/-/archive/{REV}/eigen-{REV}.tar.gz"
    archive = WORK / "eigen.tar.gz"
    run("curl", "--fail", "--location", "--retry", "3", "--max-time", "75",
        "--proto", "=https", "-o", archive, url)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Eigen archive SHA256")
    with tarfile.open(archive) as t:
        t.extractall(WORK, members=(m for m in t if m.isfile() and
                     m.name.startswith(f"eigen-{REV}/Eigen/")), filter="data")
    headers = WORK / f"eigen-{REV}"
    assert (headers / "Eigen/Dense").is_file()
    os.environ["EIGEN_INCLUDE_DIR"] = str(headers)


def audit_models():
    wheel, = DIST.glob("batchforecast_models-*.whl")
    binaries = []
    with zipfile.ZipFile(wheel) as z:
        assert z.testzip() is None
        for name in ("LICENSE", "NOTICE.md", "licenses/eigen/COPYING.MPL2",
                     "licenses/eigen/COPYING.BSD", "licenses/pybind11/LICENSE"):
            entry, = (s for s in z.namelist() if s.endswith(".dist-info/licenses/" + name))
            assert z.read(entry) == (ROOT / "packages" / "models" / name).read_bytes()
        found = {}
        for entry in z.namelist():
            parts = entry.split("/")
            if (len(parts) == 4 and parts[0] == "batchforecast_models"
                    and parts[2] == "_kernel" and entry.endswith((".so", ".pyd"))):
                found[parts[1]] = entry
        assert set(found) == set(MODELS), f"Expected extensions for {MODELS}, got {sorted(found)}"
        for model in MODELS:
            binaries.append((model, z.extract(found[model], WORK / "inspect")))
    for model, binary in binaries:
        print(f"Auditing {model}: {binary}", flush=True)
        if sys.platform == "win32":
            vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
            tools = subprocess.check_output([vswhere, "-latest", "-products", "*", "-find",
                                             r"VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe"],
                                            text=True).splitlines()
            run(tools[0], "/DEPENDENTS", binary)
        elif sys.platform == "darwin":
            run("otool", "-L", binary)
        else:
            result = subprocess.check_output(["ldd", binary], text=True)
            print(result)
            assert "not found" not in result


def build():
    print(sys.version, platform.platform(), platform.machine(), platform.processor(), flush=True)
    expected = "arm64" if os.environ["TARGET_OS"] == "macos-15" else "x86_64"
    assert platform.machine().lower().replace("amd64", "x86_64") == expected
    WORK.mkdir()
    eigen()
    for project in (*BASE, "models", None):
        source = ROOT / "packages" / project if project else ROOT
        if INTEL_MAC:
            run("uv", "build", "--python", sys.executable, "--out-dir", DIST, source)
        else:
            run(sys.executable, "-m", "build", "--outdir", DIST, source)
    wheels = sorted(DIST.glob("*.whl"))
    assert len(wheels) == len(list(DIST.glob("*.tar.gz"))) == 6
    for wheel in wheels:
        print(wheel.name, hashlib.sha256(wheel.read_bytes()).hexdigest())
    audit_models()


def check_default_blas(python):
    # No project wheels in the reference environment. Keep CPU dispatch at
    # its default for both processes; these results never replace fixtures.
    directory = WORK / "reference"
    venv.create(directory, with_pip=True)
    oracle = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run(oracle, "-I", "-m", "pip", "install", "--only-binary=:all:", "numpy==2.5.5",
        "pandas==3.1.2", "scipy==1.18.1", "statsmodels==0.15.0", "coreforecast==0.0.20",
        "utilsforecast==0.2.17")
    records = WORK / "reference.json"
    run(oracle, "-I", ".github/scripts/reference.py", records)
    run(python, "-I", ".github/scripts/compare.py", records)


def test(full):
    name = "full" if full else "base"
    directory = WORK / name
    venv.create(directory, with_pip=not INTEL_MAC)
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    wheels = [w for w in sorted(DIST.glob("*.whl"))
              if full or not w.name.startswith("batchforecast_models-")]
    assert len(wheels) == (6 if full else 5)
    if INTEL_MAC:
        # Use the same pinned versions, but the OpenBLAS wheels, not Accelerate.
        if full:
            math = WORK / "math"
            if not math.exists():
                run(sys.executable, "-m", "pip", "download", "--only-binary=:all:",
                    "--no-deps", "--platform", "macosx_10_15_x86_64", "--dest", math,
                    "numpy==2.5.5", "scipy==1.18.1")
            selected = list(math.glob("*.whl"))
            assert len(selected) == 2
            print("Intel Mac OpenBLAS:", [w.name for w in selected], flush=True)
            wheels.extend(selected)
        run("uv", "pip", "install", "--only-binary", ":all:", "--python", python,
            *wheels, "pytest==9.2.0")
        run("uv", "pip", "check", "--python", python)
    else:
        pip = [python, "-I", "-m", "pip"]
        run(*pip, "install", "--only-binary=:all:", *wheels, "pytest==9.2.0")
        run(*pip, "check")
    run(python, "-I", "-c", """
import importlib.util, pathlib, sys, batchforecast
assert pathlib.Path(batchforecast.__file__).is_relative_to(sys.prefix)
full = sys.argv[1] == "full"
assert (importlib.util.find_spec("batchforecast_models") is not None) == full
if full:
    for model in ("ets", "arima", "theta"):
        assert importlib.util.find_spec("batchforecast_models." + model) is not None
""", name)
    if INTEL_MAC and full:
        # Match the Intel Mac OpenBLAS reference even on newer CPUs.
        run(python, "-I", "-c", """
from numpy._core._multiarray_umath import __cpu_features__ as features
assert features["SSE42"], "Intel Mac reference requires SSE4.2"
""")
        os.environ["OPENBLAS_CORETYPE"] = "Nehalem"
        print("Intel Mac static ARIMA regression: OPENBLAS_CORETYPE=Nehalem", flush=True)
    if sys.platform in ("linux", "win32") and full:
        check_default_blas(python)
        # Pin the BLAS microkernel only in the static regression processes.
        # Never force an instruction set on hardware that lacks it.
        run(python, "-I", "-c", """
from numpy._core._multiarray_umath import __cpu_features__ as features
assert features["AVX2"] and features["FMA3"], "Static x64 fixture needs AVX2/FMA3"
""")
        os.environ["OPENBLAS_CORETYPE"] = "Haswell"
        print("Static ARIMA regression: OPENBLAS_CORETYPE=Haswell", flush=True)
    tests = ["tests", *(f"packages/{m}/tests" for m in BASE),
             *(f"packages/models/tests/{m}" for m in (MODELS if full else ()))]
    report = WORK / f"{name}.xml"
    run(python, "-IB", "-m", "pytest", "-q", "-rfEs", "--junitxml", report, "--import-mode=importlib",
        "-p", "no:cacheprovider", "-o", "pythonpath=", *tests)
    suite, = ET.parse(report).iter("testsuite")
    count, skips = int(suite.get("tests")), int(suite.get("skipped"))
    if full and skips:
        raise RuntimeError("Unexpected skip with batchforecast-models installed")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        print(f"- {name}: {count - skips} passed, {skips} skipped", file=summary)
    for script in ("examples/first.py", "examples/updates.py"):
        run(python, "-I", script)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    elif sys.argv[1] == "test":
        failed = []
        for full in (True, False):
            label = "full" if full else "base"
            print("::group::Test", label, flush=True)
            try:
                test(full)
            except subprocess.CalledProcessError:
                failed.append(label)
            finally:
                os.environ.pop("OPENBLAS_CORETYPE", None)
                print("::endgroup::", flush=True)
        if failed:
            sys.exit(f"Failed environments: {failed}")
    else:
        sys.exit("Expected build or test")
