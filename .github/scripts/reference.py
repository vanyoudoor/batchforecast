"""Reproduce platform references without importing BatchForecast or its code."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import zipfile

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

REV = "16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d"
SHA = "16b6a4e5e3808ac6f17aa0230c6ae767cfdd0435894743465bf6c17e419eb166"
# Native extensions only, from StatsForecast 2.1.1 cp312-314 on PyPI.
WHEELS = {
    "a7eb73dd44a31c7a117297216a77083c3bafdcd5a97308f64a91f7a6b25b7ea3",
    "e02982a9ad2d869450db35f5a531be5785ea89fa31e5be7f7af191540c018fe5",
    "fce69a9ba74adf4ad8b3a48071dae9e50bc8313a30380ad20bc723e31cd6f58c",
    "b00906992bba9c1ac779bf414801ad7f6df59754a1ab12c2869b1bc04de2cd0a",
    "20a08e87dbec02dcdd05842655e70c4d8ba7ee82e168354a51da699a8cf337f5",
    "964e7e6b1ae471972321519caaed6f758e7a841e2f001a1b51ee26ef7cbfb5bc",
    "3e160795172f33371d1a5976e817fa7d48c1a2e6aed956a672bb867e95504429",
    "3275a96605ef687a5be73af8423a8499240db54f7c6c173a28c259faf4e99176",
}


def prepare(root):
    archive = root / "source.tar.gz"
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--proto", "=https", "-o", archive,
                    f"https://codeload.github.com/Nixtla/statsforecast/tar.gz/{REV}"], check=True)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == SHA
    package = root / "oracle"
    package.mkdir()
    with tarfile.open(archive) as src:
        for name in ("arima.py", "distributions.py", "mstl.py", "utils.py"):
            file = src.extractfile(f"statsforecast-{REV}/python/statsforecast/{name}")
            (package / name).write_bytes(file.read())
    subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                    "-d", root, "statsforecast==2.1.1"], check=True)
    wheel, = root.glob("*.whl")
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() in WHEELS
    with zipfile.ZipFile(wheel) as z:
        name, = [n for n in z.namelist() if n.startswith("statsforecast/_lib.")
                 and n.endswith((".so", ".pyd"))]
        (package / Path(name).name).write_bytes(z.read(name))
        for path in z.namelist():
            if ".libs/" in path or ".dylibs/" in path:
                z.extract(path, root)
    sys.path.insert(0, str(root))


def check(y, seasonal):
    from oracle.arima import auto_arima_f, forecast_arima
    fit = auto_arima_f(y, period=4 if seasonal else 1, approximation=False)
    pred = forecast_arima(fit, h=4, level=[80, 95])
    c = fit["coef"]
    print("ORDER", len(y), fit["arma"], c, flush=True)
    if seasonal:
        assert fit["arma"] == (0, 0, 0, 1, 4, 0, 1)
        model = ARIMA(y, order=(0, 0, 0), seasonal_order=(0, 1, 1, 4), trend="t")
        params = [c["drift"], c["sma1"], fit["sigma2"]]
    else:
        # Independently filter the order actually selected by the upstream
        # optimizer. This probe does not decide the package's test assertions.
        p, q, P, Q, m, d, D = fit["arma"]
        assert (P, Q, m, d, D) == (0, 0, 1, 1, 0)
        assert len(c) == p + q
        model = ARIMA(y, order=(p, d, q))
        params = [c[f"ar{i+1}"] for i in range(p)]
        params.extend(c[f"ma{i+1}"] for i in range(q))
        params.append(fit["sigma2"])
    filtered = model.filter(params).get_forecast(4)
    mean = np.asarray(pred["mean"])
    se = (np.asarray(pred["upper"]["95%"]) - mean) / 1.959963984540054
    record = dict(n=len(y), aicc=float(fit["aicc"]), params=list(map(float, params)),
                  mean=mean.tolist(), se=se.tolist(), arma=list(map(int, fit["arma"])))
    print("REFERENCE", json.dumps(record), flush=True)
    np.testing.assert_allclose(mean, filtered.predicted_mean, rtol=0, atol=1e-6)
    np.testing.assert_allclose(se, filtered.se_mean, rtol=0, atol=1e-6)
    return record


if __name__ == "__main__":
    prepare(Path(tempfile.mkdtemp()))
    t = np.arange(64)
    series = 40 + t * 0.15 + np.array([3., -2., 1., -2.])[t % 4] + np.random.default_rng(17).normal(size=64)
    records = [check(series[:n].copy(), True) for n in (56, 58, 60, 62, 64)]
    y = np.random.default_rng(17).normal(size=160)
    for i in range(1, len(y)):
        y[i] += .8 * y[i - 1]
    records.append(check(y, False))
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(json.dumps(records, allow_nan=False))
