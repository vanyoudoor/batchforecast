"""Check installed ARIMA under the host's default BLAS, against the separate oracle."""
import json
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np
from batchforecast_models.arima import AutoARIMA, ArimaOrder, fit_and_forecast


def verify(y, ref):
    p, q, P, Q, m, d, D = ref["arma"]
    assert m == (1 if len(y) == 160 else 4)
    result = fit_and_forecast(y, AutoARIMA(m), 4, levels=[1, 80, 95, 99])
    assert result.order == ArimaOrder(p, d, q, P, D, Q, m), (ref, result.order)
    assert result.has_drift == (m == 4) and not result.has_intercept
    np.testing.assert_allclose(result.aicc, ref["aicc"], atol=1e-6, rtol=0)
    point = np.asarray(ref["mean"])
    np.testing.assert_allclose(result.mean, point, atol=1e-6, rtol=0)
    for level in (1, 80, 95, 99):
        width = NormalDist().inv_cdf(.5 + level / 200) * np.asarray(ref["se"])
        np.testing.assert_allclose(result.lower[level], point - width, atol=1e-6, rtol=0)
        np.testing.assert_allclose(result.upper[level], point + width, atol=1e-6, rtol=0)
    print("Verified default BLAS:", len(y), result.model, result.aicc)


if __name__ == "__main__":
    records = json.loads(Path(sys.argv[1]).read_text())
    assert [r["n"] for r in records] == [56, 58, 60, 62, 64, 160]
    t = np.arange(64)
    series = 40 + t * .15 + np.array([3., -2., 1., -2.])[t % 4] + np.random.default_rng(17).normal(size=64)
    for ref in records[:-1]:
        verify(series[:ref["n"]], ref)
    y = np.random.default_rng(17).normal(size=160)
    for i in range(1, len(y)):
        y[i] += .8 * y[i - 1]
    verify(y, records[-1])
