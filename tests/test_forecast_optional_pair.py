"""Dual-model integration tests when batchforecast-models is installed."""

from pathlib import Path
from runpy import run_path
from importlib.util import find_spec
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

if find_spec("batchforecast_models") is None:
    pytest.skip("requires batchforecast-models", allow_module_level=True)

from batchforecast.models import AutoARIMA, AutoETS, SeasonalNaive
from batchforecast.pro import ForecastError, Forecaster
from batchforecast_models import arima as batchforecast_arima
from batchforecast_models import ets as batchforecast_ets

_ARIMA_64 = {
    "mean": [52.800023466695976, 46.95777525279453, 50.06085300917273, 48.178438521616016],
    "lo-80": [51.415060886410735, 45.572812672509286, 48.67589042888749, 46.793475941330776],
    "hi-80": [54.184986046981216, 48.34273783307977, 51.44581558945797, 49.563401101901256],
}
_platform = run_path(str(Path(__file__).resolve().parents[1] / "packages/models/tests/arima/platform_refs.py"))
if _platform["run"] is not None:
    _ARIMA_64 = _platform["native"](64)
_ETS_64 = {
    "mean": [52.616531393800834, 47.250450451725534, 50.06196987109878, 48.082632078482966],
    "lo-80": [51.24090037580427, 45.87481939849159, 48.68633873876584, 46.70700080569402],
    "hi-80": [53.992162411797395, 48.62608150495948, 51.43760100343172, 49.45826335127191],
}


def _reference_df() -> pd.DataFrame:
    t = np.arange(64)
    y = (
        40
        + t * 0.15
        + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
        + np.random.default_rng(17).normal(size=len(t))
    )
    return pd.DataFrame({"unique_id": ["S1"] * 64, "ds": np.arange(1, 65), "y": y})


def test_dual_optional_models_forecaster_and_selection():
    df = _reference_df()
    fc = Forecaster(models=[SeasonalNaive(4), AutoARIMA(4), AutoETS(4)], freq=1)
    assert list(fc.models) == ["SeasonalNaive", "AutoARIMA", "AutoETS"]

    with pytest.raises(ForecastError) as dup:
        Forecaster(models=[AutoARIMA(4), AutoETS(4), AutoARIMA(7)], freq=1)
    assert dup.value.code == "invalid_option"

    res = fc.select(df, h=4, windows=2, step=4, levels=[95, 80])
    bt = fc.backtest(df, h=4, windows=2, step=4, levels=[95, 80])
    fut = fc.forecast(df, h=4, levels=[95, 80])

    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(fut.candidates, res.candidates)

    for model_name, ref in (("AutoARIMA", _ARIMA_64), ("AutoETS", _ETS_64)):
        sub = res.candidates.loc[res.candidates["model"] == model_name]
        assert np.allclose(sub["forecast"].to_numpy(), ref["mean"], atol=1e-6, rtol=0.0)
        assert np.allclose(sub["lower_80"].to_numpy(), ref["lo-80"], atol=1e-6, rtol=0.0)
        assert np.allclose(sub["upper_80"].to_numpy(), ref["hi-80"], atol=1e-6, rtol=0.0)


def test_session_tracks_both_optional_packages(monkeypatch):
    df = _reference_df()
    calls = []
    real_fits = {}
    for pkg in (batchforecast_arima, batchforecast_ets):
        fit = pkg.fit_and_forecast
        real_fits[pkg.__name__] = fit

        def spy(*args, _func=fit, _name=pkg.__name__, **kwargs):
            calls.append(_name)
            return _func(*args, **kwargs)

        monkeypatch.setattr(pkg, "fit_and_forecast", spy)

    session = Forecaster(
        models={"arima": AutoARIMA(4), "ets": AutoETS(4)},
        freq=1,
    ).session(h=2, windows=1, levels=[80])
    first = session.update(df)
    assert first.failures == ()
    assert calls == ["batchforecast_models.arima", "batchforecast_models.ets"] * 2

    calls.clear()
    second = session.update(df.iloc[::-1])
    assert second.failures == ()
    assert calls == []

    with monkeypatch.context() as ctx:
        ctx.setattr(batchforecast_ets, "fit_and_forecast", real_fits["batchforecast_models.ets"])
        with pytest.raises(RuntimeError, match=r"implementation changed at batchforecast_models\.ets\.fit_and_forecast"):
            session.update(df)

    with monkeypatch.context() as ctx:
        ctx.setattr(batchforecast_arima, "fit_and_forecast", real_fits["batchforecast_models.arima"])
        with pytest.raises(RuntimeError, match=r"implementation changed at batchforecast_models\.arima\.fit_and_forecast"):
            session.update(df)


@pytest.mark.parametrize(
    "first_pkg,second_pkg",
    [
        ("batchforecast_models.arima", "batchforecast_models.ets"),
        ("batchforecast_models.ets", "batchforecast_models.arima"),
    ],
)
def test_dual_optional_models_both_load_orders(first_pkg, second_pkg):
    code = f"""
import numpy as np
import pandas as pd
import {first_pkg}
import {second_pkg}
from batchforecast.models import AutoARIMA, AutoETS
from batchforecast.pro import Forecaster

t = np.arange(64)
y = (
    40
    + t * 0.15
    + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
    + np.random.default_rng(17).normal(size=len(t))
)
df = pd.DataFrame({{"unique_id": ["S1"] * 64, "ds": np.arange(1, 65), "y": y}})
res = Forecaster(models={{"arima": AutoARIMA(4), "ets": AutoETS(4)}}, freq=1).select(
    df, h=4, windows=2, step=4, levels=[95, 80],
)
for model_name, mean, lo, hi in (
    ("arima", {_ARIMA_64["mean"]!r}, {_ARIMA_64["lo-80"]!r}, {_ARIMA_64["hi-80"]!r}),
    ("ets", {_ETS_64["mean"]!r}, {_ETS_64["lo-80"]!r}, {_ETS_64["hi-80"]!r}),
):
    sub = res.candidates.loc[res.candidates["model"] == model_name]
    assert np.allclose(sub["forecast"].to_numpy(), mean, atol=1e-6, rtol=0.0)
    assert np.allclose(sub["lower_80"].to_numpy(), lo, atol=1e-6, rtol=0.0)
    assert np.allclose(sub["upper_80"].to_numpy(), hi, atol=1e-6, rtol=0.0)
print("DUAL_LOAD_ORDER_OK", {first_pkg!r}, {second_pkg!r})
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "DUAL_LOAD_ORDER_OK" in proc.stdout


def test_session_scopes_binding_checks_to_selected_model_subpackages(monkeypatch):
    import batchforecast_models
    from batchforecast_models import theta as batchforecast_theta

    df = _reference_df()

    # ETS-only session ignores loading or replacing arima / theta, but catches ets changes.
    ets_session = Forecaster(models={"ets": AutoETS(4)}, freq=1).session(h=2, windows=1, levels=[80])
    assert ets_session.update(df).failures == ()

    with monkeypatch.context() as ctx:
        real_arima_fit = batchforecast_arima.fit_and_forecast
        real_theta_fit = batchforecast_theta.fit_and_forecast
        ctx.setattr(batchforecast_arima, "fit_and_forecast", lambda *a, **kw: real_arima_fit(*a, **kw))
        ctx.setattr(batchforecast_theta, "fit_and_forecast", lambda *a, **kw: real_theta_fit(*a, **kw))
        ctx.setattr(batchforecast_models, "arima", batchforecast_theta)
        ctx.setitem(sys.modules, "batchforecast_models.arima", batchforecast_theta)
        assert ets_session.update(df).failures == ()

    with monkeypatch.context() as ctx:
        ctx.setattr(batchforecast_models, "ets", batchforecast_arima)
        with pytest.raises(RuntimeError, match=r"implementation changed at batchforecast_models\.ets"):
            ets_session.update(df)

    with monkeypatch.context() as ctx:
        import batchforecast_models.ets._kernel.ets as ets_kernel

        real_etsforecast = ets_kernel.etsforecast
        ctx.setattr(ets_kernel, "etsforecast", lambda *a, **kw: real_etsforecast(*a, **kw))
        with pytest.raises(RuntimeError, match=r"implementation changed at batchforecast_models\.ets\._kernel\.ets\.etsforecast"):
            ets_session.update(df)

    # First-time lazy import of an unselected sibling subpackage in a fresh process must not trip the session.
    code = """
import sys
import numpy as np
import pandas as pd
from batchforecast.models import AutoETS
from batchforecast.pro import Forecaster

assert "batchforecast_models.arima" not in sys.modules
assert "batchforecast_models.theta" not in sys.modules
t = np.arange(64)
y = 40 + t * 0.15 + np.array([3.0, -2.0, 1.0, -2.0])[t % 4] + np.random.default_rng(17).normal(size=len(t))
df = pd.DataFrame({"unique_id": ["S1"] * 64, "ds": np.arange(1, 65), "y": y})
sess = Forecaster(models={"ets": AutoETS(4)}, freq=1).session(h=2, windows=1, levels=[80])
assert sess.update(df).failures == ()
import batchforecast_models.arima
import batchforecast_models.theta
assert sess.update(df).failures == ()
print("UNSELECTED_LOAD_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "UNSELECTED_LOAD_OK" in proc.stdout
