"""Dual-model integration tests when both batchforecast-ets and batchforecast-arima are installed."""

from pathlib import Path
from runpy import run_path
from importlib.util import find_spec
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

if find_spec("batchforecast_arima") is None or find_spec("batchforecast_ets") is None:
    pytest.skip("requires both batchforecast-arima and batchforecast-ets", allow_module_level=True)

from batchforecast import (
    AutoARIMA,
    AutoETS,
    Forecaster,
    ForecastError,
    SeasonalNaive,
    SelectForecastSession,
    backtest,
    forecast,
    select_forecast,
)
import batchforecast_arima
import batchforecast_ets

_ARIMA_64 = {
    "mean": [52.800023466695976, 46.95777525279453, 50.06085300917273, 48.178438521616016],
    "lo-80": [51.415060886410735, 45.572812672509286, 48.67589042888749, 46.793475941330776],
    "hi-80": [54.184986046981216, 48.34273783307977, 51.44581558945797, 49.563401101901256],
}
_platform = run_path(str(Path(__file__).resolve().parents[1] / "packages/ts_arima/tests/platform_refs.py"))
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

    models = {"snaive": SeasonalNaive(4), "arima": AutoARIMA(4), "ets": AutoETS(4)}
    res = select_forecast(df, models=models, freq=1, h=4, n_windows=2, step_size=4, levels=[95, 80])
    bt = backtest(df, models=models, freq=1, h=4, n_windows=2, step_size=4, levels=[95, 80])
    fut = forecast(df, models=models, freq=1, h=4, levels=[95, 80])

    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(bt.history_intervals, res.history_intervals)
    pd.testing.assert_frame_equal(fut.future, res.future)
    pd.testing.assert_frame_equal(fut.future_intervals, res.future_intervals)

    for col, ref in (("arima", _ARIMA_64), ("ets", _ETS_64)):
        assert np.allclose(res.future[col].to_numpy(), ref["mean"], atol=1e-6, rtol=0.0)
        iv = res.future_intervals.loc[
            (res.future_intervals["model"] == col) & (res.future_intervals["level"] == 80)
        ]
        assert np.allclose(iv["lower"].to_numpy(), ref["lo-80"], atol=1e-6, rtol=0.0)
        assert np.allclose(iv["upper"].to_numpy(), ref["hi-80"], atol=1e-6, rtol=0.0)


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

    session = SelectForecastSession(
        models={"arima": AutoARIMA(4), "ets": AutoETS(4)},
        freq=1, h=2, n_windows=1, levels=[80],
    )
    first = session.update(df)
    assert first.failures == ()
    assert calls == ["batchforecast_arima", "batchforecast_ets"] * 2

    calls.clear()
    second = session.update(df.iloc[::-1])
    assert second.failures == ()
    assert calls == []

    # Replacing either package's binding must invalidate the session.
    with monkeypatch.context() as ctx:
        ctx.setattr(batchforecast_ets, "fit_and_forecast", real_fits["batchforecast_ets"])
        with pytest.raises(RuntimeError, match="implementation changed at batchforecast_ets.fit_and_forecast"):
            session.update(df)

    with monkeypatch.context() as ctx:
        ctx.setattr(batchforecast_arima, "fit_and_forecast", real_fits["batchforecast_arima"])
        with pytest.raises(RuntimeError, match="implementation changed at batchforecast_arima.fit_and_forecast"):
            session.update(df)


@pytest.mark.parametrize(
    "first_pkg,second_pkg",
    [
        ("batchforecast_arima", "batchforecast_ets"),
        ("batchforecast_ets", "batchforecast_arima"),
    ],
)
def test_dual_optional_models_both_load_orders(first_pkg, second_pkg):
    code = f"""
import numpy as np
import pandas as pd
import {first_pkg}
import {second_pkg}
from batchforecast import AutoARIMA, AutoETS, select_forecast

t = np.arange(64)
y = (
    40
    + t * 0.15
    + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
    + np.random.default_rng(17).normal(size=len(t))
)
df = pd.DataFrame({{"unique_id": ["S1"] * 64, "ds": np.arange(1, 65), "y": y}})
res = select_forecast(
    df,
    models={{"arima": AutoARIMA(4), "ets": AutoETS(4)}},
    freq=1, h=4, n_windows=2, step_size=4, levels=[95, 80],
)
assert np.allclose(res.future["arima"].to_numpy(), {_ARIMA_64["mean"]!r}, atol=1e-6, rtol=0.0)
assert np.allclose(res.future["ets"].to_numpy(), {_ETS_64["mean"]!r}, atol=1e-6, rtol=0.0)
for col, lo, hi in (
    ("arima", {_ARIMA_64["lo-80"]!r}, {_ARIMA_64["hi-80"]!r}),
    ("ets", {_ETS_64["lo-80"]!r}, {_ETS_64["hi-80"]!r}),
):
    iv = res.future_intervals.loc[
        (res.future_intervals["model"] == col) & (res.future_intervals["level"] == 80)
    ]
    assert np.allclose(iv["lower"].to_numpy(), lo, atol=1e-6, rtol=0.0)
    assert np.allclose(iv["upper"].to_numpy(), hi, atol=1e-6, rtol=0.0)
print("DUAL_LOAD_ORDER_OK", {first_pkg!r}, {second_pkg!r})
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "DUAL_LOAD_ORDER_OK" in proc.stdout
