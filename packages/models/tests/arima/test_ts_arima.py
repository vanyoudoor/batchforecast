from pathlib import Path
from runpy import run_path
import numpy as np
import pytest

from batchforecast_models.arima import AutoARIMA, fit_and_forecast, forecast_series


def _reference_series() -> np.ndarray:
    t = np.arange(64)
    return (
        40
        + t * 0.15
        + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
        + np.random.default_rng(17).normal(size=len(t))
    )


def test_auto_arima_matches_pinned_three_reference_runs():
    refs = [
        {
            "n": 56,
            "model": "ARIMA(0,0,0)(0,1,1)[4] with drift",
            "aicc": 170.50360564513426,
            "mean": [51.3653020401239, 46.00372152829028, 48.914227648128715, 46.97390212369846],
            "lo-80": [49.91468710568498, 44.55310659385136, 47.4636127136898, 45.52328718925954],
            "lo-95": [49.14677794528734, 43.78519743345372, 46.695703553292155, 44.7553780288619],
            "hi-80": [52.81591697456282, 47.454336462729195, 50.36484258256763, 48.424517058137376],
            "hi-95": [53.58382613496046, 48.22224562312684, 51.132751742965276, 49.19242621853502],
        },
        {
            "n": 60,
            "model": "ARIMA(0,0,0)(0,1,1)[4] with drift",
            "aicc": 180.16241922844907,
            "mean": [52.081586360156265, 46.53403869808431, 49.398534196665494, 47.52654585882889],
            "lo-80": [50.665039319728, 45.117491657656046, 47.98198715623723, 46.109998818400626],
            "lo-95": [49.9151646130404, 44.36761695096845, 47.23211244954963, 45.36012411171303],
            "hi-80": [53.49813340058453, 47.95058573851257, 50.81508123709376, 48.94309289925715],
            "hi-95": [54.24800810727213, 48.70046044520017, 51.56495594378136, 49.69296760594475],
        },
        {
            "n": 64,
            "model": "ARIMA(0,0,0)(0,1,1)[4] with drift",
            "aicc": 189.09457818706463,
            "mean": [52.800023466695976, 46.95777525279453, 50.06085300917273, 48.178438521616016],
            "lo-80": [51.415060886410735, 45.572812672509286, 48.67589042888749, 46.793475941330776],
            "lo-95": [50.681905982955705, 44.839657769054256, 47.94273552543246, 46.060321037875745],
            "hi-80": [54.184986046981216, 48.34273783307977, 51.44581558945797, 49.563401101901256],
            "hi-95": [54.918140950436246, 49.0758927365348, 52.178970492913, 50.29655600535629],
        },
    ]

    platform_refs = run_path(str(Path(__file__).with_name("platform_refs.py")))
    if platform_refs["run"] is not None:
        for ref in refs:
            ref.update(platform_refs["native"](ref["n"]))

    y = _reference_series()
    spec = AutoARIMA(season_length=4)

    for ref in refs:
        sub = y[: ref["n"]].copy()
        sub.flags.writeable = False
        res = fit_and_forecast(sub, spec, h=4, levels=[95, 80])

        assert res.model == ref["model"]
        assert (res.order.p, res.order.d, res.order.q) == (0, 0, 0)
        assert (res.order.P, res.order.D, res.order.Q, res.order.m) == (0, 1, 1, 4)
        assert res.has_drift is True
        assert res.aicc == pytest.approx(ref["aicc"], abs=1e-6)
        assert np.allclose(res.mean, ref["mean"], atol=1e-6, rtol=0.0)
        assert not res.mean.flags.writeable

        assert res.levels == (80, 95)
        for lv in (80, 95):
            assert np.allclose(res.lower[lv], ref[f"lo-{lv}"], atol=1e-6, rtol=0.0)
            assert np.allclose(res.upper[lv], ref[f"hi-{lv}"], atol=1e-6, rtol=0.0)
            assert not res.lower[lv].flags.writeable
            assert not res.upper[lv].flags.writeable
        assert np.all(res.lower[95] < res.lower[80])
        assert np.all(res.lower[80] < res.mean)
        assert np.all(res.mean < res.upper[80])
        assert np.all(res.upper[80] < res.upper[95])


def test_constant_series_and_invalid_inputs():
    spec = AutoARIMA(season_length=4)
    out = forecast_series([5.0, 5.0, 5.0, 5.0, 5.0, 5.0], spec, h=3)
    assert out.dtype == np.float64
    assert np.allclose(out, [5.0, 5.0, 5.0])

    const_res = fit_and_forecast([5.0] * 12, AutoARIMA(), h=2, levels=[95, 80])
    assert const_res.levels == (80, 95)
    for lv in (80, 95):
        assert np.allclose(const_res.lower[lv], [5.0, 5.0], atol=1e-12, rtol=0.0)
        assert np.allclose(const_res.upper[lv], [5.0, 5.0], atol=1e-12, rtol=0.0)

    no_levels = fit_and_forecast([5.0] * 12, AutoARIMA(), h=2)
    assert no_levels.levels == ()
    assert len(no_levels.lower) == 0
    assert len(no_levels.upper) == 0

    with pytest.raises(ValueError, match="finite"):
        forecast_series([1.0, np.nan, 3.0], spec, h=2)
    with pytest.raises(ValueError, match="positive integer"):
        AutoARIMA(season_length=0)
    for bad in ([], [80, 80], [0], [100], [80.5], [True], "80"):
        with pytest.raises(ValueError):
            fit_and_forecast([5.0] * 12, AutoARIMA(), h=2, levels=bad)


def test_integer_options_reject_durations():
    spec = AutoARIMA(np.uint64(2))
    assert type(spec.season_length) is int and spec.season_length == 2
    for bad in (True, 0, np.timedelta64(2, "ns"), np.timedelta64(2, "D"), np.timedelta64("NaT", "ns")):
        with pytest.raises(ValueError) as error:
            AutoARIMA(bad)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "season_length"}
        with pytest.raises(ValueError, match="h must"):
            forecast_series([1, 2], spec, h=bad)
        with pytest.raises(ValueError, match="level"):
            fit_and_forecast([1, 2], spec, h=1, levels=[bad])
