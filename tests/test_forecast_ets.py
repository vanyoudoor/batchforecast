"""Integration tests for optional batchforecast-models (AutoETS) wiring."""

from importlib.util import find_spec
import sys
import types

import numpy as np
import pandas as pd
import pytest

if find_spec("batchforecast_models") is None:
    pytest.skip("batchforecast-models not installed", allow_module_level=True)

from batchforecast.models import AutoETS, SeasonalNaive
from batchforecast.pro import ForecastError, Forecaster
from batchforecast_models import ets as batchforecast_ets

_D_REFS = {
    "ets_56": {
        "mean": [51.649489589425635, 45.99382941481756, 48.90338280850636, 46.687263957402344],
        "lo-95": [49.04463185632648, 43.674205674515164, 46.437020030503476, 44.33266672042005],
        "lo-80": [49.94626466682198, 44.47710897540777, 47.29071486956346, 45.147675577675166],
        "hi-80": [53.35271451202929, 47.51054985422735, 50.516050747449256, 48.22685233712952],
        "hi-95": [54.25434732252479, 48.31345315511996, 51.36974558650924, 49.04186119438464],
    },
    "ets_60": {
        "mean": [52.30606189094835, 46.505704786312656, 49.43435709371542, 47.25291768029896],
        "lo-95": [49.75244962045054, 44.23526931292046, 47.02094227660026, 44.94600053607282],
        "lo-80": [50.636344575291474, 45.02114682588841, 47.85630996551358, 45.744505637483556],
        "hi-80": [53.975779206605225, 47.9902627467369, 51.01240422191726, 48.76132972311436],
        "hi-95": [54.85967416144616, 48.77614025970485, 51.84777191083058, 49.55983482452509],
    },
    "ets_64": {
        "mean": [52.616531393800834, 47.250450451725534, 50.06196987109878, 48.082632078482966],
        "lo-95": [50.5126853030322, 45.14660430706597, 47.95812360546775, 45.978785598043004],
        "lo-80": [51.24090037580427, 45.87481939849159, 48.68633873876584, 46.70700080569402],
        "hi-80": [53.992162411797395, 48.62608150495948, 51.43760100343172, 49.45826335127191],
        "hi-95": [54.72037748456947, 49.3542965963851, 52.165816136729816, 50.18647855892293],
    },
}

_E_ETS_REF = {
    "mean": [52.616531393800834, 47.250450451725534],
    "lo-80": [51.83176172417094, 46.41321912216346],
    "lo-20": [52.18058013115759, 46.72037445763295],
    "lo-1": [52.27895646901976, 47.231055290486516],
    "hi-1": [52.95410631858191, 47.26984561296455],
    "hi-20": [53.05248265644408, 47.78052644581812],
    "hi-80": [53.40130106343073, 48.08768178128761],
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


def test_select_with_auto_ets_and_seasonal_naive():
    df = _reference_df()
    fc = Forecaster(models={"snaive": SeasonalNaive(4), "ets": AutoETS(4)}, freq=1)

    res = fc.select(df, h=4, windows=2, step=4)
    bt = fc.backtest(df, h=4, windows=2, step=4)
    fut = fc.forecast(df, h=4)

    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(bt.scores, res.scores)
    pd.testing.assert_frame_equal(fut.candidates, res.candidates)

    w1 = res.history.loc[(res.history["cutoff"] == 56) & (res.history["model"] == "ets"), "forecast"].to_numpy()
    w2 = res.history.loc[(res.history["cutoff"] == 60) & (res.history["model"] == "ets"), "forecast"].to_numpy()
    f_ets = res.candidates.loc[res.candidates["model"] == "ets", "forecast"].to_numpy()

    assert np.allclose(w1, _D_REFS["ets_56"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(w2, _D_REFS["ets_60"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(f_ets, _D_REFS["ets_64"]["mean"], atol=1e-6, rtol=0.0)

    assert res.scores.loc[res.scores["selected"], "model"].tolist() == ["ets"]
    assert list(res.forecast["model"]) == ["ets"] * 4
    assert np.allclose(res.forecast["forecast"].to_numpy(), f_ets, atol=0.0)


def test_forecaster_accepts_auto_ets_and_standalone_instance(monkeypatch):
    assert AutoETS is batchforecast_ets.AutoETS
    df = _reference_df()

    fc_list = Forecaster(models=[SeasonalNaive(4), batchforecast_ets.AutoETS(4)], freq=1)
    assert list(fc_list.models) == ["SeasonalNaive", "AutoETS"]
    sel = fc_list.select(df, h=4, windows=2, step=4)
    assert sel.status == "ok"
    assert sel.scores.loc[sel.scores["selected"], "model"].tolist() == ["AutoETS"]
    assert np.allclose(sel.forecast["forecast"].to_numpy(), _D_REFS["ets_64"]["mean"], atol=1e-6, rtol=0.0)

    fc_dict = Forecaster(models={"ets": batchforecast_ets.AutoETS(4)}, freq=1)
    pred = fc_dict.forecast(df, h=4, levels=[80])
    assert np.allclose(pred.candidates["forecast"].to_numpy(), _D_REFS["ets_64"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(pred.candidates["lower_80"].to_numpy(), _D_REFS["ets_64"]["lo-80"], atol=1e-6, rtol=0.0)
    assert np.allclose(pred.candidates["upper_80"].to_numpy(), _D_REFS["ets_64"]["hi-80"], atol=1e-6, rtol=0.0)

    impostor = type("AutoETS", (), {"__module__": "batchforecast_models.ets.models"})()
    with pytest.raises(ForecastError) as info:
        Forecaster(models=[impostor], freq=1)
    assert info.value.code == "invalid_option"
    assert "installed batchforecast-models package" in str(info.value)

    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "batchforecast_models", None)
        ctx.delitem(sys.modules, "batchforecast_models.arima", raising=False)
        with pytest.raises(ImportError, match=r"batchforecast\[models\]"):
            from batchforecast.models import AutoARIMA  # noqa: F401


def test_auto_ets_native_intervals_reselect_per_window(monkeypatch):
    df = _reference_df()
    fc = Forecaster(models={"snaive": SeasonalNaive(4), "ets": AutoETS(4)}, freq=1)
    baseline_res = fc.select(df, h=4, windows=2, step=4)

    calls = []
    real_fit_and_forecast = batchforecast_ets.fit_and_forecast

    def spy_fit_and_forecast(y, spec, h, *, levels=None):
        out = real_fit_and_forecast(y, spec, h, levels=levels)
        calls.append((len(y), levels, out.components))
        return out

    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", spy_fit_and_forecast)

    res = fc.select(df, h=4, windows=2, step=4, levels=[95, 80])
    assert calls == [
        (56, (80, 95), "MAMN"),
        (60, (80, 95), "MAMN"),
        (64, (80, 95), "AAAN"),
    ]

    bt = fc.backtest(df, h=4, windows=2, step=4, levels=[95, 80])
    fut = fc.forecast(df, h=4, levels=[95, 80])

    pd.testing.assert_frame_equal(res.history[list(baseline_res.history)], baseline_res.history)
    pd.testing.assert_frame_equal(res.scores, baseline_res.scores)
    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(fut.candidates, res.candidates)

    for cutoff, case in ((56, "ets_56"), (60, "ets_60")):
        sub = res.history.loc[(res.history["cutoff"] == cutoff) & (res.history["model"] == "ets")]
        for lv in (80, 95):
            assert np.allclose(sub[f"lower_{lv}"].to_numpy(), _D_REFS[case][f"lo-{lv}"], atol=1e-6, rtol=0.0)
            assert np.allclose(sub[f"upper_{lv}"].to_numpy(), _D_REFS[case][f"hi-{lv}"], atol=1e-6, rtol=0.0)

    for lv in (80, 95):
        assert np.allclose(res.forecast[f"lower_{lv}"].to_numpy(), _D_REFS["ets_64"][f"lo-{lv}"], atol=1e-6, rtol=0.0)
        assert np.allclose(res.forecast[f"upper_{lv}"].to_numpy(), _D_REFS["ets_64"][f"hi-{lv}"], atol=1e-6, rtol=0.0)


def test_auto_ets_fails_on_tiny_history():
    df = pd.DataFrame({"unique_id": "S1", "ds": np.arange(1, 13), "y": np.arange(12.0)})
    fc = Forecaster(models={"ets": AutoETS(4)}, freq=1)
    for data, k, location in [
        (df.iloc[:6], None, dict(stage="native")),
        (df, 2, dict(stage="inner_point", outer_cutoff=12)),
    ]:
        with pytest.raises(ForecastError) as error:
            fc.forecast(data, h=3, levels=[80], calibration_windows=k)
        assert error.value.code == "computation_failed"
        assert error.value.context == dict(entity_id="S1", model="ets", cutoff=6, **location)
        assert isinstance(error.value.__cause__.__cause__, RuntimeError)


def test_auto_ets_calibrated_intervals_match_upstream(monkeypatch):
    df = _reference_df()
    calls = []
    real_pt = batchforecast_ets.forecast_series

    def spy_pt(y, spec, h):
        calls.append(len(y))
        return real_pt(y, spec, h)

    def fail_native(*args, **kwargs):
        raise AssertionError("native interval path must not be called when calibrating")

    monkeypatch.setattr(batchforecast_ets, "forecast_series", spy_pt)
    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", fail_native)

    res = Forecaster(models={"ets": AutoETS(4)}, freq=1).forecast(
        df, h=2, levels=[80, 1, 20], calibration_windows=3,
    )
    assert calls == [64, 58, 60, 62]
    assert np.allclose(res.candidates["forecast"].to_numpy(), _E_ETS_REF["mean"], atol=1e-6, rtol=0.0)
    for lv in (1, 20, 80):
        assert np.allclose(res.candidates[f"lower_{lv}"].to_numpy(), _E_ETS_REF[f"lo-{lv}"], atol=1e-6, rtol=0.0)
        assert np.allclose(res.candidates[f"upper_{lv}"].to_numpy(), _E_ETS_REF[f"hi-{lv}"], atol=1e-6, rtol=0.0)


def test_batch_ets_tiny_history_is_local():
    short = pd.DataFrame(dict(unique_id="A", ds=np.arange(1, 10), y=np.arange(9.0)))
    good = pd.DataFrame(dict(unique_id="B", ds=np.arange(1, 41), y=np.arange(40.0) % 4 + 3.0))
    fc = Forecaster(models={"ets": AutoETS(4)}, freq=1)
    opts = dict(h=3, levels=[80], windows=1)
    batch = fc.select(pd.concat([short, good]), errors="isolate", **opts)
    failure, = batch.failures
    assert (failure.entity_id, failure.code, failure.stage) == ("A", "computation_failed", "native")
    assert failure.context["model"] == "ets" and failure.context["cutoff"] == 6
    strict = fc.select(good, **opts)
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(batch, name), getattr(strict, name), check_exact=True)


def test_batch_does_not_swallow_broken_extension_error(monkeypatch):
    import batchforecast_models.ets.models as ets_models

    def broken_loader():
        raise ImportError("batchforecast_models.ets C++ extension (_lib) is not available")

    monkeypatch.setattr(ets_models, "_load_kernel", broken_loader)
    good = pd.DataFrame(dict(unique_id="B", ds=np.arange(1, 41), y=np.arange(40.0) % 4 + 3.0))
    with pytest.raises(ImportError, match="_lib"):
        Forecaster(models={"ets": AutoETS(4)}, freq=1).select(good, h=3, levels=[80], windows=1, errors="isolate")


def test_session_evicts_ets_failure_and_refits_identical_repair(monkeypatch):
    fits = []
    fit = batchforecast_ets.fit_and_forecast

    def record(y, *args, **kwargs):
        fits.append((float(y[0]), len(y)))
        return fit(y, *args, **kwargs)

    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", record)
    session = Forecaster(
        models={"cycle": SeasonalNaive(2), "ets": AutoETS(4)}, freq=1,
    ).session(h=3, windows=1, levels=[80])
    a = pd.DataFrame(dict(unique_id="A", ds=range(1, 13), y=10.0))
    b = pd.DataFrame(dict(unique_id="B", ds=range(1, 13), y=20.0))
    short = pd.DataFrame(dict(unique_id="B", ds=range(1, 10), y=np.arange(20.0, 29.0)))

    def update(df, ids, expected_fits):
        fits.clear()
        batch = session.update(df.iloc[::-1])
        assert fits == expected_fits
        assert batch.forecast.unique_id.tolist() == [uid for uid in ids for _ in range(3)]
        assert batch.forecast.model.tolist() == ["cycle"] * (3 * len(ids))
        assert batch.forecast.forecast.tolist() == [
            value for uid in ids for value in [10.0 if uid == "A" else 20.0] * 3
        ]
        return batch.failures

    fit_a = [(10.0, 9), (10.0, 12)]
    fit_b = [(20.0, 9), (20.0, 12)]
    both = pd.concat([a, b])
    assert update(both, "AB", fit_a + fit_b) == ()
    failure, = update(pd.concat([a, short]), "A", [(20.0, 6)])
    assert (failure.entity_id, failure.code, failure.stage) == ("B", "computation_failed", "native")
    assert (failure.context["model"], failure.context["cutoff"]) == ("ets", 6)
    assert update(both, "AB", fit_b) == ()
    assert update(b, "B", []) == ()
    assert update(both, "AB", fit_a) == ()


def test_session_detects_batchforecast_ets_implementation_change(monkeypatch):
    df = pd.DataFrame(dict(unique_id="A", ds=range(1, 13), y=10.0))
    session = Forecaster(models={"ets": AutoETS(4)}, freq=1).session(h=2, windows=1, levels=[80])
    assert session.update(df).failures == ()

    real_fit = batchforecast_ets.fit_and_forecast
    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", lambda *a, **kw: real_fit(*a, **kw))
    with pytest.raises(RuntimeError, match=r"implementation changed at batchforecast_models\.ets\.fit_and_forecast"):
        session.update(df)


def test_missing_transitive_dependency_in_batchforecast_ets_is_not_masked(monkeypatch):
    pkg = types.ModuleType("batchforecast_models")
    pkg.__path__ = []
    broken = types.ModuleType("batchforecast_models.ets")

    def _missing_statsmodels(name):
        raise ModuleNotFoundError("No module named 'statsmodels'", name="statsmodels")

    broken.__getattr__ = _missing_statsmodels
    monkeypatch.setitem(sys.modules, "batchforecast_models", pkg)
    monkeypatch.setitem(sys.modules, "batchforecast_models.ets", broken)

    fake_spec = type("AutoETS", (), {"__module__": "batchforecast_models.ets.models"})()
    from batchforecast._models import _resolve_candidate

    with pytest.raises(ModuleNotFoundError, match="statsmodels") as info:
        _resolve_candidate("ets", fake_spec)
    assert info.value.name == "statsmodels"
