"""Integration tests for optional batchforecast-arima (AutoARIMA) wiring."""

from pathlib import Path
from runpy import run_path
from importlib.util import find_spec
import sys
import types

import numpy as np
import pandas as pd
import pytest

if find_spec("batchforecast_arima") is None:
    pytest.skip("batchforecast-arima not installed", allow_module_level=True)

from batchforecast import (
    AutoARIMA,
    Forecaster,
    ForecastError,
    ForecastResult,
    SeasonalNaive,
    SelectForecastSession,
    backtest,
    forecast,
    select_forecast,
    select_forecast_batch,
)
import batchforecast_arima

# Pinned upstream results from the internal validation snapshot
# (docs/reference/c_upstream.jsonl, native_upstream.jsonl, and e_upstream.jsonl).
_C_REFS = {
    "arima_56": {
        "mean": [51.3653020401239, 46.00372152829028, 48.914227648128715, 46.97390212369846],
        "lo-95": [49.14677794528734, 43.78519743345372, 46.695703553292155, 44.7553780288619],
        "lo-80": [49.91468710568498, 44.55310659385136, 47.4636127136898, 45.52328718925954],
        "hi-80": [52.81591697456282, 47.454336462729195, 50.36484258256763, 48.424517058137376],
        "hi-95": [53.58382613496046, 48.22224562312684, 51.132751742965276, 49.19242621853502],
    },
    "arima_60": {
        "mean": [52.081586360156265, 46.53403869808431, 49.398534196665494, 47.52654585882889],
        "lo-95": [49.9151646130404, 44.36761695096845, 47.23211244954963, 45.36012411171303],
        "lo-80": [50.665039319728, 45.117491657656046, 47.98198715623723, 46.109998818400626],
        "hi-80": [53.49813340058453, 47.95058573851257, 50.81508123709376, 48.94309289925715],
        "hi-95": [54.24800810727213, 48.70046044520017, 51.56495594378136, 49.69296760594475],
    },
    "arima_64": {
        "mean": [52.800023466695976, 46.95777525279453, 50.06085300917273, 48.178438521616016],
        "lo-95": [50.681905982955705, 44.839657769054256, 47.94273552543246, 46.060321037875745],
        "lo-80": [51.415060886410735, 45.572812672509286, 48.67589042888749, 46.793475941330776],
        "hi-80": [54.184986046981216, 48.34273783307977, 51.44581558945797, 49.563401101901256],
        "hi-95": [54.918140950436246, 49.0758927365348, 52.178970492913, 50.29655600535629],
    },
}

_E_ARIMA_REF = {
    "mean": [52.800023466695976, 46.95777525279453],
    "lo-80": [51.97327302932772, 46.0922100114608],
    "lo-20": [52.23797301112282, 46.66012581955795],
    "lo-1": [52.374151053367086, 46.73754276450266],
    "hi-1": [53.225895880024865, 47.17800774108639],
    "hi-20": [53.36207392226913, 47.255424686031105],
    "hi-80": [53.62677390406423, 47.82334049412825],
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


_platform = run_path(str(Path(__file__).resolve().parents[1] / "packages/ts_arima/tests/platform_refs.py"))
if _platform["run"] is not None:
    _C_REFS = {f"arima_{n}": _platform["native"](n) for n in (56, 60, 64)}
    _E_ARIMA_REF = _platform["calibrated"](_reference_df()["y"].to_numpy())


def test_select_forecast_with_auto_arima_and_seasonal_naive():
    df = _reference_df()
    models = {
        "snaive": SeasonalNaive(season_length=4),
        "arima": AutoARIMA(season_length=4),
    }

    res = select_forecast(df, models=models, freq=1, h=4, n_windows=2, step_size=4)
    bt = backtest(df, models=models, freq=1, h=4, n_windows=2, step_size=4)
    fut = forecast(df, models=models, freq=1, h=4)

    assert isinstance(fut, pd.DataFrame)
    assert bt.history_intervals is None
    assert res.history_intervals is None
    assert res.future_intervals is None
    assert res.selected_intervals is None

    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(bt.scores, res.scores)
    pd.testing.assert_frame_equal(fut, res.future)

    w1 = res.history.loc[res.history["cutoff"] == 56, "arima"].to_numpy()
    w2 = res.history.loc[res.history["cutoff"] == 60, "arima"].to_numpy()
    f_arima = res.future["arima"].to_numpy()

    assert np.allclose(w1, _C_REFS["arima_56"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(w2, _C_REFS["arima_60"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(f_arima, _C_REFS["arima_64"]["mean"], atol=1e-6, rtol=0.0)

    winner = res.scores.loc[res.scores["selected"], "model"].tolist()
    assert winner == ["arima"]
    assert list(res.selected["model"]) == ["arima"] * 4
    assert np.allclose(res.selected["y_hat"].to_numpy(), f_arima, atol=0.0)


def test_forecaster_accepts_auto_arima_and_standalone_instance(monkeypatch):
    assert AutoARIMA is batchforecast_arima.AutoARIMA
    df = _reference_df()

    fc_list = Forecaster(models=[SeasonalNaive(4), batchforecast_arima.AutoARIMA(4)], freq=1)
    assert list(fc_list.models) == ["SeasonalNaive", "AutoARIMA"]
    sel = fc_list.select_forecast(df, h=4, n_windows=2, step_size=4)
    assert sel.status == "ok"
    assert sel.scores.loc[sel.scores["selected"], "model"].tolist() == ["AutoARIMA"]
    assert np.allclose(sel.points["y_hat"].to_numpy(), _C_REFS["arima_64"]["mean"], atol=1e-6, rtol=0.0)

    with pytest.raises(ForecastError) as dup_info:
        Forecaster(models=[AutoARIMA(4), AutoARIMA(7)], freq=1)
    assert dup_info.value.code == "invalid_option"
    assert "duplicate" in str(dup_info.value).lower()

    fc_dict = Forecaster(models={"arima": batchforecast_arima.AutoARIMA(4)}, freq=1)
    pred = fc_dict.forecast(df, h=4, levels=[80])
    assert pred.mode == "single"
    assert np.allclose(pred.points["y_hat"].to_numpy(), _C_REFS["arima_64"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(pred.intervals["lower"].to_numpy(), _C_REFS["arima_64"]["lo-80"], atol=1e-6, rtol=0.0)
    assert np.allclose(pred.intervals["upper"].to_numpy(), _C_REFS["arima_64"]["hi-80"], atol=1e-6, rtol=0.0)

    # Reject impostor claiming __module__ == batchforecast_arima.models even when installed.
    impostor = type("AutoARIMA", (), {"__module__": "batchforecast_arima.models"})()
    with pytest.raises(ForecastError) as info:
        Forecaster(models=[impostor], freq=1)
    assert info.value.code == "invalid_option"
    assert "installed batchforecast-arima package" in str(info.value)

    # When batchforecast-ets is absent, importing AutoETS points to batchforecast[ets].
    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "batchforecast_ets", None)
        with pytest.raises(ImportError, match=r"batchforecast\[ets\]"):
            from batchforecast import AutoETS


def test_auto_arima_and_seasonal_naive_native_intervals_reuse_single_fit(monkeypatch):
    df = _reference_df()
    models = {
        "snaive": SeasonalNaive(season_length=4),
        "arima": AutoARIMA(season_length=4),
    }

    baseline_res = select_forecast(df, models=models, freq=1, h=4, n_windows=2, step_size=4)

    calls = []
    real_fit_and_forecast = batchforecast_arima.fit_and_forecast

    def spy_fit_and_forecast(y, spec, h, *, levels=None):
        calls.append((len(y), levels))
        return real_fit_and_forecast(y, spec, h, levels=levels)

    monkeypatch.setattr(batchforecast_arima, "fit_and_forecast", spy_fit_and_forecast)

    res = select_forecast(
        df, models=models, freq=1, h=4, n_windows=2, step_size=4, levels=[95, 80]
    )
    assert calls == [(56, (80, 95)), (60, (80, 95)), (64, (80, 95))]

    bt = backtest(df, models=models, freq=1, h=4, n_windows=2, step_size=4, levels=[95, 80])
    fut = forecast(df, models=models, freq=1, h=4, levels=[95, 80])
    assert isinstance(fut, ForecastResult)

    pd.testing.assert_frame_equal(res.history, baseline_res.history)
    pd.testing.assert_frame_equal(res.scores, baseline_res.scores)
    pd.testing.assert_frame_equal(res.future, baseline_res.future)
    pd.testing.assert_frame_equal(res.selected, baseline_res.selected)

    pd.testing.assert_frame_equal(bt.history_intervals, res.history_intervals)
    pd.testing.assert_frame_equal(fut.future, res.future)
    pd.testing.assert_frame_equal(fut.future_intervals, res.future_intervals)

    expected_cols = ["unique_id", "cutoff", "ds", "step", "model", "level", "lower", "upper"]
    assert list(res.history_intervals.columns) == expected_cols
    assert list(res.future_intervals.columns) == expected_cols
    assert list(res.selected_intervals.columns) == expected_cols
    assert len(res.history_intervals) == 8 * 2 * 2
    assert len(res.future_intervals) == 4 * 2 * 2
    assert len(res.selected_intervals) == 4 * 2

    for cutoff, case in ((56, "arima_56"), (60, "arima_60")):
        for lv in (80, 95):
            sub = res.history_intervals.loc[
                (res.history_intervals["cutoff"] == cutoff)
                & (res.history_intervals["model"] == "arima")
                & (res.history_intervals["level"] == lv)
            ]
            assert np.allclose(sub["lower"].to_numpy(), _C_REFS[case][f"lo-{lv}"], atol=1e-6, rtol=0.0)
            assert np.allclose(sub["upper"].to_numpy(), _C_REFS[case][f"hi-{lv}"], atol=1e-6, rtol=0.0)

    arima_fut_iv = res.future_intervals.loc[
        res.future_intervals["model"] == "arima"
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(res.selected_intervals, arima_fut_iv)
    assert list(res.selected_intervals["cutoff"].unique()) == [64]
    for lv in (80, 95):
        sub = res.selected_intervals.loc[res.selected_intervals["level"] == lv]
        assert np.allclose(sub["lower"].to_numpy(), _C_REFS["arima_64"][f"lo-{lv}"], atol=1e-6, rtol=0.0)
        assert np.allclose(sub["upper"].to_numpy(), _C_REFS["arima_64"][f"hi-{lv}"], atol=1e-6, rtol=0.0)


def test_auto_arima_calibrated_intervals_match_upstream(monkeypatch):
    df = _reference_df()
    calls = []
    real_pt = batchforecast_arima.forecast_series

    def spy_pt(y, spec, h):
        calls.append(len(y))
        return real_pt(y, spec, h)

    def fail_native(*args, **kwargs):
        raise AssertionError("native interval path must not be called when calibrating")

    monkeypatch.setattr(batchforecast_arima, "forecast_series", spy_pt)
    monkeypatch.setattr(batchforecast_arima, "fit_and_forecast", fail_native)

    res = forecast(
        df,
        models={"arima": AutoARIMA(season_length=4)},
        freq=1,
        h=2,
        levels=[80, 1, 20],
        calibration_windows=3,
    )
    assert isinstance(res, ForecastResult)
    assert calls == [64, 58, 60, 62]
    assert np.allclose(res.future["arima"].to_numpy(), _E_ARIMA_REF["mean"], atol=1e-6, rtol=0.0)
    for lv in (1, 20, 80):
        sub = res.future_intervals.loc[res.future_intervals["level"] == lv]
        assert np.allclose(sub["lower"].to_numpy(), _E_ARIMA_REF[f"lo-{lv}"], atol=1e-6, rtol=0.0)
        assert np.allclose(sub["upper"].to_numpy(), _E_ARIMA_REF[f"hi-{lv}"], atol=1e-6, rtol=0.0)


def test_auto_arima_overflow_failure_is_structured_and_isolated():
    bad = pd.DataFrame(dict(unique_id="A", ds=np.arange(1, 13), y=[1e200, -1e200] * 6))
    good = pd.DataFrame(dict(unique_id="B", ds=np.arange(1, 41), y=np.arange(40.0) % 4 + 3.0))
    models = {"arima": AutoARIMA(1)}

    with np.errstate(over="ignore"), pytest.raises(RuntimeError) as error:
        forecast(bad.iloc[:10], models=models, freq=1, h=2, levels=[80])
    assert error.value.code == "computation_failed"
    assert error.value.context == dict(entity_id="A", model="arima", cutoff=10, stage="native")
    assert isinstance(error.value.__cause__, RuntimeError)

    with np.errstate(over="ignore"), pytest.raises(RuntimeError) as point_error:
        forecast(bad, models=models, freq=1, h=2, levels=[80], calibration_windows=2)
    assert point_error.value.code == "computation_failed"
    assert point_error.value.context == dict(entity_id="A", model="arima", cutoff=12, stage="point")
    assert isinstance(point_error.value.__cause__, RuntimeError)

    # Also verify an inner calibration window failure reports stage='inner_point'.
    cal_df = pd.DataFrame(dict(unique_id="A", ds=np.arange(1, 13), y=np.full(12, 10.0)))
    cal_err = RuntimeError("AutoARIMA fit/forecast failed: simulated inner failure")
    cal_err.__cause__ = ValueError("simulated inner failure")
    real_pt = batchforecast_arima.forecast_series

    def _fail_inner(y, spec, h):
        if len(y) == 8:
            raise cal_err
        return real_pt(y, spec, h)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batchforecast_arima, "forecast_series", _fail_inner)
        with pytest.raises(RuntimeError) as cal_error:
            forecast(cal_df, models=models, freq=1, h=2, levels=[80], calibration_windows=2)
    assert cal_error.value.code == "computation_failed"
    assert cal_error.value.context == dict(
        entity_id="A", model="arima", cutoff=8, stage="inner_point", outer_cutoff=12
    )
    assert cal_error.value.__cause__ is cal_err

    opts = dict(models=models, freq=1, h=2, levels=[80], n_windows=1)
    with np.errstate(over="ignore"):
        batch = select_forecast_batch(pd.concat([bad.iloc[:12], good]), **opts)
    failure, = batch.failures
    assert (failure.entity_id, failure.code, failure.stage) == ("A", "computation_failed", "native")
    assert failure.context["model"] == "arima" and failure.context["cutoff"] == 10
    strict = select_forecast(good, **opts)
    for name, table in vars(strict).items():
        pd.testing.assert_frame_equal(getattr(batch.success, name), table, check_exact=True)


def test_batch_does_not_swallow_broken_arima_extension_error(monkeypatch):
    import batchforecast_arima.models as arima_models

    def broken_loader():
        raise ImportError("batchforecast_arima C++ extension (_lib) is not available")

    monkeypatch.setattr(arima_models, "_load_kernel", broken_loader)
    good = pd.DataFrame(dict(unique_id="B", ds=np.arange(1, 41), y=np.arange(40.0) % 4 + 3.0))
    with pytest.raises(ImportError, match="_lib"):
        select_forecast_batch(good, models={"arima": AutoARIMA(4)}, freq=1, h=3, levels=[80], n_windows=1)


def test_session_evicts_arima_failure_and_refits_identical_repair(monkeypatch):
    fits = []
    fit = batchforecast_arima.fit_and_forecast

    def record(y, *args, **kwargs):
        fits.append((float(y[0]), len(y)))
        return fit(y, *args, **kwargs)

    monkeypatch.setattr(batchforecast_arima, "fit_and_forecast", record)
    session = SelectForecastSession(
        models={"cycle": SeasonalNaive(2), "arima": AutoARIMA(1)},
        freq=1, h=2, n_windows=1, levels=[80],
    )
    a = pd.DataFrame(dict(unique_id="A", ds=range(1, 13), y=10.0))
    b = pd.DataFrame(dict(unique_id="B", ds=range(1, 13), y=20.0))
    bad_b = pd.DataFrame(dict(unique_id="B", ds=range(1, 13), y=[1e200, -1e200] * 6))

    def update(df, ids, expected_fits):
        fits.clear()
        with np.errstate(over="ignore"):
            batch = session.update(df.iloc[::-1])
        assert fits == expected_fits
        for name, rows in dict(
            history=2, scores=2, future=2, selected=2,
            history_intervals=4, future_intervals=4, selected_intervals=2,
        ).items():
            table = getattr(batch.success, name)
            assert table.unique_id.tolist() == [uid for uid in ids for _ in range(rows)]
        assert batch.success.selected.model.tolist() == ["cycle"] * (2 * len(ids))
        assert batch.success.selected.y_hat.tolist() == [
            value for uid in ids for value in [10.0 if uid == "A" else 20.0] * 2
        ]
        return batch.failures

    fit_a = [(10.0, 10), (10.0, 12)]
    fit_b = [(20.0, 10), (20.0, 12)]
    both = pd.concat([a, b])
    assert update(both, "AB", fit_a + fit_b) == ()
    failure, = update(pd.concat([a, bad_b]), "A", [(1e200, 10)])
    assert (failure.entity_id, failure.code, failure.stage) == ("B", "computation_failed", "native")
    assert (failure.context["model"], failure.context["cutoff"]) == ("arima", 10)
    assert update(both, "AB", fit_b) == ()
    assert update(b, "B", []) == ()
    assert update(both, "AB", fit_a) == ()


def test_session_detects_batchforecast_arima_implementation_change(monkeypatch):
    df = pd.DataFrame(dict(unique_id="A", ds=range(1, 13), y=10.0))
    session = SelectForecastSession(
        models={"arima": AutoARIMA(1)}, freq=1, h=2, n_windows=1, levels=[80]
    )
    assert session.update(df).failures == ()

    real_fit = batchforecast_arima.fit_and_forecast
    monkeypatch.setattr(batchforecast_arima, "fit_and_forecast", lambda *a, **kw: real_fit(*a, **kw))
    with pytest.raises(RuntimeError, match="implementation changed at batchforecast_arima.fit_and_forecast"):
        session.update(df)


def test_missing_transitive_dependency_in_batchforecast_arima_is_not_masked(monkeypatch):
    broken = types.ModuleType("batchforecast_arima")

    def _missing_coreforecast(name):
        raise ModuleNotFoundError("No module named 'coreforecast'", name="coreforecast")

    broken.__getattr__ = _missing_coreforecast
    monkeypatch.setitem(sys.modules, "batchforecast_arima", broken)

    fake_spec = type("AutoARIMA", (), {"__module__": "batchforecast_arima.models"})()
    from batchforecast._models import _resolve_candidate

    with pytest.raises(ModuleNotFoundError, match="coreforecast") as info:
        _resolve_candidate("arima", fake_spec)
    assert info.value.name == "coreforecast"
