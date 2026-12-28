"""Integration tests for optional batchforecast-ets (AutoETS) wiring."""

from importlib.util import find_spec
import sys
import types

import numpy as np
import pandas as pd
import pytest

if find_spec("batchforecast_ets") is None:
    pytest.skip("batchforecast-ets not installed", allow_module_level=True)

from batchforecast import (
    AutoETS,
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
import batchforecast_ets

# Pinned upstream results from the internal validation snapshot
# (docs/reference/d_upstream.jsonl and docs/reference/e_upstream.jsonl).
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


def test_select_forecast_with_auto_ets_and_seasonal_naive():
    df = _reference_df()
    models = {
        "snaive": SeasonalNaive(season_length=4),
        "ets": AutoETS(season_length=4),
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

    w1 = res.history.loc[res.history["cutoff"] == 56, "ets"].to_numpy()
    w2 = res.history.loc[res.history["cutoff"] == 60, "ets"].to_numpy()
    f_ets = res.future["ets"].to_numpy()

    assert np.allclose(w1, _D_REFS["ets_56"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(w2, _D_REFS["ets_60"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(f_ets, _D_REFS["ets_64"]["mean"], atol=1e-6, rtol=0.0)

    winner = res.scores.loc[res.scores["selected"], "model"].tolist()
    assert winner == ["ets"]
    assert list(res.selected["model"]) == ["ets"] * 4
    assert np.allclose(res.selected["y_hat"].to_numpy(), f_ets, atol=0.0)


def test_forecaster_accepts_auto_ets_and_standalone_instance(monkeypatch):
    assert AutoETS is batchforecast_ets.AutoETS
    df = _reference_df()

    fc_list = Forecaster(models=[SeasonalNaive(4), batchforecast_ets.AutoETS(4)], freq=1)
    assert list(fc_list.models) == ["SeasonalNaive", "AutoETS"]
    sel = fc_list.select_forecast(df, h=4, n_windows=2, step_size=4)
    assert sel.status == "ok"
    assert sel.scores.loc[sel.scores["selected"], "model"].tolist() == ["AutoETS"]
    assert np.allclose(sel.points["y_hat"].to_numpy(), _D_REFS["ets_64"]["mean"], atol=1e-6, rtol=0.0)

    fc_dict = Forecaster(models={"ets": batchforecast_ets.AutoETS(4)}, freq=1)
    pred = fc_dict.forecast(df, h=4, levels=[80])
    assert pred.mode == "single"
    assert np.allclose(pred.points["y_hat"].to_numpy(), _D_REFS["ets_64"]["mean"], atol=1e-6, rtol=0.0)
    assert np.allclose(pred.intervals["lower"].to_numpy(), _D_REFS["ets_64"]["lo-80"], atol=1e-6, rtol=0.0)
    assert np.allclose(pred.intervals["upper"].to_numpy(), _D_REFS["ets_64"]["hi-80"], atol=1e-6, rtol=0.0)

    # Reject impostor claiming __module__ == batchforecast_ets.models even when installed.
    impostor = type("AutoETS", (), {"__module__": "batchforecast_ets.models"})()
    with pytest.raises(ForecastError) as info:
        Forecaster(models=[impostor], freq=1)
    assert info.value.code == "invalid_option"
    assert "installed batchforecast-ets package" in str(info.value)

    # When batchforecast-arima is absent, importing AutoARIMA points to batchforecast[arima].
    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "batchforecast_arima", None)
        with pytest.raises(ImportError, match=r"batchforecast\[arima\]"):
            from batchforecast import AutoARIMA


def test_auto_ets_and_seasonal_naive_native_intervals_reselect_per_window(monkeypatch):
    df = _reference_df()
    models = {
        "snaive": SeasonalNaive(season_length=4),
        "ets": AutoETS(season_length=4),
    }

    baseline_res = select_forecast(df, models=models, freq=1, h=4, n_windows=2, step_size=4)

    calls = []
    real_fit_and_forecast = batchforecast_ets.fit_and_forecast

    def spy_fit_and_forecast(y, spec, h, *, levels=None):
        out = real_fit_and_forecast(y, spec, h, levels=levels)
        calls.append((len(y), levels, out.components))
        return out

    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", spy_fit_and_forecast)

    res = select_forecast(
        df, models=models, freq=1, h=4, n_windows=2, step_size=4, levels=[95, 80]
    )
    assert calls == [
        (56, (80, 95), "MAMN"),
        (60, (80, 95), "MAMN"),
        (64, (80, 95), "AAAN"),
    ]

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

    for cutoff, case in ((56, "ets_56"), (60, "ets_60")):
        for lv in (80, 95):
            sub = res.history_intervals.loc[
                (res.history_intervals["cutoff"] == cutoff)
                & (res.history_intervals["model"] == "ets")
                & (res.history_intervals["level"] == lv)
            ]
            assert np.allclose(sub["lower"].to_numpy(), _D_REFS[case][f"lo-{lv}"], atol=1e-6, rtol=0.0)
            assert np.allclose(sub["upper"].to_numpy(), _D_REFS[case][f"hi-{lv}"], atol=1e-6, rtol=0.0)

    ets_fut_iv = res.future_intervals.loc[res.future_intervals["model"] == "ets"].reset_index(drop=True)
    pd.testing.assert_frame_equal(res.selected_intervals, ets_fut_iv)
    assert list(res.selected_intervals["cutoff"].unique()) == [64]
    for lv in (80, 95):
        sub = res.selected_intervals.loc[res.selected_intervals["level"] == lv]
        assert np.allclose(sub["lower"].to_numpy(), _D_REFS["ets_64"][f"lo-{lv}"], atol=1e-6, rtol=0.0)
        assert np.allclose(sub["upper"].to_numpy(), _D_REFS["ets_64"][f"hi-{lv}"], atol=1e-6, rtol=0.0)


def test_auto_ets_fails_on_tiny_history():
    df = pd.DataFrame({"unique_id": "S1", "ds": np.arange(1, 13), "y": np.arange(12.0)})
    models = {"ets": AutoETS(season_length=4)}
    for data, k, location in [
        (df.iloc[:6], None, dict(stage="native")),
        (df, 2, dict(stage="inner_point", outer_cutoff=12)),
    ]:
        with pytest.raises(RuntimeError) as error:
            forecast(data, models=models, freq=1, h=3, levels=[80], calibration_windows=k)
        assert error.value.code == "computation_failed"
        assert error.value.context == dict(entity_id="S1", model="ets", cutoff=6, **location)
        assert isinstance(error.value.__cause__, RuntimeError)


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

    res = forecast(
        df,
        models={"ets": AutoETS(season_length=4)},
        freq=1,
        h=2,
        levels=[80, 1, 20],
        calibration_windows=3,
    )
    assert isinstance(res, ForecastResult)
    assert calls == [64, 58, 60, 62]
    assert np.allclose(res.future["ets"].to_numpy(), _E_ETS_REF["mean"], atol=1e-6, rtol=0.0)
    for lv in (1, 20, 80):
        sub = res.future_intervals.loc[res.future_intervals["level"] == lv]
        assert np.allclose(sub["lower"].to_numpy(), _E_ETS_REF[f"lo-{lv}"], atol=1e-6, rtol=0.0)
        assert np.allclose(sub["upper"].to_numpy(), _E_ETS_REF[f"hi-{lv}"], atol=1e-6, rtol=0.0)


def test_batch_ets_tiny_history_is_local():
    short = pd.DataFrame(dict(unique_id="A", ds=np.arange(1, 10), y=np.arange(9.0)))
    good = pd.DataFrame(dict(unique_id="B", ds=np.arange(1, 41), y=np.arange(40.0) % 4 + 3.0))
    opts = dict(models={"ets": AutoETS(4)}, freq=1, h=3, levels=[80], n_windows=1)
    batch = select_forecast_batch(pd.concat([short, good]), **opts)
    assert len(batch.failures) == 1, batch.failures
    failure, = batch.failures
    assert (failure.entity_id, failure.code, failure.stage) == ("A", "computation_failed", "native")
    assert failure.context["model"] == "ets" and failure.context["cutoff"] == 6
    strict = select_forecast(good, **opts)
    for name, table in vars(strict).items():
        pd.testing.assert_frame_equal(getattr(batch.success, name), table, check_exact=True)


def test_batch_does_not_swallow_broken_extension_error(monkeypatch):
    import batchforecast_ets.models as ets_models

    def broken_loader():
        raise ImportError("batchforecast_ets C++ extension (_lib) is not available")

    monkeypatch.setattr(ets_models, "_load_kernel", broken_loader)
    good = pd.DataFrame(dict(unique_id="B", ds=np.arange(1, 41), y=np.arange(40.0) % 4 + 3.0))
    with pytest.raises(ImportError, match="_lib"):
        select_forecast_batch(good, models={"ets": AutoETS(4)}, freq=1, h=3, levels=[80], n_windows=1)


def test_session_evicts_ets_failure_and_refits_identical_repair(monkeypatch):
    fits = []
    fit = batchforecast_ets.fit_and_forecast

    def record(y, *args, **kwargs):
        fits.append((float(y[0]), len(y)))
        return fit(y, *args, **kwargs)

    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", record)
    session = SelectForecastSession(
        models={"cycle": SeasonalNaive(2), "ets": AutoETS(4)},
        freq=1, h=3, n_windows=1, levels=[80],
    )
    a = pd.DataFrame(dict(unique_id="A", ds=range(1, 13), y=10.0))
    b = pd.DataFrame(dict(unique_id="B", ds=range(1, 13), y=20.0))
    short = pd.DataFrame(dict(unique_id="B", ds=range(1, 10), y=np.arange(20.0, 29.0)))

    def update(df, ids, expected_fits):
        fits.clear()
        batch = session.update(df.iloc[::-1])
        assert fits == expected_fits
        for name, rows in dict(
            history=3, scores=2, future=3, selected=3,
            history_intervals=6, future_intervals=6, selected_intervals=3,
        ).items():
            table = getattr(batch.success, name)
            assert table.unique_id.tolist() == [uid for uid in ids for _ in range(rows)]
        assert batch.success.selected.model.tolist() == ["cycle"] * (3 * len(ids))
        assert batch.success.selected.y_hat.tolist() == [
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
    session = SelectForecastSession(
        models={"ets": AutoETS(4)}, freq=1, h=2, n_windows=1, levels=[80]
    )
    assert session.update(df).failures == ()

    real_fit = batchforecast_ets.fit_and_forecast
    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", lambda *a, **kw: real_fit(*a, **kw))
    with pytest.raises(RuntimeError, match="implementation changed at batchforecast_ets.fit_and_forecast"):
        session.update(df)


def test_missing_transitive_dependency_in_batchforecast_ets_is_not_masked(monkeypatch):
    broken = types.ModuleType("batchforecast_ets")

    def _missing_statsmodels(name):
        raise ModuleNotFoundError("No module named 'statsmodels'", name="statsmodels")

    broken.__getattr__ = _missing_statsmodels
    monkeypatch.setitem(sys.modules, "batchforecast_ets", broken)

    # Calling _resolve_candidate with a batchforecast_ets-module spec must propagate
    # the real missing transitive dependency instead of returning None.
    fake_spec = type("AutoETS", (), {"__module__": "batchforecast_ets.models"})()
    from batchforecast._models import _resolve_candidate

    with pytest.raises(ModuleNotFoundError, match="statsmodels") as info:
        _resolve_candidate("ets", fake_spec)
    assert info.value.name == "statsmodels"
