"""Zero-refit Selection.reselect parity, isolation, failure, and zero-call tests."""

from copy import copy, deepcopy
from dataclasses import fields
import gc
import weakref

import numpy as np
import pandas as pd
import pytest

from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import ForecastError, Forecaster, Selection, friendly_errors
import batchforecast_baselines
import batchforecast_calibration
import batchforecast_series_plan


def store(y, uid="A", *, ds=None):
    return pd.DataFrame({
        "unique_id": uid,
        "ds": list(range(1, len(y) + 1)) if ds is None else ds,
        "y": np.array(y, dtype=np.float64),
    })


def pair(first="last"):
    models = {"last": Naive(), "cycle": SeasonalNaive(3)}
    ordered = {first: models[first], **models}
    return Forecaster(models=ordered, freq=1)


def assert_same_selection(actual: Selection, expected: Selection) -> None:
    assert isinstance(actual, Selection)
    assert fields(actual) == fields(expected)
    for field in fields(actual):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(right, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right, check_exact=True)
        elif right is None:
            assert left is None
        else:
            assert left == right
    assert repr(actual) == repr(expected)


@pytest.fixture
def zero_guard(monkeypatch):
    """Record every call to forecasting, calibration, and planning routines."""
    calls: list[str] = []
    targets = [
        (batchforecast_baselines, "forecast_series"),
        (batchforecast_baselines, "forecast_with_intervals"),
        (batchforecast_calibration, "calibrate_intervals"),
        (batchforecast_series_plan, "plan_backtest"),
        (batchforecast_series_plan, "plan_future"),
    ]
    for mod, name in targets:
        orig = getattr(mod, name)

        def wrapper(*args, _orig=orig, _name=name, **kwargs):
            calls.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(mod, name, wrapper)
    return calls


@pytest.mark.parametrize("start_unit", ["point", "window_total"])
@pytest.mark.parametrize("start_metric", ["mae", "mse"])
@pytest.mark.parametrize("cal", [None, 2])
def test_reselect_all_combinations_match_cold_with_zero_calls(zero_guard, start_unit, start_metric, cal):
    fc = pair()
    panel = pd.concat([
        store([1, 3, 4, 4, 4], "B"),
        store([0, 6, 4, 3, 3], "A"),
        store([0, 6, 4, 3, 4], "C"),
    ], ignore_index=True)
    if cal is not None:
        panel = pd.concat([
            store([1] * 4, "A"),
            store([2] * 4, "B"),
            store([3] * 4, "C"),
            panel.assign(ds=panel.ds + 4),
        ], ignore_index=True)
    base_opts = dict(h=2, windows=1, levels=[95, 80], calibration_windows=cal)
    r0 = fc.select(panel.iloc[::-1], score_unit=start_unit, metric=start_metric, **base_opts)
    assert zero_guard
    zero_guard.clear()

    r_same = r0.reselect()
    assert zero_guard == []
    assert r_same is not r0
    assert_same_selection(r_same, r0)

    for target_unit in ("point", "window_total"):
        for target_metric in ("mae", "mse"):
            kwargs = {}
            if target_unit != start_unit:
                kwargs["score_unit"] = target_unit
            if target_metric != start_metric:
                kwargs["metric"] = target_metric
            hot = r0.reselect(**kwargs)
            assert zero_guard == []
            cold = fc.select(panel, score_unit=target_unit, metric=target_metric, **base_opts)
            zero_guard.clear()
            assert_same_selection(hot, cold)

    r1 = r0.reselect(score_unit="window_total")
    r2 = r1.reselect(metric="mse")
    r3 = r2.reselect(score_unit="point")
    r4 = r3.reselect(metric="mae")
    assert zero_guard == []
    assert r0._reselect_state is r1._reselect_state is r2._reselect_state is r3._reselect_state is r4._reselect_state
    assert_same_selection(r4, fc.select(panel, score_unit="point", metric="mae", **base_opts))


def test_reselect_tie_order_and_overlap_and_fsum(zero_guard):
    y = [0, 6, 4, 3, 3, 5]
    df = store(y)
    for first in ("last", "cycle"):
        fc = pair(first=first)
        p = fc.select(df, h=2, windows=2, step=1, score_unit="point", metric="mae")
        zero_guard.clear()
        w = p.reselect(score_unit="window_total", metric="mse")
        assert zero_guard == []
        cold = fc.select(df, h=2, windows=2, step=1, score_unit="window_total", metric="mse")
        assert w.overlap and w.scores.n.tolist() == [2, 2]
        assert_same_selection(w, cold)

        tie_df = store([0, 6, 4, 3, 4])
        t0 = fc.select(tie_df, h=2, windows=1, score_unit="point")
        zero_guard.clear()
        t1 = t0.reselect(score_unit="window_total")
        assert zero_guard == []
        assert t1.scores.mae.tolist() == [1.0, 1.0]
        assert t1.summary.model.item() == first
        assert set(t1.forecast.model) == {first}

    fc_fsum = Forecaster(models={"s": SeasonalNaive(3)}, freq=1)
    r_fsum = fc_fsum.select(store([1e16, 1.0, -1e16] * 2), h=3, windows=1, score_unit="point")
    zero_guard.clear()
    r_tot = r_fsum.reselect(score_unit="window_total")
    assert zero_guard == []
    assert r_tot.summary.total.item() == 1.0


def test_reselect_single_model_and_different_backtest_h(zero_guard):
    df = store([0, 6, 4, 3, 3, 5, 7])
    fc_one = Forecaster(models={"only": Naive()}, freq=1)
    r0 = fc_one.select(df, h=2, backtest_h=3, windows=1, metric="mae")
    zero_guard.clear()
    r_mse = r0.reselect(metric="mse")
    assert zero_guard == []
    assert_same_selection(r_mse, fc_one.select(df, h=2, backtest_h=3, windows=1, metric="mse"))

    with pytest.raises(ForecastError) as err:
        r0.reselect(score_unit="window_total")
    assert err.value.code == "invalid_option"
    assert err.value.stage == "options"
    assert err.value.context["parameter"] == "backtest_h"

    r_eq = fc_one.select(df, h=2, backtest_h=2, windows=1, metric="mae")
    zero_guard.clear()
    r_eq_tot = r_eq.reselect(score_unit="window_total")
    assert zero_guard == []
    assert_same_selection(
        r_eq_tot, fc_one.select(df, h=2, backtest_h=2, windows=1, score_unit="window_total")
    )


@pytest.mark.parametrize("freq,unit", [("D", "s"), ("h", "ms"), ("ME", "us"), ("W-MON", "ns")])
def test_reselect_calendar_frequencies_and_dtypes(zero_guard, freq, unit):
    dates = pd.date_range("2024-01-31", periods=6, freq=freq, unit=unit)
    df = pd.concat([
        store([1, 3, 4, 2, 5, 6], "B", ds=dates),
        store([0, 6, 4, 3, 3, 5], "A", ds=dates),
    ], ignore_index=True)
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=freq)
    p = fc.select(df, h=2, windows=2, step=1, levels=[80])
    zero_guard.clear()
    w = p.reselect(score_unit="window_total", metric="mse")
    assert zero_guard == []
    cold = fc.select(df, h=2, windows=2, step=1, levels=[80], score_unit="window_total", metric="mse")
    assert w.history.ds.dtype == np.dtype(f"datetime64[{unit}]")
    assert_same_selection(w, cold)


def test_reselect_int64_extreme_and_string_ids(zero_guard):
    low, high = -(2**63), 2**63 - 1
    df = pd.concat([
        store([0, 6, 4, 3, 3], high),
        store([1, 2, 3, 4, 5], low),
    ], ignore_index=True)
    fc = pair()
    p = fc.select(df, h=2, windows=1)
    zero_guard.clear()
    w = p.reselect(score_unit="window_total")
    assert zero_guard == []
    assert_same_selection(w, fc.select(df, h=2, windows=1, score_unit="window_total"))

    s_df = pd.concat([
        store([0, 6, 4, 3, 3], "001"),
        store([1, 2, 3, 4, 5], "NA"),
    ], ignore_index=True)
    sp = fc.select(s_df, h=2, windows=1)
    zero_guard.clear()
    sw = sp.reselect(score_unit="window_total")
    assert zero_guard == []
    assert_same_selection(sw, fc.select(s_df, h=2, windows=1, score_unit="window_total"))


def test_reselect_partial_and_all_failed_semantics(zero_guard):
    fc = pair()
    good = store([0, 6, 4, 3, 3], "A")
    bad = store([1, 2], "B")
    panel = pd.concat([good, bad], ignore_index=True)

    p = fc.select(panel, h=2, windows=1, errors="isolate", levels=[90])
    assert p.status == "partial" and len(p.failures) == 1
    zero_guard.clear()
    w = p.reselect(score_unit="window_total", metric="mse")
    assert zero_guard == []
    assert w.status == "partial"
    assert_same_selection(
        w, fc.select(panel, h=2, windows=1, errors="isolate", levels=[90], score_unit="window_total", metric="mse")
    )

    all_bad = fc.select(bad, h=2, windows=1, errors="isolate", levels=[90])
    assert all_bad.status == "failed"
    zero_guard.clear()
    all_bad_mse = all_bad.reselect(score_unit="window_total", metric="mse")
    assert zero_guard == []
    assert_same_selection(
        all_bad_mse,
        fc.select(bad, h=2, windows=1, errors="isolate", levels=[90], score_unit="window_total", metric="mse"),
    )

    all_bad_diff = fc.select(bad, h=2, backtest_h=1, windows=1, errors="isolate")
    with pytest.raises(ForecastError) as err:
        all_bad_diff.reselect(score_unit="window_total")
    assert err.value.code == "invalid_option" and err.value.context["parameter"] == "backtest_h"


@pytest.mark.parametrize("case", [
    "actual_total",
    "actual_total_intermediate",
    "prediction_total",
    "score_squared_error_point",
    "score_squared_error_total",
    "score_mse",
])
def test_reselect_overflow_raises_without_silently_dropping(case, zero_guard):
    orig = batchforecast_baselines.forecast_series
    if case in ("actual_total", "actual_total_intermediate", "prediction_total"):
        if case == "actual_total":
            bad_y, h = [0.0, 1e308, 1e308, 0.0, 0.0], 2
            win_pred = [1e308, 1e308]
            stage, model = "actual_total", None
        elif case == "actual_total_intermediate":
            bad_y, h = [0.0, 1e308, 1e308, -1e308, 0.0, 0.0, 0.0], 3
            win_pred = [1e308, 1e308, -1e308]
            stage, model = "actual_total", None
        else:
            bad_y, h = [0.0, 1e308, 0.5e308, 0.0, 0.0], 2
            win_pred = [1e308, 1e308]
            stage, model = "prediction_total", "last"

        expected_cutoff = len(bad_y) - h
        bad_y = [0.0] * expected_cutoff + bad_y[1 : 1 + h]
        ctx_extra = {"cutoff": expected_cutoff}
        fc = Forecaster(models={"last": Naive()}, freq=1)
        panel = pd.concat([
            store(bad_y, "A"),
            store([1.0] * len(bad_y), "B"),
            store([1.0], "C"),
        ], ignore_index=True)

        def initial_preds(y, spec, horizon):
            if y[0] == 0.0 and len(y) == expected_cutoff:
                return np.array(win_pred, dtype=np.float64)
            if y[0] == 0.0 and len(y) == len(bad_y):
                return np.zeros(horizon, dtype=np.float64)
            return orig(y, spec, horizon)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(batchforecast_baselines, "forecast_series", initial_preds)
            r0 = fc.select(panel, h=h, windows=1, errors="isolate", score_unit="point", metric="mae")

        assert r0.status == "partial"
        assert set(r0.summary.unique_id) == {"A", "B"}
        assert [f.entity_id for f in r0.failures] == ["C"]
        to_unit, to_metric = "window_total", "mae"
    else:
        fc = Forecaster(models={"last": Naive()}, freq=1)
        if case == "score_squared_error_point":
            bad_y, h, w = [0.0, 1e155, 0.0], 2, 1
            start_unit, to_unit, to_metric = "point", "point", "mse"
            stage, model, ctx_extra = "score_squared_error", "last", {"cutoff": 1, "target": 2}
        elif case == "score_squared_error_total":
            bad_y, h, w = [0.0, 1e154, 1e154], 2, 1
            start_unit, to_unit, to_metric = "window_total", "window_total", "mse"
            stage, model, ctx_extra = "score_squared_error", "last", {"cutoff": 1}
        else:
            bad_y, h, w = [0.0, 1e154, 1e154], 2, 1
            start_unit, to_unit, to_metric = "point", "point", "mse"
            stage, model, ctx_extra = "score_mse", "last", {}

        panel = pd.concat([
            store(bad_y, "A"),
            store([1.0] * len(bad_y), "B"),
        ], ignore_index=True)
        r0 = fc.select(panel, h=h, windows=w, errors="isolate", score_unit=start_unit, metric="mae")
        assert r0.status == "ok"

    zero_guard.clear()
    with np.errstate(all="raise"), pytest.raises(ForecastError) as info:
        r0.reselect(score_unit=to_unit, metric=to_metric)
    assert zero_guard == []
    err = info.value
    assert (err.code, err.stage) == ("computation_failed", stage)
    assert err.context == {"entity_id": "A", "model": model, "stage": stage, **ctx_extra}
    assert err.__cause__.__cause__ is not None

    if case.startswith("score_"):
        with pytest.raises(ForecastError) as cold_err:
            fc.select(panel, h=h, windows=w, score_unit=to_unit, metric=to_metric)
        assert (cold_err.value.code, cold_err.value.stage) == (err.code, err.stage)
        assert cold_err.value.context == err.context
    assert set(r0.summary.unique_id) == {"A", "B"}


def test_reselect_new_winner_future_total_overflow_and_partial_no_drop(zero_guard):
    fc = pair()
    panel = pd.concat([
        store([0, 6, 4, 3, 3], "A"),
        store([1, 2], "B"),
    ], ignore_index=True)
    orig = batchforecast_baselines.forecast_series

    def inject_loser_overflow(y, spec, h):
        if isinstance(spec, SeasonalNaive) and len(y) == 5:
            return np.array([1e308, 1e308], dtype=np.float64)
        return orig(y, spec, h)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batchforecast_baselines, "forecast_series", inject_loser_overflow)
        p = fc.select(panel, h=2, windows=1, errors="isolate")

    assert p.status == "partial" and p.summary.model.tolist() == ["last"]
    zero_guard.clear()
    with np.errstate(all="raise"), pytest.raises(ForecastError) as info:
        p.reselect(score_unit="window_total")
    assert zero_guard == []
    assert info.value.code == "computation_failed"
    assert info.value.stage == "future_total"
    assert info.value.context == {"entity_id": "A", "model": "cycle", "stage": "future_total", "cutoff": 5}
    assert info.value.__cause__.__cause__ is not None
    assert p.status == "partial" and len(p.summary) == 1 and len(p.failures) == 1


def test_reselect_invalid_options_and_order_and_friendly_errors():
    fc = pair()
    df = store([0, 6, 4, 3, 3])
    r = fc.select(df, h=2, windows=1)

    with pytest.raises(TypeError):
        r.reselect("window_total")  # type: ignore[misc]

    for bad in (None, False, "total", ["point"], np.array(["point"]), 1):
        with pytest.raises(ForecastError) as err:
            r.reselect(score_unit=bad)
        assert err.value.code == "invalid_option" and err.value.stage == "options"
        assert err.value.context["parameter"] == "score_unit"

    for bad in (None, False, "rmse", ["mae"], np.array(["mae"]), 1):
        with pytest.raises(ForecastError) as err:
            r.reselect(metric=bad)
        assert err.value.code == "invalid_option" and err.value.stage == "options"
        assert err.value.context["parameter"] == "metric"

    r_diff = fc.select(df, h=2, backtest_h=1, windows=1)
    with pytest.raises(ForecastError) as err:
        r_diff.reselect(score_unit="bad", metric="bad")
    assert err.value.context["parameter"] == "score_unit"
    with pytest.raises(ForecastError) as err:
        r_diff.reselect(score_unit="window_total", metric="bad")
    assert err.value.context["parameter"] == "metric"
    with pytest.raises(ForecastError) as err:
        r_diff.reselect(score_unit="window_total", metric="mse")
    assert err.value.context["parameter"] == "backtest_h"

    with pytest.raises(SystemExit) as sys_err:
        with friendly_errors():
            r_diff.reselect(score_unit="window_total")
    assert "invalid_option/options" in str(sys_err.value)

    manual = Selection(
        history=r.history, scores=r.scores, metric="mae",
        score_unit="point", backtest_h=2, windows=1, step=1,
        status="ok", failures=(), forecast=r.forecast,
        candidates=r.candidates, summary=r.summary,
    )
    with pytest.raises(RuntimeError, match="reselect is only available"):
        manual.reselect(metric="mse")


def test_reselect_mutation_isolation_and_no_retained_references(zero_guard):
    fc = pair()
    good = store([0, 6, 4, 3, 3], "A")
    bad = store([1, 2], "B")
    panel = pd.concat([good, bad], ignore_index=True)

    fc_ref = weakref.ref(fc)
    df_ref = weakref.ref(panel)
    r0 = fc.select(panel, h=2, windows=1, errors="isolate", levels=[90])
    cold_tot = fc.select(panel, h=2, windows=1, errors="isolate", levels=[90], score_unit="window_total", metric="mse")
    cold_pt = fc.select(panel, h=2, windows=1, errors="isolate", levels=[90], score_unit="point", metric="mae")

    r0.history.iloc[0, 4] = 999999.0
    r0.history["extra"] = -1
    del r0.history["model"]
    r0.history.index.name = "mutated"
    r0.candidates.iloc[0, 4] = -999999.0
    r0.scores.iloc[0, 3] = -1.0
    r0.forecast.iloc[0, 2] = -1.0
    r0.summary.iloc[0, 2] = -1.0
    r0.failures[0].context.clear()

    del fc, panel
    gc.collect()
    assert fc_ref() is None
    assert df_ref() is None

    zero_guard.clear()
    r1 = r0.reselect(score_unit="window_total", metric="mse")
    assert zero_guard == []
    assert_same_selection(r1, cold_tot)

    r1.history.iloc[0, 4] = -12345.0
    r1.candidates.iloc[0, 4] = -54321.0
    r1.failures[0].context["tampered"] = True

    r2 = r1.reselect(score_unit="point", metric="mae")
    r3 = r0.reselect(score_unit="point", metric="mae")
    assert zero_guard == []
    assert_same_selection(r2, cold_pt)
    assert_same_selection(r3, cold_pt)

    assert_same_selection(copy(r2).reselect(score_unit="window_total", metric="mse"), cold_tot)
    assert_same_selection(deepcopy(r2).reselect(score_unit="window_total", metric="mse"), cold_tot)


def test_reselect_from_session_is_independent(zero_guard):
    fc = pair()
    s = fc.session(h=2, windows=1, levels=[80])
    df = store([0, 6, 4, 3, 3], "A")
    r0 = s.update(df)
    assert zero_guard
    zero_guard.clear()

    r_tot = r0.reselect(score_unit="window_total", metric="mse")
    assert zero_guard == []
    cold_tot = fc.select(df, h=2, windows=1, levels=[80], score_unit="window_total", metric="mse")
    assert_same_selection(r_tot, cold_tot)

    state = r0._reselect_state
    for val in (getattr(state, f) for f in ("history", "candidates", "failures")):
        assert val is not s and val is not s._engine

    r_tot.summary.iloc[0, 2] = -1.0
    r_tot.history.iloc[0, 4] = -999.0
    zero_guard.clear()
    r_next = s.update(df)
    assert zero_guard == []
    assert_same_selection(r_next, r0)

    del s
    gc.collect()
    assert_same_selection(r0.reselect(score_unit="window_total", metric="mse"), cold_tot)


def test_reselect_with_optional_auto_ets_and_auto_arima_zero_calls(zero_guard, monkeypatch):
    ets_mod = pytest.importorskip("batchforecast_models.ets")
    arima_mod = pytest.importorskip("batchforecast_models.arima")

    orig_ets = ets_mod.forecast_series
    orig_arima = arima_mod.forecast_series

    def spy_ets(*args, **kwargs):
        zero_guard.append("ets")
        return orig_ets(*args, **kwargs)

    def spy_arima(*args, **kwargs):
        zero_guard.append("arima")
        return orig_arima(*args, **kwargs)

    monkeypatch.setattr(ets_mod, "forecast_series", spy_ets)
    monkeypatch.setattr(arima_mod, "forecast_series", spy_arima)

    y = [10.0 + (i % 4) * 3.0 + 0.2 * i for i in range(28)]
    df = pd.concat([
        store(y, "A"),
        store([v * 0.5 + (i % 3) for i, v in enumerate(y)], "B"),
    ], ignore_index=True)
    fc = Forecaster(models=[ets_mod.AutoETS(4), arima_mod.AutoARIMA(4), WindowAverage(4)], freq=1)
    r0 = fc.select(df, h=4, windows=2, step=4)
    assert "ets" in zero_guard and "arima" in zero_guard
    zero_guard.clear()

    r1 = r0.reselect(score_unit="window_total")
    r2 = r1.reselect(metric="mse")
    assert zero_guard == []
    assert r1.score_unit == "window_total" and r1.metric == "mae"
    assert r2.score_unit == "window_total" and r2.metric == "mse"
    assert r2.scores.n.tolist() == [2] * 6
