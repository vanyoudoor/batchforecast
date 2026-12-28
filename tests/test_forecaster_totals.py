"""Window samples, adoption, and isolation through installed public entry points."""

from dataclasses import fields
import inspect

import numpy as np
import pandas as pd
import pytest

import batchforecast
from batchforecast import Forecaster, ForecastError, Naive, SeasonalNaive
import batchforecast_baselines
import batchforecast_eval


TOTAL = "window_total"


def store(y, key="A"):
    return pd.DataFrame(dict(unique_id=key, ds=range(1, len(y)+1), y=np.array(y, dtype=float)))


def pair():
    return Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1)


def same(result, cold):
    for field in fields(result):
        left, right = getattr(result, field.name), getattr(cold, field.name)
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right, check_exact=True)
        else:
            assert left == right


@pytest.fixture
def calls(monkeypatch):
    paths = []
    point = batchforecast_baselines.forecast_series

    def count(y, spec, h):
        paths.append((y.tolist(), h))
        return point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", count)
    return paths


@pytest.mark.parametrize("metric,loss", [("mae", [2., 1.]), ("mse", [4., 2.])])
def test_overlap_origin_keys_prefixes_and_samples(monkeypatch, calls, metric, loss):
    y = [0, 6, 4, 3, 3, 5]
    df = store(y).iloc[::-1]
    evaluate = batchforecast_eval.evaluate_and_select
    seen = []

    def record(keys, actuals, pairs, **kwargs):
        seen.append((keys, actuals, pairs))
        return evaluate(keys, actuals, pairs, **kwargs)

    monkeypatch.setattr(batchforecast_eval, "evaluate_and_select", record)
    fc = pair()
    plan = dict(h=2, n_windows=2, metric=metric, score_unit=TOTAL)
    b = fc.backtest(df, **plan)
    r = fc.select_forecast(df, **plan)
    assert seen == [([3, 4], [6., 8.], {"last": [(3, 8.), (4, 6.)],
                                       "cycle": [(3, 6.), (4, 10.)]})]*2
    assert calls == [(y[:n], 2) for n in [3, 4, 3, 4, 6] for _ in range(2)]
    for obj in (b, r):
        assert obj.overlap and (obj.score_unit, obj.backtest_h, obj.n_windows, obj.step_size) == (TOTAL, 2, 2, 1)
        assert "window_total n=2 span=2 step=1 overlap=True" in repr(obj)
        assert obj.history.ds.tolist() == [4, 5, 5, 6]
        assert obj.scores.n.tolist() == [2, 2]
        assert obj.scores[metric].tolist() == loss
        assert obj.scores.selected.tolist() == [False, True]
    assert r.summary.to_dict("records") == [dict(unique_id="A", model="cycle", total=6.)]
    assert r.points.y_hat.tolist() == [3., 3.]


@pytest.mark.parametrize("cal", [None, 2])
def test_reversal_point_and_interval_source(cal):
    fc = pair()
    x = pd.concat([store([1, 3, 4, 4, 4], "B"), store([0, 6, 4, 3, 3])])
    if cal:
        x = pd.concat([x.assign(ds=x.ds + 4), store([1]*4), store([2]*4, "B")])
    opts = dict(h=2, n_windows=1, levels=[90, 80], calibration_windows=cal)
    p = fc.select_forecast(x, **opts)
    w = fc.select_forecast(x, score_unit=TOTAL, **opts)
    assert p.score_unit == "point" and p.scores.n.tolist() == [2]*4
    assert not w.overlap and w.scores.n.tolist() == [1]*4
    assert p.summary.model.tolist() == ["last", "last"]
    assert p.summary.total.tolist() == [6., 8.]
    assert w.summary.model.tolist() == ["cycle", "last"]
    assert w.summary.unique_id.tolist() == ["A", "B"]
    assert w.summary.total.tolist() == [7., 8.]
    for name in ("history", "history_intervals", "future", "future_intervals"):
        pd.testing.assert_frame_equal(getattr(p, name), getattr(w, name), check_exact=True)
    assert w.points.model.tolist() == ["cycle"]*2 + ["last"]*2
    assert w.points.y_hat.tolist() == [4., 3., 4., 4.]
    bounds = w.future_intervals
    wanted = bounds[((bounds.unique_id == "A") & (bounds.model == "cycle")) |
                    ((bounds.unique_id == "B") & (bounds.model == "last"))]
    assert len(w.intervals) == 8
    pd.testing.assert_frame_equal(w.intervals, wanted.reset_index(drop=True), check_exact=True)


def test_switch_session_and_detach(calls):
    x = store([0, 6, 4, 3, 3])
    fc = pair()
    opts = dict(h=2, n_windows=1)
    p = fc.session(**opts)
    w = fc.session(score_unit=TOTAL, **opts)
    assert p.update(x).summary.total.item() == 6.
    result = w.update(x)
    assert len(calls) == 8
    result.summary.loc[0, "total"] = -1.
    result.points.iloc[0, 0] = "oops"
    a, b = w.update(x.iloc[::-1]), p.update(x)
    assert len(calls) == 8 and a.summary.total.item() == 7.
    same(a, fc.select_forecast(x, errors="isolate", score_unit=TOTAL, **opts))
    same(b, fc.select_forecast(x, errors="isolate", **opts))


@pytest.mark.parametrize("first", ["last", "cycle"])
def test_exact_tie_order(first):
    models = {"last": Naive(), "cycle": SeasonalNaive(3)}
    fc = Forecaster(models={first: models[first], **models}, freq=1)
    r = fc.select_forecast(store([0, 6, 4, 3, 4]), h=2, n_windows=1, score_unit=TOTAL)
    assert r.scores.mae.tolist() == [1., 1.]
    assert r.summary.model.item() == first and set(r.points.model) == {first}


def test_stable_totals_no_computation_for_loser():
    x = store([1e16, 1, -1e16]*2)
    fc = Forecaster(models={"total": SeasonalNaive(3)}, freq=1)
    r = fc.select_forecast(x, h=3, n_windows=1, score_unit=TOTAL)
    assert r.summary.total.item() == 1.
    changed = fc.backtest(store([1e16, 1, -1e16, 0, 0, 0]), h=3, n_windows=1, score_unit=TOTAL)
    assert changed.scores.mae.item() == 1.
    actual = fc.backtest(store([0, 0, 0, 1e16, 1, -1e16]), h=3, n_windows=1, score_unit=TOTAL)
    assert actual.scores.mae.item() == 1.
    # The losing last would overflow in the future; only cycle needs a total.
    mixed = pair().select_forecast(store([0, 1e308, 0, 0, 1e308]), h=2, n_windows=1, score_unit=TOTAL)
    assert mixed.summary.model.item() == "cycle" and mixed.summary.total.item() == 0.


@pytest.mark.parametrize("values,h,w,metric,stage,cutoff", [
    ([0, 1e308, 1e308], 2, 1, "mae", "actual_total", 1),
    ([0, 1e308, 1e308, -1e308], 3, 1, "mae", "actual_total", 1),
    ([1e308, 0, 0], 2, 1, "mae", "prediction_total", 1),
    ([-5e307, 5e307, 5e307], 2, 1, "mae", "score_absolute_error", 1),
    ([0, 1e154, 1e154], 2, 1, "mse", "score_squared_error", 1),
    ([0, 1e308, 0], 1, 2, "mae", "score_mae", None),
    ([0, 1e154, 0], 1, 2, "mse", "score_mse", None),
    ([0, 0, 1e308], 2, 1, "mae", "future_total", 3),
])
def test_overflow_diagnostics_and_retry(values, h, w, metric, stage, cutoff, calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=h, n_windows=w, metric=metric, score_unit=TOTAL)
    good, bad = store([1]*len(values), "B"), store(values)
    panel = pd.concat([bad, good])
    with np.errstate(all="raise"), pytest.raises(ForecastError) as info:
        fc.select_forecast(panel, **opts)
    error = info.value
    assert (error.code, error.stage) == ("computation_failed", stage)
    assert error.__cause__.__cause__ is not None
    ctx = dict(entity_id="A", model=None if stage == "actual_total" else "last", stage=stage)
    if cutoff is not None:
        ctx["cutoff"] = cutoff
    assert error.context == ctx
    if stage != "future_total":
        with pytest.raises(ForecastError) as b:
            fc.backtest(panel, **opts)
        assert b.value.context == ctx
    s = fc.session(**opts)
    repaired = pd.concat([good, good.assign(unique_id="A")])
    assert s.update(repaired).status == "ok"
    r = s.update(panel)
    same(r, fc.select_forecast(panel, errors="isolate", **opts))
    assert r.status == "partial" and r.failures[0].context == ctx
    for name in ("history", "scores", "summary", "points", "future"):
        assert set(getattr(r, name).unique_id) == {"B"}
    calls.clear()
    assert s.update(panel).status == "partial"
    assert len(calls) == (0 if stage == "actual_total" else w + int(stage == "future_total"))
    calls.clear()
    assert s.update(repaired).status == "ok" and len(calls) == w+1
    failed = s.update(bad)
    assert failed.status == "failed" and failed.summary.empty
    assert list(failed.summary) == ["unique_id", "model", "total"]
    assert failed.summary.dtypes.equals(r.summary.dtypes)
    assert "window_total" in repr(failed) and " n=" not in repr(failed)


def test_legacy_skips_overflow_new_default_does_not():
    x = store([0, 0, 1e308])
    cfg = dict(models={"last": Naive()}, freq=1)
    opts = dict(h=2, n_windows=1)
    for fn in (batchforecast.backtest, batchforecast.select_forecast, batchforecast.select_forecast_batch,
               batchforecast.SelectForecastSession, Forecaster.forecast):
        assert "score_unit" not in inspect.signature(fn).parameters
    for old in (batchforecast.select_forecast(x, **cfg, **opts),
                batchforecast.select_forecast_batch(x, **cfg, **opts).success,
                batchforecast.SelectForecastSession(**cfg, **opts).update(x).success):
        assert type(old) is batchforecast.SelectForecastResult and not hasattr(old, "summary")
        assert old.selected.y_hat.tolist() == [1e308]*2
    fc = Forecaster(**cfg)
    with pytest.raises(ForecastError) as error:
        fc.select_forecast(x, **opts)
    assert error.value.stage == "future_total"
    assert fc.session(**opts).update(x).status == "failed"
    assert fc.backtest(x, **opts).score_unit == "point"
    assert fc.forecast(x, h=2).points.y_hat.tolist() == [1e308]*2


def test_validate_before_models(calls):
    fc = pair()
    df = store([0, 6, 4, 3, 3])
    for fn, args in [(fc.backtest, [df]), (fc.select_forecast, [df]), (fc.session, [])]:
        for bad in (None, "total", False, ["point"], np.array(["point"])):
            with pytest.raises(ForecastError) as error:
                fn(*args, h=2, n_windows=1, score_unit=bad)
            assert error.value.code == "invalid_option" and error.value.context["parameter"] == "score_unit"
        if fn != fc.backtest:
            with pytest.raises(ForecastError) as error:
                fn(*args, h=2, n_windows=1, backtest_h=1, score_unit=TOTAL)
            assert error.value.context["parameter"] == "backtest_h"
    assert not calls
    p = fc.select_forecast(df, h=2, n_windows=1, backtest_h=1, score_unit="point")
    assert p.scores.n.tolist() == [1, 1] and p.summary.total.item() == 6.


def test_calendar_overlap_and_cutoff_on_failure():
    x = store([1, 2, 3, 4, 5])
    x["ds"] = pd.date_range("2024-01-31", periods=5, freq="ME")
    fc = Forecaster(models={"last": Naive()}, freq="ME")
    plan = dict(h=2, n_windows=2, score_unit=TOTAL)
    r = fc.select_forecast(x, **plan)
    assert r.history.cutoff.tolist() == list(x.ds.iloc[[1, 1, 2, 2]])
    assert r.scores.n.item() == 2 and r.scores.mae.item() == 3.
    assert r.summary.total.item() == 10.
    with pytest.raises(ForecastError) as info:
        fc.backtest(x.assign(y=[1., 2., 3., 1e154, 1e154]), metric="mse", **plan)
    assert info.value.stage == "score_squared_error"
    assert info.value.context["cutoff"] == x.ds.iloc[2]
    assert "target" not in info.value.context


def test_bad_candidate_not_skipped(monkeypatch):
    fc = pair()
    df = store([0, 6, 4, 3, 3])
    opts = dict(h=2, n_windows=1, score_unit=TOTAL)
    point = batchforecast_baselines.forecast_series

    def broken(y, spec, h):
        if isinstance(spec, SeasonalNaive):
            return path
        return point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", broken)
    path = np.array([np.inf, 0.])
    r = fc.select_forecast(df, errors="isolate", **opts)
    assert r.status == "failed" and r.failures[0].context["model"] == "cycle"
    assert r.failures[0].stage == "point" and r.failures[0].context["cutoff"] == 3
    path = np.array([0.])
    # Malformed model return is a programming error, not an expected refusal.
    with pytest.raises(ValueError, match="path length"):
        fc.select_forecast(df, errors="isolate", **opts)


def test_calibrated_calls_single_pass(calls):
    fc = pair()
    x = store(range(15))
    fc.select_forecast(x, h=2, n_windows=2, score_unit=TOTAL, levels=[90], calibration_windows=2)
    for y, h in calls:
        assert y == list(range(len(y))) and h == 2
    assert sorted(len(y) for y, _ in calls) == sorted(
        origin - back for origin in (12, 13, 15) for back in (0, 2, 4) for _ in range(2)
    )
