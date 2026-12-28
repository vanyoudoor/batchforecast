"""Public task path: compare every populated table, not just its printed preview."""

import doctest

import pandas as pd
from pandas.testing import assert_frame_equal as same
import pytest

from batchforecast import (
    CrostonClassic, Evaluation, ForecastError, Forecaster, Naive, Prediction,
    SeasonalNaive, Selection, backtest, forecast, select_forecast,
)


def panel():
    return pd.DataFrame(dict(
        unique_id=["A"] * 8 + ["B"] * 8, ds=list(range(1, 9)) * 2,
        y=[2., 8.] * 4 + list(range(1, 9)),
    ))


def test_public_help_examples():
    runner = doctest.DocTestRunner()
    for item in (Forecaster, Forecaster.forecast, Forecaster.backtest, Forecaster.select_forecast):
        example = doctest.DocTestParser().get_doctest(item.__doc__, {}, item.__name__, "", 0)
        assert example.examples
        runner.run(example)
    assert runner.summarize().failed == 0


def test_single_stable_points_multi_no_implicit_winner():
    df = panel().iloc[::-1]
    fc = Forecaster(models=[("last", Naive())], freq=1)
    plain = fc.forecast(df, h=2)
    bounded = fc.forecast(df, h=2, levels=[95, 80])
    assert type(plain) is type(bounded) is Prediction
    assert plain.mode == bounded.mode == "single" and plain.status == "ok" and not plain.failures
    assert plain.intervals is plain.future_intervals is None
    same(plain.points, bounded.points)
    assert list(plain.points) == ["unique_id", "ds", "model", "y_hat"]
    assert plain.points.y_hat.tolist() == [8., 8., 8., 8.]
    old = forecast(df, models=dict(fc.models), freq=1, h=2, levels=[95, 80])
    same(old.future, plain.future)
    same(old.future_intervals, bounded.intervals)
    assert bounded.intervals.level.tolist() == [80, 95] * 4
    multi = Forecaster(models={"z": Naive(), "a": SeasonalNaive(2)}, freq=1)
    for levels in (None, [90]):
        r = multi.forecast(df, h=2, levels=levels)
        assert r.mode == "candidates" and r.points is r.intervals is None
        assert list(r.future) == ["unique_id", "ds", "z", "a"]
        assert (r.future_intervals is None) == (levels is None)
        assert "no selected path" in repr(r) and "future_intervals" in repr(r)


@pytest.mark.parametrize("errors", ["raise", "isolate"])
@pytest.mark.parametrize("metric", ["mae", "mse"])
def test_backtest_and_selected_match_legacy(errors, metric):
    models = {"z": Naive(), "a": SeasonalNaive(2)}
    fc = Forecaster(models=models, freq=1)
    df = panel().iloc[::-1]
    plan = dict(h=2, n_windows=2, step_size=1, metric=metric, levels=[95, 80])
    b = fc.backtest(df, **plan)
    assert isinstance(b, Evaluation) and b.overlap
    assert (b.metric, b.backtest_h, b.n_windows, b.step_size) == (metric, 2, 2, 1)
    old = backtest(df, models=models, freq=1, **plan)
    for name in ("scores", "history", "history_intervals"):
        same(getattr(b, name), getattr(old, name))
    plan.update(h=3, backtest_h=2, expected_cutoff=8)
    r = fc.select_forecast(df, errors=errors, **plan)
    assert isinstance(r, Selection) and r.mode == "selected"
    assert r.status == "ok" and r.failures == ()
    ref = select_forecast(df, models=models, freq=1, **plan)
    for name in ("scores", "history", "history_intervals", "future", "future_intervals"):
        same(getattr(r, name), getattr(ref, name))
    same(r.scores, b.scores)
    same(r.points, ref.selected)
    same(r.intervals, ref.selected_intervals)
    assert r.scores.model.tolist() == ["z", "a"] * 2
    assert r.points.model.tolist() == ["a"] * 3 + ["z"] * 3
    assert r.points.y_hat.tolist() == [2., 8., 2., 8., 8., 8.]
    assert r.intervals.model.tolist() == ["a"] * 6 + ["z"] * 6
    for row in r.points.itertuples():
        data = r.future_intervals
        mask = (data.unique_id == row.unique_id) & (data.ds == row.ds)
        same(data[mask & (data.model == row.model)].reset_index(drop=True),
             r.intervals[(r.intervals.unique_id == row.unique_id) &
                         (r.intervals.ds == row.ds)].reset_index(drop=True))


def test_snapshot_no_cross_batch_state_or_implicit_reordering():
    models = {"z": Naive(), "a": Naive()}
    fc = Forecaster(models=models, freq=1)
    models.clear()
    with pytest.raises(TypeError):
        fc.models["z"] = SeasonalNaive(3)
    with pytest.raises(AttributeError):
        fc.freq = "D"
    plan = dict(h=2, n_windows=2, step_size=2)
    r = fc.select_forecast(panel(), **plan)
    assert not r.overlap and r.points.model.tolist() == ["z"] * 4
    assert r.intervals is r.history_intervals is r.future_intervals is None
    r.points.loc[:, "y_hat"] = -1.
    r.scores.loc[:, "mae"] = -1.
    other = panel().iloc[:8].copy()
    other.loc[7, "y"] = 42.
    changed = fc.select_forecast(other, **plan)
    assert changed.points.y_hat.tolist() == [42., 42.]
    fresh = fc.select_forecast(panel(), **plan)
    assert fresh.points.y_hat.tolist() == [8.] * 4 and fresh.scores.mae.min() >= 0


@pytest.mark.parametrize("models", [
    [], {},
    [Naive(), Naive()],
    [SeasonalNaive(7), SeasonalNaive(14)],
    [Naive(), ("week", SeasonalNaive(7))],
    [("last", Naive()), SeasonalNaive(7)],
    [Naive],
    [object()],
    [Naive(), object()],
    [("a", Naive()), ("a", SeasonalNaive(2))],
    [("ds", Naive())], [(None, Naive())], [("x", object())], (("x", Naive()),),
])
def test_bad_candidates(models):
    with pytest.raises(ForecastError) as info:
        Forecaster(models=models, freq=1)
    assert info.value.code == "invalid_option" and info.value.context["parameter"] == "models"
    assert isinstance(info.value.__cause__, ValueError)


def test_global_rejections_and_croston_calibration():
    with pytest.raises(ForecastError) as info:
        Forecaster(models={"last": Naive()}, freq="week")
    assert info.value.context["parameter"] == "freq"
    fc = Forecaster(models={"c": CrostonClassic()}, freq=1)
    plan = dict(h=1, n_windows=1, errors="isolate")
    with pytest.raises(ForecastError) as info:
        fc.select_forecast(panel(), levels=[90], **plan)
    assert info.value.context == {"model": "c", "parameter": "levels"}
    assert len(fc.select_forecast(panel(), levels=[90], calibration_windows=2, **plan).intervals) == 2
    for df in (panel().assign(price=0), panel().rename(columns={"ds": "y"})):
        with pytest.raises(ForecastError) as info:
            fc.select_forecast(df, **plan)
        assert info.value.code == "invalid_data" and info.value.stage == "input"
    with pytest.raises(ForecastError) as info:
        fc.select_forecast(panel(), h=1, n_windows=1, errors="skip")
    assert info.value.context["parameter"] == "errors"


def test_strict_partial_failed_repair_and_new_cutoff():
    df = panel()
    df.ds = pd.Timestamp("2024-01-01") + pd.to_timedelta(df.ds, unit="D")
    fc = Forecaster(models={"level": Naive()}, freq="D")
    plan = dict(h=2, n_windows=2, expected_cutoff=df.ds.max(), levels=[90])
    gap = df.drop(2)
    with pytest.raises(ForecastError) as info:
        fc.select_forecast(gap, **plan)
    e = info.value
    assert (e.code, e.stage) == ("missing_time", "timeline")
    assert e.context["entity_id"] == "A" and e.context["time"] == df.ds.iloc[2]
    assert e.__cause__.code == e.code
    plan["errors"] = "isolate"
    r = fc.select_forecast(gap, **plan)
    assert r.status == "partial" and r.failures[0].code == e.code
    assert "partial 1/2" in repr(r) and "missing_time" in repr(r) and "2024-01-04" in repr(r)
    bad = fc.select_forecast(gap.drop(10), **plan)
    assert bad.status == "failed" and [f.entity_id for f in bad.failures] == ["A", "B"]
    assert "no deliverable rows" in repr(bad)
    assert " n=" not in repr(bad)
    good = fc.select_forecast(df, **plan)
    assert good.status == "ok" and good.failures == ()
    for name in ("scores", "points", "intervals", "history", "future", "history_intervals", "future_intervals"):
        expected = getattr(good, name)
        same(expected.iloc[:0], getattr(bad, name))
        same(expected[expected.unique_id == "B"].reset_index(drop=True), getattr(r, name))
    late = fc.select_forecast(df.drop(7), **plan)
    assert late.failures[0].code == "cutoff_mismatch"
    assert late.failures[0].context["actual_cutoff"] == df.ds.iloc[6]
    plan.update(expected_cutoff=df.ds.iloc[6], levels=None)
    assert fc.select_forecast(df.drop([7, 15]), **plan).status == "ok"
    blocked = fc.select_forecast(df, **plan)
    assert blocked.status == "failed" and blocked.intervals is blocked.future_intervals is None


@pytest.mark.parametrize("errors", ["raise", "isolate"])
def test_unexpected_model_cause_escapes(monkeypatch, errors):
    import batchforecast_baselines

    def broken(*args):
        raise RuntimeError("wrapped") from KeyError("program fault")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", broken)
    fc = Forecaster(models={"last": Naive()}, freq=1)
    with pytest.raises(KeyError, match="program fault"):
        fc.select_forecast(panel(), h=1, n_windows=2, errors=errors)


def test_expected_computation_failure_chain_and_isolation(monkeypatch):
    import batchforecast_baselines

    def broken(*args):
        raise FloatingPointError("out of range")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", broken)
    fc = Forecaster(models={"last": Naive()}, freq=1)
    with pytest.raises(ForecastError) as info:
        fc.forecast(panel(), h=1)
    assert info.value.code == "computation_failed" and info.value.stage == "point"
    assert isinstance(info.value.__cause__.__cause__, FloatingPointError)
    r = fc.select_forecast(panel(), h=1, n_windows=1, errors="isolate")
    assert r.status == "failed" and all(f.code == info.value.code for f in r.failures)
