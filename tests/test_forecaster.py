"""Public task path: compare every populated table, not just its printed preview."""

import pandas as pd
from pandas.testing import assert_frame_equal as same
import pytest

from batchforecast.models import CrostonClassic, Naive, SeasonalNaive
from batchforecast.pro import Evaluation, ForecastError, Forecaster, Prediction, Selection


def panel():
    return pd.DataFrame(dict(
        unique_id=["A"] * 8 + ["B"] * 8, ds=list(range(1, 9)) * 2,
        y=[2., 8.] * 4 + list(range(1, 9)),
    ))


def test_single_and_multi_candidates_unified_table():
    df = panel().iloc[::-1]
    fc = Forecaster(models={"last": Naive()}, freq=1)
    plain = fc.forecast(df, h=2)
    bounded = fc.forecast(df, h=2, levels=[95, 80])
    assert type(plain) is type(bounded) is Prediction
    assert list(plain.candidates) == ["unique_id", "ds", "step", "model", "forecast"]
    assert list(bounded.candidates) == [
        "unique_id", "ds", "step", "model", "forecast",
        "lower_80", "upper_80", "lower_95", "upper_95",
    ]
    same(plain.candidates, bounded.candidates[list(plain.candidates)])
    assert plain.candidates["forecast"].tolist() == [8., 8., 8., 8.]
    assert plain.candidates["model"].tolist() == ["last"] * 4
    assert plain.candidates["step"].tolist() == [1, 2, 1, 2]
    assert not hasattr(plain, "points") and not hasattr(plain, "future") and not hasattr(plain, "intervals")
    assert "candidates" in repr(plain)

    multi = Forecaster(models={"z": Naive(), "a": SeasonalNaive(2)}, freq=1)
    for levels in (None, [90]):
        r = multi.forecast(df, h=2, levels=levels)
        expected_cols = ["unique_id", "ds", "step", "model", "forecast"]
        if levels is not None:
            expected_cols.extend(["lower_90", "upper_90"])
        assert list(r.candidates) == expected_cols
        assert r.candidates["model"].tolist() == ["z", "a"] * 4
        assert "2 entities × 2 models" in repr(r)


@pytest.mark.parametrize("errors", ["raise", "isolate"])
@pytest.mark.parametrize("metric", ["mae", "mse"])
def test_backtest_and_select_match_and_project_forecast(errors, metric):
    models = {"z": Naive(), "a": SeasonalNaive(2)}
    fc = Forecaster(models=models, freq=1)
    df = panel().iloc[::-1]
    plan = dict(h=2, windows=2, step=1, metric=metric, levels=[95, 80])
    b = fc.backtest(df, **plan)
    assert isinstance(b, Evaluation) and b.overlap
    assert (b.metric, b.backtest_h, b.windows, b.step) == (metric, 2, 2, 1)
    assert list(b.history) == [
        "unique_id", "cutoff", "ds", "step", "y", "model", "forecast",
        "lower_80", "upper_80", "lower_95", "upper_95",
    ]
    plan.update(h=3, backtest_h=2, expected_cutoff=8)
    r = fc.select(df, errors=errors, **plan)
    assert isinstance(r, Selection)
    assert r.status == "ok" and r.failures == ()
    same(r.scores, b.scores)
    same(r.history, b.history)
    assert list(r.forecast) == [
        "unique_id", "ds", "forecast", "lower_80", "upper_80", "lower_95", "upper_95", "model"
    ]
    assert r.scores.model.tolist() == ["z", "a"] * 2
    assert r.forecast.model.tolist() == ["a"] * 3 + ["z"] * 3
    assert r.forecast.forecast.tolist() == [2., 8., 2., 8., 8., 8.]

    for row in r.forecast.itertuples():
        matched = r.candidates[
            (r.candidates.unique_id == row.unique_id)
            & (r.candidates.ds == row.ds)
            & (r.candidates.model == row.model)
        ]
        assert len(matched) == 1
        m = matched.iloc[0]
        assert row.forecast == m.forecast
        assert row.lower_80 == m.lower_80 and row.upper_80 == m.upper_80
        assert row.lower_95 == m.lower_95 and row.upper_95 == m.upper_95


def test_snapshot_no_cross_batch_state_or_implicit_reordering():
    models = {"z": Naive(), "a": Naive()}
    fc = Forecaster(models=models, freq=1)
    models.clear()
    with pytest.raises(TypeError):
        fc.models["z"] = SeasonalNaive(3)
    with pytest.raises(AttributeError):
        fc.freq = "D"
    plan = dict(h=2, windows=2, step=2)
    r = fc.select(panel(), **plan)
    assert not r.overlap and r.forecast.model.tolist() == ["z"] * 4
    assert list(r.forecast) == ["unique_id", "ds", "forecast", "model"]
    r.forecast.loc[:, "forecast"] = -1.
    r.scores.loc[:, "mae"] = -1.
    other = panel().iloc[:8].copy()
    other.loc[7, "y"] = 42.
    changed = fc.select(other, **plan)
    assert changed.forecast.forecast.tolist() == [42., 42.]
    fresh = fc.select(panel(), **plan)
    assert fresh.forecast.forecast.tolist() == [8.] * 4 and fresh.scores.mae.min() >= 0


@pytest.mark.parametrize("models", [
    [], {},
    [Naive(), Naive()],
    [SeasonalNaive(7), SeasonalNaive(14)],
    [Naive(), ("week", SeasonalNaive(7))],
    [("last", Naive()), SeasonalNaive(7)],
    [("last", Naive())],
    [Naive],
    [object()],
    [Naive(), object()],
    {None: Naive()}, {"": Naive()}, {"x": object()}, (("x", Naive()),),
])
def test_bad_candidates(models):
    with pytest.raises(ForecastError) as info:
        Forecaster(models=models, freq=1)
    assert info.value.code == "invalid_option" and info.value.context["parameter"] == "models"
    assert isinstance(info.value.__cause__, ValueError)


def test_model_names_matching_output_columns_allowed():
    fc = Forecaster(models={"forecast": Naive(), "lower_80": SeasonalNaive(2)}, freq=1)
    r = fc.select(panel(), h=2, windows=2, levels=[80])
    assert set(r.candidates.model) == {"forecast", "lower_80"}
    assert set(r.scores.model) == {"forecast", "lower_80"}
    assert list(r.candidates) == [
        "unique_id", "ds", "step", "model", "forecast", "lower_80", "upper_80"
    ]


def test_global_rejections_and_croston_calibration():
    with pytest.raises(ForecastError) as info:
        Forecaster(models={"last": Naive()}, freq="week")
    assert info.value.context["parameter"] == "freq"
    fc = Forecaster(models={"c": CrostonClassic()}, freq=1)
    plan = dict(h=1, windows=1, errors="isolate")
    with pytest.raises(ForecastError) as info:
        fc.select(panel(), levels=[90], **plan)
    assert info.value.context == {"model": "c", "parameter": "levels"}
    res = fc.select(panel(), levels=[90], calibration_windows=2, **plan)
    assert len(res.forecast) == 2 and "lower_90" in res.forecast and "upper_90" in res.forecast
    for df in (panel().assign(price=0), panel().rename(columns={"ds": "y"})):
        with pytest.raises(ForecastError) as info:
            fc.select(df, **plan)
        assert info.value.code == "invalid_data" and info.value.stage == "input"
    with pytest.raises(ForecastError) as info:
        fc.select(panel(), h=1, windows=1, errors="skip")
    assert info.value.context["parameter"] == "errors"


def test_strict_partial_failed_repair_and_new_cutoff():
    df = panel()
    df.ds = pd.Timestamp("2024-01-01") + pd.to_timedelta(df.ds, unit="D")
    fc = Forecaster(models={"level": Naive()}, freq="D")
    plan = dict(h=2, windows=2, expected_cutoff=df.ds.max(), levels=[90])
    gap = df.drop(2)
    with pytest.raises(ForecastError) as info:
        fc.select(gap, **plan)
    e = info.value
    assert (e.code, e.stage) == ("missing_time", "timeline")
    assert e.context["entity_id"] == "A" and e.context["time"] == df.ds.iloc[2]
    assert e.__cause__.code == e.code
    plan["errors"] = "isolate"
    r = fc.select(gap, **plan)
    assert r.status == "partial" and r.failures[0].code == e.code
    assert "partial 1/2" in repr(r) and "missing_time" in repr(r) and "2024-01-04" in repr(r)
    bad = fc.select(gap.drop(10), **plan)
    assert bad.status == "failed" and [f.entity_id for f in bad.failures] == ["A", "B"]
    assert "no deliverable rows" in repr(bad)
    assert " n=" not in repr(bad)
    good = fc.select(df, **plan)
    assert good.status == "ok" and good.failures == ()
    for name in ("scores", "forecast", "candidates", "history", "summary"):
        expected = getattr(good, name)
        same(expected.iloc[:0], getattr(bad, name))
        same(expected[expected.unique_id == "B"].reset_index(drop=True), getattr(r, name))
    late = fc.select(df.drop(7), **plan)
    assert late.failures[0].code == "cutoff_mismatch"
    assert late.failures[0].context["actual_cutoff"] == df.ds.iloc[6]
    plan.update(expected_cutoff=df.ds.iloc[6], levels=None)
    assert fc.select(df.drop([7, 15]), **plan).status == "ok"
    blocked = fc.select(df, **plan)
    assert blocked.status == "failed" and "lower_90" not in blocked.forecast


@pytest.mark.parametrize("errors", ["raise", "isolate"])
def test_unexpected_model_cause_escapes(monkeypatch, errors):
    import batchforecast_baselines

    def broken(*args):
        raise RuntimeError("wrapped") from KeyError("program fault")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", broken)
    fc = Forecaster(models={"last": Naive()}, freq=1)
    with pytest.raises(KeyError, match="program fault"):
        fc.select(panel(), h=1, windows=2, errors=errors)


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
    r = fc.select(panel(), h=1, windows=1, errors="isolate")
    assert r.status == "failed" and all(f.code == info.value.code for f in r.failures)
