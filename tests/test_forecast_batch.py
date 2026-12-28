import numpy as np
import pandas as pd
import pytest

from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import EntityFailure, ForecastError, Forecaster, Selection
import batchforecast_baselines
import batchforecast_eval


def _store(uid, n=14, start=1):
    return pd.DataFrame(dict(unique_id=uid, ds=range(start, start + n), y=np.arange(n) % 4))


def _shuffle(*stores):
    df = pd.concat(stores, ignore_index=True).sample(frac=1, random_state=982)
    df.index = [7] * len(df)
    return df


def _check(fc, batch, original, good, bad, **opts):
    assert isinstance(batch, Selection)
    assert set(original.unique_id) == set(good) | set(bad)
    assert set(good).isdisjoint(bad)
    assert [failure.entity_id for failure in batch.failures] == bad
    assert all(isinstance(f, EntityFailure) and f.reason for f in batch.failures)
    if not good:
        assert batch.status == "failed"
        assert batch.forecast.empty and batch.candidates.empty and batch.history.empty
        assert batch.scores.empty and batch.summary.empty
        return
    expected_status = "partial" if bad else "ok"
    assert batch.status == expected_status
    cold = [fc.select(original[original.unique_id == uid], **opts) for uid in good]
    strict = fc.select(original[original.unique_id.isin(good)], **opts)
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        table = getattr(batch, name)
        expected = getattr(strict, name)
        assert table.unique_id.unique().tolist() == good
        pd.testing.assert_frame_equal(table, expected, check_exact=True)
        individual = pd.concat([getattr(result, name) for result in cold], ignore_index=True)
        pd.testing.assert_frame_equal(table, individual, check_exact=True)


def test_batch_shuffled_mixed_failures_and_repair():
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1)
    opts = dict(h=4, backtest_h=2, windows=2, step=1, metric="mse",
                levels=[90, 50], calibration_windows=2)
    top = (1 << 63) - 1
    df = _shuffle(_store("Z"), _store("A"), _store("G").drop(5), _store("D"),
                  _store("F", start=top - 13), _store("T"), _store("Y"), _store("S", 10))
    df["ds"] = df.ds.astype(object)
    df["y"] = df.y.astype(object)
    df.loc[(df.unique_id == "D") & (df.ds == 4), "ds"] = 3
    df.loc[(df.unique_id == "T") & (df.ds == 6), "ds"] = False
    df.loc[(df.unique_id == "Y") & (df.ds == 4), "y"] = 2**53 + 1
    saved = df.copy(deep=True)
    with pytest.raises(ForecastError) as err:
        fc.select(df, **opts)
    assert err.value.code == "invalid_data"
    result = fc.select(df, errors="isolate", **opts)
    pd.testing.assert_frame_equal(df, saved)
    _check(fc, result, df, ["A", "Z"], ["D", "F", "G", "S", "T", "Y"], **opts)
    dup, future, gap, short, ds, y = result.failures
    assert (dup.stage, dup.code, dup.context["time"]) == ("timeline", "duplicate_time", 3)
    assert dup.context["positions"] == tuple(np.flatnonzero((df.unique_id == "D") & (df.ds == 3)))
    assert (future.stage, future.code, future.context["last_time"]) == ("future", "time_overflow", top)
    assert (gap.stage, gap.code, gap.context["time"]) == ("timeline", "missing_time", 6)
    assert (short.stage, short.code) == ("history", "insufficient_history")
    assert short.context == dict(entity_id="S", model="cycle", required=11, actual=10)
    for failure, field, bad in [(ds, "ds", False), (y, "y", 2**53 + 1)]:
        assert (failure.stage, failure.code) == ("input", "invalid_data")
        pos, = np.flatnonzero((df.unique_id == failure.entity_id) & (df[field] == bad))
        assert failure.context == dict(field=field, position=pos)
    repaired = _shuffle(*(_store(uid) for uid in df.unique_id.unique()))
    rerun = fc.select(repaired, errors="isolate", **opts)
    assert rerun.failures == ()
    _check(fc, rerun, repaired, sorted(df.unique_id.unique()), [], **opts)


def test_batch_all_failed_nullable_and_exact_integer_keys():
    top = (1 << 63) - 1
    df = _shuffle(*(_store(uid, start=top - 20) for uid in [top, top - 1, top - 2]))
    df = df.astype({"unique_id": "UInt64", "ds": "UInt64", "y": "Int64"})
    df.loc[(df.unique_id == top) & (df.ds == top - 20), "ds"] = pd.NA
    df.loc[(df.unique_id == top - 1) & (df.ds == top - 20), "y"] = pd.NA
    df.loc[(df.unique_id == top - 2) & (df.ds == top - 20), "ds"] = top + 1
    # Model alias matching a former reserved column name is now allowed.
    fc_n = Forecaster(models={"n": Naive()}, freq=1)
    opts = dict(h=1, windows=1)
    batch = fc_n.select(df, errors="isolate", **opts)
    _check(fc_n, batch, df, [], [top - 2, top - 1, top], **opts)
    for failure, field in zip(batch.failures, ["ds", "y", "ds"], strict=True):
        assert type(failure.entity_id) is int
        assert failure.context["field"] == field
        assert df.unique_id.iloc[failure.context["position"]] == failure.entity_id


def test_batch_daily_and_no_intervals():
    df = _shuffle(*(_store(uid) for uid in "ABCD"))
    df["ds"] = (pd.Timestamp("2024-02-22") + pd.to_timedelta(df.ds, unit="D")).astype("datetime64[s]")
    for uid, bad in [("B", pd.NaT), ("C", pd.Timestamp("2024-02-29 12:00"))]:
        df.loc[(df.unique_id == uid) & (df.ds.dt.day == 29), "ds"] = bad
    fc = Forecaster(models={"last": Naive()}, freq="D")
    opts = dict(h=1, windows=2)
    batch = fc.select(df, errors="isolate", **opts)
    _check(fc, batch, df, ["A", "D"], ["B", "C"], **opts)
    for failure in batch.failures:
        pos = failure.context["position"]
        assert df.unique_id.iloc[pos] == failure.entity_id
        assert failure.context["field"] == "ds"


def test_batch_global_errors_before_model_calls(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("model called before global checks")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", unexpected)
    df = _shuffle(_store("A"), _store("B"))
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1, errors="isolate")
    for changes in (dict(metric="bad"), dict(backtest_h=True),
                    dict(levels=[100]), dict(calibration_windows=2)):
        with pytest.raises(ForecastError) as exc:
            fc.select(df, **(opts | changes))
        assert exc.value.code == "invalid_option"
    mixed = df.unique_id.astype(object)
    mixed.iloc[-1] = 3
    for bad in (
        df.iloc[:0], df.drop(columns="y"), df.assign(extra=0), df.assign(unique_id=mixed),
        df.assign(unique_id=df.unique_id.mask(df.unique_id == "B")),
        df.astype({"ds": float}), df.astype({"ds": "category"}), df.astype({"y": bool}),
        df.assign(ds=pd.Series([None] * len(df), index=df.index, dtype=object), y="text"),
        df.assign(ds=pd.Series([None] * len(df), index=df.index, dtype=object), y=pd.Series(["text"] * len(df), index=df.index, dtype=object)),
        df.assign(ds=pd.Series(["2024-01-01"] * len(df), index=df.index, dtype=object)),
    ):
        with pytest.raises(ForecastError) as exc:
            fc.select(bad, **opts)
        assert exc.value.code == "invalid_data"
    aware = df.assign(ds=pd.Timestamp("2024-01-01", tz="UTC"))
    with pytest.raises(ForecastError) as exc:
        Forecaster(models={"last": Naive()}, freq="D").select(aware, **opts)
    assert exc.value.code == "invalid_data"


def test_batch_model_and_score_failures_discard_partial_results(monkeypatch):
    top = (1 << 63) - 1
    stores = [_store(top - i, n=6, start=top - 12) for i in range(4)]
    stores[1]["y"] = [0., 0., 0., 0., 0., 1e155]
    stores[2]["y"] = [0., 0., 0., 0., 1e154, 1e154]
    stores[3]["y"] = [9.] * 6
    df = _shuffle(*stores)
    real = batchforecast_baselines.forecast_series

    def fail_future(y, spec, h):
        if len(y) == 6 and y[0] == 9 and isinstance(spec, SeasonalNaive):
            raise RuntimeError("fit failed")
        return real(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_future)
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1)
    opts = dict(h=3, backtest_h=2, windows=1, metric="mse")
    result = fc.select(df, errors="isolate", **opts)
    _check(fc, result, df, [top], [top - 3, top - 2, top - 1], **opts)
    fit, total, square = result.failures
    assert all(f.code == "computation_failed" for f in result.failures)
    assert "fit failed" in fit.reason
    assert (fit.stage, fit.context["model"], fit.context["cutoff"]) == ("point", "cycle", top - 7)
    assert total.stage == "score_mse" and "cutoff" not in total.context
    assert square.stage == "score_squared_error"
    assert square.context == dict(entity_id=top - 1, model="last", stage=square.stage,
                                  cutoff=top - 9, target=top - 7)


@pytest.mark.parametrize("error", [KeyError, AssertionError, TypeError, MemoryError, RecursionError, OSError])
@pytest.mark.parametrize("wrapped", [False, True])
def test_batch_unexpected_errors_escape(monkeypatch, error, wrapped):
    def broken(*args):
        if not wrapped:
            raise error("bug")
        try:
            raise error("bug")
        except Exception as exc:
            raise RuntimeError("automatic fit failed") from exc

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", broken)
    with pytest.raises(error, match="bug"):
        Forecaster(models={"last": Naive()}, freq=1).select(_store("X"), h=1, windows=1, errors="isolate")


def test_batch_unexpected_scoring_error_escapes(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("missing pair")

    monkeypatch.setattr(batchforecast_eval, "evaluate_and_select", broken)
    with pytest.raises(ValueError, match="missing pair"):
        Forecaster(models={"last": Naive()}, freq=1).select(_store("X"), h=1, windows=1, errors="isolate")


def test_batch_inner_failure_with_outer_location(monkeypatch):
    original = batchforecast_baselines.forecast_series

    def bad_inner(y, spec, h):
        if len(y) == 6 and y[0] == 8:
            return np.full(h, np.inf)
        return original(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", bad_inner)
    df = _shuffle(_store("A", 12).assign(y=8), _store("B", 12))
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=3, backtest_h=1, windows=1, levels=[90], calibration_windows=2)
    result = fc.select(df, errors="isolate", **opts)
    _check(fc, result, df, ["B"], ["A"], **opts)
    error, = result.failures
    assert error.context == dict(entity_id="A", model="last", cutoff=6, outer_cutoff=12,
                                 stage="inner_point")
    assert "non-finite" in error.reason


def test_batch_nullable_integer_no_loss_when_another_store_missing():
    top = 2**63 - 1
    df = _shuffle(_store(top, start=top - 20), _store(top - 1, start=top - 20))
    df = df.astype({"unique_id": "Int64", "ds": "UInt64", "y": "UInt64"})
    df.loc[df.unique_id == top - 1, "ds"] = pd.NA
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    result = fc.select(df, errors="isolate", **opts)
    _check(fc, result, df, [top], [top - 1], **opts)
    assert result.forecast.ds.tolist() == [top - 6, top - 5]
