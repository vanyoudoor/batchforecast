from collections import defaultdict
from copy import deepcopy
from dataclasses import fields
import pickle
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import ForecastError, Forecaster, Selection
import batchforecast_baselines
import batchforecast_eval


def store(uid, n=14):
    return pd.DataFrame(dict(unique_id=uid, ds=range(n), y=uid * 100 + np.arange(n, dtype=float)))


def check(fc, session, df, opts, calls, expected):
    calls.clear()
    batch = session.update(df)
    assert calls == expected
    cold = fc.select(df, errors="isolate", **opts)
    assert batch.status == cold.status
    assert batch.failures == cold.failures
    for field in fields(Selection):
        table = getattr(batch, field.name)
        ref = getattr(cold, field.name)
        if isinstance(ref, pd.DataFrame):
            pd.testing.assert_frame_equal(table, ref, check_exact=True)
        elif ref is None:
            assert table is None
        else:
            assert table == ref
    return batch


@pytest.fixture
def calls(monkeypatch):
    log = []
    for name in ("forecast_series", "forecast_with_intervals"):
        original = getattr(batchforecast_baselines, name)

        def count(y, *args, func=original, **kwargs):
            log.append(int(y[0] // 100))
            return func(y, *args, **kwargs)

        monkeypatch.setattr(batchforecast_baselines, name, count)
    return log


@pytest.mark.parametrize("extra", [{}, {"levels": [80, 90]}, {"levels": [80], "calibration_windows": 2}])
def test_complete_snapshots(extra, calls):
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1)
    opts = dict(h=3, backtest_h=2, windows=2, step=2, metric="mse", **extra)
    session = fc.session(**opts)
    n = 18 if "calibration_windows" in extra else 6
    df = pd.concat([store(3), store(1)])
    check(fc, session, df, opts, calls, [1]*n + [3]*n)
    check(fc, session, df.iloc[::-1], opts, calls, [])
    df.iloc[-1, 2] += 1
    check(fc, session, df, opts, calls, [1]*n)
    check(fc, session, pd.concat([store(2), store(3)]), opts, calls, [2]*n)
    check(fc, session, df, opts, calls, [1]*n)
    check(fc, session, pd.concat([store(1, 15), store(3, 15)]), opts, calls, [1]*n + [3]*n)


def test_failures_positions_repair_and_ownership(calls):
    models = {"cycle": SeasonalNaive(2)}
    cold_models = deepcopy(models)
    fc = Forecaster(models=models, freq=1)
    cold_fc = Forecaster(models=cold_models, freq=1)
    opts = dict(h=2, windows=1, levels=[80])
    cold = deepcopy(opts)
    session = fc.session(**opts)
    object.__setattr__(models["cycle"], "season_length", 8)
    models.clear()
    opts["levels"].append(90)
    df = pd.concat([store(2), store(1)], ignore_index=True)
    check(cold_fc, session, df, cold, calls, [1, 1, 2, 2])
    broken = df.copy()
    broken.loc[1, "ds"] = 0
    batch = check(cold_fc, session, broken, cold, calls, [])
    batch.failures[0].context.clear()
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        table = getattr(batch, name)
        table.iloc[:, 0] = -1
        table.columns.name = "bad"
        table.index.name = "bad"
        del table[table.columns[-1]]
    check(cold_fc, session, broken.iloc[::-1], cold, calls, [])
    check(cold_fc, session, df, cold, calls, [2, 2])
    broken.loc[19, "y"] = np.nan
    check(cold_fc, session, broken, cold, calls, [])
    check(cold_fc, session, broken.iloc[::-1], cold, calls, [])
    check(cold_fc, session, df, cold, calls, [1, 1, 2, 2])


def test_date_precision_and_time_values(calls):
    fc = Forecaster(models={"last": Naive()}, freq="h")
    opts = dict(h=2, windows=1, expected_cutoff=pd.Timestamp("2000-01-01 13:00"))
    df = pd.concat([store(1), store(2)])
    df["ds"] = pd.date_range("2000", periods=14, freq="h", unit="s").tolist() * 2
    df["ds"] = df.ds.astype("datetime64[s]")
    session = fc.session(**opts)
    check(fc, session, df, opts, calls, [1, 1, 2, 2])
    df["ds"] = df.ds.astype("datetime64[ns]")
    check(fc, session, df, opts, calls, [1, 1, 2, 2])
    df.loc[df.unique_id == 2, "ds"] += pd.Timedelta(hours=1)
    batch = check(fc, session, df, opts, calls, [])
    assert batch.failures[0].code == "cutoff_mismatch"
    opts.pop("expected_cutoff")
    session = fc.session(**opts)
    check(fc, session, df, opts, calls, [1, 1, 2, 2])
    df.loc[df.unique_id == 1, "ds"] += pd.Timedelta(hours=2)
    check(fc, session, df, opts, calls, [1, 1])


def test_validation_before_hit_and_signed_zero(calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=1, windows=1)
    session = fc.session(**opts)
    df = store(1).astype({"y": object})
    df.iloc[-1, 2] = 0.
    check(fc, session, df, opts, calls, [1, 1])
    df.iloc[-1, 2] = -0.
    batch = check(fc, session, df, opts, calls, [1, 1])
    assert np.signbit(batch.forecast["forecast"].iloc[0])
    df.iloc[-1, 2] = False
    check(fc, session, df, opts, calls, [])


def test_global_and_unexpected_errors_are_atomic(monkeypatch):
    calls = []
    error = None
    original = batchforecast_baselines.forecast_series

    def predict(y, *args):
        uid = int(y[0] // 100)
        calls.append(uid)
        if error and uid == 2:
            raise error("broken")
        return original(y, *args)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", predict)
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    session = fc.session(**opts)
    df = pd.concat([store(1), store(2)])
    check(fc, session, df, opts, calls, [1, 1, 2, 2])
    for invalid in (df.iloc[:0], df.assign(unique_id=None), df.astype({"ds": float})):
        calls.clear()
        with pytest.raises(ForecastError) as err:
            session.update(invalid)
        assert err.value.code == "invalid_data"
        assert not calls
    error = KeyError
    changed = df.assign(y=df.y + 1)
    with pytest.raises(KeyError):
        session.update(changed)
    assert calls == [1, 1, 2]
    error = None
    check(fc, session, df, opts, calls, [])
    error = RuntimeError
    check(fc, session, changed, opts, calls, [1, 1, 2])
    check(fc, session, changed, opts, calls, [2])
    error = None
    check(fc, session, changed, opts, calls, [2, 2])


def test_model_validation_does_not_copy_mapping(calls):
    for models in (MappingProxyType({"last": Naive()}), {"bad": (i for i in [])}):
        with pytest.raises(ForecastError) as err:
            Forecaster(models=models, freq=1)
        assert err.value.code == "invalid_option" and err.value.context["parameter"] == "models"

    models = defaultdict((i for i in []).__next__, last=Naive())
    fc = Forecaster(models=models, freq=1)
    models.clear()
    opts = dict(h=2, windows=1)
    session = fc.session(**opts)
    check(Forecaster(models={"last": Naive()}, freq=1), session, store(1), opts, calls, [1, 1])


def test_contract_and_replacement(monkeypatch):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    session = fc.session(h=2, windows=1)
    with pytest.raises(TypeError):
        pickle.dumps(session)
    session.update(store(1))
    for package, name in [(batchforecast_baselines, "forecast_series"), (batchforecast_eval, "evaluate_and_select")]:
        with monkeypatch.context() as patch:
            patch.setattr(package, name, lambda *a, **kw: None)
            with pytest.raises(RuntimeError, match="implementation changed"):
                session.update(store(1))
    monkeypatch.setattr(batchforecast_baselines.forecast_series, "__code__", (lambda: None).__code__)
    with pytest.raises(RuntimeError, match="implementation changed"):
        session.update(store(1))


@pytest.mark.parametrize("calibration", [None, 2])
def test_merged_winners_and_ties(calibration, calls):
    fc = Forecaster(models={"season": SeasonalNaive(2), "last": Naive()}, freq="h")
    opts = dict(h=3, backtest_h=2, windows=2, step=2, metric="mse",
                levels=[95, 50], calibration_windows=calibration)
    dates = pd.date_range("2000-02-28 18:00", periods=14, freq="h", unit="ms")
    df = pd.concat([store(3).assign(y=300.), store(1), store(2).assign(y=[200., 201.] * 7)])
    df["ds"] = dates.take(df.ds)
    session = fc.session(**opts)
    n = 6 if calibration is None else 18
    check(fc, session, df, opts, calls, [1]*n + [2]*n + [3]*n)
    df.loc[df.unique_id == 2, "y"] += 1.
    result = check(fc, session, df.iloc[::-1], opts, calls, [2]*n)
    assert result.forecast.ds.dtype == df.ds.dtype
    assert result.forecast.model.tolist() == ["last"]*3 + ["season"]*6
    assert list(result.forecast) == [
        "unique_id", "ds", "forecast", "lower_50", "upper_50", "lower_95", "upper_95", "model"
    ]
    assert result.scores.loc[result.scores.unique_id == 3, "mse"].tolist() == [0., 0.]
    for uid, winner in [(1, "last"), (2, "season"), (3, "season")]:
        chosen = result.forecast[result.forecast.unique_id == uid].reset_index(drop=True)
        cand = result.candidates[
            (result.candidates.unique_id == uid) & (result.candidates.model == winner)
        ].reset_index(drop=True)
        expected = cand[["unique_id", "ds", "forecast", "lower_50", "upper_50", "lower_95", "upper_95", "model"]]
        pd.testing.assert_frame_equal(chosen, expected, check_exact=True)
