from collections import defaultdict
from copy import deepcopy
from dataclasses import fields
from inspect import signature
import pickle
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from batchforecast import (
    InvalidDataError, Naive, SeasonalNaive, SelectForecastResult, SelectForecastSession,
    select_forecast_batch,
)
import batchforecast_baselines
import batchforecast_eval


def store(uid, n=14):
    return pd.DataFrame(dict(unique_id=uid, ds=range(n), y=uid * 100 + np.arange(n, dtype=float)))


def check(session, df, opts, calls, expected):
    calls.clear()
    batch = session.update(df)
    assert calls == expected
    cold = select_forecast_batch(df, **opts)
    assert batch.failures == cold.failures
    if cold.success is None:
        assert batch.success is None
    else:
        for field in fields(SelectForecastResult):
            table = getattr(batch.success, field.name)
            ref = getattr(cold.success, field.name)
            if ref is None:
                assert table is None
            else:
                pd.testing.assert_frame_equal(table, ref, check_exact=True)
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
    opts = dict(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1, h=3,
                backtest_h=2, n_windows=2, step_size=2, metric="mse", **extra)
    session = SelectForecastSession(**opts)
    n = 18 if "calibration_windows" in extra else 6
    df = pd.concat([store(3), store(1)])
    check(session, df, opts, calls, [1]*n + [3]*n)
    check(session, df.iloc[::-1], opts, calls, [])
    df.iloc[-1, 2] += 1
    check(session, df, opts, calls, [1]*n)
    # Drop 1 and insert 2; reintroducing the exact old rows must still compute 1.
    check(session, pd.concat([store(2), store(3)]), opts, calls, [2]*n)
    check(session, df, opts, calls, [1]*n)
    check(session, pd.concat([store(1, 15), store(3, 15)]), opts, calls, [1]*n + [3]*n)


def test_failures_positions_repair_and_ownership(calls):
    opts = dict(models={"cycle": SeasonalNaive(2)}, freq=1, h=2, n_windows=1, levels=[80])
    cold = deepcopy(opts)
    session = SelectForecastSession(**opts)
    object.__setattr__(opts["models"]["cycle"], "season_length", 8)
    opts["models"].clear()
    opts["levels"].append(90)
    df = pd.concat([store(2), store(1)], ignore_index=True)
    check(session, df, cold, calls, [1, 1, 2, 2])
    broken = df.copy()
    broken.loc[1, "ds"] = 0
    batch = check(session, broken, cold, calls, [])
    batch.failures[0].context.clear()
    for field in fields(SelectForecastResult):
        table = getattr(batch.success, field.name)
        table.iloc[:, 0] = -1
        table.columns.name = "bad"
        table.index.name = "bad"
        del table[table.columns[-1]]
    check(session, broken.iloc[::-1], cold, calls, [])
    check(session, df, cold, calls, [2, 2])
    broken.loc[19, "y"] = np.nan
    check(session, broken, cold, calls, [])
    check(session, broken.iloc[::-1], cold, calls, [])
    check(session, df, cold, calls, [1, 1, 2, 2])


def test_date_precision_and_time_values(calls):
    opts = dict(models={"last": Naive()}, freq="h", h=2, n_windows=1,
                expected_cutoff=pd.Timestamp("2000-01-01 13:00"))
    df = pd.concat([store(1), store(2)])
    df["ds"] = pd.date_range("2000", periods=14, freq="h", unit="s").tolist() * 2
    df["ds"] = df.ds.astype("datetime64[s]")
    session = SelectForecastSession(**opts)
    check(session, df, opts, calls, [1, 1, 2, 2])
    df["ds"] = df.ds.astype("datetime64[ns]")
    check(session, df, opts, calls, [1, 1, 2, 2])
    df.loc[df.unique_id == 2, "ds"] += pd.Timedelta(hours=1)
    batch = check(session, df, opts, calls, [])
    assert batch.failures[0].code == "cutoff_mismatch"
    opts.pop("expected_cutoff")
    session = SelectForecastSession(**opts)
    check(session, df, opts, calls, [1, 1, 2, 2])
    df.loc[df.unique_id == 1, "ds"] += pd.Timedelta(hours=2)
    check(session, df, opts, calls, [1, 1])


def test_validation_before_hit_and_signed_zero(calls):
    opts = dict(models={"last": Naive()}, freq=1, h=1, n_windows=1)
    session = SelectForecastSession(**opts)
    df = store(1).astype({"y": object})
    df.iloc[-1, 2] = 0.
    check(session, df, opts, calls, [1, 1])
    df.iloc[-1, 2] = -0.
    batch = check(session, df, opts, calls, [1, 1])
    assert np.signbit(batch.success.future["last"].iloc[0])
    df.iloc[-1, 2] = False
    check(session, df, opts, calls, [])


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
    opts = dict(models={"last": Naive()}, freq=1, h=2, n_windows=1)
    session = SelectForecastSession(**opts)
    df = pd.concat([store(1), store(2)])
    check(session, df, opts, calls, [1, 1, 2, 2])
    for invalid in (df.iloc[:0], df.assign(unique_id=None), df.astype({"ds": float})):
        calls.clear()
        with pytest.raises(InvalidDataError):
            session.update(invalid)
        assert not calls
    error = KeyError
    changed = df.assign(y=df.y + 1)
    with pytest.raises(KeyError):
        session.update(changed)
    assert calls == [1, 1, 2]
    error = None
    check(session, df, opts, calls, [])
    error = RuntimeError
    check(session, changed, opts, calls, [1, 1, 2])
    check(session, changed, opts, calls, [2])
    error = None
    check(session, changed, opts, calls, [2, 2])


def test_model_validation_does_not_copy_mapping(calls):
    opts = dict(freq=1, h=2, n_windows=1)
    for models in (MappingProxyType({"last": Naive()}), {"bad": (i for i in [])}):
        with pytest.raises(ValueError) as cold:
            select_forecast_batch(store(1), models=models, **opts)
        with pytest.raises(type(cold.value)) as session:
            SelectForecastSession(models=models, **opts)
        assert session.value.context == cold.value.context
        assert str(session.value) == str(cold.value)

    models = defaultdict((i for i in []).__next__, last=Naive())
    session = SelectForecastSession(models=models, **opts)
    models.clear()
    check(session, store(1), dict(models={"last": Naive()}, **opts), calls, [1, 1])


def test_contract_and_replacement(monkeypatch):
    params = dict(signature(select_forecast_batch).parameters)
    del params["df"]
    assert signature(SelectForecastSession).parameters == params
    opts = dict(models={"last": Naive()}, freq=1, h=2, n_windows=1)
    session = SelectForecastSession(**opts)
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
    opts = dict(models={"season": SeasonalNaive(2), "last": Naive()}, freq="h",
                h=3, backtest_h=2, n_windows=2, metric="mse",
                levels=[95, 50], calibration_windows=calibration)
    dates = pd.date_range("2000-02-28 18:00", periods=14, freq="h", unit="ms")
    df = pd.concat([store(3).assign(y=300.), store(1), store(2).assign(y=[200., 201.] * 7)])
    df["ds"] = dates.take(df.ds)
    session = SelectForecastSession(**opts)
    n = 6 if calibration is None else 18
    check(session, df, opts, calls, [1]*n + [2]*n + [3]*n)
    # Reuse the tie and trend around a recomputed seasonal store.
    df.loc[df.unique_id == 2, "y"] += 1.
    result = check(session, df.iloc[::-1], opts, calls, [2]*n).success
    assert result.selected.ds.dtype == df.ds.dtype
    assert result.selected.model.tolist() == ["last"]*3 + ["season"]*6
    assert result.selected_intervals.level.tolist() == [50, 95]*9
    assert result.scores.loc[result.scores.unique_id == 3, "mse"].tolist() == [0., 0.]
    for uid, winner in [(1, "last"), (2, "season"), (3, "season")]:
        future = result.future
        points = result.selected
        np.testing.assert_array_equal(points.y_hat[points.unique_id == uid],
                                      future.loc[future.unique_id == uid, winner])
        bounds = result.future_intervals
        chosen = result.selected_intervals
        pd.testing.assert_frame_equal(
            chosen[chosen.unique_id == uid].reset_index(drop=True),
            bounds[(bounds.unique_id == uid) & (bounds.model == winner)].reset_index(drop=True),
            check_exact=True,
        )
