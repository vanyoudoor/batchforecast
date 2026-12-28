"""End-to-end coverage of declared rosters and explicitly stateful updates."""

from copy import copy
from dataclasses import fields
import doctest

import numpy as np
import pandas as pd
import pytest

from batchforecast import ForecastError, Forecaster, Naive, Selection
import batchforecast_baselines


def store(key):
    return pd.DataFrame(dict(unique_id=key, ds=range(1, 7), y=range(10, 16)))


def panel(*keys):
    return pd.concat([store(k) for k in keys], ignore_index=True)


@pytest.fixture
def fc():
    return Forecaster(models={"last": Naive()}, freq=1)


@pytest.fixture
def calls(monkeypatch):
    logged = []
    for attr in ("forecast_series", "forecast_with_intervals"):
        original = getattr(batchforecast_baselines, attr)

        def count(y, *args, func=original, **kwargs):
            logged.append(len(y))
            return func(y, *args, **kwargs)

        monkeypatch.setattr(batchforecast_baselines, attr, count)
    return logged


def test_session_examples(fc):
    runner = doctest.DocTestRunner()
    for item in (fc.session, fc.session(h=1, n_windows=1).update):
        example = doctest.DocTestParser().get_doctest(item.__doc__, {}, item.__name__, "", 0)
        assert example.examples
        runner.run(example)
    assert runner.summarize().failed == 0


@pytest.mark.parametrize("bad", [
    [], "", "AB", {"A"}, {"A": 1}, b"AB", ["A", "A"], ["A", 1], [1., 2.],
    [""], [True], [np.bool_(False)], [np.timedelta64(1, "ns")], [np.uint64(2**63)],
    [-(2**63)-1], [10**5000], [pd.NA], [None], [[1]], [1, np.int64(1)], np.array([[1, 2]]),
])
def test_invalid_roster_before_input(fc, bad):
    for create in (fc.session, lambda **kw: fc.select_forecast(None, **kw)):
        with pytest.raises(ForecastError) as err:
            create(h=1, n_windows=1, expected_ids=bad)
        assert err.value.code == "invalid_option"
        assert err.value.context["parameter"] == "expected_ids"


def mismatch(submit, df, missing, extra):
    with pytest.raises(ForecastError) as err:
        submit(df)
    assert err.value.code == "roster_mismatch"
    assert err.value.stage == "roster"
    assert err.value.context == {"missing": missing, "extra": extra}
    assert err.value.__cause__ is not None
    err.value.context["missing"].clear()


def test_roster_order_and_schema_precedence(fc, calls):
    plan = dict(h=1, n_windows=1, expected_ids=["B", "A", "01"])
    for submit in (lambda df: fc.select_forecast(df, **plan),
                   lambda df: fc.select_forecast(df, errors="isolate", **plan),
                   fc.session(**plan).update):
        mismatch(submit, panel("D", "A", "C").drop(3), ["01", "B"], ["C", "D"])
        mismatch(submit, panel(1, 2), ["01", "A", "B"], [1, 2])
        mismatch(submit, panel("A").iloc[:0], ["01", "A", "B"], [])
        mismatch(submit, pd.DataFrame(columns=["unique_id", "ds", "y"]), ["01", "A", "B"], [])
        for df in (panel("A").drop(columns="ds"), panel("A").assign(price=1),
                   panel("A", 1), panel(True), panel(1.), panel(np.uint64(2**63))):
            with pytest.raises(ForecastError) as err:
                submit(df)
            assert err.value.code == "invalid_data"
    assert not calls


def test_exact_int64_and_unsigned(fc):
    low, high = -(2**63), 2**63-1
    df = panel(high, low)
    for roster in ([np.uint64(high), np.int64(low)], pd.Index([low, high]), np.array([high, low])):
        session = fc.session(h=1, n_windows=1, expected_ids=roster)
        assert session.update(df).points.unique_id.tolist() == [low, high]
        mismatch(session.update, panel(high-1, low+1), [low, high], [low+1, high-1])


def compare(r, cold):
    assert isinstance(r, Selection)
    for field in fields(r):
        value, expected = getattr(r, field.name), getattr(cold, field.name)
        if isinstance(expected, pd.DataFrame):
            pd.testing.assert_frame_equal(value, expected, check_exact=True)
        else:
            assert value == expected


def test_atomic_rejection_repair_revision_and_advance(fc, calls):
    df = panel("A", "B")
    ids = ["A", "B"]
    levels = [90]
    plan = dict(h=1, n_windows=1, expected_cutoff=6, expected_ids=ids, levels=levels)
    session = fc.session(**plan)
    with pytest.raises(TypeError):
        copy(session)
    ids.clear()
    levels[0] = 80
    plan.update(expected_ids=("B", "A"), levels=[90])

    def check(frame, expected_calls):
        calls.clear()
        r = session.update(frame)
        end = plan["expected_cutoff"]
        assert calls == [end - 1, end] * expected_calls
        compare(r, fc.select_forecast(frame, errors="isolate", **plan))
        return r

    r = check(df, 2)
    for name in ("history", "history_intervals", "scores", "points", "intervals",
                 "future", "future_intervals"):
        table = getattr(r, name)
        table.iloc[0, 0] = "corrupt"
        table.columns = range(len(table.columns))
    check(df.iloc[::-1], 0)
    calls.clear()
    mismatch(session.update, store("B").assign(y=42), ["A"], [])
    mismatch(session.update, panel("A", "B", "C"), [], ["C"])
    mismatch(session.update, df.iloc[:0], ["A", "B"], [])
    assert not calls
    check(df, 0)
    r = check(df.drop(2), 0)
    assert r.status == "partial" and list(r.points.unique_id) == ["B"]
    r.failures[0].context.clear()
    assert check(df.drop(2), 0).failures[0].context["time"] == 3
    check(df, 1)
    assert check(df.drop([2, 8]), 0).status == "failed"
    check(df, 2)
    df.loc[5, "y"] += 8
    assert check(df, 1).points.y_hat.tolist() == [23., 15.]
    later = pd.concat([df, df.loc[[5, 11]].assign(ds=7, y=1)])
    r = check(later, 0)
    assert [e.code for e in r.failures] == ["cutoff_mismatch"]*2
    plan.update(expected_cutoff=7)
    session = fc.session(**plan)
    assert check(later, 2).points.ds.tolist() == [8, 8]


def test_undeclared_absence_deletes(fc, calls):
    session = fc.session(h=1, n_windows=1, expected_cutoff=6)
    for frame, n in [(panel("A", "B"), 2), (store("A"), 0), (panel("A", "B"), 1)]:
        calls.clear()
        r = session.update(frame)
        assert r.status == "ok" and r.points.unique_id.tolist() == frame.unique_id.unique().tolist()
        assert calls == [5, 6] * n
    with pytest.raises(ForecastError) as err:
        session.update(frame.iloc[:0])
    assert err.value.code == "invalid_data"
