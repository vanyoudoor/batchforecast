from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from batchforecast import (
    InvalidDataError, Naive, SeasonalNaive, backtest, forecast, select_forecast, select_forecast_batch,
)
import batchforecast_baselines


def _store(uid, axis):
    return pd.DataFrame(dict(unique_id=uid, ds=axis, y=np.arange(len(axis)) % 3))


def _no_models(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("model called before prechecks")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("freq,start", [("ME", "1999-01-31"), ("h", "1969-12-31 11:00")])
@pytest.mark.parametrize("calibration", [None, 2])
def test_calendar_all_tables_match_integer_reference(unit, freq, start, calibration):
    # Staggered starts, common cutoff. Both calendars cross a boundary in the forecast.
    axis = pd.date_range(start, periods=15, freq=freq, unit=unit)
    periods = np.arange(12)
    df = pd.concat([_store("B", periods[2:]), _store("A", periods)]).sample(frac=1, random_state=9)
    dates = df.assign(ds=axis.take(df.ds))
    opts = dict(models={"cycle": SeasonalNaive(3), "last": Naive()},
                levels=[90, 50], calibration_windows=calibration)
    select_opts = dict(**opts, h=3, backtest_h=2, n_windows=2, step_size=1, metric="mse")
    reference = select_forecast(df, freq=1, **select_opts)
    cutoff = axis[11].as_unit("us")
    result = select_forecast(dates, freq=freq, expected_cutoff=cutoff, **select_opts)
    batch = select_forecast_batch(dates, freq=freq, expected_cutoff=cutoff, **select_opts)
    assert batch.failures == ()
    bt = backtest(dates, freq=freq, h=2, n_windows=2, metric="mse", **opts)
    ft = forecast(dates, freq=freq, h=3, **opts)
    for name, expected in vars(reference).items():
        for field in ("ds", "cutoff"):
            if field in expected:
                expected[field] = axis.take(expected[field])
        for output in (result, batch.success, bt, ft):
            if hasattr(output, name):
                pd.testing.assert_frame_equal(getattr(output, name), expected, check_exact=True)


@pytest.mark.parametrize("freq", [1, "D", "h", "ME"])
def test_common_cutoff_rejects_early_and_late_no_trimming(monkeypatch, freq):
    if freq == 1:
        axis = np.arange(9, dtype=np.int64) + 2**60
        cutoff = axis[6]
    else:
        axis = pd.date_range("2000-01-31", periods=9, freq=freq, unit="ms").to_numpy()
        cutoff = pd.Timestamp(axis[6]).as_unit("ns")
    df = pd.concat([_store("C", axis[:8]), _store("A", axis[:7]), _store("B", axis[:6])])
    opts = dict(models={"last": Naive()}, freq=freq, h=1, n_windows=1)
    _no_models(monkeypatch)
    with pytest.raises(ValueError) as exc:
        select_forecast(df, expected_cutoff=cutoff, **opts)
    assert exc.value.code == "cutoff_mismatch"
    assert exc.value.context == dict(entity_id="B", actual_cutoff=axis[5], expected_cutoff=axis[6])
    monkeypatch.undo()
    default = select_forecast(df, **opts)
    np.testing.assert_array_equal(default.selected.ds, axis[[7, 6, 8]])
    batch = select_forecast_batch(df, expected_cutoff=cutoff, **opts)
    assert batch.success.selected.unique_id.tolist() == ["A"]
    for failure, uid, actual in zip(batch.failures, "BC", axis[[5, 7]], strict=True):
        assert (failure.entity_id, failure.code, failure.stage) == (uid, "cutoff_mismatch", "cutoff")
        assert failure.context == dict(entity_id=uid, actual_cutoff=actual, expected_cutoff=axis[6])
        for key in ("actual_cutoff", "expected_cutoff"):
            if freq == 1:
                assert type(failure.context[key]) is int
            else:
                assert failure.context[key].dtype == axis.dtype


@pytest.mark.parametrize("freq", [1, "D", "h", "ME"])
def test_cutoff_validation_global(monkeypatch, freq):
    _no_models(monkeypatch)
    if freq == 1:
        df = _store("A", range(4))
        invalid = [True, 3., np.timedelta64(3, "ns"), 2**63, -2**63-1, pd.Timestamp("2000-01-01")]
    else:
        df = _store("A", pd.date_range("1999-12-31", periods=4, freq=freq, unit="ns"))
        invalid = [1, "2000-01-31", pd.NaT, datetime(2000, 1, 31), np.datetime64("2000-01-31"),
                   pd.Timestamp("2000-01-31", tz="UTC"), pd.Timestamp("2000-01-31 00:00:00.000000001"),
                   pd.Timestamp("9999-12-31"), pd.Timestamp("0001-01-31")]
        if freq != "h":
            invalid.append(pd.Timestamp("2000-01-31 01:00"))
        if freq == "ME":
            invalid.append(pd.Timestamp("2000-02-28"))
    for select in (select_forecast, select_forecast_batch):
        for value in invalid:
            with pytest.raises(ValueError) as exc:
                select(df, models={"last": Naive()}, freq=freq, h=1, n_windows=1, expected_cutoff=value)
            assert exc.value.code == "invalid_option"
            assert exc.value.context == {"parameter": "expected_cutoff"}


@pytest.mark.parametrize("freq,last", [("h", "2262-04-11 23:00"), ("ME", "2262-03-31")])
def test_calendar_forecast_overflow_only_after_backtest(monkeypatch, freq, last):
    edge = pd.date_range(end=last, periods=6, freq=freq, unit="us").as_unit("ns")
    normal = pd.date_range(end="2024-02-29", periods=6, freq=freq, unit="ns")
    df = pd.concat([_store("A", normal), _store("Z", edge)])
    opts = dict(models={"last": Naive()}, freq=freq, h=1, levels=[90])
    _no_models(monkeypatch)
    for call in (lambda: forecast(df, **opts), lambda: select_forecast(df, n_windows=1, **opts)):
        with pytest.raises(ValueError) as exc:
            call()
        assert exc.value.code == "time_overflow"
        assert exc.value.context == dict(entity_id="Z", last_time=edge[-1].asm8)
    monkeypatch.undo()
    bt = backtest(df, n_windows=1, **opts)
    assert bt.history.ds.tolist() == [normal[-1], edge[-1]]
    batch = select_forecast_batch(df, n_windows=1, **opts)
    assert batch.failures[0].code == "time_overflow"
    assert batch.success.selected.unique_id.tolist() == ["A"]
    previous = _store("Z", edge[:-1])
    valid = select_forecast(previous, n_windows=1, expected_cutoff=edge[-2], **opts)
    assert valid.selected_intervals.ds.tolist() == [edge[-1]]


@pytest.mark.parametrize("freq", ["h", "ME"])
def test_calendar_input_errors_and_locations(monkeypatch, freq):
    axis = pd.date_range(start="2000-01-31", periods=6, freq=freq, unit="us")
    df = pd.concat([_store(uid, axis) for uid in "ABCDE"], ignore_index=True)
    df.at[7, "ds"] = pd.NaT
    df.at[13, "ds"] += pd.Timedelta(1, "us")
    df.at[19, "ds"] = axis[0]
    df = df.drop(25)
    opts = dict(models={"last": Naive()}, h=1, n_windows=1, freq=freq)
    _no_models(monkeypatch)
    for entry in (select_forecast, select_forecast_batch):
        with pytest.raises(InvalidDataError) as exc:
            entry(df.assign(ds=df.ds.dt.tz_localize("UTC")), **opts)
        assert exc.value.context == {"field": "ds"}
    with pytest.raises(InvalidDataError) as exc:
        select_forecast(df, **opts)
    assert exc.value.context == {"field": "ds", "position": 7}
    monkeypatch.undo()
    batch = select_forecast_batch(df, **opts)
    assert batch.success.selected.unique_id.tolist() == ["A"]
    assert [f.entity_id for f in batch.failures] == list("BCDE")
    nat, off, duplicate, gap = batch.failures
    assert nat.context == dict(field="ds", position=7)
    assert off.context == dict(field="ds", position=13)
    assert duplicate.context == dict(entity_id="D", time=axis[0].asm8, positions=(18, 19))
    assert gap.context == dict(entity_id="E", time=axis[1].asm8)


@pytest.mark.parametrize("freq,start,expected", [
    ("ME", ["0001-01-31", "0001-02-28"], "0001-03-31"),
    ("ME", ["9999-10-31", "9999-11-30"], "9999-12-31"),
    ("h", ["0001-01-01T00", "0001-01-01T01"], "0001-01-01T02"),
    ("h", ["9999-12-31T21", "9999-12-31T22"], "9999-12-31T23"),
])
def test_calendar_seconds_not_narrowed_to_ns(freq, start, expected):
    df = _store("wide", np.array(start, dtype="datetime64[s]"))
    opts = dict(models={"last": Naive()}, h=1, n_windows=1, freq=freq, levels=[90])
    batch = select_forecast_batch(df, expected_cutoff=pd.Timestamp(start[-1]), **opts)
    assert not batch.failures
    assert batch.success.selected_intervals.ds.dtype == df.ds.dtype
    assert batch.success.selected_intervals.ds.iloc[0] == pd.Timestamp(expected)
    with pytest.raises(ValueError) as exc:
        select_forecast(df, expected_cutoff=pd.Timestamp(np.datetime64("10000-01-31", "s")), **opts)
    assert exc.value.code == "invalid_option"


@pytest.mark.parametrize("freq", ["h", "ME"])
def test_calendar_inner_failure_retains_date_units(freq, monkeypatch):
    axis = pd.date_range("1999-12-31", periods=9, freq=freq, unit="ms")
    real = batchforecast_baselines.forecast_series

    def fail_inner(y, spec, h):
        if len(y) == 3:
            raise RuntimeError("failed fit")
        return real(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_inner)
    result = select_forecast_batch(
        _store("X", axis), models={"last": Naive()}, freq=freq, h=3, backtest_h=2,
        n_windows=1, levels=[90], calibration_windows=2, expected_cutoff=axis[-1],
    )
    failure, = result.failures
    assert result.success is None
    assert failure.stage == "inner_point"
    assert failure.context["cutoff"] == axis[2].asm8
    assert failure.context["outer_cutoff"] == axis[6].asm8
    assert failure.context["cutoff"].dtype == axis.dtype


_ALL_WEEKLY = ["W-MON", "W-TUE", "W-WED", "W-THU", "W-FRI", "W-SAT", "W-SUN"]


@pytest.mark.parametrize("freq", _ALL_WEEKLY)
def test_weekly_all_anchors_match_integer_reference(freq):
    # Crosses 2023->2024 leap year boundary.
    axis = pd.date_range("2023-12-01", periods=15, freq=freq, unit="us")
    periods = np.arange(12)
    df = pd.concat([_store("B", periods[2:]), _store("A", periods)]).sample(frac=1, random_state=17)
    dates = df.assign(ds=axis.take(df.ds))
    opts = dict(models={"cycle": SeasonalNaive(3), "last": Naive()},
                levels=[90, 50], calibration_windows=2)
    select_opts = dict(**opts, h=3, backtest_h=2, n_windows=2, step_size=1, metric="mse")
    reference = select_forecast(df, freq=1, **select_opts)
    cutoff = axis[11].as_unit("ns")
    result = select_forecast(dates, freq=freq, expected_cutoff=cutoff, **select_opts)
    batch = select_forecast_batch(dates, freq=freq, expected_cutoff=cutoff, **select_opts)
    assert batch.failures == ()
    bt = backtest(dates, freq=freq, h=2, n_windows=2, metric="mse", **opts)
    ft = forecast(dates, freq=freq, h=3, **opts)
    for name, expected in vars(reference).items():
        for field in ("ds", "cutoff"):
            if field in expected:
                expected[field] = axis.take(expected[field])
        for output in (result, batch.success, bt, ft):
            if hasattr(output, name):
                pd.testing.assert_frame_equal(getattr(output, name), expected, check_exact=True)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_weekly_units_preserved_and_cutoff_validation(monkeypatch, unit):
    axis = pd.date_range("1999-12-27", periods=8, freq="W-MON", unit=unit)
    df = pd.concat([_store("C", axis[:7]), _store("A", axis[:6]), _store("B", axis[:5])])
    opts = dict(models={"last": Naive()}, freq="W-MON", h=1, n_windows=1)
    cutoff = axis[5].as_unit("ns")
    _no_models(monkeypatch)
    with pytest.raises(ValueError) as exc:
        select_forecast(df, expected_cutoff=cutoff, **opts)
    assert exc.value.code == "cutoff_mismatch"
    assert exc.value.context == dict(
        entity_id="B", actual_cutoff=axis[4].asm8, expected_cutoff=axis[5].asm8
    )
    assert exc.value.context["actual_cutoff"].dtype == np.dtype(f"datetime64[{unit}]")
    assert exc.value.context["expected_cutoff"].dtype == np.dtype(f"datetime64[{unit}]")

    bad_cutoffs = [
        1, "2000-01-03", pd.NaT, datetime(2000, 1, 3), np.datetime64("2000-01-03"),
        pd.Timestamp("2000-01-03", tz="UTC"),
        pd.Timestamp("2000-01-03 00:00:00.000000001"),
        pd.Timestamp("2000-01-04"),  # Tuesday
        pd.Timestamp("9999-12-27"),  # valid Mon, check non-Mon year edge below
    ]
    # 9999-12-27 is a valid anchor, so replace with out-of-range / wrong weekday.
    bad_cutoffs[-1] = pd.Timestamp("0001-01-02")  # Tuesday
    for value in bad_cutoffs:
        with pytest.raises(ValueError) as exc:
            select_forecast(df, expected_cutoff=value, **opts)
        assert exc.value.code == "invalid_option"
        assert exc.value.context == {"parameter": "expected_cutoff"}

    for bad_freq in ("W", "w-mon", "W-Mon", "1W-MON", "W-MONDAY", "W-MON "):
        with pytest.raises(ValueError) as exc:
            select_forecast(df, models={"last": Naive()}, freq=bad_freq, h=1, n_windows=1)
        assert exc.value.code == "invalid_option"
        assert exc.value.context == {"parameter": "freq"}
    monkeypatch.undo()

    batch = select_forecast_batch(df, expected_cutoff=cutoff, **opts)
    assert batch.success.selected.unique_id.tolist() == ["A"]
    assert batch.success.selected.ds.dtype == df.ds.dtype
    assert batch.success.selected.ds.iloc[0] == axis[6]
    assert [(f.entity_id, f.code, f.stage) for f in batch.failures] == [
        ("B", "cutoff_mismatch", "cutoff"),
        ("C", "cutoff_mismatch", "cutoff"),
    ]


def test_weekly_input_errors_boundaries_and_overflow(monkeypatch):
    axis = pd.date_range("2023-12-25", periods=6, freq="W-MON", unit="us")
    df = pd.concat([_store(uid, axis) for uid in "ABCDEF"], ignore_index=True)
    df.at[7, "ds"] = pd.NaT
    df.at[13, "ds"] += pd.Timedelta(1, "us")
    df.at[19, "ds"] += pd.Timedelta(1, "D")  # Tuesday
    df.at[25, "ds"] = axis[0]
    df = df.drop(31)
    opts = dict(models={"last": Naive()}, h=1, n_windows=1, freq="W-MON")
    _no_models(monkeypatch)
    for entry in (select_forecast, select_forecast_batch):
        with pytest.raises(InvalidDataError) as exc:
            entry(df.assign(ds=df.ds.dt.tz_localize("UTC")), **opts)
        assert exc.value.context == {"field": "ds"}
    with pytest.raises(InvalidDataError) as exc:
        select_forecast(df, **opts)
    assert exc.value.context == {"field": "ds", "position": 7}
    monkeypatch.undo()
    batch = select_forecast_batch(df, **opts)
    assert batch.success.selected.unique_id.tolist() == ["A"]
    assert [f.entity_id for f in batch.failures] == list("BCDEF")
    nat, off, wrong_day, duplicate, gap = batch.failures
    assert nat.context == dict(field="ds", position=7)
    assert off.context == dict(field="ds", position=13)
    assert wrong_day.context == dict(field="ds", position=19)
    assert duplicate.context == dict(entity_id="E", time=axis[0].asm8, positions=(24, 25))
    assert gap.context == dict(entity_id="F", time=axis[1].asm8)

    # Forecast overflow on W-MON ns boundary (2262-04-07), backtest still runs.
    edge = pd.date_range(end="2262-04-07", periods=6, freq="W-MON", unit="us").as_unit("ns")
    normal = pd.date_range(end="2024-03-04", periods=6, freq="W-MON", unit="ns")
    edge_df = pd.concat([_store("A", normal), _store("Z", edge)])
    _no_models(monkeypatch)
    for call in (lambda: forecast(edge_df, models={"last": Naive()}, freq="W-MON", h=1),
                 lambda: select_forecast(edge_df, **opts)):
        with pytest.raises(ValueError) as exc:
            call()
        assert exc.value.code == "time_overflow"
        assert exc.value.context == dict(entity_id="Z", last_time=edge[-1].asm8)
    monkeypatch.undo()
    bt = backtest(edge_df, **opts)
    assert bt.history.ds.tolist() == [normal[-1], edge[-1]]

    # Seconds unit at 0001 and 9999 not narrowed to ns.
    sec_df = _store("wide", np.array(["9999-12-13", "9999-12-20"], dtype="datetime64[s]"))
    res = select_forecast(sec_df, models={"last": Naive()}, freq="W-MON", h=1, n_windows=1,
                          expected_cutoff=pd.Timestamp("9999-12-20"))
    assert res.selected.ds.dtype == sec_df.ds.dtype
    assert res.selected.ds.iloc[0] == pd.Timestamp("9999-12-27")


def test_weekly_session_forecaster_and_window_total(monkeypatch):
    from batchforecast import Forecaster, SelectForecastSession

    axis = pd.date_range("2023-12-25", periods=8, freq="W-MON", unit="us")
    base = pd.concat([
        _store("A", axis).assign(y=np.arange(8, dtype=float) % 3),
        _store("B", axis).assign(y=np.arange(8, dtype=float) * 2),
    ], ignore_index=True)

    calls = []
    real_point = batchforecast_baselines.forecast_series

    def spy(y, spec, h):
        calls.append(len(y))
        return real_point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", spy)
    fc = Forecaster(models={"cycle": SeasonalNaive(2), "last": Naive()}, freq="W-MON")
    sess = fc.session(
        h=2, n_windows=2, step_size=1, metric="mse",
        score_unit="window_total", expected_cutoff=axis[-1], expected_ids=["A", "B"],
    )
    first = sess.update(base)
    assert first.status == "ok" and first.failures == ()
    assert len(calls) > 0
    first_calls = len(calls)

    # Row-reordered revision on B only recomputes B.
    rev = base.copy()
    rev.loc[rev.index[-1], "y"] += 5.0
    rev = rev.sample(frac=1, random_state=3).reset_index(drop=True)
    second = sess.update(rev)
    assert second.status == "ok"
    assert len(calls) - first_calls == first_calls // 2
    cold = fc.select_forecast(
        rev, h=2, n_windows=2, step_size=1, metric="mse",
        score_unit="window_total", expected_cutoff=axis[-1], expected_ids=["A", "B"],
    )
    pd.testing.assert_frame_equal(second.points, cold.points, check_exact=True)
    pd.testing.assert_frame_equal(second.summary, cold.summary, check_exact=True)

    # Wrong weekday on B isolates B; missing week on A isolates A.
    bad_b = rev.copy()
    b_last = bad_b.index[(bad_b.unique_id == "B") & (bad_b.ds == axis[-1])][0]
    bad_b.at[b_last, "ds"] += pd.Timedelta(1, "D")
    calls.clear()
    part = sess.update(bad_b)
    assert part.status == "partial"
    assert calls == []
    assert part.points.unique_id.unique().tolist() == ["A"]
    assert [(f.entity_id, f.stage, f.code) for f in part.failures] == [
        ("B", "input", "invalid_data")
    ]
    assert part.failures[0].context == {"field": "ds", "position": int(b_last)}

    bad_a = rev.drop(rev.index[(rev.unique_id == "A") & (rev.ds == axis[3])]).reset_index(drop=True)
    calls.clear()
    part_a = sess.update(bad_a)
    assert part_a.status == "partial"
    assert len(calls) == first_calls // 2  # only B recomputed (was evicted on prior batch)
    assert part_a.points.unique_id.unique().tolist() == ["B"]
    assert [(f.entity_id, f.stage, f.code) for f in part_a.failures] == [
        ("A", "timeline", "missing_time")
    ]
    assert part_a.failures[0].context == {"entity_id": "A", "time": axis[3].asm8}

    # Repairing A recomputes only A and matches cold select_forecast.
    calls.clear()
    repaired = sess.update(rev)
    assert repaired.status == "ok"
    assert len(calls) == first_calls // 2
    pd.testing.assert_frame_equal(repaired.points, cold.points, check_exact=True)
    pd.testing.assert_frame_equal(repaired.summary, cold.summary, check_exact=True)

    # Legacy SelectForecastSession also works directly on W-MON.
    legacy = SelectForecastSession(
        models={"last": Naive()}, freq="W-MON", h=1, n_windows=1, expected_cutoff=axis[-1],
    )
    leg_res = legacy.update(base)
    assert leg_res.failures == ()
    assert leg_res.success.selected.ds.tolist() == [axis[-1] + pd.Timedelta(days=7)] * 2
