from calendar import monthrange
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from batchforecast_series_plan import (
    SeriesPlanError, make_future_times, plan_backtest, plan_future, prepare_series,
    validate_freq, validate_last_time,
)


def _prepare(times, freq):
    return prepare_series(["a"]*len(times), times, list(range(len(times))), freq=freq)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("freq,dates", [
    ("h", ["1969-12-31T23", "1970-01-01T00", "1970-01-01T01"]),
    ("ME", ["1969-12-31", "1970-01-31", "1970-02-28"]),
    ("ME", ["1900-01-31", "1900-02-28", "1900-03-31"]),
    ("ME", ["2000-01-31", "2000-02-29", "2000-03-31"]),
    ("ME", ["2100-01-31", "2100-02-28", "2100-03-31"]),
])
def test_calendar_roundtrip_and_errors(unit, freq, dates):
    times = np.array(dates, dtype=f"datetime64[{unit}]")
    opposite = times.astype(times.dtype.newbyteorder("S"))
    series = _prepare(opposite[::-1], freq)
    assert not series[0].times.flags.writeable
    np.testing.assert_array_equal(series[0].times, times)
    assert series[0].values.tolist() == [2, 1, 0]
    plan, = plan_backtest(series, h=2, n_windows=1)
    window, = plan.windows
    forecast = make_future_times(window.cutoff, freq=freq, h=2)
    assert forecast.dtype == times.dtype
    np.testing.assert_array_equal(forecast, window.target_times)
    np.testing.assert_array_equal(forecast, times[1:])
    for bad, code in [(opposite[[2, 0]], "missing_time"), (opposite[[1, 1]], "duplicate_time")]:
        with pytest.raises(SeriesPlanError) as e:
            _prepare(bad, freq)
        assert e.value.code == code
        assert e.value.context == {"entity_id": "a", "time": times[1]}
        assert e.value.context["time"].dtype == times.dtype
    for bad in [np.datetime64("NaT", unit), times[1] + np.timedelta64(1, unit)]:
        with pytest.raises(SeriesPlanError) as e:
            _prepare([times[0], bad], freq)
        assert e.value.code == "invalid_data"
        assert e.value.context == {"field": "times", "position": 1}
        with pytest.raises(SeriesPlanError) as e:
            validate_last_time(bad, freq=freq)
        assert e.value.context == {"field": "last_time"}


@pytest.mark.parametrize("freq,unit,first,penultimate,last", [
    ("h", "ns", "1677-09-21T01", "2262-04-11T22", "2262-04-11T23"),
    ("ME", "ns", "1677-09-30", "2262-02-28", "2262-03-31"),
    ("h", "s", "0001-01-01T00", "9999-12-31T22", "9999-12-31T23"),
    ("ME", "us", "0001-01-31", "9999-11-30", "9999-12-31"),
])
def test_calendar_boundaries(freq, unit, first, penultimate, last):
    early, prev, end = (np.datetime64(d, unit) for d in (first, penultimate, last))
    assert validate_last_time(early, freq=freq) == early
    assert validate_last_time(end, freq=freq) == end
    assert make_future_times(prev, freq=freq, h=1)[0] == end
    series = _prepare([prev, end], freq)
    assert plan_backtest(series, h=1, n_windows=1)[0].windows[0].cutoff == prev
    with pytest.raises(SeriesPlanError) as exc:
        plan_future(series, freq=freq, h=1)
    assert exc.value.code == "time_overflow"
    assert exc.value.context == {"entity_id": "a", "last_time": end}
    for h in [2, 10**5000]:
        with pytest.raises(SeriesPlanError) as exc:
            make_future_times(prev, freq=freq, h=h)
        assert exc.value.code == "time_overflow"
    with pytest.raises(SeriesPlanError) as exc:
        _prepare([early, end], freq)
    assert exc.value.code == "missing_time"
    assert exc.value.context["time"] == make_future_times(early, freq=freq, h=1)[0]


@pytest.mark.parametrize("freq", ["h", "ME"])
def test_calendar_rejects_wrong_input_without_coercion(freq):
    for bad in [np.datetime64("0000-12-31", "s"), np.datetime64("10000-01-31", "us"),
                np.datetime64("1970-01-31", "D"), np.datetime64("1970-01-31", "2s"),
                datetime(2000, 1, 31, tzinfo=timezone.utc), "2000-01-31"]:
        with pytest.raises(SeriesPlanError):
            _prepare([bad], freq)
        with pytest.raises(SeriesPlanError):
            make_future_times(bad, freq=freq, h=1)
    with pytest.raises(SeriesPlanError):
        _prepare([np.datetime64("0001-01-31", "s"), np.datetime64("2000-01-31", "ns")], freq)
    if freq == "ME":
        for day in ["2000-02-28", "1900-02-27", "2024-04-01", "2024-04-30T01"]:
            with pytest.raises(SeriesPlanError):
                _prepare([np.datetime64(day, "s")], freq)


def test_month_end_across_centuries_and_overlapping_visible_prefixes():
    # Gregorian oracle spans non-leap 1900/2100 and leap 2000.
    ends = np.array([
        datetime(year, month, monthrange(year, month)[1])
        for year in range(1899, 2101) for month in range(1, 13)
    ], dtype="datetime64[s]")
    future = make_future_times(ends[0], freq="ME", h=len(ends) - 1)
    np.testing.assert_array_equal(future, ends[1:])

    # Nov 2099 to Apr 2100: first train on Nov only, then through Jan.
    history = ends[-14:-8]
    series = _prepare(history, "ME")
    plan, = plan_backtest(series, h=3, n_windows=2, step_size=2)
    assert plan.min_train_len == 1
    first, second = plan.windows
    for window, start, stop in [(first, 1, 4), (second, 3, 6)]:
        assert (window.train_end, window.target_start, window.target_end) == (start, start, stop)
        assert window.cutoff == history[start - 1]
        np.testing.assert_array_equal(window.target_times, history[start:stop])
    assert first.target_times[-1] == second.target_times[0] == np.datetime64("2100-02-28")


_WEEKLY_SPECS = [
    ("W-MON", 0, "1969-12-29", "1970-01-05", "1970-01-12"),
    ("W-TUE", 1, "1969-12-30", "1970-01-06", "1970-01-13"),
    ("W-WED", 2, "1969-12-31", "1970-01-07", "1970-01-14"),
    ("W-THU", 3, "1969-12-25", "1970-01-01", "1970-01-08"),
    ("W-FRI", 4, "1969-12-26", "1970-01-02", "1970-01-09"),
    ("W-SAT", 5, "1969-12-27", "1970-01-03", "1970-01-10"),
    ("W-SUN", 6, "1969-12-28", "1970-01-04", "1970-01-11"),
]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("freq,weekday,d0,d1,d2", _WEEKLY_SPECS)
def test_weekly_all_anchors_roundtrip_and_errors(unit, freq, weekday, d0, d1, d2):
    assert validate_freq(freq) == freq
    times = np.array([d0, d1, d2], dtype=f"datetime64[{unit}]")
    # Sanity check against stdlib date.weekday().
    for d in (d0, d1, d2):
        assert date.fromisoformat(d).weekday() == weekday
    opposite = times.astype(times.dtype.newbyteorder("S"))
    series = _prepare(opposite[::-1], freq)
    assert not series[0].times.flags.writeable
    assert np.datetime_data(series[0].times.dtype) == np.datetime_data(times.dtype)
    np.testing.assert_array_equal(series[0].times, times)
    assert series[0].values.tolist() == [2, 1, 0]

    plan, = plan_backtest(series, h=2, n_windows=1)
    window, = plan.windows
    future = make_future_times(window.cutoff, freq=freq, h=2)
    assert future.dtype == times.dtype
    np.testing.assert_array_equal(future, window.target_times)
    np.testing.assert_array_equal(future, times[1:])

    for bad, code in [(opposite[[2, 0]], "missing_time"), (opposite[[1, 1]], "duplicate_time")]:
        with pytest.raises(SeriesPlanError) as e:
            _prepare(bad, freq)
        assert e.value.code == code
        assert e.value.context == {"entity_id": "a", "time": times[1]}
        assert e.value.context["time"].dtype == times.dtype

    # Reject NaT, +1 tick after midnight, -1 tick before midnight (pre-epoch), and wrong weekday.
    bads = [
        np.datetime64("NaT", unit),
        times[1] + np.timedelta64(1, unit),
        times[0] - np.timedelta64(1, unit),
        times[1] + np.timedelta64(1, "D"),
        times[0] - np.timedelta64(1, "D"),
    ]
    for bad in bads:
        with pytest.raises(SeriesPlanError) as e:
            _prepare([times[0], bad], freq)
        assert e.value.code == "invalid_data"
        assert e.value.context == {"field": "times", "position": 1}
        with pytest.raises(SeriesPlanError) as e:
            validate_last_time(bad, freq=freq)
        assert e.value.context == {"field": "last_time"}


def test_weekly_rejects_invalid_freq_and_wrong_input():
    for bad_freq in (
        "W", "w-mon", "W-mon", "W-Mon", "W-tue", "W-MONDAY",
        "1W-MON", "2W-MON", "W-MON ", " W-MON", "W-FOO", "week",
    ):
        with pytest.raises(SeriesPlanError) as exc:
            validate_freq(bad_freq)
        assert exc.value.code == "invalid_option"
        assert exc.value.context == {"parameter": "freq"}

    for bad in [
        np.datetime64("0000-12-25", "s"),  # Monday in year 0
        np.datetime64("10000-01-03", "us"),  # Monday in year 10000
        np.datetime64("2024-01-01", "D"),
        np.datetime64("2024-01-01", "2s"),
        np.datetime64("2024-01-01", "W"),
        datetime(2024, 1, 1, tzinfo=timezone.utc),
        date(2024, 1, 1),
        "2024-01-01",
    ]:
        with pytest.raises(SeriesPlanError):
            _prepare([bad], "W-MON")
        with pytest.raises(SeriesPlanError):
            make_future_times(bad, freq="W-MON", h=1)

    with pytest.raises(SeriesPlanError):
        _prepare([np.datetime64("2024-01-01", "s"), np.datetime64("2024-01-08", "ns")], "W-MON")


def test_string_one_freq_normalization_and_mismatch_hints():
    assert validate_freq(1) == 1
    assert validate_freq("1") == 1
    assert validate_freq(np.int64(1)) == 1
    assert validate_freq(np.str_("1")) == 1

    for bad in (" 1", "1 ", "01", "+1", "1.0", 1.0, np.float64(1.0), True, False, np.bool_(True),
                np.timedelta64(1, "ns"), 2, "2", "d", "1D", None):
        with pytest.raises(SeriesPlanError) as exc:
            validate_freq(bad)
        assert exc.value.code == "invalid_option"
        assert exc.value.context == {"parameter": "freq"}
        assert "integer periods are not calendar dates" in str(exc.value)

    p_int = prepare_series(["A", "A"], [1, 2], [10.0, 20.0], freq=1)
    p_str = prepare_series(["A", "A"], [1, 2], [10.0, 20.0], freq="1")
    np.testing.assert_array_equal(p_int[0].times, p_str[0].times)
    np.testing.assert_array_equal(p_int[0].values, p_str[0].values)
    np.testing.assert_array_equal(
        make_future_times(2, freq="1", h=2),
        make_future_times(2, freq=1, h=2),
    )
    assert validate_last_time(2, freq="1") == validate_last_time(2, freq=1) == 2

    with pytest.raises(SeriesPlanError) as dt_exc:
        prepare_series(["A", "A"], np.array(["2026-11-02", "2026-11-03"], dtype="datetime64[us]"), [1.0, 2.0], freq=1)
    assert dt_exc.value.code == "invalid_data"
    assert "'D'" in str(dt_exc.value)

    with pytest.raises(SeriesPlanError) as last_dt_exc:
        validate_last_time(np.datetime64("2026-11-02", "D"), freq="1")
    assert last_dt_exc.value.code == "invalid_data"
    assert "'D'" in str(last_dt_exc.value)

    with pytest.raises(SeriesPlanError) as int_daily_exc:
        prepare_series(["A", "A"], np.array([1, 2], dtype=np.int64), [1.0, 2.0], freq="D")
    assert int_daily_exc.value.code == "invalid_data"
    assert "freq=1" in str(int_daily_exc.value)

    with pytest.raises(SeriesPlanError) as int_weekly_exc:
        prepare_series(["A", "A"], np.array([1, 2], dtype=np.int64), [1.0, 2.0], freq="W-MON")
    assert int_weekly_exc.value.code == "invalid_data"
    assert "freq=1" in str(int_weekly_exc.value)


    # Every non-Monday day in a week is rejected for W-MON.
    base = np.datetime64("2024-01-01", "s")  # Monday
    for offset in range(1, 7):
        with pytest.raises(SeriesPlanError) as exc:
            _prepare([base, base + np.timedelta64(offset, "D")], "W-MON")
        assert exc.value.code == "invalid_data"
        assert exc.value.context == {"field": "times", "position": 1}


@pytest.mark.parametrize("freq,unit,first,penultimate,last", [
    ("W-MON", "s", "0001-01-01", "9999-12-20", "9999-12-27"),
    ("W-MON", "ms", "0001-01-01", "9999-12-20", "9999-12-27"),
    ("W-MON", "us", "0001-01-01", "9999-12-20", "9999-12-27"),
    ("W-MON", "ns", "1677-09-27", "2262-03-31", "2262-04-07"),
    ("W-FRI", "ns", "1677-09-24", "2262-04-04", "2262-04-11"),
    ("W-SAT", "ns", "1677-09-25", "2262-03-29", "2262-04-05"),
    ("W-SUN", "s", "0001-01-07", "9999-12-19", "9999-12-26"),
])
def test_weekly_boundaries_and_overflow(freq, unit, first, penultimate, last):
    # Verify boundary anchor weekday against stdlib date.
    expected_wd = [w for f, w, *_ in _WEEKLY_SPECS if f == freq][0]
    for d in (first, penultimate, last):
        assert date.fromisoformat(d).weekday() == expected_wd
    early, prev, end = (np.datetime64(d, unit) for d in (first, penultimate, last))
    assert validate_last_time(early, freq=freq) == early
    assert validate_last_time(end, freq=freq) == end
    assert make_future_times(prev, freq=freq, h=1)[0] == end
    series = _prepare([prev, end], freq)
    assert plan_backtest(series, h=1, n_windows=1)[0].windows[0].cutoff == prev
    with pytest.raises(SeriesPlanError) as exc:
        plan_future(series, freq=freq, h=1)
    assert exc.value.code == "time_overflow"
    assert exc.value.context == {"entity_id": "a", "last_time": end}
    for h in [2, 10**5000]:
        with pytest.raises(SeriesPlanError) as exc:
            make_future_times(prev, freq=freq, h=h)
        assert exc.value.code == "time_overflow"
    with pytest.raises(SeriesPlanError) as exc:
        _prepare([early, end], freq)
    assert exc.value.code == "missing_time"
    assert exc.value.context["time"] == make_future_times(early, freq=freq, h=1)[0]


def test_weekly_ns_span_over_292_years_and_cross_century_oracle():
    # Span from 1677-09-27 to 2262-04-07 is 30498 weeks; h*7*86400e9 > INT64_MAX.
    first_mon = date(1677, 9, 27)
    last_mon = date(2262, 4, 7)
    span_weeks = (last_mon - first_mon).days // 7
    assert span_weeks * 7 * 86_400_000_000_000 > (1 << 63) - 1
    start = np.datetime64(first_mon.isoformat(), "ns")
    future = make_future_times(start, freq="W-MON", h=span_weeks)
    assert future.dtype == np.dtype("datetime64[ns]")
    assert future[0] == np.datetime64((first_mon + timedelta(days=7)).isoformat(), "ns")
    assert future[-1] == np.datetime64(last_mon.isoformat(), "ns")
    with pytest.raises(SeriesPlanError) as exc:
        make_future_times(start, freq="W-MON", h=span_weeks + 1)
    assert exc.value.code == "time_overflow"

    # Cross-century oracle including non-leap 1900/2100 and leap 2000.
    start_d = date(1899, 12, 25)  # Monday
    assert start_d.weekday() == 0
    weeks = [start_d + timedelta(days=7 * i) for i in range(10500)]
    arr = np.array([d.isoformat() for d in weeks], dtype="datetime64[s]")
    out = make_future_times(arr[0], freq="W-MON", h=len(arr) - 1)
    np.testing.assert_array_equal(out, arr[1:])


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("dates", [
    ["1969-12-31", "1970-03-31", "1970-06-30"],
    ["1900-03-31", "1900-06-30", "1900-09-30"],
    ["2023-12-31", "2024-03-31", "2024-06-30"],
    ["2024-09-30", "2024-12-31", "2025-03-31"],
    ["2099-12-31", "2100-03-31", "2100-06-30"],
])
def test_quarter_end_roundtrip_and_errors(unit, dates):
    assert validate_freq("QE") == "QE"
    times = np.array(dates, dtype=f"datetime64[{unit}]")
    opposite = times.astype(times.dtype.newbyteorder("S"))
    series = _prepare(opposite[::-1], "QE")
    assert not series[0].times.flags.writeable
    assert np.datetime_data(series[0].times.dtype) == np.datetime_data(times.dtype)
    np.testing.assert_array_equal(series[0].times, times)
    assert series[0].values.tolist() == [2, 1, 0]

    plan, = plan_backtest(series, h=2, n_windows=1)
    window, = plan.windows
    forecast = make_future_times(window.cutoff, freq="QE", h=2)
    assert forecast.dtype == times.dtype
    np.testing.assert_array_equal(forecast, window.target_times)
    np.testing.assert_array_equal(forecast, times[1:])

    for bad, code in [(opposite[[2, 0]], "missing_time"), (opposite[[1, 1]], "duplicate_time")]:
        with pytest.raises(SeriesPlanError) as e:
            _prepare(bad, "QE")
        assert e.value.code == code
        assert e.value.context == {"entity_id": "a", "time": times[1]}
        assert e.value.context["time"].dtype == times.dtype

    # Reject NaT, +1 tick after midnight, -1 tick before midnight, day before, and day after.
    bads = [
        np.datetime64("NaT", unit),
        times[1] + np.timedelta64(1, unit),
        times[0] - np.timedelta64(1, unit),
        times[1] - np.timedelta64(1, "D"),
        times[1] + np.timedelta64(1, "D"),
    ]
    for bad in bads:
        with pytest.raises(SeriesPlanError) as e:
            _prepare([times[0], bad], "QE")
        assert e.value.code == "invalid_data"
        assert e.value.context == {"field": "times", "position": 1}
        with pytest.raises(SeriesPlanError) as e:
            validate_last_time(bad, freq="QE")
        assert e.value.context == {"field": "last_time"}


@pytest.mark.parametrize("unit,first,penultimate,last", [
    ("s", "0001-03-31", "9999-09-30", "9999-12-31"),
    ("ms", "0001-03-31", "9999-09-30", "9999-12-31"),
    ("us", "0001-03-31", "9999-09-30", "9999-12-31"),
    ("ns", "1677-09-30", "2261-12-31", "2262-03-31"),
])
def test_quarter_end_boundaries_and_overflow(unit, first, penultimate, last):
    early, prev, end = (np.datetime64(d, unit) for d in (first, penultimate, last))
    assert validate_last_time(early, freq="QE") == early
    assert validate_last_time(end, freq="QE") == end
    assert make_future_times(prev, freq="QE", h=1)[0] == end
    series = _prepare([prev, end], "QE")
    assert plan_backtest(series, h=1, n_windows=1)[0].windows[0].cutoff == prev
    with pytest.raises(SeriesPlanError) as exc:
        plan_future(series, freq="QE", h=1)
    assert exc.value.code == "time_overflow"
    assert exc.value.context == {"entity_id": "a", "last_time": end}
    for h in [2, 10**5000]:
        with pytest.raises(SeriesPlanError) as exc:
            make_future_times(prev, freq="QE", h=h)
        assert exc.value.code == "time_overflow"
        assert exc.value.context == {"last_time": prev}
    with pytest.raises(SeriesPlanError) as exc:
        _prepare([early, end], "QE")
    assert exc.value.code == "missing_time"
    assert exc.value.context["time"] == make_future_times(early, freq="QE", h=1)[0]
    assert exc.value.context["time"].dtype == early.dtype


def test_quarter_end_max_spans_and_cross_century_oracle():
    # Full ns span: 1677-09-30 to 2262-03-31 is 2338 quarters (>292y, exceeds int64 ns step).
    ns_start = np.datetime64("1677-09-30", "ns")
    ns_end = np.datetime64("2262-03-31", "ns")
    ns_span = (2262 - 1677) * 4 - 2
    assert ns_span * 91 * 86_400_000_000_000 > (1 << 63) - 1
    ns_future = make_future_times(ns_start, freq="QE", h=ns_span)
    assert ns_future.dtype == np.dtype("datetime64[ns]")
    assert ns_future[0] == np.datetime64("1677-12-31", "ns")
    assert ns_future[-1] == ns_end
    with pytest.raises(SeriesPlanError) as exc:
        make_future_times(ns_start, freq="QE", h=ns_span + 1)
    assert exc.value.code == "time_overflow"

    # Full Gregorian s span: 0001-03-31 to 9999-12-31 is 39995 quarters.
    s_start = np.datetime64("0001-03-31", "s")
    s_end = np.datetime64("9999-12-31", "s")
    s_span = (9999 - 1) * 4 + 3
    s_future = make_future_times(s_start, freq="QE", h=s_span)
    assert s_future.dtype == np.dtype("datetime64[s]")
    assert s_future[0] == np.datetime64("0001-06-30", "s")
    assert s_future[-1] == s_end
    with pytest.raises(SeriesPlanError) as exc:
        make_future_times(s_start, freq="QE", h=s_span + 1)
    assert exc.value.code == "time_overflow"

    # Cross-century oracle (non-leap 1900/2100, leap 2000) across full prepared history.
    ends = np.array([
        datetime(year, month, monthrange(year, month)[1])
        for year in range(1899, 2101) for month in (3, 6, 9, 12)
    ], dtype="datetime64[s]")
    future = make_future_times(ends[0], freq="QE", h=len(ends) - 1)
    np.testing.assert_array_equal(future, ends[1:])

    # Full history prepare_series and overlapping backtest windows crossing 2099->2100.
    full = _prepare(ends, "QE")
    np.testing.assert_array_equal(full[0].times, ends)
    history = ends[-6:]  # 2099-09-30 .. 2100-12-31
    series = _prepare(history, "QE")
    plan, = plan_backtest(series, h=3, n_windows=2, step_size=2)
    assert plan.min_train_len == 1
    first, second = plan.windows
    for window, start, stop in [(first, 1, 4), (second, 3, 6)]:
        assert (window.train_end, window.target_start, window.target_end) == (start, start, stop)
        assert window.cutoff == history[start - 1]
        np.testing.assert_array_equal(window.target_times, history[start:stop])
    assert first.target_times[-1] == second.target_times[0] == np.datetime64("2100-06-30", "s")


def test_quarter_end_rejects_invalid_freq_and_wrong_input():
    for bad_freq in (
        "Q", "q", "qe", "Qe", "QE-DEC", "QE-MAR", "QE-JUN", "QE-SEP",
        "QS", "QS-JAN", "Q-DEC", "1QE", "2QE", "QE ", " QE", "quarterly",
    ):
        with pytest.raises(SeriesPlanError) as exc:
            validate_freq(bad_freq)
        assert exc.value.code == "invalid_option"
        assert exc.value.context == {"parameter": "freq"}

    for bad in [
        np.datetime64("0000-12-31", "s"),
        np.datetime64("10000-03-31", "us"),
        np.datetime64("2024-03-31", "D"),
        np.datetime64("2024-03-31", "2s"),
        np.datetime64("2024-03", "M"),
        "2024Q1",
        datetime(2024, 3, 31, tzinfo=timezone.utc),
        datetime(2024, 3, 31),
        date(2024, 3, 31),
        "2024-03-31",
    ]:
        with pytest.raises(SeriesPlanError) as exc:
            _prepare([bad], "QE")
        assert exc.value.code == "invalid_data"
        with pytest.raises(SeriesPlanError) as exc:
            make_future_times(bad, freq="QE", h=1)
        assert exc.value.code == "invalid_data"
        assert exc.value.context == {"field": "last_time"}

    # All 8 non-quarter month-ends in a leap year plus non-midnight/off-anchor dates.
    anchor = np.datetime64("2024-03-31", "s")
    for non_qe in (
        "2024-01-31", "2024-02-29", "2024-04-30", "2024-05-31",
        "2024-07-31", "2024-08-31", "2024-10-31", "2024-11-30",
        "2024-03-30", "2024-04-01", "2024-03-31T01", "2024-03-31T00:00:01",
    ):
        bad = np.datetime64(non_qe, "s")
        with pytest.raises(SeriesPlanError) as exc:
            _prepare([anchor, bad], "QE")
        assert exc.value.code == "invalid_data"
        assert exc.value.context == {"field": "times", "position": 1}
        with pytest.raises(SeriesPlanError) as exc:
            validate_last_time(bad, freq="QE")
        assert exc.value.code == "invalid_data"
        assert exc.value.context == {"field": "last_time"}

    # Mixed units rejected.
    with pytest.raises(SeriesPlanError) as exc:
        _prepare([np.datetime64("2024-03-31", "s"), np.datetime64("2024-06-30", "ns")], "QE")
    assert exc.value.code == "invalid_data"

    # Integer times rejected with freq=1 hint; QE datetime64 rejected for freq=1 with 'QE' hint.
    with pytest.raises(SeriesPlanError) as int_exc:
        prepare_series(["A", "A"], np.array([1, 2], dtype=np.int64), [1.0, 2.0], freq="QE")
    assert int_exc.value.code == "invalid_data"
    assert "freq=1" in str(int_exc.value)

    with pytest.raises(SeriesPlanError) as dt_exc:
        prepare_series(
            ["A", "A"],
            np.array(["2024-03-31", "2024-06-30"], dtype="datetime64[us]"),
            [1.0, 2.0],
            freq=1,
        )
    assert dt_exc.value.code == "invalid_data"
    assert "'QE'" in str(dt_exc.value)

    with pytest.raises(SeriesPlanError) as last_dt_exc:
        validate_last_time(np.datetime64("2024-03-31", "s"), freq=1)
    assert last_dt_exc.value.code == "invalid_data"
    assert "'QE'" in str(last_dt_exc.value)


def test_quarter_end_multi_entity_and_matches_integer_planning():
    # Interleaved, unsorted entities with distinct lengths and year/leap-year crossings.
    t_a = ["2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30"]
    v_a = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    t_b = ["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31", "2024-03-31", "2024-06-30", "2024-09-30"]
    v_b = [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0]
    t_c = ["2024-09-30", "2024-12-31", "2025-03-31", "2025-06-30", "2025-09-30"]
    v_c = [30.0, 31.0, 32.0, 33.0, 34.0]

    raw_rows = (
        [("B", t_b[i], i + 1, v_b[i]) for i in [5, 0, 7, 2, 4, 1, 6, 3]]
        + [("A", t_a[i], i + 1, v_a[i]) for i in [4, 1, 5, 0, 3, 2]]
        + [("C", t_c[i], i + 1, v_c[i]) for i in [2, 4, 0, 3, 1]]
    )
    ids = [r[0] for r in raw_rows]
    # Homogeneous list of np.datetime64 scalars exercises the sequence input path too.
    q_times = [np.datetime64(r[1], "us") for r in raw_rows]
    i_times = [r[2] for r in raw_rows]
    vals = [r[3] for r in raw_rows]

    q_prepared = prepare_series(ids, q_times, vals, freq="QE")
    i_prepared = prepare_series(ids, i_times, vals, freq=1)
    assert [s.entity_id for s in q_prepared] == ["A", "B", "C"]
    for qs, is_, exp_dates in zip(q_prepared, i_prepared, [t_a, t_b, t_c]):
        assert not qs.times.flags.writeable and not qs.values.flags.writeable
        assert qs.times.dtype == np.dtype("datetime64[us]")
        np.testing.assert_array_equal(qs.times, np.array(exp_dates, dtype="datetime64[us]"))
        np.testing.assert_array_equal(qs.values, is_.values)

    q_horizons = plan_future(q_prepared, freq="QE", h=2)
    assert [h.entity_id for h in q_horizons] == ["A", "B", "C"]
    for h in q_horizons:
        assert not h.future_times.flags.writeable
        assert h.future_times.dtype == np.dtype("datetime64[us]")
    np.testing.assert_array_equal(
        q_horizons[0].future_times, np.array(["2024-12-31", "2025-03-31"], dtype="datetime64[us]")
    )
    np.testing.assert_array_equal(
        q_horizons[1].future_times, np.array(["2024-12-31", "2025-03-31"], dtype="datetime64[us]")
    )
    np.testing.assert_array_equal(
        q_horizons[2].future_times, np.array(["2025-12-31", "2026-03-31"], dtype="datetime64[us]")
    )

    q_plans = plan_backtest(q_prepared, h=2, n_windows=2, step_size=1)
    i_plans = plan_backtest(i_prepared, h=2, n_windows=2, step_size=1)
    for qp, ip, qs, is_ in zip(q_plans, i_plans, q_prepared, i_prepared):
        assert qp.entity_id == ip.entity_id
        assert qp.min_train_len == ip.min_train_len
        assert len(qp.windows) == len(ip.windows)
        for qw, iw in zip(qp.windows, ip.windows):
            assert (qw.train_end, qw.target_start, qw.target_end) == (
                iw.train_end, iw.target_start, iw.target_end
            )
            assert qw.cutoff == qs.times[qw.train_end - 1]
            assert not qw.target_times.flags.writeable
            np.testing.assert_array_equal(qw.target_times, qs.times[qw.target_start:qw.target_end])
            np.testing.assert_array_equal(qs.values[:qw.train_end], is_.values[:iw.train_end])
            np.testing.assert_array_equal(
                qs.values[qw.target_start:qw.target_end],
                is_.values[iw.target_start:iw.target_end],
            )

    # All-or-nothing overflow check across multiple entities: entity B hits ns max.
    edge_series = prepare_series(
        ["A", "B"],
        np.array(["2024-03-31", "2262-03-31"], dtype="datetime64[ns]"),
        [1.0, 2.0],
        freq="QE",
    )
    with pytest.raises(SeriesPlanError) as exc:
        plan_future(edge_series, freq="QE", h=1)
    assert exc.value.code == "time_overflow"
    assert exc.value.context == {"entity_id": "B", "last_time": np.datetime64("2262-03-31", "ns")}
