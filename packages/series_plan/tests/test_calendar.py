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
