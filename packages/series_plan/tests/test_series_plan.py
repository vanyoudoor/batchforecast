from datetime import date

import numpy as np
import pytest

from batchforecast_series_plan import (
    SeriesPlanError,
    WindowBounds,
    make_future_times,
    normalize_int_times,
    plan_backtest,
    plan_future,
    plan_windows,
    prepare_series,
    window_span,
)


def test_prepare_and_plan_future_integer_interleaved():
    prepared = prepare_series(
        entity_ids=["B", "A", "B", "A", "A", "B"],
        times=[3, 2, 1, 3, 1, 2],
        values=[30, 8, 10, 2, 2, 20],
        freq=1,
    )
    assert [s.entity_id for s in prepared] == ["A", "B"]
    assert np.array_equal(prepared[0].times, np.array([1, 2, 3], dtype=np.int64))
    assert np.array_equal(prepared[0].values, np.array([2.0, 8.0, 2.0]))
    assert np.array_equal(prepared[1].times, np.array([1, 2, 3], dtype=np.int64))
    assert np.array_equal(prepared[1].values, np.array([10.0, 20.0, 30.0]))
    assert not prepared[0].values.flags.writeable

    horizons = plan_future(prepared, freq=1, h=2)
    assert [h.entity_id for h in horizons] == ["A", "B"]
    assert np.array_equal(horizons[0].future_times, np.array([4, 5], dtype=np.int64))
    assert np.array_equal(horizons[1].future_times, np.array([4, 5], dtype=np.int64))


def test_prepare_and_plan_future_daily_different_end_dates_and_leap_day():
    prepared = prepare_series(
        entity_ids=["A", "A", "B", "B"],
        times=[date(2024, 2, 28), date(2024, 2, 29), date(2024, 3, 1), date(2024, 3, 2)],
        values=[1, 2, 3, 4],
        freq="D",
    )
    horizons = plan_future(prepared, freq="D", h=2)
    assert np.array_equal(
        horizons[0].future_times, np.array(["2024-03-01", "2024-03-02"], dtype="datetime64[D]")
    )
    assert np.array_equal(
        horizons[1].future_times, np.array(["2024-03-03", "2024-03-04"], dtype="datetime64[D]")
    )
    assert np.array_equal(
        make_future_times(date(2024, 2, 28), freq="D", h=2),
        np.array(["2024-02-29", "2024-03-01"], dtype="datetime64[D]"),
    )


def test_rejects_duplicate_and_missing_times():
    with pytest.raises(SeriesPlanError, match="duplicate") as dup_exc:
        prepare_series(["A", "A"], [1, 1], [2.0, 3.0], freq=1)
    assert dup_exc.value.code == "duplicate_time"
    assert dup_exc.value.context == {"entity_id": "A", "time": 1}

    with pytest.raises(SeriesPlanError, match="missing") as gap_exc:
        prepare_series(["A", "A"], [1, 4], [2.0, 4.0], freq=1)
    assert gap_exc.value.code == "missing_time"
    assert gap_exc.value.context == {"entity_id": "A", "time": 2}

    # Extreme int64 and datetime64[ns] spans compute exact first missing time without diff overflow.
    i64_min, i64_max = -(1 << 63), (1 << 63) - 1
    with pytest.raises(SeriesPlanError) as wide_int_exc:
        prepare_series(["A", "A"], [i64_min, i64_max], [1.0, 2.0], freq=1)
    assert wide_int_exc.value.code == "missing_time"
    assert wide_int_exc.value.context == {"entity_id": "A", "time": i64_min + 1}

    ns_times = np.array(["1677-09-22", "2262-04-11"], dtype="datetime64[ns]")
    with pytest.raises(SeriesPlanError) as wide_ns_exc:
        prepare_series(["A", "A"], ns_times, [1.0, 2.0], freq="D")
    assert wide_ns_exc.value.code == "missing_time"
    assert wide_ns_exc.value.context == {
        "entity_id": "A",
        "time": np.datetime64("1677-09-23", "ns"),
    }


def test_freq_validation_invalid_times_and_future_overflow():
    for bad_freq in (True, 1.0, 1 + 0j, 2, "d", "1D", np.timedelta64(1, "ns"), None):
        with pytest.raises(SeriesPlanError) as exc_info:
            prepare_series(["A"], [1], [1.0], freq=bad_freq)
        assert isinstance(exc_info.value, ValueError)
        assert exc_info.value.code == "invalid_option"
        assert exc_info.value.context == {"parameter": "freq"}

    # Invalid elements locate 0-based position in batchforecast_series_plan.
    with pytest.raises(SeriesPlanError) as nat_exc:
        prepare_series(
            ["A", "A"],
            np.array(["2024-02-28", "NaT"], dtype="datetime64[us]"),
            [1.0, 2.0],
            freq="D",
        )
    assert nat_exc.value.code == "invalid_data"
    assert nat_exc.value.context == {"field": "times", "position": 1}

    with pytest.raises(SeriesPlanError) as noon_exc:
        prepare_series(
            ["A", "A"],
            np.array(["2024-02-28T00:00:00", "2024-02-29T12:00:00"], dtype="datetime64[s]"),
            [1.0, 2.0],
            freq="D",
        )
    assert noon_exc.value.code == "invalid_data"
    assert noon_exc.value.context == {"field": "times", "position": 1}

    # timedelta64 arrays are rejected as invalid_data for freq=1 (not treated as int64).
    for td_unit in ("D", "ns"):
        with pytest.raises(SeriesPlanError) as td_exc:
            prepare_series(
                ["A", "A"],
                np.array([1, 2], dtype=f"timedelta64[{td_unit}]"),
                [1.0, 2.0],
                freq=1,
            )
        assert td_exc.value.code == "invalid_data"
        assert td_exc.value.context == {"field": "times"}

    # Non-native big-endian datetime64[ns]: valid midnight advances preserving unit; noon is rejected.
    be_valid = np.array(["2024-02-28", "2024-02-29"], dtype=">M8[ns]")
    be_prepared = prepare_series(["A", "A"], be_valid, [1.0, 2.0], freq="D")
    be_horizons = plan_future(be_prepared, freq="D", h=1)
    assert be_horizons[0].future_times.dtype == np.dtype("datetime64[ns]")
    assert be_horizons[0].future_times[0] == np.datetime64("2024-03-01", "ns")

    be_noon = np.array(["2024-02-28T00:00:00", "2024-02-29T12:00:00"], dtype=">M8[ns]")
    with pytest.raises(SeriesPlanError) as be_noon_exc:
        prepare_series(["A", "A"], be_noon, [1.0, 2.0], freq="D")
    assert be_noon_exc.value.code == "invalid_data"
    assert be_noon_exc.value.context == {"field": "times", "position": 1}

    # Max representable integer / datetime64[ns] vs datetime64[us] boundaries.
    i64_max = (1 << 63) - 1
    prepared_int = prepare_series(
        ["A", "B"],
        [1, i64_max],
        [1.0, 2.0],
        freq=1,
    )
    with pytest.raises(SeriesPlanError) as ov_int:
        plan_future(prepared_int, freq=1, h=1)
    assert ov_int.value.code == "time_overflow"
    assert ov_int.value.context == {"entity_id": "B", "last_time": i64_max}

    assert np.array_equal(
        make_future_times(i64_max - 1, freq=1, h=1),
        np.array([i64_max], dtype=np.int64),
    )

    ns_max_day = np.datetime64("2262-04-11", "ns")
    prepared_ns = prepare_series(["A"], np.array([ns_max_day]), [1.0], freq="D")
    with pytest.raises(SeriesPlanError) as ov_ns:
        plan_future(prepared_ns, freq="D", h=1)
    assert ov_ns.value.code == "time_overflow"
    assert ov_ns.value.context == {"entity_id": "A", "last_time": ns_max_day}

    # Same calendar date fits comfortably in datetime64[us].
    us_fut = make_future_times(np.datetime64("2262-04-11", "us"), freq="D", h=1)
    assert us_fut.dtype == np.dtype("datetime64[us]")
    assert us_fut[0] == np.datetime64("2262-04-12", "us")

    us_max_day = np.datetime64("294247-01-10", "us")
    with pytest.raises(SeriesPlanError) as ov_us:
        make_future_times(us_max_day, freq="D", h=1)
    assert ov_us.value.code == "time_overflow"
    assert ov_us.value.context == {"last_time": us_max_day}


def test_plan_backtest_expanding_windows_from_each_entity_end():
    prepared = prepare_series(
        entity_ids=["A"] * 6 + ["B"] * 7,
        times=[1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9, 10],
        values=[2, 8, 2, 8, 2, 8, 1, 2, 3, 4, 5, 6, 7],
        freq=1,
    )
    plans = plan_backtest(prepared, h=2, n_windows=2, step_size=1)
    plan_a, plan_b = plans

    assert plan_a.min_train_len == 3
    assert [(w.train_end, int(w.cutoff), w.target_times.tolist()) for w in plan_a.windows] == [
        (3, 3, [4, 5]),
        (4, 4, [5, 6]),
    ]
    assert plan_b.min_train_len == 4
    assert [(w.train_end, int(w.cutoff), w.target_times.tolist()) for w in plan_b.windows] == [
        (4, 7, [8, 9]),
        (5, 8, [9, 10]),
    ]
    assert not plan_a.windows[0].target_times.flags.writeable

    with pytest.raises(ValueError, match="need at least"):
        plan_backtest(prepared[:1], h=2, n_windows=5, step_size=1)


def test_window_bounds_and_span():
    assert window_span(h=2, n_windows=3, step_size=2) == 6
    assert plan_windows(7, h=2, n_windows=3, step_size=2) == (
        WindowBounds(1, 1, 3), WindowBounds(3, 3, 5), WindowBounds(5, 5, 7)
    )
    assert plan_windows(5, h=2, n_windows=2) == (WindowBounds(2, 2, 4), WindowBounds(3, 3, 5))
    assert plan_windows(6, h=1, n_windows=2, step_size=4) == (
        WindowBounds(1, 1, 2), WindowBounds(5, 5, 6)
    )
    assert plan_windows(3, h=2, n_windows=1, step_size=99) == (WindowBounds(1, 1, 3),)
    assert window_span(h=2, n_windows=np.uint64(2**63), step_size=2) == 2**64
    with pytest.raises(ValueError, match="need at least 7"):
        plan_windows(6, h=2, n_windows=3, step_size=2)
    with pytest.raises(ValueError, match="length"):
        plan_windows(True, h=1, n_windows=1)
    for bad in (0, False, np.timedelta64(1, "D"), 1.5):
        with pytest.raises(ValueError, match="step_size"):
            window_span(h=1, n_windows=1, step_size=bad)
        with pytest.raises(ValueError, match="n_windows"):
            plan_backtest([], h=1, n_windows=bad)


def test_normalize_int_times_order_and_readonly_view():
    lo, hi = -(2**63), 2**63 - 1
    source = np.array([hi, lo, lo], dtype=np.int64)
    result = normalize_int_times(source)
    assert result.tolist() == [hi, lo, lo]
    assert source.flags.writeable and not result.flags.writeable
    with pytest.raises(ValueError):
        result[0] = 0
    source[0] = 7
    if np.shares_memory(result, source):
        assert result[0] == 7
    source.flags.writeable = False
    assert not normalize_int_times(source).flags.writeable
    assert not source.flags.writeable
    for times in ([np.uint64(hi), 0], np.array([hi, 0], dtype=">u8")):
        result = normalize_int_times(times)
        assert result.dtype == np.int64 and not result.flags.writeable
        assert result.tolist() == [hi, 0]


def test_normalize_int_times_first_error():
    for times, pos in [
        (np.array([0, 2**63], dtype=np.uint64), 1),
        ([1, -(2**63) - 1, True], 1),
        (np.array([2**63, None], dtype=object), 0),
        ([np.bool_(True), 2**63], 0),
        ([1, np.timedelta64(1, "ns")], 1),
        (np.array([1], dtype="timedelta64[ns]"), None),
        (np.array([True]), None),
        (np.array([[1]]), None),
    ]:
        with pytest.raises(SeriesPlanError) as err:
            normalize_int_times(times)
        assert err.value.code == "invalid_data"
        expected = {"field": "times"}
        if pos is not None:
            expected["position"] = pos
        assert err.value.context == expected


@pytest.mark.parametrize("freq,last", [(1, 7), ("D", np.datetime64("2024-02-29", "ns"))])
def test_future_overflow_without_formatting_horizon(freq, last):
    h = 10**5000
    with pytest.raises(SeriesPlanError) as direct:
        make_future_times(last, freq=freq, h=h)
    assert direct.value.code == "time_overflow"
    assert direct.value.context == {"last_time": last}

    prepared = prepare_series(["A"], np.array([last]), [1], freq=freq)
    with pytest.raises(SeriesPlanError) as batch:
        plan_future(prepared, freq=freq, h=h)
    assert batch.value.code == "time_overflow"
    assert batch.value.context == {"entity_id": "A", "last_time": last}
