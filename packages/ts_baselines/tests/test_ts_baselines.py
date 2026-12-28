from statistics import NormalDist
import math

import numpy as np
import pytest

from batchforecast_baselines import (
    BaselineForecastResult,
    CrostonClassic,
    CrostonSBA,
    Naive,
    SeasonalNaive,
    TSB,
    WindowAverage,
    forecast_batch,
    forecast_croston_classic,
    forecast_croston_sba,
    forecast_naive,
    forecast_seasonal_naive,
    forecast_series,
    forecast_tsb,
    forecast_window_average,
    forecast_with_intervals,
    required_history,
)


def test_naive_and_seasonal_naive_basic():
    y_a = np.array([2.0, 8.0, 2.0, 8.0, 2.0, 8.0])
    y_a.flags.writeable = False
    y_b = [1, 2, 3, 4, 5, 6]

    assert np.array_equal(forecast_naive(y_a, h=2), np.array([8.0, 8.0]))
    assert np.array_equal(forecast_seasonal_naive(y_a, h=2, season_length=2), np.array([2.0, 8.0]))
    assert np.array_equal(forecast_series(y_b, Naive(), h=2), np.array([6.0, 6.0]))
    assert np.array_equal(
        forecast_series(y_b, SeasonalNaive(season_length=2), h=2),
        np.array([5.0, 6.0]),
    )


def test_seasonal_naive_cycles_past_period():
    out = forecast_series([2, 8, 4, 6], SeasonalNaive(season_length=2), h=5)
    assert out.dtype == np.float64
    assert np.array_equal(out, np.array([4.0, 6.0, 4.0, 6.0, 4.0]))


def test_required_history_and_short_history_error():
    assert required_history(Naive()) == 1
    assert required_history(SeasonalNaive(season_length=2)) == 2
    with pytest.raises(ValueError, match="at least 2"):
        forecast_seasonal_naive([10.0], h=2, season_length=2)
    with pytest.raises(ValueError, match="positive integer"):
        SeasonalNaive(season_length=0)


def test_native_intervals_match_pinned_references_and_shortest_history():
    y = np.array([2.0, 8.0, 4.0, 6.0])
    y.flags.writeable = False

    # Naive on [2, 8, 4, 6], h=5, levels=[95, 80] (normalized to ascending (80, 95))
    res_naive = forecast_with_intervals(y, Naive(), h=5, levels=[95, 80])
    assert isinstance(res_naive, BaselineForecastResult)
    assert res_naive.levels == (80, 95)
    assert np.array_equal(res_naive.mean, np.array([6.0, 6.0, 6.0, 6.0, 6.0]))
    assert np.allclose(
        res_naive.lower[80],
        [0.4630644080445325, -1.8304094081297242, -3.590253763503325, -5.073871183910935, -6.380964370650464],
        atol=1e-12,
        rtol=0.0,
    )
    assert np.allclose(
        res_naive.lower[95],
        [-2.4680122413482426, -5.975577758056076, -8.66702744113036, -10.936024482696485, -12.935051005955028],
        atol=1e-12,
        rtol=0.0,
    )
    assert np.allclose(
        res_naive.upper[80],
        [11.536935591955467, 13.830409408129725, 15.590253763503325, 17.073871183910935, 18.380964370650464],
        atol=1e-12,
        rtol=0.0,
    )
    assert np.allclose(
        res_naive.upper[95],
        [14.468012241348243, 17.975577758056076, 20.667027441130358, 22.936024482696485, 24.935051005955028],
        atol=1e-12,
        rtol=0.0,
    )
    assert not res_naive.mean.flags.writeable
    assert not res_naive.lower[80].flags.writeable

    # SeasonalNaive(2) on [2, 8, 4, 6], h=5: sigma=2, steps 1..2 -> 2, 3..4 -> 2*sqrt(2), 5 -> 2*sqrt(3)
    res_seas = forecast_with_intervals(y, SeasonalNaive(2), h=5, levels=[95, 80])
    assert res_seas.levels == (80, 95)
    assert np.array_equal(res_seas.mean, np.array([4.0, 6.0, 4.0, 6.0, 4.0]))
    assert np.allclose(
        res_seas.lower[80],
        [1.4368968689107993, 3.4368968689107993, 0.37522479025270705, 2.375224790252707, -0.43942484808536797],
        atol=1e-12,
        rtol=0.0,
    )
    assert np.allclose(
        res_seas.lower[95],
        [0.0800720309198919, 2.080072030919892, -1.5436152973987118, 0.45638470260128816, -2.78951440445703],
        atol=1e-12,
        rtol=0.0,
    )
    assert np.allclose(
        res_seas.upper[80],
        [6.563103131089201, 8.5631031310892, 7.624775209747293, 9.624775209747293, 8.439424848085368],
        atol=1e-12,
        rtol=0.0,
    )
    assert np.allclose(
        res_seas.upper[95],
        [7.919927969080108, 9.919927969080108, 9.543615297398713, 11.543615297398713, 10.78951440445703],
        atol=1e-12,
        rtol=0.0,
    )

    # Shortest history (no lag-p differences) yields zero-width intervals.
    res_one_cycle = forecast_with_intervals([2.0, 8.0], SeasonalNaive(2), h=3, levels=[95, 80])
    for lv in (80, 95):
        assert np.array_equal(res_one_cycle.lower[lv], np.array([2.0, 8.0, 2.0]))
        assert np.array_equal(res_one_cycle.upper[lv], np.array([2.0, 8.0, 2.0]))

    res_one_point = forecast_with_intervals([7.0], Naive(), h=2, levels=[80])
    assert np.array_equal(res_one_point.lower[80], np.array([7.0, 7.0]))
    assert np.array_equal(res_one_point.upper[80], np.array([7.0, 7.0]))


def test_levels_validation():
    for bad in ([], [80, 80], [0], [100], [-10], [80.5], [True], "80", 80):
        with pytest.raises(ValueError):
            forecast_with_intervals([1.0, 2.0, 3.0], Naive(), h=2, levels=bad)

    res_none = forecast_with_intervals([1.0, 2.0, 3.0], Naive(), h=2, levels=None)
    assert res_none.levels == ()
    assert len(res_none.lower) == 0
    assert len(res_none.upper) == 0


def test_integer_options_reject_durations():
    spec = SeasonalNaive(np.uint64(2))
    assert type(spec.season_length) is int and spec.season_length == 2
    for bad in (True, 0, np.timedelta64(2, "ns"), np.timedelta64(2, "D"), np.timedelta64("NaT", "ns")):
        with pytest.raises(ValueError) as error:
            SeasonalNaive(bad)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "season_length"}
        with pytest.raises(ValueError, match="h must"):
            forecast_series([1, 2], spec, h=bad)
        with pytest.raises(ValueError, match="level"):
            forecast_with_intervals([1, 2], spec, h=1, levels=[bad])


def test_seasonal_naive_partial_cycles_with_unequal_lag_errors():
    history = [3, 10, 7, 4, 13]
    spec = SeasonalNaive(3)
    expected = np.array([7, 4, 13, 7, 4, 13, 7])
    np.testing.assert_array_equal(forecast_series(history, spec, h=7), expected)
    result = forecast_with_intervals(history, spec, h=7, levels=[80])
    np.testing.assert_array_equal(result.mean, expected)

    # Lag-3 errors +1 and +3 give mean square 5. Each new cycle
    # adds another 5, starting at steps 4 and 7 (not 3 and 6).
    widths = NormalDist().inv_cdf(0.9) * np.sqrt([5, 5, 5, 10, 10, 10, 15])
    np.testing.assert_allclose(result.lower[80], expected - widths, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.upper[80], expected + widths, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    ("history", "expected_value"),
    [
        # Leading zeros: first interval is counted from period 1 -> p=[3], z=[5].
        ([0, 0, 5], 5.0 / 3.0),
        # Internal zeros: z=[4, 10], p=[1, 3] -> q=4.6, a=1.2.
        ([4, 0, 0, 10], 4.6 / 1.2),
        # Trailing zeros do not update either smoothed state.
        ([4, 0, 0, 10, 0, 0, 0], 4.6 / 1.2),
        # Single positive demand at period 1 or surrounded by zeros.
        ([6], 6.0),
        ([0, 6, 0, 0], 3.0),
        # All zeros (including -0.0).
        ([0], 0.0),
        ([0, 0, 0, -0.0], 0.0),
        # Multiple positive demands with leading, consecutive, internal and trailing zeros:
        # z=[2, 4, 6] -> 2.0 -> 2.2 -> 2.58; p=[2, 1, 2] -> 2.0 -> 1.9 -> 1.91.
        ([0, 2, 4, 0, 6, 0], 2.58 / 1.91),
    ],
)
def test_croston_classic_hand_computed_cases(history, expected_value):
    spec = CrostonClassic()
    assert required_history(spec) == 1
    arr = np.array(history, dtype=np.float64)
    arr.flags.writeable = False

    direct = forecast_croston_classic(arr, h=4)
    dispatched = forecast_series(arr, spec, h=4)
    res_none = forecast_with_intervals(arr, spec, h=4, levels=None)

    expected = np.full(4, expected_value, dtype=np.float64)
    assert direct.dtype == np.float64
    np.testing.assert_allclose(direct, expected, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(dispatched, direct)
    np.testing.assert_array_equal(res_none.mean, direct)
    assert not res_none.mean.flags.writeable
    assert res_none.levels == ()
    assert len(res_none.lower) == 0
    assert len(res_none.upper) == 0
    if expected_value == 0.0:
        assert not np.signbit(direct).any()


def test_croston_classic_rejects_negative_nonfinite_short_and_invalid_inputs():
    spec = CrostonClassic()
    with pytest.raises(TypeError):
        CrostonClassic(0.1)
    with pytest.raises(TypeError):
        CrostonClassic(alpha=0.1)

    with pytest.raises(ValueError, match="at least 1"):
        forecast_croston_classic([], h=2)
    for neg in ([-1], [0.0, -0.1, 2.0], [2.0, 0.0, -5.0]):
        with pytest.raises(ValueError, match="non-negative"):
            forecast_series(neg, spec, h=2)
    for bad in ([np.nan, 1.0], [1.0, np.inf], [-np.inf, 1.0]):
        with pytest.raises(ValueError, match="finite"):
            forecast_croston_classic(bad, h=2)
    for bad_y in ([[1.0, 2.0]], [True, False], ["1", "2"]):
        with pytest.raises(ValueError):
            forecast_croston_classic(bad_y, h=2)
    for bad_h in (0, -1, True, 1.5, np.timedelta64(2, "ns")):
        with pytest.raises(ValueError) as error:
            forecast_series([0, 1], spec, h=bad_h)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "h"}

    # Native prediction intervals are rejected before inspecting y.
    for bad_levels in ([80], [95, 80], []):
        with pytest.raises(ValueError, match="native"):
            forecast_with_intervals([-1.0, 2.0], spec, h=2, levels=bad_levels)


def test_croston_classic_matches_reference_recurrence_on_long_and_edge_series():
    rng = np.random.default_rng(20261227)
    raw = rng.integers(0, 5, size=2000).astype(np.float64)
    raw[raw <= 2] = 0.0
    raw.flags.writeable = False

    def ref_ses(vals):
        lvl = float(vals[0])
        for v in vals[1:]:
            lvl = 0.1 * float(v) + 0.9 * lvl
        return lvl

    pos = np.flatnonzero(raw > 0.0)
    expected = ref_ses(raw[pos]) / ref_ses(np.diff(pos + 1, prepend=0).astype(np.float64))
    out = forecast_croston_classic(raw, h=3)
    assert np.array_equal(out, np.full(3, expected, dtype=np.float64))
    # Priority when both negative and non-finite values are present.
    with pytest.raises(ValueError, match="finite"):
        forecast_croston_classic([-1.0, np.nan], h=2)
    with pytest.raises(ValueError, match="finite"):
        forecast_croston_classic([-1.0, np.inf], h=2)


@pytest.mark.parametrize(
    ("history", "expected_value"),
    [
        ([0, 0, 5], (5.0 / 3.0) * 0.95),
        ([4, 0, 0, 10], (4.6 / 1.2) * 0.95),
        ([4, 0, 0, 10, 0, 0, 0], (4.6 / 1.2) * 0.95),
        ([6], 6.0 * 0.95),
        ([0], 0.0),
        ([0, 0, -0.0], 0.0),
        ([0, 2, 4, 0, 6, 0], (2.58 / 1.91) * 0.95),
    ],
)
def test_croston_sba_hand_computed_cases(history, expected_value):
    spec = CrostonSBA()
    assert required_history(spec) == 1
    arr = np.array(history, dtype=np.float64)
    arr.flags.writeable = False

    direct = forecast_croston_sba(arr, h=4)
    dispatched = forecast_series(arr, spec, h=4)
    res_none = forecast_with_intervals(arr, spec, h=4, levels=None)

    expected = np.full(4, expected_value, dtype=np.float64)
    assert direct.dtype == np.float64
    np.testing.assert_allclose(direct, expected, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(dispatched, direct)
    np.testing.assert_array_equal(res_none.mean, direct)
    assert not res_none.mean.flags.writeable
    if expected_value == 0.0:
        assert not np.signbit(direct).any()


def test_croston_sba_rejects_invalid_inputs():
    spec = CrostonSBA()
    with pytest.raises(TypeError):
        CrostonSBA(0.95)
    with pytest.raises(ValueError, match="at least 1"):
        forecast_croston_sba([], h=2)
    for neg in ([-1], [0.0, -0.1, 2.0]):
        with pytest.raises(ValueError, match="non-negative"):
            forecast_series(neg, spec, h=2)
    for bad in ([np.nan, 1.0], [1.0, np.inf], [-1.0, np.nan]):
        with pytest.raises(ValueError, match="finite"):
            forecast_croston_sba(bad, h=2)
    for bad_h in (0, -1, True, 1.5, np.timedelta64(2, "ns")):
        with pytest.raises(ValueError) as error:
            forecast_series([0, 1], spec, h=bad_h)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "h"}
    for bad_levels in ([80], [95, 80], []):
        with pytest.raises(ValueError, match="native"):
            forecast_with_intervals([-1.0, 2.0], spec, h=2, levels=bad_levels)


@pytest.mark.parametrize(
    ("history", "window_size", "expected_value"),
    [
        ([1, 2, 3, 4, 5], 3, 4.0),
        ([1, 2, 3, 4, 5], 5, 3.0),
        ([7], 1, 7.0),
        ([-4, 2, -6, 0], 3, -4.0 / 3.0),
        ([0, 0, 0], 2, 0.0),
        ([10, 0, 0], 2, 0.0),
    ],
)
def test_window_average_hand_computed_cases(history, window_size, expected_value):
    spec = WindowAverage(window_size)
    assert required_history(spec) == window_size
    arr = np.array(history, dtype=np.float64)
    arr.flags.writeable = False

    direct = forecast_window_average(arr, h=3, window_size=window_size)
    dispatched = forecast_series(arr, spec, h=3)
    res_none = forecast_with_intervals(arr, spec, h=3, levels=None)

    expected = np.full(3, expected_value, dtype=np.float64)
    assert direct.dtype == np.float64
    np.testing.assert_allclose(direct, expected, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(dispatched, direct)
    np.testing.assert_array_equal(res_none.mean, direct)
    assert not res_none.mean.flags.writeable


def test_window_average_validation_and_short_history():
    spec = WindowAverage(np.uint64(3))
    assert type(spec.window_size) is int and spec.window_size == 3
    for bad in (0, -2, True, 2.5, np.timedelta64(3, "ns"), np.timedelta64("NaT", "ns")):
        with pytest.raises(ValueError) as error:
            WindowAverage(bad)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "window_size"}
    with pytest.raises(ValueError, match="at least 3"):
        forecast_window_average([1.0, 2.0], h=2, window_size=3)
    with pytest.raises(ValueError, match="at least 3"):
        forecast_series([], spec, h=2)
    for bad in ([np.nan, 1.0, 2.0, 3.0], [1.0, 2.0, np.inf], [1.0, -np.inf, 3.0]):
        with pytest.raises(ValueError, match="finite"):
            forecast_window_average(bad, h=2, window_size=2)
    for bad_levels in ([80], [95, 80], []):
        with pytest.raises(ValueError, match="native"):
            forecast_with_intervals([1.0], spec, h=2, levels=bad_levels)


def test_window_average_overflow_raises_floating_point_error_without_warning():
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(FloatingPointError, match="non-finite"):
            forecast_window_average([1e308, 1e308], h=2, window_size=2)
    assert caught == []

    # Same for dispatch and mixed signed overflow yielding inf/nan.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(FloatingPointError, match="non-finite"):
            forecast_series([-1e308, -1e308], WindowAverage(2), h=1)
    assert caught == []

    # Normal rounding is preserved (matches ndarray.mean() exactly).
    vals = np.array([1.0, 1e-16, 1e-16], dtype=np.float64)
    np.testing.assert_array_equal(
        forecast_window_average(vals, h=2, window_size=3),
        np.full(2, float(vals.mean()), dtype=np.float64),
    )


def test_intermittent_non_finite_output_guard(monkeypatch):
    from batchforecast_baselines import models as b_models

    monkeypatch.setattr(b_models, "_croston_classic_mean", lambda arr: math.inf)
    with pytest.raises(FloatingPointError, match="non-finite"):
        forecast_croston_classic([0.0, 1.0], h=2)
    with pytest.raises(FloatingPointError, match="non-finite"):
        forecast_croston_sba([0.0, 1.0], h=2)

    monkeypatch.setattr(b_models, "_ses_level", lambda vals, alpha: math.inf)
    with pytest.raises(FloatingPointError, match="non-finite"):
        forecast_tsb([0.0, 1.0], h=2, alpha_d=0.1, alpha_p=0.1)


def test_tsb_longdouble_alpha_bounds_checked_before_float_conversion():
    ld_above_one = np.nextafter(np.longdouble(1), np.longdouble(2))
    ld_below_zero = np.nextafter(np.longdouble(0), np.longdouble(-1))
    # Only assert when platform longdouble is strictly wider than float64.
    if ld_above_one > 1 and float(ld_above_one) == 1.0:
        for bad in (ld_above_one, ld_below_zero):
            with pytest.raises(ValueError) as error:
                TSB(bad, 0.1)
            assert error.value.code == "invalid_option"
            assert error.value.context == {"parameter": "alpha_d"}
            with pytest.raises(ValueError) as error:
                TSB(0.1, bad)
            assert error.value.code == "invalid_option"
            assert error.value.context == {"parameter": "alpha_p"}
    else:
        with pytest.raises(ValueError) as error:
            TSB(ld_above_one, 0.1)
        assert error.value.code == "invalid_option"
        with pytest.raises(ValueError) as error:
            TSB(ld_below_zero, 0.1)
        assert error.value.code == "invalid_option"

    # The smallest positive longdouble may still be representable in float64.
    ld_tiny_pos = np.nextafter(np.longdouble(0), np.longdouble(1))
    spec_tiny = TSB(ld_tiny_pos, np.longdouble(-0.0))
    assert spec_tiny.alpha_d == float(ld_tiny_pos) and not np.signbit(spec_tiny.alpha_d)
    assert spec_tiny.alpha_p == 0.0 and not np.signbit(spec_tiny.alpha_p)
    # Normal huge positive/negative longdouble outside [0, 1].
    for bad in (np.finfo(np.longdouble).max, -np.finfo(np.longdouble).max):
        with pytest.raises(ValueError) as error:
            TSB(bad, 0.1)
        assert error.value.code == "invalid_option"


@pytest.mark.parametrize(
    "spec",
    [
        Naive(),
        SeasonalNaive(1),
        SeasonalNaive(3),
        SeasonalNaive(5),
        WindowAverage(1),
        WindowAverage(4),
        CrostonClassic(),
        CrostonSBA(),
        TSB(0.1, 0.2),
        TSB(0.0, 1.0),
    ],
)
@pytest.mark.parametrize("h", [1, 3, 7])
def test_forecast_batch_matches_row_by_row_across_specs_and_layouts(spec, h):
    rng = np.random.default_rng(20261227)
    raw = rng.integers(0, 6, size=(9, 14)).astype(np.float64)
    raw[raw <= 2] = 0.0
    # Include an all-zero row and a row with -0.0.
    raw[0, :] = 0.0
    raw[1, :] = -0.0
    if isinstance(spec, (Naive, SeasonalNaive, WindowAverage)):
        raw[2, -3] = -5.0

    expected = np.vstack([forecast_series(raw[i], spec, h) for i in range(raw.shape[0])])
    for view in (
        raw,
        np.asfortranarray(raw),
        np.ascontiguousarray(raw.T).T,
        raw[:, ::-1].copy()[:, ::-1],
    ):
        view_copy = view.copy()
        view_ro = view.copy()
        view_ro.flags.writeable = False
        got = forecast_batch(view_ro, spec, h)
        assert got.shape == (raw.shape[0], h)
        assert got.dtype == np.float64
        assert got.flags.c_contiguous
        assert got.flags.writeable
        assert not np.shares_memory(got, view_ro)
        np.testing.assert_array_equal(got, expected)
        if isinstance(spec, (CrostonClassic, CrostonSBA, TSB)):
            assert not np.signbit(got[0]).any()
            assert not np.signbit(got[1]).any()
        np.testing.assert_array_equal(view_ro, view_copy)


def test_forecast_batch_non_contiguous_strided_and_mixed_numeric():
    base = np.arange(48, dtype=np.float64).reshape(6, 8)
    strided = base[::2, ::2]
    strided.flags.writeable = False
    for spec in (Naive(), SeasonalNaive(2), WindowAverage(3), CrostonClassic(), CrostonSBA(), TSB(0.2, 0.3)):
        expected = np.vstack([forecast_series(strided[i], spec, 5) for i in range(strided.shape[0])])
        np.testing.assert_array_equal(forecast_batch(strided, spec, 5), expected)

    # Mixed int and float Python nested lists promote cleanly to float64.
    mixed = [[0, 2.0, 4, 0.0], [1.0, 0, np.int64(3), np.float32(5.0)]]
    expected_mixed = np.vstack([forecast_series(row, WindowAverage(2), 3) for row in mixed])
    np.testing.assert_array_equal(forecast_batch(mixed, WindowAverage(2), 3), expected_mixed)

    # Fortran-order WindowAverage preserves exact 1D row mean() rounding (no 1-ULP drift).
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 32))
    xf = np.asfortranarray(x)
    expected_wa = np.vstack([forecast_series(x[i], WindowAverage(28), 2) for i in range(x.shape[0])])
    np.testing.assert_array_equal(forecast_batch(xf, WindowAverage(28), 2), expected_wa)

    # Negative values allowed for Naive / SeasonalNaive / WindowAverage.
    neg = np.array([[-3.0, -1.0, -2.0], [4.0, -6.0, 2.0]])
    for spec in (Naive(), SeasonalNaive(2), WindowAverage(3)):
        expected_neg = np.vstack([forecast_series(neg[i], spec, 4) for i in range(2)])
        np.testing.assert_array_equal(forecast_batch(neg, spec, 4), expected_neg)

    # Point-forecast only: levels kwarg is rejected.
    with pytest.raises(TypeError):
        forecast_batch(neg, Naive(), 2, levels=[80])


def test_forecast_batch_validation_and_atomic_localization():
    # Unsupported spec and invalid horizon.
    with pytest.raises(TypeError):
        forecast_batch([[1.0, 2.0]], object(), 2)
    for bad_h in (0, -1, True, 1.5, np.timedelta64(2, "ns")):
        with pytest.raises(ValueError) as error:
            forecast_batch([[1.0, 2.0]], Naive(), bad_h)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "h"}

    # Empty, wrong ndim, ragged, non-numeric, bool, string, object, complex.
    for bad_histories in (
        [],
        np.empty((0, 4), dtype=np.float64),
        np.empty((0, 0), dtype=np.float64),
        [1.0, 2.0, 3.0],
        np.ones((2, 3, 2)),
        [[1.0, 2.0], [1.0, 2.0, 3.0]],
        [[True, False], [False, True]],
        [["1.0", "2.0"]],
        np.array([[1.0, None]], dtype=object),
        np.array([[1.0, "2.0"]], dtype=object),
        np.array([[1.0 + 0j, 2.0 + 1j]]),
        np.array([[np.timedelta64(1, "D"), np.timedelta64(2, "D")]]),
    ):
        with pytest.raises(ValueError):
            forecast_batch(bad_histories, Naive(), 2)

    # Empty time axis and short history rejected atomically.
    with pytest.raises(ValueError, match="at least 1"):
        forecast_batch(np.empty((2, 0), dtype=np.float64), Naive(), 2)
    with pytest.raises(ValueError, match="at least 3"):
        forecast_batch([[1.0, 2.0], [3.0, 4.0]], SeasonalNaive(3), 2)
    with pytest.raises(ValueError, match="at least 3"):
        forecast_batch([[1.0, 2.0], [3.0, 4.0]], WindowAverage(3), 2)

    # Non-finite values rejected across all specs (including Naive/SeasonalNaive)
    # with exact row-major (row, column) localization.
    for spec in (Naive(), SeasonalNaive(2), WindowAverage(2), CrostonClassic(), CrostonSBA(), TSB(0.1, 0.1)):
        for bad_val in (np.nan, np.inf, -np.inf):
            arr = np.array([[1.0, 2.0, 3.0], [4.0, bad_val, 6.0], [7.0, 8.0, bad_val]])
            with pytest.raises(ValueError, match="finite") as error:
                forecast_batch(arr, spec, 2)
            assert error.value.code == "invalid_data"
            assert error.value.context == {"row": 1, "column": 1}

    # Test conversion overflow if the exponent range is wider, otherwise use infinity.
    info = np.finfo(np.longdouble)
    large = info.max if info.maxexp > np.finfo(np.float64).maxexp else np.inf
    ld_arr = np.array([[1.0, large]], dtype=np.longdouble)
    with pytest.raises(ValueError, match="finite") as error:
        forecast_batch(ld_arr, Naive(), 1)
    assert error.value.context == {"row": 0, "column": 1}

    # Negative values rejected for intermittent specs with exact (row, column),
    # and finite errors take priority over negative values.
    for spec in (CrostonClassic(), CrostonSBA(), TSB(0.1, 0.1)):
        neg_arr = np.array([[0.0, 1.0, 2.0], [3.0, -0.5, -1.0], [-2.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="non-negative") as error:
            forecast_batch(neg_arr, spec, 2)
        assert error.value.code == "invalid_data"
        assert error.value.context == {"row": 1, "column": 1}

        mixed_err = np.array([[-1.0, 0.0], [2.0, np.nan]])
        with pytest.raises(ValueError, match="finite") as error:
            forecast_batch(mixed_err, spec, 2)
        assert error.value.code == "invalid_data"
        assert error.value.context == {"row": 1, "column": 1}

    # Non-finite computed forecast raises FloatingPointError without warning and with row context.
    import warnings

    overflow_arr = np.array([[1.0, 2.0], [1e308, 1e308], [3.0, 4.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(FloatingPointError, match="non-finite") as error:
            forecast_batch(overflow_arr, WindowAverage(2), 3)
        assert error.value.context == {"row": 1}
    assert caught == []


def test_forecast_batch_intermittent_non_finite_output_guard(monkeypatch):
    from batchforecast_baselines import models as b_models

    arr = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 2.0]])
    monkeypatch.setattr(b_models, "_croston_classic_mean", lambda row: math.inf)
    for spec in (CrostonClassic(), CrostonSBA()):
        with pytest.raises(FloatingPointError, match="non-finite") as error:
            forecast_batch(arr, spec, 2)
        assert error.value.context == {"row": 1}

    monkeypatch.setattr(b_models, "_ses_level", lambda vals, alpha: math.inf)
    with pytest.raises(FloatingPointError, match="non-finite") as error:
        forecast_batch(arr, TSB(0.1, 0.1), 2)
    assert error.value.context == {"row": 1}


def test_forecast_batch_window_average_large_non_contiguous_chunked():
    # Exercises the >8 MiB non-contiguous chunking path in _window_means_exact.
    rng = np.random.default_rng(123)
    x = rng.normal(size=(5000, 220))
    xf = np.asfortranarray(x)
    # 5000 * 210 * 8 = 8.4 MB > 8 MiB
    got = forecast_batch(xf, WindowAverage(210), 2)
    sample_rows = [0, 17, 1024, 4999]
    for r in sample_rows:
        np.testing.assert_array_equal(got[r], forecast_series(x[r], WindowAverage(210), 2))


@pytest.mark.parametrize(
    ("history", "alpha_d", "alpha_p", "expected_value"),
    [
        # All zeros (including -0.0).
        ([0], 0.1, 0.1, 0.0),
        ([0, 0, -0.0], 0.2, 0.5, 0.0),
        # Leading zeros: demand=[5] -> 5.0; prob=[0,0,1] -> 0 -> 0 -> alpha_p.
        ([0, 0, 5], 0.2, 0.3, 0.3 * 5.0),
        # Trailing zeros decay probability while demand level stays unchanged.
        ([5, 0, 0], 0.4, 0.2, 0.64 * 5.0),
        # Internal + trailing zeros: demand=[4, 10] with a_d=0.5 -> 7.0;
        # prob=[1, 0, 0, 1, 0] with a_p=0.5 -> 1 -> 0.5 -> 0.25 -> 0.625 -> 0.3125.
        ([4, 0, 0, 10, 0], 0.5, 0.5, 0.3125 * 7.0),
        # Single positive demand.
        ([6], 0.1, 0.1, 6.0),
        # Endpoint alphas: alpha_d=0 freezes initial demand, alpha_p=1 takes last indicator.
        ([4, 0, 10], 0.0, 1.0, 1.0 * 4.0),
        ([4, 10, 0], 1.0, 1.0, 0.0),
        ([0, 4, 10], 1.0, 0.0, 0.0),
    ],
)
def test_tsb_hand_computed_cases(history, alpha_d, alpha_p, expected_value):
    spec = TSB(alpha_d=alpha_d, alpha_p=alpha_p)
    assert required_history(spec) == 1
    arr = np.array(history, dtype=np.float64)
    arr.flags.writeable = False

    direct = forecast_tsb(arr, h=4, alpha_d=alpha_d, alpha_p=alpha_p)
    dispatched = forecast_series(arr, spec, h=4)
    res_none = forecast_with_intervals(arr, spec, h=4, levels=None)

    expected = np.full(4, expected_value, dtype=np.float64)
    assert direct.dtype == np.float64
    np.testing.assert_allclose(direct, expected, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(dispatched, direct)
    np.testing.assert_array_equal(res_none.mean, direct)
    assert not res_none.mean.flags.writeable
    if expected_value == 0.0:
        assert not np.signbit(direct).any()


def test_tsb_parameter_and_input_validation():
    spec = TSB(np.float32(0.0), np.int64(1))
    assert type(spec.alpha_d) is float and spec.alpha_d == 0.0 and not np.signbit(spec.alpha_d)
    assert type(spec.alpha_p) is float and spec.alpha_p == 1.0
    neg_zero = TSB(-0.0, np.float64(-0.0))
    assert not np.signbit(neg_zero.alpha_d) and not np.signbit(neg_zero.alpha_p)

    for bad in (
        -0.01, 1.01, np.nan, np.inf, -np.inf, True, False, np.bool_(True),
        np.timedelta64(1, "ns"), "0.1", None, 1 + 0j, 10**400,
    ):
        with pytest.raises(ValueError) as error:
            TSB(bad, 0.1)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "alpha_d"}
        with pytest.raises(ValueError) as error:
            TSB(0.1, bad)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "alpha_p"}
        with pytest.raises(ValueError) as error:
            forecast_tsb([1, 2], h=1, alpha_d=bad, alpha_p=0.1)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "alpha_d"}

    with pytest.raises(ValueError, match="at least 1"):
        forecast_tsb([], h=2, alpha_d=0.1, alpha_p=0.1)
    for neg in ([-1], [0.0, -0.1, 2.0]):
        with pytest.raises(ValueError, match="non-negative"):
            forecast_series(neg, TSB(0.1, 0.1), h=2)
    for bad in ([np.nan, 1.0], [1.0, np.inf], [-1.0, np.nan]):
        with pytest.raises(ValueError, match="finite"):
            forecast_tsb(bad, h=2, alpha_d=0.1, alpha_p=0.1)
    for bad_levels in ([80], [95, 80], []):
        with pytest.raises(ValueError, match="native"):
            forecast_with_intervals([-1.0, 2.0], TSB(0.1, 0.1), h=2, levels=bad_levels)
