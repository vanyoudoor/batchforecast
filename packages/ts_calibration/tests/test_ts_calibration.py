from fractions import Fraction
import math

import pytest

from batchforecast_calibration import CalibratedIntervals, calibrate_intervals


def test_per_step_conformal_distribution_hand_values():
    # K=3, h=2; matches PRODUCT 11-point example at cutoff 8 for Naive.
    # Step 0 sorted m +/- e: [11, 19, 20, 22, 23, 31]
    # Step 1 sorted m +/- e: [10, 16, 20, 22, 26, 32]
    # Ranks for K=3 (2K=6): L=1 -> (3,4), L=20 -> (2,5), L=80 -> clamped (1,6).
    res = calibrate_intervals(
        [21.0, 21.0],
        [[1.0, 5.0], [2.0, 1.0], [10.0, 11.0]],
        [80, 1, 20],
    )
    assert isinstance(res, CalibratedIntervals)
    assert list(res.lower.keys()) == [1, 20, 80]
    assert list(res.upper.keys()) == [1, 20, 80]

    assert res.lower[1] == (20.0, 20.0)
    assert res.upper[1] == (22.0, 22.0)
    assert res.lower[20] == (19.0, 16.0)
    assert res.upper[20] == (23.0, 26.0)
    assert res.lower[80] == (11.0, 10.0)
    assert res.upper[80] == (31.0, 32.0)


def test_two_window_small_sample_clamps_and_shares_bounds():
    # K=2 (2K=4, 2K+1=5): L=1 -> (2,3), L=20 -> (2,3), L=80 -> clamped (1,4).
    res = calibrate_intervals(
        [10.0, 10.0],
        [[1.0, 5.0], [2.0, 1.0]],
        [80, 20, 1],
    )
    assert res.lower[1] == (9.0, 9.0)
    assert res.upper[1] == (11.0, 11.0)
    assert res.lower[20] == (9.0, 9.0)
    assert res.upper[20] == (11.0, 11.0)
    assert res.lower[80] == (8.0, 5.0)
    assert res.upper[80] == (12.0, 15.0)


def test_exact_integer_ranks_and_negative_lower_allowed():
    # Values can go negative (no clipping).
    res = calibrate_intervals(
        [9.0, 12.0],
        [[1.0, 13.0], [11.0, 4.0], [12.0, 4.0]],
        [80, 20, 1],
    )
    assert res.lower[80] == (-3.0, -1.0)
    assert res.upper[80] == (21.0, 25.0)
    assert res.lower[20] == (-2.0, 8.0)
    assert res.upper[20] == (20.0, 16.0)
    assert res.lower[1] == (8.0, 8.0)
    assert res.upper[1] == (10.0, 16.0)


def test_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        calibrate_intervals([], [], [80])
    with pytest.raises(ValueError, match="at least 2"):
        calibrate_intervals([1.0], [[0.5]], [80])
    with pytest.raises(ValueError, match="length"):
        calibrate_intervals([1.0, 2.0], [[0.5], [0.5]], [80])
    with pytest.raises(ValueError, match="non-negative"):
        calibrate_intervals([1.0], [[-0.5], [0.5]], [80])
    with pytest.raises(ValueError, match="finite"):
        calibrate_intervals([math.nan], [[0.5], [0.5]], [80])
    with pytest.raises(ValueError, match="finite"):
        calibrate_intervals([1.0], [[math.inf], [0.5]], [80])
    with pytest.raises(ValueError, match="finite"):
        calibrate_intervals([1.0], [[1.0], [True]], [80])
    for bad_levels in ([], [80, 80], [0], [100], [80.5], [True], "80"):
        with pytest.raises(ValueError):
            calibrate_intervals([1.0], [[0.5], [1.0]], bad_levels)
    with pytest.raises(ValueError, match="non-finite"):
        calibrate_intervals([1e308], [[1e308], [1.0]], [80])


def test_twelve_windows_rank_jump_per_step():
    # Errors ascend 1..12 in step one, descend 1200..100 in step two.
    errors = [(i, 100 * (13 - i)) for i in range(1, 13)]
    result = calibrate_intervals([2, -50], errors, [80, 76, 77, 75])

    # 25 * (100-L)/200 = 3.125, 3 exactly, 2.875, 2.5.
    # Ranks (3,22) use the third largest errors (10,1000).
    for level in (75, 76):
        assert result.lower[level] == (-8, -1050)
        assert result.upper[level] == (12, 950)
    # Ranks (2,23) still exclude both extremes even at 80%.
    for level in (77, 80):
        assert result.lower[level] == (-9, -1150)
        assert result.upper[level] == (13, 1050)


def test_exact_rational_ranks_all_levels_across_k():
    # Independent exact-rational criterion via Fraction (no integer-division
    # formula or IEEE-754 float arithmetic). With center 0 and distinct errors
    # 1..K, sorted signed samples are [-K..-1, +1..+K], so every 1-based rank
    # maps to a unique value with no ties able to mask a one-rank drift.
    # For example, (K=12, L=12) has exact ranks (11, 14) -> (-2.0, 2.0), whereas
    # IEEE-754 forms like 25 * (112 / 200.0) drift hi_rank to 15 -> 3.0.
    levels = tuple(range(1, 100))
    for k in range(2, 200):
        n_samples = 2 * k
        errors = [[float(i)] for i in range(1, k + 1)]
        result = calibrate_intervals([0.0], errors, levels)
        assert tuple(result.lower.keys()) == levels
        assert tuple(result.upper.keys()) == levels
        for lv in levels:
            lo_rank = max(1, min(n_samples, math.floor(Fraction((n_samples + 1) * (100 - lv), 200))))
            hi_rank = max(1, min(n_samples, math.ceil(Fraction((n_samples + 1) * (100 + lv), 200))))
            expected_lo = float(lo_rank - k - 1 if lo_rank <= k else lo_rank - k)
            expected_hi = float(hi_rank - k - 1 if hi_rank <= k else hi_rank - k)
            assert result.lower[lv] == (expected_lo,), (k, lv, lo_rank)
            assert result.upper[lv] == (expected_hi,), (k, lv, hi_rank)
        if k == 12:
            assert result.lower[12] == (-2.0,)
            assert result.upper[12] == (2.0,)
