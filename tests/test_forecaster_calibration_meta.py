"""Read-only conformal calibration rank-resolution metadata tests."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, fields
import warnings

import numpy as np
import pandas as pd
import pytest

import batchforecast
from batchforecast import (
    Evaluation,
    Forecaster,
    Naive,
    Prediction,
    SeasonalNaive,
    SelectForecastResult,
    SelectForecastSession,
    Selection,
    WindowAverage,
    backtest,
    forecast,
    select_forecast,
)
from batchforecast._forecaster import CalibrationMeta, LevelRank, _calibration_meta
import batchforecast_baselines
from batchforecast_calibration import calibrate_intervals


def _series(uid: str, length: int, *, constant: bool = False) -> pd.DataFrame:
    if constant:
        y = np.full(length, 10.0, dtype=np.float64)
    else:
        t = np.arange(length, dtype=np.float64)
        y = 10.0 + 0.5 * t + np.sin(t * 0.7) * 2.0 + (t % 3)
    return pd.DataFrame({"unique_id": [uid] * length, "ds": np.arange(1, length + 1), "y": y})


def _panel(*items: tuple[str, int]) -> pd.DataFrame:
    return pd.concat([_series(uid, length) for uid, length in items], ignore_index=True)


def test_formula_matches_real_calibrate_intervals_for_all_levels_and_many_k():
    """Verify exact integer rank formula against calibrate_intervals with strictly increasing errors."""
    all_levels = tuple(range(1, 100))
    for k in (2, 3, 4, 5, 6, 7, 10, 15, 20, 33, 50, 99, 100, 101):
        meta = _calibration_meta(k, all_levels)
        assert meta is not None
        assert meta.calibration_windows == k
        assert meta.sample_count == 2 * k
        assert len(meta.level_ranks) == 99

        # Strictly increasing positive errors guarantee 2K strictly distinct symmetric samples:
        # sorted = [-k, -(k-1), ..., -1, +1, ..., +(k-1), +k] (zero mean).
        abs_errors = [[float(i)] for i in range(1, k + 1)]
        samples = sorted([-float(i) for i in range(1, k + 1)] + [float(i) for i in range(1, k + 1)])
        cal = calibrate_intervals([0.0], abs_errors, all_levels)

        seen_pairs: dict[tuple[int, int], list[int]] = {}
        for lr in meta.level_ranks:
            assert 1 <= lr.lower_rank <= 2 * k
            assert 1 <= lr.upper_rank <= 2 * k
            assert cal.lower[lr.level][0] == samples[lr.lower_rank - 1]
            assert cal.upper[lr.level][0] == samples[lr.upper_rank - 1]
            seen_pairs.setdefault((lr.lower_rank, lr.upper_rank), []).append(lr.level)

        expected_groups = tuple(tuple(lvs) for lvs in seen_pairs.values() if len(lvs) > 1)
        assert meta.shared_rank_groups == expected_groups
        assert meta.has_shared_ranks is bool(expected_groups)


def test_k3_shared_ranks_vs_k20_separated_and_no_warnings():
    df = _series("A", 30)
    fc_one = Forecaster(models=[Naive()], freq=1)
    fc_two = Forecaster(models=[Naive(), WindowAverage(2)], freq=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # K=3, levels=[95, 80]: both select (1, 6) out of 6.
        p3_one = fc_one.forecast(df, h=1, levels=[95, 80], calibration_windows=3)
        p3_two = fc_two.forecast(df, h=1, levels=[95, 80], calibration_windows=3)
        bt3 = fc_two.backtest(df, h=1, n_windows=1, levels=[95, 80], calibration_windows=3)
        s3 = fc_two.select_forecast(df, h=1, n_windows=1, levels=[95, 80], calibration_windows=3)
        sess3 = fc_two.session(h=1, n_windows=1, levels=[95, 80], calibration_windows=3)
        u3 = sess3.update(df)
        r3 = s3.reselect(score_unit="window_total", metric="mse")
        ur3 = u3.reselect(metric="mse")

        expected_k3 = CalibrationMeta(
            calibration_windows=3,
            sample_count=6,
            level_ranks=(LevelRank(80, 1, 6), LevelRank(95, 1, 6)),
            shared_rank_groups=((80, 95),),
        )
        for obj in (p3_one, p3_two, bt3, s3, u3, r3, ur3):
            assert obj.calibration_meta == expected_k3
            assert obj.calibration_meta.has_shared_ranks is True
            assert "shared calibration ranks for levels 80/95 (see .calibration_meta)" in repr(obj)

        # K=20, levels=[95, 80]: distinct ranks (4, 37) and (1, 40) out of 40.
        p20 = fc_two.forecast(df, h=1, levels=[95, 80], calibration_windows=20)
        bt20 = fc_two.backtest(df, h=1, n_windows=1, levels=[95, 80], calibration_windows=20)
        s20 = fc_two.select_forecast(df, h=1, n_windows=1, levels=[95, 80], calibration_windows=20)
        expected_k20 = CalibrationMeta(
            calibration_windows=20,
            sample_count=40,
            level_ranks=(LevelRank(80, 4, 37), LevelRank(95, 1, 40)),
            shared_rank_groups=(),
        )
        for obj in (p20, bt20, s20):
            assert obj.calibration_meta == expected_k20
            assert obj.calibration_meta.has_shared_ranks is False
            assert "calibration_meta" not in repr(obj)

    assert caught == []


def test_equal_bounds_with_distinct_ranks_are_not_reported_as_shared():
    """Constant series yields identical numeric bounds for all levels, yet K=20 ranks stay distinct."""
    df_const = _series("C", 30, constant=True)
    fc = Forecaster(models=[Naive()], freq=1)
    pred = fc.forecast(df_const, h=1, levels=[80, 95], calibration_windows=20)
    iv = pred.intervals
    lo80, hi80 = iv.loc[iv["level"] == 80, ["lower", "upper"]].iloc[0]
    lo95, hi95 = iv.loc[iv["level"] == 95, ["lower", "upper"]].iloc[0]
    assert (lo80, hi80) == (lo95, hi95) == (10.0, 10.0)
    assert pred.calibration_meta.level_ranks == (LevelRank(80, 4, 37), LevelRank(95, 1, 40))
    assert pred.calibration_meta.shared_rank_groups == ()
    assert pred.calibration_meta.has_shared_ranks is False
    assert "shared calibration ranks" not in repr(pred)


def test_multiple_collision_groups_and_single_level():
    df = _series("A", 30)
    fc = Forecaster(models=[Naive()], freq=1)

    # K=5 (2K=10): check deterministic ordering of multiple collision groups.
    levels = [95, 50, 90, 55, 80, 75]
    p_multi = fc.forecast(df, h=1, levels=levels, calibration_windows=5)
    meta = p_multi.calibration_meta
    assert meta is not None
    assert [lr.level for lr in meta.level_ranks] == [50, 55, 75, 80, 90, 95]
    assert meta.sample_count == 10
    # Exact ranks for 2K+1=11:
    # 50: floor(550/200)=2, ceil(1650/200)=9 -> (2, 9)
    # 55: floor(495/200)=2, ceil(1705/200)=9 -> (2, 9)
    # 75: floor(275/200)=1, ceil(1925/200)=10 -> (1, 10)
    # 80: floor(220/200)=1, ceil(1980/200)=10 -> (1, 10)
    # 90: floor(110/200)=0->1, ceil(2090/200)=11->10 -> (1, 10)
    # 95: floor(55/200)=0->1, ceil(2145/200)=11->10 -> (1, 10)
    assert meta.shared_rank_groups == ((50, 55), (75, 80, 90, 95))
    assert "shared calibration ranks for levels 50/55, 75/80/90/95 (see .calibration_meta)" in repr(p_multi)

    # Single level never has shared ranks.
    p_one = fc.forecast(df, h=1, levels=[90], calibration_windows=3)
    assert p_one.calibration_meta == CalibrationMeta(
        calibration_windows=3,
        sample_count=6,
        level_ranks=(LevelRank(90, 1, 6),),
        shared_rank_groups=(),
    )
    assert p_one.calibration_meta.has_shared_ranks is False
    assert "calibration_meta" not in repr(p_one)


def test_none_without_calibration_and_native_intervals_and_legacy_unchanged():
    df = _series("A", 20)
    fc = Forecaster(models=[Naive(), SeasonalNaive(2)], freq=1)

    for obj in (
        fc.forecast(df, h=2),
        fc.forecast(df, h=2, levels=[95, 80]),
        fc.backtest(df, h=2, n_windows=1),
        fc.backtest(df, h=2, n_windows=1, levels=[95, 80]),
        fc.select_forecast(df, h=2, n_windows=1),
        fc.select_forecast(df, h=2, n_windows=1, levels=[95, 80]),
        fc.session(h=2, n_windows=1, levels=[95, 80]).update(df),
    ):
        assert obj.calibration_meta is None
        assert "calibration_meta" not in repr(obj)
        assert "calibration_meta" not in {f.name for f in fields(obj)}

    # Legacy functions and result dataclasses stay unchanged.
    models = {"last": Naive()}
    assert not hasattr(forecast(df, models=models, freq=1, h=1, levels=[80, 95], calibration_windows=3), "calibration_meta")
    assert not hasattr(backtest(df, models=models, freq=1, h=1, n_windows=1, levels=[80, 95], calibration_windows=3), "calibration_meta")
    assert not hasattr(select_forecast(df, models=models, freq=1, h=1, n_windows=1, levels=[80, 95], calibration_windows=3), "calibration_meta")
    old_sess = SelectForecastSession(models=models, freq=1, h=1, n_windows=1, levels=[80, 95], calibration_windows=3)
    old_res = old_sess.update(df)
    assert not hasattr(old_res, "calibration_meta")
    assert not hasattr(old_res.success, "calibration_meta")
    assert "calibration_meta" not in {f.name for f in fields(SelectForecastResult)}


def test_partial_all_failed_session_cache_and_immutability(monkeypatch):
    calls = []
    orig = batchforecast_baselines.forecast_series

    def spy(y, spec, h):
        calls.append((len(y), h))
        return orig(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", spy)

    fc = Forecaster(models={"last": Naive(), "win": WindowAverage(2)}, freq=1)
    s = fc.session(h=1, n_windows=1, levels=[95, 80], calibration_windows=3)
    expected = CalibrationMeta(3, 6, (LevelRank(80, 1, 6), LevelRank(95, 1, 6)), ((80, 95),))

    # Partial batch: A succeeds, B fails insufficient_history.
    part = _panel(("A", 12), ("B", 3))
    r_part = s.update(part)
    assert r_part.status == "partial"
    assert r_part.calibration_meta == expected
    assert r_part.reselect(metric="mse").calibration_meta == expected
    assert "shared calibration ranks for levels 80/95" in repr(r_part)

    # Cache hit on A keeps calibration_meta with zero new calls.
    calls.clear()
    r_hit = s.update(part.iloc[::-1])
    assert r_hit.cache_report.reused == ("A",)
    assert calls == []
    assert r_hit.calibration_meta == expected

    # All-failed batch still exposes configured calibration_meta and repr hint.
    all_bad = _panel(("A", 2), ("B", 2))
    r_fail = s.update(all_bad)
    assert r_fail.status == "failed"
    assert r_fail.calibration_meta == expected
    assert r_fail.reselect(score_unit="window_total").calibration_meta == expected
    assert "shared calibration ranks for levels 80/95" in repr(r_fail)

    s_fail = fc.select_forecast(all_bad, h=1, n_windows=1, levels=[95, 80], calibration_windows=3, errors="isolate")
    assert s_fail.status == "failed"
    assert s_fail.calibration_meta == expected

    # Immutability: result property, metadata object, and nested records are frozen.
    with pytest.raises(AttributeError):
        r_part.calibration_meta = None  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        r_part.calibration_meta.calibration_windows = 99  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        r_part.calibration_meta.level_ranks[0].lower_rank = 2  # type: ignore[misc]
    assert copy(r_part).calibration_meta == expected
    assert deepcopy(r_part).calibration_meta == expected

    # Manually constructed objects default to None.
    manual = Selection(
        status="ok", failures=(), history=r_part.history, history_intervals=None,
        scores=r_part.scores, metric="mae", score_unit="point", backtest_h=1,
        n_windows=1, step_size=1, points=r_part.points, intervals=None,
        future=r_part.future, future_intervals=None, summary=r_part.summary,
    )
    assert manual.calibration_meta is None


def test_user_levels_sequence_is_iterated_only_once():
    class OneShotLevels(Sequence):
        def __init__(self, values):
            self._values = list(values)
            self.iterations = 0

        def __getitem__(self, index):
            return self._values[index]

        def __len__(self):
            return len(self._values)

        def __iter__(self):
            self.iterations += 1
            if self.iterations > 1:
                raise RuntimeError("levels sequence iterated more than once")
            return iter(self._values)

    df = _series("A", 20)
    fc = Forecaster(models=[Naive()], freq=1)
    for fn in (
        lambda lv: fc.forecast(df, h=1, levels=lv, calibration_windows=3),
        lambda lv: fc.backtest(df, h=1, n_windows=1, levels=lv, calibration_windows=3),
        lambda lv: fc.select_forecast(df, h=1, n_windows=1, levels=lv, calibration_windows=3),
        lambda lv: fc.session(h=1, n_windows=1, levels=lv, calibration_windows=3).update(df),
    ):
        seq = OneShotLevels([95, 80])
        res = fn(seq)
        assert seq.iterations == 1
        assert res.calibration_meta is not None
        assert res.calibration_meta.shared_rank_groups == ((80, 95),)
