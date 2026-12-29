"""Unit, fallback, safety, and wiring tests for single-step session window reuse (N3)."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import FrozenInstanceError, fields
import gc

import numpy as np
import pandas as pd
import pytest

from batchforecast._core import (
    _SelectionColumns,
    _can_reuse_windows,
    _extract_reused_forecasts,
    _match_single_append_prefix,
    _selection_options,
)
import batchforecast._forecaster as fc_mod
from batchforecast.models import CrostonClassic, Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import CacheReport, ForecastError, Forecaster, Selection
import batchforecast_baselines
from batchforecast_series_plan import PreparedSeries, plan_backtest


def int_series(uid: str | int, y: list[float], *, start: int = 1) -> pd.DataFrame:
    return pd.DataFrame({
        "unique_id": [uid] * len(y),
        "ds": list(range(start, start + len(y))),
        "y": np.asarray(y, dtype=np.float64),
    })


def weekly_series(
    uid: str | int,
    y: list[float],
    *,
    start: str = "2020-01-03",
    unit: str = "us",
) -> pd.DataFrame:
    ds = pd.date_range(start, periods=len(y), freq="W-FRI", unit=unit)
    return pd.DataFrame({
        "unique_id": [uid] * len(y),
        "ds": ds,
        "y": np.asarray(y, dtype=np.float64),
    })


@pytest.fixture
def baseline_calls(monkeypatch):
    """Record (marker, len(y), h) for every baseline forecasting call."""
    log: list[tuple[str, int, int]] = []
    for name in ("forecast_series", "forecast_with_intervals"):
        orig = getattr(batchforecast_baselines, name)

        def spy(y, spec, h, *args, _orig=orig, _name=name, **kwargs):
            log.append((type(spec).__name__, len(y), h))
            return _orig(y, spec, h, *args, **kwargs)

        monkeypatch.setattr(batchforecast_baselines, name, spy)
    return log


def assert_matches_cold(
    fc: Forecaster,
    sel: Selection,
    df: pd.DataFrame,
    opts: dict,
    *,
    expected_ids=None,
    expected_cutoff=None,
) -> Selection:
    cold_opts = dict(opts)
    if expected_ids is not None:
        cold_opts["expected_ids"] = expected_ids
    if expected_cutoff is not None:
        cold_opts["expected_cutoff"] = expected_cutoff
    cold = fc.select(df, errors="isolate", **cold_opts)
    assert sel.status == cold.status
    assert sel.failures == cold.failures
    for f in fields(Selection):
        got = getattr(sel, f.name)
        ref = getattr(cold, f.name)
        if isinstance(ref, pd.DataFrame):
            pd.testing.assert_frame_equal(got, ref, check_exact=True)
        elif ref is None:
            assert got is None
        else:
            assert got == ref
    return cold


def assert_reselect_matches_cold(sel: Selection, cold: Selection, **kwargs) -> None:
    got = sel.reselect(**kwargs)
    ref = cold.reselect(**kwargs)
    assert got.cache_report is sel.cache_report
    for f in fields(Selection):
        a = getattr(got, f.name)
        b = getattr(ref, f.name)
        if isinstance(b, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        elif b is None:
            assert a is None
        else:
            assert a == b


def _make_opts(**overrides):
    base = dict(
        models={"last": Naive()},
        freq=1,
        h=1,
        windows=4,
        step=1,
        levels=None,
        calibration_windows=None,
        backtest_h=None,
        metric="mae",
        expected_cutoff=None,
        expected_ids=None,
        score_unit="point",
        include_diagnostics=False,
    )
    base.update(overrides)
    return _selection_options(**base)


def test_can_reuse_windows_unit_matrix():
    assert _can_reuse_windows(_make_opts()) is True
    assert _can_reuse_windows(_make_opts(windows=1)) is True
    assert _can_reuse_windows(_make_opts(windows=2, metric="mse", score_unit="window_total")) is True
    assert _can_reuse_windows(_make_opts(h=2, step=1)) is False
    assert _can_reuse_windows(_make_opts(backtest_h=2, step=1)) is False
    assert _can_reuse_windows(_make_opts(h=2, backtest_h=2, step=2)) is False
    assert _can_reuse_windows(_make_opts(step=2)) is False
    assert _can_reuse_windows(_make_opts(levels=[80])) is False
    assert _can_reuse_windows(_make_opts(levels=[80], calibration_windows=2)) is False
    assert _can_reuse_windows(_make_opts(include_diagnostics=True)) is False


def test_match_single_append_prefix_unit():
    t5 = np.arange(5, dtype=np.int64)
    y5 = np.array([1.0, 2.0, 0.0, 4.0, 5.0], dtype=np.float64)
    t6 = np.arange(6, dtype=np.int64)
    y6 = np.array([1.0, 2.0, 0.0, 4.0, 5.0, 6.0], dtype=np.float64)
    prev = (t5.dtype.str, t5.tobytes(), y5.tobytes())
    good = (t6.dtype.str, t6.tobytes(), y6.tobytes())
    assert _match_single_append_prefix(prev, good, 8) is True

    # Signed zero mismatch in prefix fails.
    y6_neg0 = y6.copy()
    y6_neg0[2] = -0.0
    assert _match_single_append_prefix(prev, (t6.dtype.str, t6.tobytes(), y6_neg0.tobytes()), 8) is False

    # Appending -0.0 keeps bit-identical prefix.
    y6_app_neg0 = y6.copy()
    y6_app_neg0[5] = -0.0
    assert _match_single_append_prefix(prev, (t6.dtype.str, t6.tobytes(), y6_app_neg0.tobytes()), 8) is True

    # Dtype mismatch, wrong length (+0, +2, -1), edited prefix all fail.
    assert _match_single_append_prefix(prev, ("<M8[s]", t6.tobytes(), y6.tobytes()), 8) is False
    assert _match_single_append_prefix(prev, prev, 8) is False
    t7 = np.arange(7, dtype=np.int64)
    y7 = np.arange(7, dtype=np.float64)
    assert _match_single_append_prefix(prev, (t7.dtype.str, t7.tobytes(), y7.tobytes()), 8) is False
    y6_edit = y6.copy()
    y6_edit[0] = 999.0
    assert _match_single_append_prefix(prev, (t6.dtype.str, t6.tobytes(), y6_edit.tobytes()), 8) is False
    assert _match_single_append_prefix((t5.dtype.str, b"", b""), good, 8) is False


def test_extract_reused_forecasts_rejects_corrupted_alignment():
    times = np.arange(1, 12, dtype=np.int64)
    values = np.arange(1, 12, dtype=np.float64)
    series = PreparedSeries(entity_id="A", times=times, values=values)
    (plan,) = plan_backtest((series,), h=1, n_windows=4, step_size=1)
    model_names = ("m1", "m2")

    def make_prev(
        *,
        cutoff_shift: int = 0,
        cand_ds_val: int = 11,
        cand_models: list[str] | None = None,
        hist_fc_val: float = 10.0,
        hist_uid: str = "A",
    ) -> _SelectionColumns:
        hist = {
            "unique_id": [hist_uid] * 8,
            "cutoff": np.repeat(np.array([6, 7, 8, 9], dtype=np.int64) + cutoff_shift, 2),
            "ds": np.repeat(np.array([7, 8, 9, 10], dtype=np.int64) + cutoff_shift, 2),
            "step": np.ones(8, dtype=np.int64),
            "y": np.repeat(np.array([7.0, 8.0, 9.0, 10.0]), 2),
            "model": ["m1", "m2"] * 4,
            "forecast": np.full(8, hist_fc_val, dtype=np.float64),
        }
        cand = {
            "unique_id": ["A", "A"],
            "ds": np.array([cand_ds_val, cand_ds_val], dtype=np.int64),
            "step": np.array([1, 1], dtype=np.int64),
            "model": list(model_names) if cand_models is None else cand_models,
            "forecast": np.array([10.5, 11.5], dtype=np.float64),
        }
        return _SelectionColumns(hist, {}, cand, {})

    ok = _extract_reused_forecasts(make_prev(), plan, model_names)
    assert ok is not None and len(ok) == 4
    assert [arr.tolist() for arr in ok] == [[10.0, 10.0], [10.0, 10.0], [10.0, 10.0], [10.5, 11.5]]
    assert _extract_reused_forecasts(make_prev(cutoff_shift=1), plan, model_names) is None
    assert _extract_reused_forecasts(make_prev(cand_ds_val=12), plan, model_names) is None
    assert _extract_reused_forecasts(make_prev(cand_models=["m2", "m1"]), plan, model_names) is None
    assert _extract_reused_forecasts(make_prev(hist_fc_val=float("nan")), plan, model_names) is None
    assert _extract_reused_forecasts(make_prev(hist_uid="B"), plan, model_names) is None


@pytest.mark.parametrize("windows", [1, 2, 4])
@pytest.mark.parametrize("score_unit,metric", [("point", "mae"), ("window_total", "mse")])
def test_update_window_reuse_call_counts_and_exact_equality(
    baseline_calls, windows, score_unit, metric
):
    models = {"last": Naive(), "seas": SeasonalNaive(3)}
    fc = Forecaster(models=models, freq="W-FRI")
    opts = dict(h=1, windows=windows, step=1, score_unit=score_unit, metric=metric)
    session = fc.session(**opts)

    s1_vals = [10.0, 14.0, 11.0, 16.0, 12.0, 19.0, 13.0, 21.0, 14.0, 22.0, 15.0, 23.0]
    s2_vals = [20.0, 20.0, 25.0, 21.0, 22.0, 28.0, 20.0, 24.0, 29.0, 21.0, 25.0, 30.0]
    df1 = pd.concat([weekly_series("S1", s1_vals), weekly_series("S2", s2_vals)], ignore_index=True)

    # Round 1: cold (windows + 1 calls per model per store).
    baseline_calls.clear()
    r1 = session.update(df1)
    assert r1.cache_report == CacheReport(reused=(), recomputed=("S1", "S2"), evicted=(), reused_windows=0)
    assert len(baseline_calls) == 2 * len(models) * (windows + 1)
    cold1 = assert_matches_cold(fc, r1, df1, opts)
    assert_reselect_matches_cold(r1, cold1, metric="mse" if metric == "mae" else "mae")

    # Round 2: identical data -> whole-entity reuse, reused_windows stays 0.
    baseline_calls.clear()
    r2 = session.update(df1.iloc[::-1].reset_index(drop=True))
    assert r2.cache_report == CacheReport(reused=("S1", "S2"), recomputed=(), evicted=(), reused_windows=0)
    assert baseline_calls == []
    assert_matches_cold(fc, r2, df1, opts)

    # Round 3: strict +1 week append -> reuse all `windows` overlapping origins per store, 1 new future origin per model.
    s1_vals2 = s1_vals + [99.0]
    s2_vals2 = s2_vals + [18.0]
    df2 = pd.concat([weekly_series("S1", s1_vals2), weekly_series("S2", s2_vals2)], ignore_index=True)
    baseline_calls.clear()
    r3 = session.update(df2)
    assert r3.cache_report == CacheReport(
        reused=(),
        recomputed=("S1", "S2"),
        evicted=(),
        reused_windows=2 * windows,
    )
    assert len(baseline_calls) == 2 * len(models) * 1
    assert {ln for _, ln, h in baseline_calls} == {len(s1_vals2)}
    assert {h for _, _, h in baseline_calls} == {1}
    cold3 = assert_matches_cold(fc, r3, df2, opts)
    assert_reselect_matches_cold(r3, cold3, score_unit="window_total", metric="mae")
    assert_reselect_matches_cold(r3, cold3, score_unit="point", metric="mse")

    # Round 4: another strict +1 week append -> previous round's future becomes the new last backtest window.
    s1_vals3 = s1_vals2 + [12.0]
    s2_vals3 = s2_vals2 + [35.0]
    df3 = pd.concat([weekly_series("S1", s1_vals3), weekly_series("S2", s2_vals3)], ignore_index=True)
    baseline_calls.clear()
    r4 = session.update(df3)
    assert r4.cache_report == CacheReport(
        reused=(),
        recomputed=("S1", "S2"),
        evicted=(),
        reused_windows=2 * windows,
    )
    assert len(baseline_calls) == 2 * len(models) * 1
    assert {ln for _, ln, _ in baseline_calls} == {len(s1_vals3)}
    cold4 = assert_matches_cold(fc, r4, df3, opts)
    assert_reselect_matches_cold(r4, cold4, score_unit="point", metric="mae")


def test_patch_window_reuse_mixed_operations_and_guards(baseline_calls):
    models = {"last": Naive(), "avg": WindowAverage(3)}
    fc = Forecaster(models=models, freq="W-FRI")
    opts = dict(h=1, windows=4, step=1)
    session = fc.session(**opts)

    base = {
        uid: [float(i + 1) + (idx % 3) * 5.0 for idx in range(12)]
        for i, uid in enumerate(("A", "B", "C", "D", "E"))
    }
    df0 = pd.concat([weekly_series(uid, vals) for uid, vals in base.items()], ignore_index=True)
    r0 = session.update(df0)
    assert r0.cache_report == CacheReport(
        reused=(), recomputed=("A", "B", "C", "D", "E"), evicted=(), reused_windows=0
    )

    # A: untouched (whole-entity reuse)
    # B: append 1 week (window reuse: 4 saved, 1 computed)
    # C: no-op correct + append 1 week (window reuse: 4 saved, 1 computed)
    # D: real prefix correct + append 1 week (cold: 0 saved, 5 computed)
    # E: remove (evicted)
    # F: add (cold: 0 saved, 5 computed)
    next_week = pd.date_range("2020-01-03", periods=13, freq="W-FRI", unit="us")[-1]
    t_fix = pd.date_range("2020-01-03", periods=12, freq="W-FRI", unit="us")[2]
    append_df = pd.DataFrame({
        "unique_id": ["B", "C", "D"],
        "ds": [next_week, next_week, next_week],
        "y": [50.0, 60.0, 70.0],
    })
    correct_df = pd.DataFrame({
        "unique_id": ["C", "D"],
        "ds": [t_fix, t_fix],
        "y": [base["C"][2], base["D"][2] + 99.0],
    })
    f_vals = [100.0 + idx for idx in range(13)]
    add_df = weekly_series("F", f_vals)

    baseline_calls.clear()
    r1 = session.patch(
        append=append_df,
        correct=correct_df,
        add=add_df,
        remove=["E"],
        expected_ids=["A", "B", "C", "D", "F"],
    )
    assert r1.cache_report == CacheReport(
        reused=("A",),
        recomputed=("B", "C", "D", "F"),
        evicted=("E",),
        reused_windows=8,  # B (4) + C (4)
    )
    # Expected per-model calls: B=1, C=1, D=5, F=5 -> 12 per model -> 24 total.
    assert len(baseline_calls) == 24
    ref_parts = [
        weekly_series("A", base["A"]),
        weekly_series("B", base["B"] + [50.0]),
        weekly_series("C", base["C"] + [60.0]),
        weekly_series("D", base["D"][:2] + [base["D"][2] + 99.0] + base["D"][3:] + [70.0]),
        add_df,
    ]
    ref_df = pd.concat(ref_parts, ignore_index=True)
    cold1 = assert_matches_cold(fc, r1, ref_df, opts, expected_ids=["A", "B", "C", "D", "F"])
    assert_reselect_matches_cold(r1, cold1, metric="mse")

    # Delete-and-readd: removing B then adding B with +1 week must cold-recompute B.
    r2 = session.patch(remove=["B"])
    assert r2.cache_report == CacheReport(
        reused=("A", "C", "D", "F"), recomputed=(), evicted=("B",), reused_windows=0
    )
    b_readd = weekly_series("B", base["B"] + [50.0, 55.0])
    baseline_calls.clear()
    r3 = session.patch(add=b_readd)
    assert r3.cache_report == CacheReport(
        reused=("A", "C", "D", "F"), recomputed=("B",), evicted=(), reused_windows=0
    )
    assert len(baseline_calls) == 2 * 5

    # Append 2 weeks to A must fall back to cold (no partial reuse).
    next2 = pd.date_range("2020-01-03", periods=14, freq="W-FRI", unit="us")[-2:]
    app2 = pd.DataFrame({"unique_id": ["A", "A"], "ds": next2, "y": [11.0, 12.0]})
    baseline_calls.clear()
    r4 = session.patch(append=app2)
    assert r4.cache_report == CacheReport(
        reused=("B", "C", "D", "F"), recomputed=("A",), evicted=(), reused_windows=0
    )
    assert len(baseline_calls) == 2 * 5


def test_winner_actuals_and_scores_are_rebound_not_reused(baseline_calls):
    # Naive wins before the new observation; SeasonalNaive(2) wins after a sharp spike flips MAE.
    fc = Forecaster(models={"naive": Naive(), "seas2": SeasonalNaive(2)}, freq=1)
    opts = dict(h=1, windows=4, step=1)
    session = fc.session(**opts)

    y0 = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 20.0]
    df0 = int_series("X", y0)
    r0 = session.update(df0)
    assert r0.summary["model"].tolist() == ["naive"]

    # Append 10.0: for last window (cutoff=10, y_last=20): naive predicts 20 (err=10), seas2 predicts 10 (err=0).
    df1 = int_series("X", y0 + [10.0])
    baseline_calls.clear()
    r1 = session.update(df1)
    assert r1.cache_report.reused_windows == 4
    assert len(baseline_calls) == 2
    assert r1.summary["model"].tolist() == ["seas2"]
    assert_matches_cold(fc, r1, df1, opts)


@pytest.mark.parametrize(
    "extra",
    [
        {"h": 2, "step": 1},
        {"backtest_h": 2, "step": 1},
        {"h": 2, "backtest_h": 2, "step": 2},
        {"step": 2},
        {"step": 3},
        {"levels": [80]},
        {"levels": [80], "calibration_windows": 2},
        {"include_diagnostics": True},
    ],
)
def test_non_eligible_configurations_fall_back_to_cold(baseline_calls, extra):
    models = {"last": Naive(), "seas": SeasonalNaive(2)}
    fc = Forecaster(models=models, freq=1)
    opts = dict(h=1, windows=4, step=1)
    opts.update(extra)
    session = fc.session(**opts)

    y0 = [float(10 + (i % 3)) for i in range(25)]
    y1 = y0 + [15.0]
    df0 = int_series("A", y0)
    df1 = int_series("A", y1)

    r0 = session.update(df0)
    assert r0.cache_report.reused_windows == 0

    baseline_calls.clear()
    r1 = session.update(df1)
    assert r1.cache_report == CacheReport(reused=(), recomputed=("A",), evicted=(), reused_windows=0)
    expected_outer = len(models) * 5
    if "calibration_windows" in extra:
        assert len(baseline_calls) == expected_outer * (1 + extra["calibration_windows"])
    else:
        assert len(baseline_calls) == expected_outer
    assert_matches_cold(fc, r1, df1, opts)


def test_prefix_edits_signed_zero_dtype_shorten_and_readd_fall_back(baseline_calls):
    fc = Forecaster(models={"last": Naive()}, freq="W-FRI")
    opts = dict(h=1, windows=4, step=1)
    session = fc.session(**opts)

    base = [1.0, 2.0, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    df0 = weekly_series("A", base, unit="s")
    session.update(df0)

    # 1. Dtype unit change (s -> ns) on strict +1 append -> cold fallback.
    df_ns = weekly_series("A", base + [9.0], unit="ns")
    baseline_calls.clear()
    r_ns = session.update(df_ns)
    assert r_ns.cache_report.reused_windows == 0 and len(baseline_calls) == 5
    assert_matches_cold(fc, r_ns, df_ns, opts)

    # 2. Signed zero change in prefix (+0.0 -> -0.0) on +1 append -> cold fallback.
    mod_zero = list(base + [9.0])
    mod_zero[2] = -0.0
    df_z = weekly_series("A", mod_zero + [10.0], unit="ns")
    baseline_calls.clear()
    r_z = session.update(df_z)
    assert r_z.cache_report.reused_windows == 0 and len(baseline_calls) == 5
    assert_matches_cold(fc, r_z, df_z, opts)

    # 3. Append -0.0 as the NEW observation -> window reuse fires and preserves -0.0 bit-for-bit.
    vals_app_z = mod_zero + [10.0, -0.0]
    df_app_z = weekly_series("A", vals_app_z, unit="ns")
    baseline_calls.clear()
    r_app_z = session.update(df_app_z)
    assert r_app_z.cache_report.reused_windows == 4 and len(baseline_calls) == 1
    assert np.signbit(r_app_z.history["y"].iloc[-1])
    assert np.signbit(r_app_z.forecast["forecast"].iloc[0])
    assert_matches_cold(fc, r_app_z, df_app_z, opts)

    # 4. Shorten series -> cold fallback.
    df_short = weekly_series("A", base, unit="ns")
    baseline_calls.clear()
    r_short = session.update(df_short)
    assert r_short.cache_report.reused_windows == 0 and len(baseline_calls) == 5

    # 5. Append 2 rows -> cold fallback.
    df_plus2 = weekly_series("A", base + [9.0, 10.0], unit="ns")
    baseline_calls.clear()
    r_plus2 = session.update(df_plus2)
    assert r_plus2.cache_report.reused_windows == 0 and len(baseline_calls) == 5

    # 6. Edit earliest observation + append 1 -> cold fallback.
    edited = list(base + [9.0, 10.0, 11.0])
    edited[0] = -100.0
    df_edit = weekly_series("A", edited, unit="ns")
    baseline_calls.clear()
    r_edit = session.update(df_edit)
    assert r_edit.cache_report.reused_windows == 0 and len(baseline_calls) == 5


def test_failures_rollback_impl_guard_and_mutation_isolation(monkeypatch):
    fc = Forecaster(models={"last": Naive(), "alias": Naive()}, freq=1)
    opts = dict(h=1, windows=4, step=1)
    session = fc.session(**opts)

    a = int_series("A", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    b = int_series("B", [10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    df0 = pd.concat([a, b], ignore_index=True)
    r0 = session.update(df0)
    # Mutating returned tables must not affect cached window forecasts.
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        tbl = getattr(r0, name)
        tbl.iloc[0, 0] = "MUTATED"
        tbl.columns.name = "bad"
        tbl.index.name = "bad"

    a1 = int_series("A", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    b1 = int_series("B", [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0])
    df1 = pd.concat([a1, b1], ignore_index=True)
    r_mut = session.update(df1)
    assert r_mut.cache_report == CacheReport(reused=(), recomputed=("A", "B"), evicted=(), reused_windows=8)
    assert_matches_cold(fc, r_mut, df1, opts)

    # Non-negative model check runs before window reuse.
    fc_c = Forecaster(models={"croston": CrostonClassic()}, freq=1)
    s_c = fc_c.session(**opts)
    s_c.update(int_series("A", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    neg_df = int_series("A", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -0.5])
    r_neg = s_c.update(neg_df)
    assert r_neg.status == "failed" and r_neg.failures[0].code == "negative_observation"
    assert r_neg.cache_report == CacheReport(reused=(), recomputed=(), evicted=("A",), reused_windows=0)

    # Future failure on B after window reuse: isolated/evicted on update, excluded from reused_windows.
    orig_fs = batchforecast_baselines.forecast_series
    fail_mode = [None]
    calls: list[float] = []

    def guarded_fs(y, spec, h):
        calls.append(float(y[0]))
        if fail_mode[0] == "runtime" and y[0] == 10.0:
            raise RuntimeError("boom")
        if fail_mode[0] == "keyerror" and y[0] == 10.0:
            raise KeyError("unexpected")
        return orig_fs(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", guarded_fs)
    session2 = fc.session(**opts)
    session2.update(df0)

    calls.clear()
    fail_mode[0] = "runtime"
    r_part = session2.update(df1)
    assert r_part.status == "partial"
    assert [f.entity_id for f in r_part.failures] == ["B"]
    assert r_part.cache_report == CacheReport(reused=(), recomputed=("A",), evicted=("B",), reused_windows=4)
    assert calls == [1.0, 1.0, 10.0]

    # Recover healthy snapshot, then fail patch atomically on unexpected KeyError.
    fail_mode[0] = None
    session2.update(df0)
    calls.clear()
    fail_mode[0] = "keyerror"
    with pytest.raises(KeyError, match="unexpected"):
        session2.patch(append=pd.DataFrame({"unique_id": ["A", "B"], "ds": [7, 7], "y": [7.0, 16.0]}))
    fail_mode[0] = None
    calls.clear()
    r_rec = session2.update(df1)
    assert r_rec.cache_report == CacheReport(reused=(), recomputed=("A", "B"), evicted=(), reused_windows=8)
    assert len(calls) == 4

    # Report build failure rolls back transaction.
    orig_report = fc_mod.CacheReport
    fail_report = [False]

    def boom_report(*args, **kwargs):
        if fail_report[0]:
            raise RuntimeError("report boom")
        return orig_report(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(fc_mod, "CacheReport", boom_report)
        session3 = fc.session(**opts)
        session3.update(df1)
        a2 = int_series("A", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        b2 = int_series("B", [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0])
        df2 = pd.concat([a2, b2], ignore_index=True)
        fail_report[0] = True
        with pytest.raises(RuntimeError, match="report boom"):
            session3.update(df2)
        fail_report[0] = False
        calls.clear()
        r_after_rb = session3.update(df2)
        assert r_after_rb.cache_report == CacheReport(reused=(), recomputed=("A", "B"), evicted=(), reused_windows=8)
        assert len(calls) == 4

    # Implementation binding change raises RuntimeError and leaves session intact.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(batchforecast_baselines, "forecast_series", lambda *args, **kwargs: None)
        with pytest.raises(RuntimeError, match="implementation changed"):
            session2.update(df2)
    calls.clear()
    r_after_imp = session2.update(df2)
    assert r_after_imp.cache_report == CacheReport(reused=(), recomputed=("A", "B"), evicted=(), reused_windows=8)
    assert len(calls) == 4
    calls.clear()
    r_whole = session2.update(df2)
    assert r_whole.cache_report == CacheReport(reused=("A", "B"), recomputed=(), evicted=(), reused_windows=0)
    assert calls == []

    # CacheReport immutability, no backrefs, and positional default compatibility.
    rep = r_after_rb.cache_report
    assert CacheReport(("A",), ("B",), ()) == CacheReport(("A",), ("B",), (), 0)
    with pytest.raises(FrozenInstanceError):
        rep.reused_windows = 99  # type: ignore[misc]
    for ref in gc.get_referents(rep):
        assert not isinstance(ref, (pd.DataFrame, Selection, Forecaster))
    assert copy(rep) == rep and deepcopy(rep) == rep


def test_extreme_value_score_overflow_matches_cold_without_calling_future(baseline_calls):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=1, windows=4, step=1)
    session = fc.session(**opts)
    y0 = [0.0, 0.0, 0.0, 0.0, 0.0, -1e308]
    df0 = int_series("E", y0)
    session.update(df0)

    df1 = int_series("E", y0 + [1e308])
    baseline_calls.clear()
    r1 = session.update(df1)
    assert baseline_calls == []  # failed during score_absolute_error before future fit
    assert r1.status == "failed"
    assert r1.cache_report == CacheReport(reused=(), recomputed=(), evicted=("E",), reused_windows=0)
    assert_matches_cold(fc, r1, df1, opts)


def test_window_reuse_auto_ets_optional(monkeypatch):
    ets_mod = pytest.importorskip("batchforecast_models.ets")
    calls: list[tuple[int, int]] = []
    orig = ets_mod.forecast_series

    def spy(y, spec, h):
        calls.append((len(y), h))
        return orig(y, spec, h)

    monkeypatch.setattr(ets_mod, "forecast_series", spy)
    fc = Forecaster(models=[Naive(), SeasonalNaive(52), ets_mod.AutoETS(1)], freq="W-FRI")
    opts = dict(h=1, windows=4, step=1)
    session = fc.session(**opts)

    vals = [100.0 + 10.0 * np.sin(i / 4.0) + 0.3 * i for i in range(60)]
    df0 = weekly_series("S1", vals)
    df1 = weekly_series("S1", vals + [135.0])

    calls.clear()
    r0 = session.update(df0)
    assert len(calls) == 5
    assert r0.cache_report == CacheReport(reused=(), recomputed=("S1",), evicted=(), reused_windows=0)

    calls.clear()
    r1 = session.update(df1)
    assert len(calls) == 1 and calls == [(61, 1)]
    assert r1.cache_report == CacheReport(reused=(), recomputed=("S1",), evicted=(), reused_windows=4)
    cold1 = assert_matches_cold(fc, r1, df1, opts)
    assert_reselect_matches_cold(r1, cold1, metric="mse")
