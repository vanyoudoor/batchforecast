"""Tests for zero-refit equal-weight Selection.combine() and Combination."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import replace
import gc
import math
import sys
import weakref

import numpy as np
import pandas as pd
import pytest

import batchforecast as bf
from batchforecast._combine import _equal_weight_mean
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import (
    CacheReport,
    Combination,
    Evaluation,
    ForecastError,
    Forecaster,
    Selection,
    friendly_errors,
)
import batchforecast_baselines
import batchforecast_calibration
import batchforecast_series_plan


def store(y, uid="A", *, ds=None):
    return pd.DataFrame({
        "unique_id": uid,
        "ds": list(range(1, len(y) + 1)) if ds is None else ds,
        "y": np.array(y, dtype=np.float64),
    })


def assert_combination_schema(
    comb: Combination,
    *,
    metric: str,
    uid_dtype,
    ds_dtype,
) -> None:
    assert isinstance(comb, Combination)
    assert not isinstance(comb, Selection)
    assert not isinstance(comb, Evaluation)
    for banned in (
        "candidates",
        "diagnostics",
        "calibration_meta",
        "levels",
        "selected",
        "reselect",
        "combine",
        "points",
        "intervals",
        "to_frame",
    ):
        assert not hasattr(comb, banned), f"Combination leaked {banned!r}"

    assert list(comb.forecast.columns) == ["unique_id", "ds", "forecast"]
    assert list(comb.history.columns) == ["unique_id", "cutoff", "ds", "step", "y", "forecast"]
    assert list(comb.scores.columns) == ["unique_id", "n", metric]
    assert list(comb.summary.columns) == ["unique_id", "total"]

    for frame in (comb.forecast, comb.history, comb.scores, comb.summary):
        assert "model" not in frame.columns
        assert "selected" not in frame.columns
        assert not any(c.startswith(("lower_", "upper_")) for c in frame.columns)
        assert frame["unique_id"].dtype == uid_dtype

    assert comb.forecast["ds"].dtype == ds_dtype
    assert comb.forecast["forecast"].dtype == np.float64
    assert comb.history["cutoff"].dtype == ds_dtype
    assert comb.history["ds"].dtype == ds_dtype
    assert comb.history["step"].dtype == np.int64
    assert comb.history["y"].dtype == np.float64
    assert comb.history["forecast"].dtype == np.float64
    assert comb.scores["n"].dtype == np.int64
    assert comb.scores[metric].dtype == np.float64
    assert comb.summary["total"].dtype == np.float64


@pytest.fixture
def zero_guard(monkeypatch):
    """Record every call to forecasting, calibration, and planning routines."""
    calls: list[str] = []
    targets = [
        (batchforecast_baselines, "forecast_series"),
        (batchforecast_baselines, "forecast_with_intervals"),
        (batchforecast_calibration, "calibrate_intervals"),
        (batchforecast_series_plan, "plan_backtest"),
        (batchforecast_series_plan, "plan_future"),
    ]
    for mod, name in targets:
        orig = getattr(mod, name)

        def wrapper(*args, _orig=orig, _name=name, **kwargs):
            calls.append(_name)
            return _orig(*args, **kwargs)

        monkeypatch.setattr(mod, name, wrapper)
    return calls


def test_combine_signature_exports_and_non_selection():
    assert "Combination" not in bf.__all__
    assert not hasattr(bf, "Combination")

    df = store([1.0, 2.0, 3.0, 4.0, 5.0])
    sel = Forecaster(models=[Naive(), SeasonalNaive(2)], freq=1).select(df, h=1, windows=1)
    with pytest.raises(TypeError):
        sel.combine("extra")  # type: ignore[misc]
    with pytest.raises(TypeError):
        sel.combine(metric="mse")  # type: ignore[call-arg]

    comb = sel.combine()
    assert_combination_schema(
        comb,
        metric="mae",
        uid_dtype=sel.scores["unique_id"].dtype,
        ds_dtype=sel.candidates["ds"].dtype,
    )
    assert comb.model_names == ("Naive", "SeasonalNaive")
    assert comb.cache_report is None
    assert "Combination ok 1/1" in repr(comb)


def test_hand_computed_error_of_average_ne_average_of_errors(zero_guard, monkeypatch):
    """Cancellation between opposite model errors yields error(avg) < avg(error)."""
    # One backtest point: actual y = 0.0, model A predicts +2.0, model B predicts -2.0.
    # Individual MAE: 2.0 and 2.0 (avg = 2.0). Combined: 0.0 -> MAE = 0.0.
    # Individual MSE: 4.0 and 4.0 (avg = 4.0). Combined: 0.0 -> MSE = 0.0.
    # Future (h=2): A predicts [10.0, -4.0], B predicts [2.0, 8.0] -> combined [6.0, 2.0], total = 8.0.
    orig = batchforecast_baselines.forecast_series

    def fake_forecast(y, spec, horizon):
        if len(y) == 2:
            return np.array([2.0 if isinstance(spec, Naive) else -2.0], dtype=np.float64)
        if len(y) == 3:
            if isinstance(spec, Naive):
                return np.array([10.0, -4.0], dtype=np.float64)
            return np.array([2.0, 8.0], dtype=np.float64)
        return orig(y, spec, horizon)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fake_forecast)
    fc = Forecaster(models={"a": Naive(), "b": SeasonalNaive(2)}, freq=1)
    sel = fc.select(store([1.0, 1.0, 0.0]), h=2, backtest_h=1, windows=1, metric="mae")
    assert sel.scores["mae"].tolist() == [2.0, 2.0]
    assert sel.summary["model"].tolist() == ["a"]
    assert sel.forecast["forecast"].tolist() == [10.0, -4.0]
    zero_guard.clear()

    comb_mae = sel.combine()
    assert zero_guard == []
    assert comb_mae.history["forecast"].tolist() == [0.0]
    assert comb_mae.scores["mae"].tolist() == [0.0]
    assert comb_mae.scores["n"].tolist() == [1]
    assert comb_mae.forecast["forecast"].tolist() == [6.0, 2.0]
    assert comb_mae.summary["total"].tolist() == [8.0]
    assert comb_mae.score_unit == "point" and comb_mae.metric == "mae"

    comb_mse = sel.reselect(metric="mse").combine()
    assert zero_guard == []
    assert comb_mse.scores["mse"].tolist() == [0.0]
    assert comb_mse.metric == "mse"

    # Source selection stays intact.
    assert sel.summary["model"].tolist() == ["a"]
    assert sel.forecast["forecast"].tolist() == [10.0, -4.0]


def test_combine_overlapping_windows_and_both_score_units_and_different_backtest_h(zero_guard):
    df = pd.concat([
        store([1.0, 3.0, 4.0, 4.0, 4.0, 6.0], "B"),
        store([0.0, 6.0, 4.0, 3.0, 3.0, 5.0], "A"),
    ], ignore_index=True)
    fc = Forecaster(models={"n": Naive(), "s": SeasonalNaive(3)}, freq=1)
    sel = fc.select(df, h=2, windows=2, step=1, score_unit="point", metric="mae")
    assert sel.overlap is True
    zero_guard.clear()

    # Point mode: every (unique_id, cutoff, ds) combined independently (never collapsed across cutoffs).
    c_pt = sel.combine()
    assert zero_guard == []
    assert_combination_schema(
        c_pt, metric="mae", uid_dtype=sel.scores["unique_id"].dtype, ds_dtype=sel.candidates["ds"].dtype
    )
    assert len(c_pt.history) == 2 * 2 * 2  # 2 entities * 2 windows * 2 steps
    assert c_pt.scores["n"].tolist() == [4, 4]
    assert c_pt.history["unique_id"].tolist() == ["A"] * 4 + ["B"] * 4
    assert c_pt.history["cutoff"].tolist() == [3, 3, 4, 4, 3, 3, 4, 4]
    assert c_pt.history["ds"].tolist() == [4, 5, 5, 6, 4, 5, 5, 6]
    assert c_pt.history["step"].tolist() == [1, 2, 1, 2, 1, 2, 1, 2]

    # Manually check every row against sel.history.
    grp_h = sel.history.groupby(["unique_id", "cutoff", "ds"], sort=False)["forecast"].mean()
    expected_h = [grp_h.loc[(r.unique_id, r.cutoff, r.ds)] for r in c_pt.history.itertuples()]
    np.testing.assert_allclose(c_pt.history["forecast"].to_numpy(), expected_h, rtol=0, atol=0)
    err_pt = np.abs(c_pt.history["y"].to_numpy() - c_pt.history["forecast"].to_numpy())
    assert c_pt.scores["mae"].tolist() == [
        float(math.fsum(err_pt[:4]) / 4),
        float(math.fsum(err_pt[4:]) / 4),
    ]

    # Switch to window_total + mse via reselect().combine().
    c_wt = sel.reselect(score_unit="window_total", metric="mse").combine()
    assert zero_guard == []
    assert_combination_schema(
        c_wt, metric="mse", uid_dtype=sel.scores["unique_id"].dtype, ds_dtype=sel.candidates["ds"].dtype
    )
    assert c_wt.score_unit == "window_total" and c_wt.metric == "mse"
    assert c_wt.scores["n"].tolist() == [2, 2]
    pd.testing.assert_frame_equal(c_wt.history, c_pt.history, check_exact=True)
    pd.testing.assert_frame_equal(c_wt.forecast, c_pt.forecast, check_exact=True)
    pd.testing.assert_frame_equal(c_wt.summary, c_pt.summary, check_exact=True)
    expected_mse = []
    for base in (0, 4):
        sq_errs = []
        for w_off in (0, 2):
            y_tot = math.fsum(c_wt.history["y"].iloc[base + w_off : base + w_off + 2])
            f_tot = math.fsum(c_wt.history["forecast"].iloc[base + w_off : base + w_off + 2])
            sq_errs.append((y_tot - f_tot) ** 2)
        expected_mse.append(math.fsum(sq_errs) / 2)
    assert c_wt.scores["mse"].tolist() == expected_mse

    # Different backtest_h != h works in point mode.
    sel_diff = fc.select(df, h=3, backtest_h=2, windows=1, metric="mse")
    zero_guard.clear()
    c_diff = sel_diff.combine()
    assert zero_guard == []
    assert c_diff.backtest_h == 2
    assert c_diff.scores["n"].tolist() == [2, 2]
    assert len(c_diff.forecast) == 6
    assert c_diff.forecast["ds"].tolist() == [7, 8, 9, 7, 8, 9]


def test_combine_window_total_combines_points_before_summing(zero_guard):
    """Per-model window total would overflow 1e308+1e308, but step-wise mean cancels first."""
    fc = Forecaster(models={"a": Naive(), "b": SeasonalNaive(2)}, freq=1)
    sel = fc.select(store([0.0, 0.0, 0.0, 0.0]), h=2, windows=1, score_unit="window_total", metric="mae")
    st = sel._reselect_state
    h_arrays = dict(st.history.arrays)
    c_arrays = dict(st.candidates.arrays)
    # Step 1: a=1e308, b=-1e308 -> mean=0.0. Step 2: a=1e308, b=1e308 -> mean=1e308.
    # Model a's own total (1e308+1e308) would overflow, but combined window total is 1e308.
    h_fc = np.array([1e308, -1e308, 1e308, 1e308], dtype=np.float64)
    h_fc.flags.writeable = False
    c_fc = np.array([1e308, -1e308, 1e308, -1e308], dtype=np.float64)
    c_fc.flags.writeable = False
    h_arrays["forecast"] = h_fc
    c_arrays["forecast"] = c_fc
    new_st = replace(
        st,
        history=replace(st.history, arrays=h_arrays),
        candidates=replace(st.candidates, arrays=c_arrays),
    )
    sel_wt = replace(sel, score_unit="window_total")
    object.__setattr__(sel_wt, "_reselect_state", new_st)
    zero_guard.clear()

    with np.errstate(all="raise"):
        comb = sel_wt.combine()
    assert zero_guard == []
    assert comb.history["forecast"].tolist() == [0.0, 1e308]
    assert comb.scores["mae"].tolist() == [1e308]
    assert comb.forecast["forecast"].tolist() == [0.0, 0.0]
    assert comb.summary["total"].tolist() == [0.0]


def test_combine_single_model_identity_and_mixed_aliases_one_vote_per_name(zero_guard):
    df = store([2.0, 5.0, 1.0, 4.0, 7.0, 3.0, 6.0])

    # Single model is exact identity.
    fc_one = Forecaster(models={"only": SeasonalNaive(3)}, freq=1)
    sel_one = fc_one.select(df, h=2, windows=2, step=1, metric="mse")
    zero_guard.clear()
    c_one = sel_one.combine()
    assert zero_guard == []
    assert c_one.model_names == ("only",)
    pd.testing.assert_frame_equal(
        c_one.forecast, sel_one.forecast[["unique_id", "ds", "forecast"]], check_exact=True
    )
    pd.testing.assert_frame_equal(
        c_one.history,
        sel_one.history[["unique_id", "cutoff", "ds", "step", "y", "forecast"]],
        check_exact=True,
    )
    pd.testing.assert_frame_equal(
        c_one.scores, sel_one.scores[["unique_id", "n", "mse"]], check_exact=True
    )
    pd.testing.assert_frame_equal(
        c_one.summary, sel_one.summary[["unique_id", "total"]], check_exact=True
    )

    # Same model under two distinct aliases receives two votes.
    fc_alias = Forecaster(
        models={"n1": Naive(), "n2": Naive(), "s": SeasonalNaive(3)},
        freq=1,
    )
    sel_alias = fc_alias.select(df, h=2, windows=1, metric="mae")
    zero_guard.clear()
    c_alias = sel_alias.combine()
    assert zero_guard == []
    assert c_alias.model_names == ("n1", "n2", "s")
    # At end (len 7): Naive predicts [6.0, 6.0]; SeasonalNaive(3) predicts [7.0, 3.0].
    # Equal weight per alias: (6 + 6 + 7) / 3 and (6 + 6 + 3) / 3.
    expected_fc = [math.fsum([6.0, 6.0, 7.0]) / 3, math.fsum([6.0, 6.0, 3.0]) / 3]
    assert c_alias.forecast["forecast"].tolist() == expected_fc
    assert c_alias.summary["total"].item() == math.fsum(expected_fc)


@pytest.mark.parametrize("cal", [None, 2])
def test_combine_extracts_points_from_interval_selection_and_drops_extras(zero_guard, cal):
    df = store([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    fc = Forecaster(models=[Naive(), SeasonalNaive(2)], freq=1)
    sel = fc.select(df, h=2, windows=1, levels=[95, 80], calibration_windows=cal)
    assert "lower_80" in sel.forecast.columns
    assert (sel.calibration_meta is not None) == (cal is not None)
    zero_guard.clear()

    comb = sel.combine()
    assert zero_guard == []
    assert_combination_schema(
        comb, metric="mae", uid_dtype=sel.scores["unique_id"].dtype, ds_dtype=sel.candidates["ds"].dtype
    )
    # Source selection preserves intervals and calibration metadata untouched.
    assert "lower_80" in sel.forecast.columns and "upper_95" in sel.forecast.columns
    assert (sel.calibration_meta is not None) == (cal is not None)


def test_combine_partial_and_all_failed_isolation(zero_guard):
    fc = Forecaster(models={"n": Naive(), "s": SeasonalNaive(3)}, freq=1)
    good = store([0.0, 6.0, 4.0, 3.0, 3.0], "A")
    bad = store([1.0, 2.0], "B")
    panel = pd.concat([good, bad], ignore_index=True)

    sel_part = fc.select(panel, h=2, windows=1, errors="isolate", levels=[90])
    assert sel_part.status == "partial" and len(sel_part.failures) == 1
    zero_guard.clear()
    c_part = sel_part.combine()
    assert zero_guard == []
    assert_combination_schema(
        c_part, metric="mae", uid_dtype=sel_part.scores["unique_id"].dtype, ds_dtype=sel_part.candidates["ds"].dtype
    )
    assert c_part.status == "partial"
    assert len(c_part.failures) == 1 and c_part.failures[0].entity_id == "B"
    assert c_part.failures[0] == sel_part.failures[0]
    assert c_part.failures[0].context is not sel_part.failures[0].context
    assert c_part.summary["unique_id"].tolist() == ["A"]
    assert "Combination partial 1/2  1 failed" in repr(c_part)

    sel_fail = fc.select(bad, h=2, windows=1, errors="isolate", levels=[90])
    assert sel_fail.status == "failed"
    zero_guard.clear()
    c_fail = sel_fail.combine()
    assert zero_guard == []
    assert_combination_schema(
        c_fail, metric="mae",
        uid_dtype=sel_fail.scores["unique_id"].dtype, ds_dtype=sel_fail.candidates["ds"].dtype,
    )
    assert c_fail.status == "failed"
    assert all(len(t) == 0 for t in (c_fail.forecast, c_fail.history, c_fail.scores, c_fail.summary))
    assert len(c_fail.failures) == 1
    assert "no deliverable rows" in repr(c_fail)

    c_fail_wt_mse = sel_fail.reselect(score_unit="window_total", metric="mse").combine()
    assert zero_guard == []
    assert_combination_schema(
        c_fail_wt_mse, metric="mse",
        uid_dtype=sel_fail.scores["unique_id"].dtype, ds_dtype=sel_fail.candidates["ds"].dtype,
    )
    assert c_fail_wt_mse.status == "failed" and c_fail_wt_mse.score_unit == "window_total"


def test_equal_weight_mean_numerical_extremes_and_non_finite():
    sub = 5e-324  # smallest positive float64 subnormal
    assert _equal_weight_mean([sub, sub]) == sub
    assert _equal_weight_mean([sub, sub, sub]) == sub
    assert _equal_weight_mean([1.5e-323, 0.0]) == 1e-323
    assert _equal_weight_mean([1e16, 1.0, -1e16]) == 1.0 / 3.0
    assert _equal_weight_mean([1e308, -1e308, 1.0]) == 1.0 / 3.0
    assert _equal_weight_mean([1e308, 1e308]) == 1e308
    assert _equal_weight_mean([1e308, 1e308, 1e308]) == 1e308
    assert _equal_weight_mean([-1e308, -1e308, -1e308]) == -1e308
    assert _equal_weight_mean([sys.float_info.max, sys.float_info.max]) == sys.float_info.max
    assert _equal_weight_mean([1.5e308, 1.5e308, -0.5e308]) == float(2.5 / 3 * 1e308)
    assert _equal_weight_mean([math.copysign(0.0, -1.0)]) == 0.0
    assert math.copysign(1.0, _equal_weight_mean([math.copysign(0.0, -1.0)])) == -1.0

    for bad in (
        [float("nan"), 1.0],
        [float("inf"), 1.0],
        [float("-inf"), 1.0],
        [float("inf"), float("-inf")],
        [float("nan")],
    ):
        with pytest.raises(FloatingPointError):
            _equal_weight_mean(bad)


def test_combine_extreme_values_and_overflow_errors(zero_guard):
    fc = Forecaster(models={"a": Naive(), "b": SeasonalNaive(2)}, freq=1)
    df = store([0.0, 0.0, 0.0, 0.0], "A")
    sel = fc.select(df, h=2, windows=1)

    def make_sel_with_arrays(*, hist_fc=None, cand_fc=None, hist_y=None, score_unit="point", metric="mae"):
        st = sel._reselect_state
        h_arrays = dict(st.history.arrays)
        c_arrays = dict(st.candidates.arrays)
        if hist_fc is not None:
            arr = np.asarray(hist_fc, dtype=np.float64).copy()
            arr.flags.writeable = False
            h_arrays["forecast"] = arr
        if hist_y is not None:
            arr = np.asarray(hist_y, dtype=np.float64).copy()
            arr.flags.writeable = False
            h_arrays["y"] = arr
        if cand_fc is not None:
            arr = np.asarray(cand_fc, dtype=np.float64).copy()
            arr.flags.writeable = False
            c_arrays["forecast"] = arr
        new_st = replace(
            st,
            history=replace(st.history, arrays=h_arrays),
            candidates=replace(st.candidates, arrays=c_arrays),
        )
        out = replace(sel, score_unit=score_unit, metric=metric)
        object.__setattr__(out, "_reselect_state", new_st)
        return out

    # Same-sign 1e308 mean stays representable; matching y yields finite MAE=0.0,
    # and future points [+1e308, -1e308] cancel cleanly to summary.total=0.0.
    s_ok = make_sel_with_arrays(
        hist_y=[1e308, 1e308, -1e308, -1e308],
        hist_fc=[1e308, 1e308, -1e308, -1e308],
        cand_fc=[1e308, 1e308, -1e308, -1e308],
    )
    zero_guard.clear()
    with np.errstate(all="raise"):
        c_ok = s_ok.combine()
    assert zero_guard == []
    assert c_ok.history["forecast"].tolist() == [1e308, -1e308]
    assert c_ok.scores["mae"].tolist() == [0.0]
    assert c_ok.forecast["forecast"].tolist() == [1e308, -1e308]
    assert c_ok.summary["total"].tolist() == [0.0]

    # Point MAE sum overflow still fails with standard ForecastError and model=None.
    s_mae_ov = make_sel_with_arrays(hist_fc=[1e308, 1e308, -1e308, -1e308])
    with np.errstate(all="raise"), pytest.raises(ForecastError) as err:
        s_mae_ov.combine()
    assert (err.value.code, err.value.stage) == ("computation_failed", "score_mae")
    assert err.value.context == {"entity_id": "A", "model": None, "stage": "score_mae"}

    # Future total overflow still fails with standard ForecastError and model=None.
    s_ft_ov = make_sel_with_arrays(cand_fc=[1e308, 1e308, 1e308, 1e308])
    with np.errstate(all="raise"), pytest.raises(ForecastError) as err:
        s_ft_ov.combine()
    assert (err.value.code, err.value.stage) == ("computation_failed", "future_total")
    assert err.value.context == {"entity_id": "A", "model": None, "stage": "future_total", "cutoff": 4}

    # Window prediction_total overflow fails with model=None.
    s_pt_ov = make_sel_with_arrays(
        hist_fc=[1e308, 1e308, 1e308, 1e308],
        score_unit="window_total",
    )
    with np.errstate(all="raise"), pytest.raises(ForecastError) as err:
        s_pt_ov.combine()
    assert (err.value.code, err.value.stage) == ("computation_failed", "prediction_total")
    assert err.value.context == {"entity_id": "A", "model": None, "stage": "prediction_total", "cutoff": 2}

    # Non-finite values in snapshot are never skipped or reweighted.
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        s_bad_h = make_sel_with_arrays(hist_fc=[bad_val, 1.0, 2.0, 2.0])
        with pytest.raises(ForecastError) as err:
            s_bad_h.combine()
        assert (err.value.code, err.value.stage) == ("computation_failed", "point")
        assert err.value.context == {
            "entity_id": "A", "model": None, "stage": "point", "cutoff": 2, "target": 3
        }

        s_bad_c = make_sel_with_arrays(cand_fc=[1.0, 1.0, bad_val, 2.0])
        with pytest.raises(ForecastError) as err:
            s_bad_c.combine()
        assert (err.value.code, err.value.stage) == ("computation_failed", "point")
        assert err.value.context == {
            "entity_id": "A", "model": None, "stage": "point", "cutoff": 4, "target": 6
        }

    # Non-finite actual y raises computation_failed instead of raw ValueError.
    s_bad_y = make_sel_with_arrays(hist_y=[float("nan"), float("nan"), 0.0, 0.0])
    with pytest.raises(ForecastError) as err:
        s_bad_y.combine()
    assert (err.value.code, err.value.stage) == ("computation_failed", "score_absolute_error")
    assert err.value.context["model"] is None

    # MSE overflow raises computation_failed with model=None.
    s_mse_ov = make_sel_with_arrays(
        hist_fc=[1e155, 1e155, 0.0, 0.0],
        metric="mse",
    )
    with pytest.raises(ForecastError) as err:
        s_mse_ov.combine()
    assert (err.value.code, err.value.stage) == ("computation_failed", "score_squared_error")
    assert err.value.context == {
        "entity_id": "A", "model": None, "stage": "score_squared_error", "cutoff": 2, "target": 3
    }

    # Ensure error during combine does not modify source Selection.
    assert s_ft_ov.summary["total"].tolist() == [0.0]
    assert s_ft_ov.forecast["forecast"].tolist() == [0.0, 0.0]

    # friendly_errors formats combine ForecastError cleanly.
    with pytest.raises(SystemExit) as sys_err:
        with friendly_errors():
            s_ft_ov.combine()
    assert "computation_failed/future_total" in str(sys_err.value)


def test_combine_mutation_isolation_session_cache_report_and_manual_reject(zero_guard):
    fc = Forecaster(models={"n": Naive(), "s": SeasonalNaive(3)}, freq=1)
    good = store([0.0, 6.0, 4.0, 3.0, 3.0], "A")
    bad = store([1.0, 2.0], "B")
    panel = pd.concat([good, bad], ignore_index=True)

    fc_ref = weakref.ref(fc)
    df_ref = weakref.ref(panel)
    sel = fc.select(panel, h=2, windows=1, errors="isolate", levels=[80])
    baseline = sel.combine()

    # Mutate all public tables and failure context on source Selection.
    sel.history.iloc[0, 4] = 999999.0
    sel.history["extra"] = -1
    del sel.history["model"]
    sel.candidates.iloc[0, 4] = -999999.0
    sel.scores.iloc[0, 3] = -1.0
    sel.forecast.iloc[0, 2] = -1.0
    sel.summary.iloc[0, 2] = -1.0
    sel.failures[0].context["tampered"] = True

    del fc, panel
    gc.collect()
    assert fc_ref() is None and df_ref() is None

    zero_guard.clear()
    comb = sel.combine()
    assert zero_guard == []
    for attr in ("history", "scores", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(comb, attr), getattr(baseline, attr), check_exact=True)
    assert "tampered" not in comb.failures[0].context

    # Mutate Combination and verify source / future calls are untouched.
    comb.history.iloc[0, 5] = -777.0
    comb.forecast.iloc[0, 2] = -888.0
    comb.scores.iloc[0, 2] = -999.0
    comb.summary.iloc[0, 1] = -111.0
    comb.failures[0].context["comb_tampered"] = True

    comb2 = sel.combine()
    assert zero_guard == []
    for attr in ("history", "scores", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(comb2, attr), getattr(baseline, attr), check_exact=True)
    assert "comb_tampered" not in comb2.failures[0].context

    for copied in (copy(comb2), deepcopy(comb2)):
        pd.testing.assert_frame_equal(copied.forecast, baseline.forecast, check_exact=True)

    # Session update and patch preserve cache_report and remain independent.
    fc_s = Forecaster(models={"n": Naive(), "s": SeasonalNaive(3)}, freq=1)
    sess = fc_s.session(h=1, windows=2, step=1)
    s0 = sess.update(good)
    assert isinstance(s0.cache_report, CacheReport)
    zero_guard.clear()
    c_u = s0.combine()
    assert zero_guard == []
    assert c_u.cache_report == s0.cache_report

    s1 = sess.patch(append=store([5.0], "A", ds=[6]))
    assert s1.cache_report is not None and s1.cache_report.reused_windows == 2
    zero_guard.clear()
    c_p = s1.combine()
    assert zero_guard == []
    assert c_p.cache_report == s1.cache_report

    c_p_baseline = s1.combine()
    c_p.forecast.iloc[0, 2] = -555.0
    c_p.summary.iloc[0, 1] = -555.0
    del sess
    gc.collect()
    pd.testing.assert_frame_equal(s1.combine().forecast, c_p_baseline.forecast, check_exact=True)
    pd.testing.assert_frame_equal(s1.combine().summary, c_p_baseline.summary, check_exact=True)

    # Manually constructed Selection has no snapshot and raises RuntimeError.
    manual = Selection(
        history=sel.history, scores=sel.scores, metric="mae",
        score_unit="point", backtest_h=2, windows=1, step=1,
        status="ok", failures=(), forecast=sel.forecast,
        candidates=sel.candidates, summary=sel.summary,
    )
    with pytest.raises(RuntimeError, match="combine is only available"):
        manual.combine()


@pytest.mark.parametrize("freq,unit", [("D", "s"), ("h", "ms"), ("ME", "us"), ("QE", "us"), ("W-MON", "ns")])
def test_combine_calendar_frequencies_and_dtypes(zero_guard, freq, unit):
    dates = pd.date_range("2024-01-31", periods=6, freq=freq, unit=unit)
    df = pd.concat([
        store([1.0, 3.0, 4.0, 2.0, 5.0, 6.0], "B", ds=dates),
        store([0.0, 6.0, 4.0, 3.0, 3.0, 5.0], "A", ds=dates),
    ], ignore_index=True)
    fc = Forecaster(models={"n": Naive(), "s": SeasonalNaive(3)}, freq=freq)
    sel = fc.select(df, h=2, windows=2, step=1, levels=[80])
    zero_guard.clear()
    comb = sel.combine()
    assert zero_guard == []
    expected_ds_dtype = np.dtype(f"datetime64[{unit}]")
    assert_combination_schema(
        comb, metric="mae", uid_dtype=sel.scores["unique_id"].dtype, ds_dtype=expected_ds_dtype
    )


def test_combine_int64_extreme_and_string_ids(zero_guard):
    low, high = -(2**63), 2**63 - 1
    df_int = pd.concat([
        store([0.0, 6.0, 4.0, 3.0, 3.0], high),
        store([1.0, 2.0, 3.0, 4.0, 5.0], low),
    ], ignore_index=True)
    fc = Forecaster(models={"n": Naive(), "s": SeasonalNaive(3)}, freq=1)
    s_int = fc.select(df_int, h=2, windows=1)
    zero_guard.clear()
    c_int = s_int.combine()
    assert zero_guard == []
    assert c_int.summary["unique_id"].tolist() == [low, high]
    assert c_int.summary["unique_id"].dtype == np.int64

    df_str = pd.concat([
        store([0.0, 6.0, 4.0, 3.0, 3.0], "001"),
        store([1.0, 2.0, 3.0, 4.0, 5.0], "NA"),
    ], ignore_index=True)
    s_str = fc.select(df_str, h=2, windows=1)
    zero_guard.clear()
    c_str = s_str.combine()
    assert zero_guard == []
    assert c_str.summary["unique_id"].tolist() == ["001", "NA"]
    assert c_str.summary["unique_id"].dtype == s_str.scores["unique_id"].dtype


def test_combine_optional_models_zero_calls(zero_guard, monkeypatch):
    ets_mod = pytest.importorskip("batchforecast_models.ets")
    arima_mod = pytest.importorskip("batchforecast_models.arima")
    theta_mod = pytest.importorskip("batchforecast_models.theta")

    orig_ets = ets_mod.forecast_series
    orig_arima = arima_mod.forecast_series
    orig_theta = theta_mod.forecast_series

    def spy_ets(*args, **kwargs):
        zero_guard.append("ets")
        return orig_ets(*args, **kwargs)

    def spy_arima(*args, **kwargs):
        zero_guard.append("arima")
        return orig_arima(*args, **kwargs)

    def spy_theta(*args, **kwargs):
        zero_guard.append("theta")
        return orig_theta(*args, **kwargs)

    monkeypatch.setattr(ets_mod, "forecast_series", spy_ets)
    monkeypatch.setattr(arima_mod, "forecast_series", spy_arima)
    monkeypatch.setattr(theta_mod, "forecast_series", spy_theta)

    y = [10.0 + (i % 4) * 3.0 + 0.2 * i for i in range(28)]
    df = pd.concat([
        store(y, "A"),
        store([v * 0.5 + (i % 3) for i, v in enumerate(y)], "B"),
    ], ignore_index=True)
    fc = Forecaster(
        models=[ets_mod.AutoETS(4), arima_mod.AutoARIMA(4), theta_mod.AutoTheta(4), WindowAverage(4)],
        freq=1,
    )
    sel = fc.select(df, h=4, windows=2, step=4, include_diagnostics=True, levels=[80], calibration_windows=2)
    assert "ets" in zero_guard and "arima" in zero_guard and "theta" in zero_guard
    assert sel.diagnostics is not None and sel.calibration_meta is not None
    zero_guard.clear()

    comb = sel.reselect(score_unit="window_total", metric="mse").combine()
    assert zero_guard == []
    assert comb.model_names == ("AutoETS", "AutoARIMA", "AutoTheta", "WindowAverage")
    assert comb.score_unit == "window_total" and comb.metric == "mse"
    assert not hasattr(comb, "diagnostics") and not hasattr(comb, "calibration_meta")
    assert comb.scores["n"].tolist() == [2, 2]


@pytest.mark.parametrize("score_unit", ["point", "window_total"])
@pytest.mark.parametrize("metric", ["mae", "mse"])
def test_combine_passes_str_model_name_at_eval_boundary_without_leaking(
    monkeypatch, score_unit, metric
):
    import batchforecast_eval

    orig_eval = batchforecast_eval.evaluate_and_select
    seen_calls: list[tuple[list[object], tuple[object, ...] | None]] = []

    def spy_eval(sample_keys, actuals, predictions, *, model_order=None, metric="mae"):
        seen_calls.append((list(predictions.keys()), None if model_order is None else tuple(model_order)))
        return orig_eval(sample_keys, actuals, predictions, model_order=model_order, metric=metric)

    monkeypatch.setattr(batchforecast_eval, "evaluate_and_select", spy_eval)

    fc = Forecaster(models={"a": Naive(), "b": SeasonalNaive(2)}, freq=1)
    sel = fc.select(
        store([1.0, 2.0, 3.0, 4.0, 5.0], "A"),
        h=1,
        backtest_h=1,
        windows=2,
        step=1,
        score_unit=score_unit,
        metric=metric,
    )
    seen_calls.clear()

    comb = sel.combine()
    assert len(seen_calls) == 1
    pred_keys, order = seen_calls[0]
    assert order is not None and len(order) == 1
    assert type(order[0]) is str and order[0] != ""
    assert pred_keys == list(order)
    internal_key = order[0]
    assert internal_key not in comb.model_names
    assert internal_key not in repr(comb)

    # Error context and message must keep model=None, preserve error location,
    # and never expose the internal eval key (both point and window_total hit eval).
    st = sel._reselect_state
    h_arrays = dict(st.history.arrays)
    bad_val = 1e155 if metric == "mse" else 1e308
    bad_fc = np.array([bad_val, bad_val, -bad_val, -bad_val], dtype=np.float64)
    bad_fc.flags.writeable = False
    h_arrays["forecast"] = bad_fc
    bad_sel = replace(sel, score_unit=score_unit, metric=metric)
    object.__setattr__(bad_sel, "_reselect_state", replace(st, history=replace(st.history, arrays=h_arrays)))

    seen_calls.clear()
    with pytest.raises(ForecastError) as err:
        bad_sel.combine()
    assert len(seen_calls) == 1
    assert seen_calls[0][0] == [internal_key]
    assert seen_calls[0][1] == (internal_key,)

    expected_stage = "score_mae" if metric == "mae" else "score_squared_error"
    expected_ctx = {"entity_id": "A", "model": None, "stage": expected_stage}
    if metric == "mse":
        expected_ctx["cutoff"] = 3
        if score_unit == "point":
            expected_ctx["target"] = 4
    assert (err.value.code, err.value.stage) == ("computation_failed", expected_stage)
    assert err.value.context == expected_ctx
    assert internal_key not in str(err.value)
    assert err.value.__cause__ is not None
    assert internal_key not in str(err.value.__cause__)
    assert err.value.__cause__.__cause__ is not None

