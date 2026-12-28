import sys
from datetime import date
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from batchforecast import (
    ForecastResult,
    InvalidDataError,
    Naive,
    SeasonalNaive,
    backtest,
    forecast,
    select_forecast,
)
import batchforecast_series_plan
import batchforecast_baselines
import batchforecast_eval


def test_base_exports_without_optional_packages(monkeypatch):
    import types

    # Even if unrelated/third-party ts_arima or ts_ets modules exist, batchforecast
    # must never probe or import them, and must reject legacy ts_arima / ts_ets clearly.
    fake_arima = types.ModuleType("ts_arima")
    fake_arima.AutoARIMA = type("AutoARIMA", (), {"__module__": "ts_arima.models"})
    fake_ets = types.ModuleType("ts_ets")
    fake_ets.AutoETS = type("AutoETS", (), {"__module__": "ts_ets.models"})
    monkeypatch.setitem(sys.modules, "ts_arima", fake_arima)
    monkeypatch.setitem(sys.modules, "ts_ets", fake_ets)

    namespace = {}
    exec("from batchforecast import *", namespace)
    assert set(namespace) - {"__builtins__"} == {
        "CrostonClassic", "CrostonSBA", "Naive", "SeasonalNaive", "TSB", "WindowAverage",
        "ForecastResult", "BacktestResult", "SelectForecastResult", "InvalidDataError",
        "forecast", "backtest", "select_forecast", "EntityFailure",
        "SelectForecastBatchResult", "select_forecast_batch", "SelectForecastSession",
    }

    df = _two_store_shuffled()
    with pytest.raises(ValueError, match="legacy module 'ts_arima'"):
        forecast(df, models={"a": fake_arima.AutoARIMA()}, freq=1, h=2)
    with pytest.raises(ValueError, match="legacy module 'ts_ets'"):
        forecast(df, models={"e": fake_ets.AutoETS()}, freq=1, h=2)

    # Impostors from unrelated modules must also be rejected.
    impostor_arima = type("AutoARIMA", (), {"__module__": "other_pkg.models"})()
    with pytest.raises(ValueError, match="installed batchforecast-arima package"):
        forecast(df, models={"a": impostor_arima}, freq=1, h=2)
    impostor_ets = type("AutoETS", (), {"__module__": "other_pkg.models"})()
    with pytest.raises(ValueError, match="installed batchforecast-ets package"):
        forecast(df, models={"e": impostor_ets}, freq=1, h=2)

    # Simulate batchforecast_arima and batchforecast_ets being genuinely absent.
    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "batchforecast_arima", None)
        with pytest.raises(ImportError, match=r"batchforecast\[arima\]"):
            from batchforecast import AutoARIMA
        fake_new_arima = type("AutoARIMA", (), {"__module__": "batchforecast_arima.models"})()
        with pytest.raises(ValueError, match=r"batchforecast\[arima\]"):
            forecast(df, models={"a": fake_new_arima}, freq=1, h=2)

    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "batchforecast_ets", None)
        with pytest.raises(ImportError, match=r"batchforecast\[ets\]"):
            from batchforecast import AutoETS
        fake_new_ets = type("AutoETS", (), {"__module__": "batchforecast_ets.models"})()
        with pytest.raises(ValueError, match=r"batchforecast\[ets\]"):
            forecast(df, models={"e": fake_new_ets}, freq=1, h=2)

    # Broken optional installs (missing transitive dependency or stub lacking model class)
    # must propagate their real error instead of claiming the extra is not installed.
    for mod_name, cls_name, dep_name, extra in (
        ("batchforecast_arima", "AutoARIMA", "coreforecast", "batchforecast[arima]"),
        ("batchforecast_ets", "AutoETS", "scipy", "batchforecast[ets]"),
    ):
        with monkeypatch.context() as ctx:
            broken = types.ModuleType(mod_name)

            def _missing_dep(name, _dep=dep_name):
                raise ModuleNotFoundError(f"No module named {_dep!r}", name=_dep)

            broken.__getattr__ = _missing_dep
            ctx.setitem(sys.modules, mod_name, broken)
            with pytest.raises(ModuleNotFoundError, match=dep_name) as info:
                getattr(__import__("batchforecast"), cls_name)
            assert info.value.name == dep_name

        with monkeypatch.context() as ctx:
            stub = types.ModuleType(mod_name)
            ctx.setitem(sys.modules, mod_name, stub)
            with pytest.raises(ImportError, match=f"cannot import name {cls_name!r}") as info:
                getattr(__import__("batchforecast"), cls_name)
            assert extra not in str(info.value)


def _two_store_shuffled() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "y": [2, 1, 8, 2, 2, 3, 8, 4, 2, 5, 8, 6],
            "ds": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
            "unique_id": ["A", "B"] * 6,
        }
    )
    shuffled = df.iloc[[9, 0, 11, 4, 2, 7, 1, 10, 6, 3, 8, 5]].copy()
    shuffled.index = [10, 10, 5, 5, 1, 1, 99, 99, 3, 3, 0, 0]
    return shuffled


def test_two_store_select_forecast_and_three_entry_consistency():
    shuffled = _two_store_shuffled()
    snapshot = shuffled.copy(deep=True)
    models = {"last": Naive(), "cycle": SeasonalNaive(season_length=2)}

    res = select_forecast(shuffled, models=models, freq=1, h=2, n_windows=2, step_size=1)
    bt = backtest(shuffled, models=models, freq=1, h=2, n_windows=2, step_size=1)
    fut = forecast(shuffled, models=models, freq=1, h=2)

    expected_history = pd.DataFrame(
        {
            "unique_id": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "cutoff": [3, 3, 4, 4, 3, 3, 4, 4],
            "ds": [4, 5, 5, 6, 4, 5, 5, 6],
            "step": [1, 2, 1, 2, 1, 2, 1, 2],
            "y": [8.0, 2.0, 2.0, 8.0, 4.0, 5.0, 5.0, 6.0],
            "last": [2.0, 2.0, 8.0, 8.0, 3.0, 3.0, 4.0, 4.0],
            "cycle": [8.0, 2.0, 2.0, 8.0, 2.0, 3.0, 3.0, 4.0],
        }
    )
    expected_scores = pd.DataFrame(
        {
            "unique_id": ["A", "A", "B", "B"],
            "model": ["last", "cycle", "last", "cycle"],
            "n": [4, 4, 4, 4],
            "mae": [3.0, 0.0, 1.5, 2.0],
            "selected": [False, True, True, False],
        }
    )
    expected_future = pd.DataFrame(
        {
            "unique_id": ["A", "A", "B", "B"],
            "ds": [7, 8, 7, 8],
            "last": [8.0, 8.0, 6.0, 6.0],
            "cycle": [2.0, 8.0, 5.0, 6.0],
        }
    )
    expected_selected = pd.DataFrame(
        {
            "unique_id": ["A", "A", "B", "B"],
            "ds": [7, 8, 7, 8],
            "model": ["cycle", "cycle", "last", "last"],
            "y_hat": [2.0, 8.0, 6.0, 6.0],
        }
    )

    pd.testing.assert_frame_equal(res.history, expected_history)
    pd.testing.assert_frame_equal(res.scores, expected_scores)
    pd.testing.assert_frame_equal(res.future, expected_future)
    pd.testing.assert_frame_equal(res.selected, expected_selected)

    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(bt.scores, res.scores)
    pd.testing.assert_frame_equal(fut, res.future)
    pd.testing.assert_frame_equal(shuffled, snapshot)
    assert isinstance(fut, pd.DataFrame)
    assert bt.history_intervals is None
    assert res.history_intervals is None
    assert res.future_intervals is None
    assert res.selected_intervals is None


def test_daily_different_end_dates_and_leap_day():
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * 6 + ["B"] * 3,
            "ds": list(pd.date_range("2024-02-25", periods=6, freq="D"))
            + list(pd.date_range("2024-03-08", periods=3, freq="D")),
            "y": [5, 5, 5, 5, 5, 5, 10, 20, 30],
        }
    )
    future = forecast(df, models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq="D", h=2)

    assert list(future["unique_id"]) == ["A", "A", "B", "B"]
    assert list(future["ds"]) == [
        pd.Timestamp("2024-03-02"),
        pd.Timestamp("2024-03-03"),
        pd.Timestamp("2024-03-11"),
        pd.Timestamp("2024-03-12"),
    ]
    assert list(future["last"]) == [5.0, 5.0, 30.0, 30.0]
    assert list(future["cycle"]) == [5.0, 5.0, 20.0, 30.0]


def test_backtest_passes_only_visible_history(monkeypatch):
    seen_histories = []
    real_fn = batchforecast_baselines.forecast_series

    def spy_forecast_series(y, spec, h):
        assert not isinstance(y, pd.DataFrame)
        assert y.ndim == 1
        seen_histories.append(y.tolist())
        return real_fn(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", spy_forecast_series)

    df = pd.DataFrame({"unique_id": ["A"] * 6, "ds": [1, 2, 3, 4, 5, 6], "y": [2, 8, 2, 8, 2, 8]})
    select_forecast(df, models={"last": Naive()}, freq=1, h=2, n_windows=2, step_size=1)
    # Two backtest windows (len 3 and 4) + one future call (len 6); no future leakage or duplicate runs.
    assert seen_histories == [[2.0, 8.0, 2.0], [2.0, 8.0, 2.0, 8.0], [2.0, 8.0, 2.0, 8.0, 2.0, 8.0]]


def test_two_store_native_intervals_alignment_and_winner_source(monkeypatch):
    shuffled = _two_store_shuffled()
    models = {"last": Naive(), "cycle": SeasonalNaive(season_length=2)}

    plain = select_forecast(shuffled, models=models, freq=1, h=2, n_windows=2, step_size=1)

    seen_calls = []
    real_iv_fn = batchforecast_baselines.forecast_with_intervals

    def spy_iv(y, spec, h, *, levels=None):
        assert not isinstance(y, pd.DataFrame)
        assert y.ndim == 1
        seen_calls.append((type(spec).__name__, y.tolist(), levels))
        return real_iv_fn(y, spec, h, levels=levels)

    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", spy_iv)

    res = select_forecast(
        shuffled, models=models, freq=1, h=2, n_windows=2, step_size=1, levels=[95, 80]
    )
    # 2 stores * (2 backtest windows + 1 future) * 2 models = 12 single-pass calls; no leakage.
    assert len(seen_calls) == 12
    assert all(lv == (80, 95) for _, _, lv in seen_calls)
    assert seen_calls[0] == ("Naive", [2.0, 8.0, 2.0], (80, 95))
    assert seen_calls[1] == ("SeasonalNaive", [2.0, 8.0, 2.0], (80, 95))

    bt = backtest(shuffled, models=models, freq=1, h=2, n_windows=2, step_size=1, levels=[95, 80])
    fut = forecast(shuffled, models=models, freq=1, h=2, levels=[95, 80])
    assert isinstance(fut, ForecastResult)

    # Point tables and scores are unchanged when intervals are requested.
    pd.testing.assert_frame_equal(res.history, plain.history)
    pd.testing.assert_frame_equal(res.scores, plain.scores)
    pd.testing.assert_frame_equal(res.future, plain.future)
    pd.testing.assert_frame_equal(res.selected, plain.selected)

    pd.testing.assert_frame_equal(bt.history_intervals, res.history_intervals)
    pd.testing.assert_frame_equal(fut.future, res.future)
    pd.testing.assert_frame_equal(fut.future_intervals, res.future_intervals)

    expected_cols = ["unique_id", "cutoff", "ds", "step", "model", "level", "lower", "upper"]
    for tbl in (res.history_intervals, res.future_intervals, res.selected_intervals):
        assert list(tbl.columns) == expected_cols

    assert len(res.history_intervals) == 32
    assert len(res.future_intervals) == 16
    assert len(res.selected_intervals) == 8

    # Verify exact row ordering: (point row order, candidate order, level ascending).
    first_point_rows = res.history_intervals.iloc[:4]
    assert list(first_point_rows["unique_id"]) == ["A"] * 4
    assert list(first_point_rows["cutoff"]) == [3] * 4
    assert list(first_point_rows["ds"]) == [4] * 4
    assert list(first_point_rows["step"]) == [1] * 4
    assert list(first_point_rows["model"]) == ["last", "last", "cycle", "cycle"]
    assert list(first_point_rows["level"]) == [80, 95, 80, 95]

    # Overlapping target ds=5 for store A preserves both cutoff=3 (step=2) and cutoff=4 (step=1).
    overlap = res.history_intervals.loc[
        (res.history_intervals["unique_id"] == "A")
        & (res.history_intervals["ds"] == 5)
        & (res.history_intervals["model"] == "last")
        & (res.history_intervals["level"] == 80)
    ]
    assert list(overlap["cutoff"]) == [3, 4]
    assert list(overlap["step"]) == [2, 1]
    z80 = NormalDist().inv_cdf(0.9)
    z95 = NormalDist().inv_cdf(0.975)
    # cutoff=3 visible=[2,8,2] -> mean=2, sigma=6, step=2 -> 2 ± z80 * 6*sqrt(2)
    # cutoff=4 visible=[2,8,2,8] -> mean=8, sigma=6, step=1 -> 8 ± z80 * 6
    assert np.allclose(
        overlap["lower"].to_numpy(),
        [2.0 - z80 * 6.0 * np.sqrt(2.0), 8.0 - z80 * 6.0],
        atol=1e-12,
    )

    # Selected intervals: A won by cycle (zero residual diffs -> zero width), B won by last (sigma=1).
    expected_selected_iv = pd.DataFrame(
        {
            "unique_id": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "cutoff": [6, 6, 6, 6, 6, 6, 6, 6],
            "ds": [7, 7, 8, 8, 7, 7, 8, 8],
            "step": [1, 1, 2, 2, 1, 1, 2, 2],
            "model": ["cycle", "cycle", "cycle", "cycle", "last", "last", "last", "last"],
            "level": [80, 95, 80, 95, 80, 95, 80, 95],
            "lower": [
                2.0,
                2.0,
                8.0,
                8.0,
                6.0 - z80 * 1.0,
                6.0 - z95 * 1.0,
                6.0 - z80 * np.sqrt(2.0),
                6.0 - z95 * np.sqrt(2.0),
            ],
            "upper": [
                2.0,
                2.0,
                8.0,
                8.0,
                6.0 + z80 * 1.0,
                6.0 + z95 * 1.0,
                6.0 + z80 * np.sqrt(2.0),
                6.0 + z95 * np.sqrt(2.0),
            ],
        }
    )
    pd.testing.assert_frame_equal(res.selected_intervals, expected_selected_iv)

    # Different daily end dates use each entity's own last observed date as future cutoff.
    daily_df = pd.DataFrame(
        {
            "unique_id": ["A"] * 2 + ["B"] * 3,
            "ds": list(pd.date_range("2024-02-28", periods=2, freq="D"))
            + list(pd.date_range("2024-03-08", periods=3, freq="D")),
            "y": [2, 8, 10, 20, 30],
        }
    )
    daily_res = forecast(
        daily_df, models={"cycle": SeasonalNaive(2)}, freq="D", h=2, levels=[80]
    )
    assert isinstance(daily_res, ForecastResult)
    assert list(daily_res.future_intervals["cutoff"]) == [
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-02-29"),
        pd.Timestamp("2024-03-10"),
        pd.Timestamp("2024-03-10"),
    ]
    # Store A has shortest history (2 points for season_length=2) -> zero-width interval.
    a_iv = daily_res.future_intervals.loc[daily_res.future_intervals["unique_id"] == "A"]
    assert np.array_equal(a_iv["lower"].to_numpy(), np.array([2.0, 8.0]))
    assert np.array_equal(a_iv["upper"].to_numpy(), np.array([2.0, 8.0]))


def test_eleven_point_calibrated_intervals_no_leakage_and_short_history(monkeypatch):
    sales = [1, 4, 5, 9, 7, 10, 20, 21, 16, 9, 12]
    df = pd.DataFrame({"unique_id": ["S1"] * 11, "ds": list(range(1, 12)), "y": sales})
    models = {"last": Naive(), "cycle": SeasonalNaive(season_length=2)}

    plain = select_forecast(df, models=models, freq=1, h=2, n_windows=2, step_size=1)

    planned_lengths = []
    real_plan = batchforecast_series_plan.plan_windows

    def spy_plan(length, **kwargs):
        planned_lengths.append(length)
        return real_plan(length, **kwargs)

    monkeypatch.setattr(batchforecast_series_plan, "plan_windows", spy_plan)
    point_calls = []
    real_pt = batchforecast_baselines.forecast_series

    def spy_pt(y, spec, h):
        point_calls.append((type(spec).__name__, y.tolist(), h))
        return real_pt(y, spec, h)

    def fail_native(*args, **kwargs):
        raise AssertionError("native interval path must not be called when calibrating")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", spy_pt)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_native)

    res = select_forecast(
        df,
        models=models,
        freq=1,
        h=2,
        n_windows=2,
        step_size=1,
        levels=[80, 1, 20],
        calibration_windows=3,
    )
    # 3 origins (outer cutoffs 8, 9, final 11) x 2 models x (1 outer + 3 inner) = 24 point-only calls.
    expected_calls = [
        (cls_name, sales[:end], 2)
        for ends in ((8, 2, 4, 6), (9, 3, 5, 7), (11, 5, 7, 9))
        for cls_name in ("Naive", "SeasonalNaive")
        for end in ends
    ]
    assert point_calls == expected_calls
    assert planned_lengths == [8, 9, 11]
    point_calls.clear()
    planned_lengths.clear()

    bt = backtest(
        df,
        models=models,
        freq=1,
        h=2,
        n_windows=2,
        step_size=1,
        levels=[80, 1, 20],
        calibration_windows=3,
    )
    fut = forecast(df, models=models, freq=1, h=2, levels=[80, 1, 20], calibration_windows=3)
    assert point_calls == expected_calls
    assert planned_lengths == [8, 9, 11]
    assert isinstance(fut, ForecastResult)

    # Point tables and scores are unchanged.
    pd.testing.assert_frame_equal(res.history, plain.history)
    pd.testing.assert_frame_equal(res.scores, plain.scores)
    pd.testing.assert_frame_equal(res.future, plain.future)
    pd.testing.assert_frame_equal(res.selected, plain.selected)
    pd.testing.assert_frame_equal(bt.history_intervals, res.history_intervals)
    pd.testing.assert_frame_equal(fut.future, res.future)
    pd.testing.assert_frame_equal(fut.future_intervals, res.future_intervals)

    expected_cols = ["unique_id", "cutoff", "ds", "step", "model", "level", "lower", "upper"]
    for tbl in (res.history_intervals, res.future_intervals, res.selected_intervals):
        assert list(tbl.columns) == expected_cols
    assert len(res.history_intervals) == 24
    assert len(res.future_intervals) == 12
    assert len(res.selected_intervals) == 6

    # Check cutoff=8 Naive 20% bounds (PRODUCT worked example).
    sub = res.history_intervals.loc[
        (res.history_intervals["cutoff"] == 8)
        & (res.history_intervals["model"] == "last")
        & (res.history_intervals["level"] == 20)
    ]
    assert list(sub["lower"]) == [19.0, 16.0]
    assert list(sub["upper"]) == [23.0, 26.0]

    # Check cutoff=11 SeasonalNaive(2) 80% bounds allow negative values.
    sub11 = res.future_intervals.loc[
        (res.future_intervals["cutoff"] == 11)
        & (res.future_intervals["model"] == "cycle")
        & (res.future_intervals["level"] == 80)
    ]
    assert list(sub11["lower"]) == [-3.0, -1.0]
    assert list(sub11["upper"]) == [21.0, 25.0]

    # selected_intervals matches the winning model's calibrated future intervals.
    winner = res.scores.loc[res.scores["selected"], "model"].tolist()
    assert len(winner) == 1
    expected_sel_iv = res.future_intervals.loc[
        res.future_intervals["model"] == winner[0]
    ].reset_index(drop=True)
    pd.testing.assert_frame_equal(res.selected_intervals, expected_sel_iv)

    # Short history is rejected without shrinking calibration_windows.
    options = dict(freq=1, h=2, levels=[80], calibration_windows=3)
    _assert_short_history(
        lambda: forecast(df.iloc[:6], models={"last": Naive()}, **options),
        "S1", "last", 7, 6,
    )
    _assert_short_history(
        lambda: backtest(df.iloc[:10], models={"cycle": SeasonalNaive(2)}, n_windows=2, **options),
        "S1", "cycle", 11, 10,
    )

    # Invalid calibration_windows or missing levels are rejected.
    for bad_k in (0, 1, -2, True, 2.5, "3"):
        with pytest.raises(ValueError, match="calibration_windows"):
            forecast(df, models={"last": Naive()}, freq=1, h=2, levels=[80], calibration_windows=bad_k)
    with pytest.raises(ValueError, match="levels"):
        forecast(df, models={"last": Naive()}, freq=1, h=2, calibration_windows=3)
    with pytest.raises(ValueError, match="levels"):
        backtest(df, models={"last": Naive()}, freq=1, h=2, n_windows=1, calibration_windows=3)
    with pytest.raises(ValueError, match="levels"):
        select_forecast(df, models={"last": Naive()}, freq=1, h=2, n_windows=1, calibration_windows=3)


def _assert_invalid_data(fn, *, field: str, position: int | None = None):
    with pytest.raises(InvalidDataError) as exc_info:
        fn()
    err = exc_info.value
    assert isinstance(err, ValueError)
    assert err.code == "invalid_data"
    assert err.context["field"] == field
    if position is not None:
        assert err.context["position"] == position
        assert type(err.context["position"]) is int
    else:
        assert "position" not in err.context


def test_invalid_table_structure_rejected_across_entries_before_models(monkeypatch):
    def fail_model(*args, **kwargs):
        raise AssertionError("model must not be called for invalid input data")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_model)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_model)
    models = {"last": Naive()}

    dup_col_df = pd.DataFrame(
        [["A", 1, 1.0, 2.0]],
        columns=["unique_id", "ds", "y", "y"],
    )
    bad_tables = [
        None,
        pd.DataFrame({"unique_id": pd.Series([], dtype="str"), "ds": pd.Series([], dtype="int64"), "y": pd.Series([], dtype="float64")}),
        pd.DataFrame({"unique_id": ["A"], "ds": [1]}),
        pd.DataFrame({"unique_id": ["A"], "ds": [1], "y": [1.0], "extra": [0]}),
        dup_col_df,
    ]
    for bad_df in bad_tables:
        _assert_invalid_data(lambda d=bad_df: forecast(d, models=models, freq=1, h=1), field="df")
        _assert_invalid_data(
            lambda d=bad_df: backtest(d, models=models, freq=1, h=1, n_windows=1),
            field="df",
        )
        _assert_invalid_data(
            lambda d=bad_df: select_forecast(d, models=models, freq=1, h=1, n_windows=1),
            field="df",
        )


def test_invalid_unique_id_and_y_rejected_with_row_position(monkeypatch):
    def fail_model(*args, **kwargs):
        raise AssertionError("model must not be called for invalid input data")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_model)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_model)
    models = {"last": Naive()}

    # Non-default, duplicate row index verifies context["position"] is 0-based row position.
    idx = [99, 99, 42, 7]

    bad_id_cases = [
        (pd.Series([True, 1, True, 1], dtype=object), 0),
        (pd.Series(["A", "A", 1, 1], dtype=object), 2),
        (pd.Series(["A", "", "A", "A"], dtype="str"), 1),
        (pd.Series(["A", pd.NA, "A", "A"], dtype="str"), 1),
        (pd.Series([1, pd.NA, 1, 1], dtype="Int64"), 1),
        (pd.Series(["A", "A", "B", "B"], dtype="category"), None),
        (pd.Series([True, True, False, False], dtype="bool"), None),
        (pd.Series([1, 2**63, 1, 1], dtype="uint64"), 1),
        (pd.Series([1, -(2**63) - 1, 1, 1], dtype=object), 1),
        (pd.Series([1, np.timedelta64(2, "ns"), 1, 1], dtype=object), 1),
        (pd.Series([1, np.timedelta64(2, "D"), 1, 1], dtype=object), 1),
        (pd.Series([1, np.timedelta64("NaT", "ns"), 1, 1], dtype=object), 1),
    ]
    for uid_col, expected_pos in bad_id_cases:
        bad_df = pd.DataFrame(
            {
                "unique_id": pd.Series(uid_col.array, index=idx, dtype=uid_col.dtype),
                "ds": [1, 2, 1, 2],
                "y": [1.0, 2.0, 3.0, 4.0],
            },
            index=idx,
        )
        _assert_invalid_data(
            lambda d=bad_df: forecast(d, models=models, freq=1, h=1),
            field="unique_id",
            position=expected_pos,
        )
        _assert_invalid_data(
            lambda d=bad_df: backtest(d, models=models, freq=1, h=1, n_windows=1),
            field="unique_id",
            position=expected_pos,
        )
        _assert_invalid_data(
            lambda d=bad_df: select_forecast(d, models=models, freq=1, h=1, n_windows=1),
            field="unique_id",
            position=expected_pos,
        )

    bad_y_cases = [
        (pd.Series([1.0, 2.0, 3.0, np.nan], dtype="float64"), 3),
        (pd.Series([np.inf, 2.0, 3.0, 4.0], dtype="float64"), 0),
        (pd.Series([1.0, -np.inf, 3.0, 4.0], dtype="float64"), 1),
        (pd.Series([1, 2, 2**53 + 1, 4], dtype="int64"), 2),
        (pd.Series([1, -(2**53) - 1, 3, 4], dtype="int64"), 1),
        (pd.Series([1, 2, 3, 2**53 + 1], dtype="uint64"), 3),
        (pd.Series([1, pd.NA, 3, 4], dtype="Int64"), 1),
        (pd.Series([1.0, 2.0, pd.NA, 4.0], dtype="Float64"), 2),
        (pd.Series([1.0, True, 3.0, 4.0], dtype=object), 1),
        (pd.Series([1, np.timedelta64(2, "ns"), 3, 4], dtype=object), 1),
        (pd.Series([1, np.timedelta64(2, "D"), 3, 4], dtype=object), 1),
        (pd.Series([1, np.timedelta64("NaT", "ns"), 3, 4], dtype=object), 1),
        (pd.Series([True, False, True, False], dtype="bool"), None),
        (pd.Series([True, False, True, False], dtype="boolean"), None),
        (pd.Series(["1.0", "2.0", "3.0", "4.0"], dtype="str"), None),
    ]
    for y_col, expected_pos in bad_y_cases:
        bad_df = pd.DataFrame(
            {"unique_id": ["A", "A", "B", "B"], "ds": [1, 2, 1, 2], "y": pd.Series(y_col.array, index=idx, dtype=y_col.dtype)},
            index=idx,
        )
        _assert_invalid_data(
            lambda d=bad_df: forecast(d, models=models, freq=1, h=1),
            field="y",
            position=expected_pos,
        )
        _assert_invalid_data(
            lambda d=bad_df: backtest(d, models=models, freq=1, h=1, n_windows=1),
            field="y",
            position=expected_pos,
        )
        _assert_invalid_data(
            lambda d=bad_df: select_forecast(d, models=models, freq=1, h=1, n_windows=1),
            field="y",
            position=expected_pos,
        )


def test_valid_nullable_unicode_and_boundary_integers_preserved():
    models = {"last": Naive()}

    # Nullable Int64 unique_id and y without missing values, including exact +/-2^53.
    idx_num = [50, 50, 1, 1]
    df_nullable = pd.DataFrame(
        {
            "y": pd.Series([-(2**53), 2**53, 10, 20], index=idx_num, dtype="Int64"),
            "unique_id": pd.Series(
                [2**63 - 1, 2**63 - 1, -(2**63), -(2**63)], index=idx_num, dtype="Int64"
            ),
            "ds": [1, 2, 1, 2],
        },
        index=idx_num,
    )
    fut_num = forecast(df_nullable, models=models, freq=1, h=1)
    assert list(fut_num["unique_id"]) == [-(2**63), 2**63 - 1]
    assert fut_num["unique_id"].dtype == np.dtype("int64")
    assert list(fut_num["last"]) == [20.0, float(2**53)]
    assert int(fut_num["last"].iloc[1]) == 2**53

    # Distinct Unicode keys ordered by Unicode code point (shuffled + duplicate row index).
    # "\u5e97" is a CJK character (U+5E97, "store") kept as an escape for ASCII-only source.
    df_unicode = pd.DataFrame(
        {
            "unique_id": ["\u5e97", "α", "A", "\u5e97", "α", "A"],
            "ds": [1, 1, 1, 2, 2, 2],
            "y": [1, 2, 3, 4, 5, 6],
        },
        index=[8, 8, 2, 2, 0, 0],
    )
    res_uni = select_forecast(df_unicode, models=models, freq=1, h=1, n_windows=1, step_size=1)
    assert list(res_uni.future["unique_id"]) == ["A", "α", "\u5e97"]
    assert list(res_uni.selected["y_hat"]) == [6.0, 5.0, 4.0]
    assert list(res_uni.history["unique_id"]) == ["A", "α", "\u5e97"]
    assert list(res_uni.scores["unique_id"]) == ["A", "α", "\u5e97"]


def _assert_coded_value_error(fn, *, code: str, expected_context: dict):
    with pytest.raises(ValueError) as exc_info:
        fn()
    err = exc_info.value
    assert err.code == code
    assert err.context == expected_context


def test_time_axis_validation_and_invalid_freq_across_entries(monkeypatch):
    def fail_model(*args, **kwargs):
        raise AssertionError("model must not be called for invalid freq or ds")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_model)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_model)
    models = {"last": Naive()}
    valid_df = pd.DataFrame({"unique_id": ["A", "A"], "ds": [1, 2], "y": [1.0, 2.0]})

    for bad_freq in (True, 1.0, 2, "d", "1D", np.timedelta64(1, "ns"), None):
        _assert_coded_value_error(
            lambda f=bad_freq: forecast(valid_df, models=models, freq=f, h=1),
            code="invalid_option",
            expected_context={"parameter": "freq"},
        )
        _assert_coded_value_error(
            lambda f=bad_freq: backtest(valid_df, models=models, freq=f, h=1, n_windows=1),
            code="invalid_option",
            expected_context={"parameter": "freq"},
        )
        _assert_coded_value_error(
            lambda f=bad_freq: select_forecast(valid_df, models=models, freq=f, h=1, n_windows=1),
            code="invalid_option",
            expected_context={"parameter": "freq"},
        )

    # Non-default duplicate index verifies context["position"] is 0-based row position.
    idx = [99, 99, 42]
    bad_ds_daily = [
        (pd.Series(pd.to_datetime(["2024-02-28", "NaT", "2024-03-01"]), dtype="datetime64[us]"), 1),
        (pd.Series(pd.to_datetime(["2024-02-28 00:00:00", "2024-02-29 12:00:00", "2024-03-01 00:00:00"]), dtype="datetime64[us]"), 1),
        (pd.Series(pd.date_range("2024-02-28", periods=3, freq="D", tz="UTC")), None),
        (pd.Series(["2024-02-28", "2024-02-29", "2024-03-01"], dtype="str"), None),
        (pd.Series([date(2024, 2, 28), date(2024, 2, 29), date(2024, 3, 1)], dtype=object), None),
        (pd.Series(pd.period_range("2024-02-28", periods=3, freq="D")), None),
        (pd.Series([1, 2, 3], dtype="int64"), None),
        (pd.Series(pd.Categorical(pd.date_range("2024-02-28", periods=3, freq="D"))), None),
    ]
    for ds_col, expected_pos in bad_ds_daily:
        bad_df = pd.DataFrame(
            {"unique_id": ["A", "A", "A"], "ds": pd.Series(ds_col.array, index=idx, dtype=ds_col.dtype), "y": [1.0, 2.0, 3.0]},
            index=idx,
        )
        _assert_invalid_data(lambda d=bad_df: forecast(d, models=models, freq="D", h=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: backtest(d, models=models, freq="D", h=1, n_windows=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: select_forecast(d, models=models, freq="D", h=1, n_windows=1), field="ds", position=expected_pos)

    bad_ds_int = [
        (pd.Series([1, pd.NA, 3], dtype="Int64"), 1),
        (pd.Series([1, 2**63, 3], dtype="uint64"), 1),
        (pd.Series([1, True, 3], dtype=object), 1),
        (pd.Series([1, np.timedelta64(2, "ns"), 3], dtype=object), 1),
        (pd.Series([1.0, 2.0, 3.0], dtype="float64"), None),
        (pd.Series(["1", "2", "3"], dtype="str"), None),
        (pd.Series([True, False, True], dtype="bool"), None),
    ]
    for ds_col, expected_pos in bad_ds_int:
        bad_df = pd.DataFrame(
            {"unique_id": ["A", "A", "A"], "ds": pd.Series(ds_col.array, index=idx, dtype=ds_col.dtype), "y": [1.0, 2.0, 3.0]},
            index=idx,
        )
        _assert_invalid_data(lambda d=bad_df: forecast(d, models=models, freq=1, h=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: backtest(d, models=models, freq=1, h=1, n_windows=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: select_forecast(d, models=models, freq=1, h=1, n_windows=1), field="ds", position=expected_pos)

    # Duplicate and missing time (reports exact first missing time).
    dup_df = pd.DataFrame({"unique_id": ["A", "A"], "ds": [2, 2], "y": [1.0, 2.0]})
    _assert_coded_value_error(
        lambda: select_forecast(dup_df, models=models, freq=1, h=1, n_windows=1),
        code="duplicate_time",
        expected_context={"entity_id": "A", "time": 2},
    )
    gap_df = pd.DataFrame(
        {
            "unique_id": ["A", "A"],
            "ds": pd.to_datetime(["2024-02-28", "2024-03-01"]).as_unit("us"),
            "y": [1.0, 2.0],
        }
    )
    _assert_coded_value_error(
        lambda: forecast(gap_df, models=models, freq="D", h=1),
        code="missing_time",
        expected_context={"entity_id": "A", "time": np.datetime64("2024-02-29", "us")},
    )


def test_last_store_future_overflow_prechecked_and_backtest_unaffected(monkeypatch):
    def fail_model(*args, **kwargs):
        raise AssertionError("model must not run before future overflow is caught")

    models = {"last": Naive()}
    i64_max = (1 << 63) - 1

    # Store A is normal; last store B ends at int64 max (valid nullable Int64 ds).
    df_int = pd.DataFrame(
        {
            "unique_id": ["A", "A", "A", "B", "B", "B"],
            "ds": pd.Series([1, 2, 3, i64_max - 2, i64_max - 1, i64_max], dtype="Int64"),
            "y": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_model)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_model)
    _assert_coded_value_error(
        lambda: forecast(df_int, models=models, freq=1, h=1),
        code="time_overflow",
        expected_context={"entity_id": "B", "last_time": i64_max},
    )
    _assert_coded_value_error(
        lambda: select_forecast(df_int, models=models, freq=1, h=1, n_windows=1, step_size=1),
        code="time_overflow",
        expected_context={"entity_id": "B", "last_time": i64_max},
    )

    # Same for datetime64[ns] max representable midnight on last store B.
    ns_max_day = np.datetime64("2262-04-11", "ns")
    df_ns = pd.DataFrame(
        {
            "unique_id": ["A", "A", "A", "B", "B", "B"],
            "ds": pd.Series(
                pd.to_datetime(
                    [
                        "2024-02-27",
                        "2024-02-28",
                        "2024-02-29",
                        "2262-04-09",
                        "2262-04-10",
                        "2262-04-11",
                    ]
                ).as_unit("ns")
            ),
            "y": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    _assert_coded_value_error(
        lambda: forecast(df_ns, models=models, freq="D", h=1),
        code="time_overflow",
        expected_context={"entity_id": "B", "last_time": ns_max_day},
    )
    _assert_coded_value_error(
        lambda: select_forecast(df_ns, models=models, freq="D", h=1, n_windows=1, step_size=1),
        code="time_overflow",
        expected_context={"entity_id": "B", "last_time": ns_max_day},
    )

    # Restore real forecast_series: backtest alone succeeds even at max representable end times.
    monkeypatch.undo()
    bt_int = backtest(df_int, models=models, freq=1, h=1, n_windows=1, step_size=1)
    assert list(bt_int.history["unique_id"]) == ["A", "B"]
    assert list(bt_int.history["ds"]) == [3, i64_max]

    bt_ns = backtest(df_ns, models=models, freq="D", h=1, n_windows=1, step_size=1)
    assert list(bt_ns.history["ds"]) == [
        pd.Timestamp("2024-02-29").as_unit("ns"),
        pd.Timestamp("2262-04-11").as_unit("ns"),
    ]

    # Same max date in datetime64[us] succeeds for forecast too (within us representable range).
    df_us = df_ns.copy()
    df_us["ds"] = df_us["ds"].dt.as_unit("us")
    fut_us = forecast(df_us, models=models, freq="D", h=1)
    assert fut_us["ds"].iloc[0] == pd.Timestamp("2024-03-01").as_unit("us")
    assert fut_us["ds"].iloc[1] == pd.Timestamp("2262-04-12").as_unit("us")

    # Max representable future end time (last_time == i64_max - 1, h == 1) succeeds without wraparound.
    df_edge = pd.DataFrame(
        {
            "unique_id": ["A", "A"],
            "ds": pd.Series([i64_max - 2, i64_max - 1], dtype="UInt64"),
            "y": [5.0, 6.0],
        }
    )
    fut_edge = forecast(df_edge, models=models, freq=1, h=1)
    assert list(fut_edge["ds"]) == [i64_max]
    assert fut_edge["ds"].dtype == np.dtype("int64")


def _assert_short_history(fn, entity, model, required, actual):
    _assert_coded_value_error(
        fn,
        code="insufficient_history",
        expected_context=dict(entity_id=entity, model=model, required=required, actual=actual),
    )


def test_short_history_binding_candidate_and_total_length():
    models = {"three": SeasonalNaive(3), "z": SeasonalNaive(5), "a": SeasonalNaive(5)}
    opts = dict(models=models, freq=1, h=2)
    df = pd.DataFrame({"unique_id": [9] * 14, "ds": range(14), "y": range(14)})
    _assert_short_history(lambda: forecast(df.iloc[:2], **opts), 9, "z", 5, 2)
    for entry in (backtest, select_forecast):
        _assert_short_history(lambda: entry(df.iloc[:2], n_windows=1, **opts), 9, "z", 7, 2)
        # Overlap and gap; two inner windows each reserve two more points.
        for step, total in [(1, 12), (3, 14)]:
            windows = dict(n_windows=2, step_size=step, levels=[80], calibration_windows=2)
            entry(df.iloc[:total], **opts, **windows)
            _assert_short_history(
                lambda: entry(df.iloc[:total - 1], **opts, **windows), 9, "z", total, total - 1,
            )


def test_window_precheck_priority_without_model_calls(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("no prediction or window allocation before batch prechecks")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail)
    monkeypatch.setattr(batchforecast_series_plan, "plan_windows", fail)
    monkeypatch.setattr(batchforecast_series_plan, "plan_backtest", fail)
    last = (1 << 63) - 1
    df = pd.DataFrame(
        {"unique_id": ["A"] * 4 + ["B"] * 2, "ds": [1, 2, 3, 4, last - 1, last], "y": range(6)}
    )
    k = 10**5000
    opts = dict(
        models={"cycle": SeasonalNaive(season_length=2)},
        freq=1,
        h=2,
        levels=[80],
        calibration_windows=k,
    )
    _assert_coded_value_error(
        lambda: select_forecast(df, n_windows=1, **opts),
        code="time_overflow",
        expected_context={"entity_id": "B", "last_time": last},
    )
    # B cannot form an outer window; this precedes A's model-history check.
    _assert_short_history(lambda: backtest(df, n_windows=1, **opts), "B", "cycle", 2 * k + 4, 2)
    normal = df.assign(ds=[1, 2, 3, 4, 1, 2])
    plain = dict(models={"cycle": SeasonalNaive(3)}, freq=1, h=1)
    for entry in (backtest, select_forecast):
        _assert_short_history(
            lambda: entry(normal, n_windows=1, **opts), "B", "cycle", 2 * k + 4, 2,
        )
        _assert_short_history(
            lambda: entry(normal.iloc[:4], n_windows=1, **opts), "A", "cycle", 2 * k + 4, 4,
        )
        _assert_short_history(
            lambda: entry(normal, n_windows=k, step_size=3, **plain), "A", "cycle", 3 * k + 1, 4,
        )
        # A exactly passes, B can form a window but cannot train the model.
        _assert_short_history(lambda: entry(normal, n_windows=1, **plain), "B", "cycle", 4, 2)
    _assert_short_history(lambda: forecast(normal, **plain), "B", "cycle", 3, 2)
    _assert_short_history(lambda: forecast(normal, **opts), "A", "cycle", 2 * k + 2, 4)


def test_integer_ds_first_error_before_models(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("invalid input reached prediction")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail)
    # Every case also has invalid y. Only daily content and continuity wait until after y.
    cases = [
        (pd.Series([2**63, pd.NA], dtype="UInt64"), 1, "ds", 1, "missing"),
        (pd.Series([2**63, pd.NA], dtype=object), 1, "ds", 0, "range"),
        (pd.Series([1, 2**63], dtype="UInt64"), 1, "ds", 1, "range"),
        (pd.Series([True, None], dtype=object), 1, "ds", 0, "boolean"),
        (pd.Series([np.timedelta64(1, "ns"), 2**63], dtype=object), 1, "ds", 0, "integer"),
        (pd.Series(pd.Categorical([1, 2])), 1, "ds", None, "categorical"),
        (pd.Series([1, 2], dtype="timedelta64[ns]"), 1, "ds", None, "integer"),
        (pd.Series([1, 1]), 1, "y", 1, "missing"),
        (pd.Series(pd.to_datetime(["2024-01-01 12:00", None])), "D", "y", 1, "missing"),
    ]
    for missing in (None, pd.NA, pd.NaT, np.nan):
        cases.append((pd.Series([missing, False], dtype=object), 1, "ds", 0, "missing"))
    for times, freq, field, pos, diagnostic in cases:
        df = pd.DataFrame({"unique_id": ["A", "A"], "ds": times, "y": [1, np.nan]})
        df.index = [99, 99]
        expected = {"field": field}
        if pos is not None:
            expected["position"] = pos
        for entry in (forecast, backtest, select_forecast):
            opts = {} if entry is forecast else {"n_windows": 1}
            with pytest.raises(InvalidDataError, match=diagnostic) as error:
                entry(df, freq=freq, models={"last": Naive()}, h=1, **opts)
            assert error.value.code == "invalid_data"
            assert error.value.context == expected


def test_integer_ds_uint64_no_narrowing_before_validation():
    last = 2**63 - 1
    for dtype in ("UInt64", "uint64", object):
        times = pd.Series([last, last - 1], dtype=dtype)
        df = pd.DataFrame({"unique_id": ["A", "A"], "ds": times, "y": [1, 2]})
        before = df.copy(deep=True)
        result = backtest(df, freq=1, models={"last": Naive()}, h=1, n_windows=1)
        assert result.history["ds"].tolist() == [last]
        assert result.history["cutoff"].tolist() == [last - 1]
        pd.testing.assert_frame_equal(df, before)


def test_candidate_validation_and_execution_order(monkeypatch):
    for entry in (forecast, backtest, select_forecast):
        opts = {} if entry is forecast else {"n_windows": 1}
        with pytest.raises(ValueError, match="unsupported model spec for 'bad'"):
            entry(pd.DataFrame(), models={"bad": object(), "ds": Naive()}, freq=1, h=0, **opts)

    calls = []
    real_point = batchforecast_baselines.forecast_series

    failure = RuntimeError("inner forecast failed")

    def fail_inner(y, spec, h):
        calls.append((type(spec), len(y)))
        if len(calls) == 2:
            raise failure
        return real_point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_inner)
    df = pd.DataFrame({"unique_id": ["A"] * 8, "ds": range(8), "y": range(8)})
    with pytest.raises(RuntimeError) as error:
        select_forecast(
            df, models={"last": Naive(), "cycle": SeasonalNaive(season_length=2)},
            freq=1, h=1, n_windows=1, levels=[80], calibration_windows=2,
        )
    assert calls == [(Naive, 7), (Naive, 5)]
    assert error.value.code == "computation_failed"
    assert error.value.context == dict(
        entity_id="A", model="last", stage="inner_point", cutoff=4, outer_cutoff=6,
    )
    assert error.value.__cause__ is failure


def test_computation_failed_extreme_intervals():
    for y, k, stage, location in [
        ([-1e308, 1e308], None, "native", dict(cutoff=11)),
        ([0., 1e308, -1e308], 2, "absolute_error", dict(cutoff=11, outer_cutoff=12)),
        ([0., 1e308, 1e308], 2, "calibration", dict(cutoff=12)),
    ]:
        df = pd.DataFrame(dict(unique_id="B", ds=np.arange(len(y)) + 10, y=y))
        for policy in ("raise", "ignore"):
            with np.errstate(all=policy):
                before = np.geterr()
                with pytest.raises(RuntimeError) as error:
                    forecast(df, models={"last": Naive()}, freq=1, h=1,
                             levels=[80], calibration_windows=k)
                assert np.geterr() == before
            assert error.value.code == "computation_failed"
            assert error.value.context == dict(entity_id="B", model="last", stage=stage, **location)
            assert error.value.__cause__ is not None


def test_computation_failed_daily_point_before_next_candidate(monkeypatch):
    ds = pd.date_range("2024-02-27", periods=5)
    df = pd.DataFrame(dict(unique_id="A", ds=ds, y=range(5))).iloc[::-1]
    calls = []

    def bad_point(y, spec, h):
        calls.append((type(spec), len(y)))
        return np.full(h, np.nan if len(y) == 3 else 1.)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", bad_point)
    with pytest.raises(RuntimeError) as error:
        backtest(df, models={"last": Naive(), "cycle": SeasonalNaive(2)},
                 freq="D", h=2, n_windows=2, step_size=1)
    assert calls == [(Naive, 2), (SeasonalNaive, 2), (Naive, 3)]
    assert error.value.code == "computation_failed"
    assert error.value.context == dict(
        entity_id="A", model="last", stage="point", cutoff=np.datetime64("2024-02-29"),
    )


def test_invalid_options_locate_parameter_and_candidate_before_forecasting(monkeypatch):
    df = _two_store_shuffled()
    before = df.copy(deep=True)

    def unexpected(*args, **kwargs):
        pytest.fail("prediction ran before option validation")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", unexpected)
    duration = np.timedelta64(2, "ns")
    for entry in (forecast, backtest, select_forecast):
        opts = dict(models={"last": Naive()}, freq=1, h=1)
        if entry is not forecast:
            opts["n_windows"] = 1

        def check(parameter, value, **context):
            with pytest.raises(ValueError) as error:
                entry(df, **(opts | {parameter: value}))
            assert error.value.code == "invalid_option"
            assert error.value.context == {"parameter": parameter, **context}

        check("models", {})
        check("models", [("last", Naive())])
        for key in (None, 7, "", "ds", "unique_id", "cutoff", "y_hat"):
            check("models", {"last": Naive(), key: Naive()}, model=key)
        check("models", {"last": Naive(), "bad": object()}, model="bad")
        check("freq", 10**5000)
        check("levels", memoryview(np.array([[80]])))
        check("calibration_windows", 2)  # no levels
        for levels in ([], [80, 80], [0], [100], [80.5], "80", {80}, np.array([[80]])):
            check("levels", levels)
        opts["levels"] = [80]
        for bad in (True, np.bool_(True), duration, np.timedelta64(2, "D"), np.timedelta64("NaT", "ns")):
            check("h", bad)
            check("levels", [bad])
            check("calibration_windows", bad)
            if entry is not forecast:
                check("n_windows", bad)
                check("step_size", bad)
    pd.testing.assert_frame_equal(df, before)


def test_numpy_integer_options_match_python_integers():
    df = _two_store_shuffled()

    def run(integer):
        return select_forecast(
            df, models={"cycle": SeasonalNaive(integer(2))}, freq=integer(1),
            h=integer(1), n_windows=integer(2), step_size=integer(1),
            levels=[integer(95), integer(80)], calibration_windows=integer(2),
        )

    expected = run(int)
    actual = run(np.uint64)
    for name, table in vars(expected).items():
        pd.testing.assert_frame_equal(getattr(actual, name), table)


@pytest.mark.parametrize("entry", [backtest, select_forecast])
def test_score_failure_single_window(entry):
    for y, stage, cause, times in [
        ([-1e308, 1e308], "score_absolute_error", batchforecast_eval.NonFiniteAbsoluteError,
         dict(cutoff=-1, target=0)),
        ([0., 1e308, 1e308], "score_mae", batchforecast_eval.MAEOverflow, {}),
    ]:
        df = pd.DataFrame(dict(unique_id=17, ds=np.arange(len(y)) - 1, y=y))
        opts = dict(models={"last": Naive()}, freq=1, h=len(y)-1)
        with pytest.raises(RuntimeError) as error:
            entry(df, n_windows=1, **opts)
        assert error.value.code == "computation_failed"
        ctx = error.value.context
        assert ctx == dict(entity_id=17, model="last", stage=stage, **times)
        assert all(type(ctx[k]) is int for k in times)
        assert isinstance(error.value.__cause__, cause)
        if cause is batchforecast_eval.MAEOverflow:
            assert isinstance(error.value.__cause__.__cause__, OverflowError)
        assert forecast(df, **opts)["last"].tolist() == [1e308] * opts["h"]


def test_score_failure_second_candidate_overlapping_daily_targets(monkeypatch):
    # Feb 29 occurs twice. First failure is the second step from Feb 27.
    ds = pd.date_range("2024-02-25", periods=6)
    df = pd.DataFrame(dict(unique_id="B", ds=ds, y=[1e308, -1e308] + [1e308]*4)).iloc[::-1]
    calls = []
    original = batchforecast_baselines.forecast_series

    def observe(y, spec, h):
        calls.append((type(spec), len(y)))
        return original(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", observe)
    with pytest.raises(RuntimeError) as error:
        select_forecast(df, models={"last": Naive(), "cycle": SeasonalNaive(3)},
                        freq="D", h=2, n_windows=2)
    assert calls == [(Naive, 3), (SeasonalNaive, 3), (Naive, 4), (SeasonalNaive, 4)]
    assert error.value.code == "computation_failed"
    assert error.value.context == dict(
        entity_id="B", model="cycle", stage="score_absolute_error",
        cutoff=ds.to_numpy()[2], target=ds.to_numpy()[4],
    )
    assert isinstance(error.value.__cause__, batchforecast_eval.NonFiniteAbsoluteError)


def test_score_failure_only_translates_calculation_errors(monkeypatch):
    df = pd.DataFrame(dict(unique_id="B", ds=[1, 2], y=[0., 1.]))

    def fail(*args, **kwargs):
        raise problem

    monkeypatch.setattr(batchforecast_eval, "evaluate_and_select", fail)
    for problem in (ValueError("missing pair"), OverflowError("bad input")):
        with pytest.raises(type(problem)) as error:
            backtest(df, models={"last": Naive()}, freq=1, h=1, n_windows=1)
        assert error.value is problem

    problem = batchforecast_eval.NonFiniteMAE("last")
    with pytest.raises(RuntimeError) as error:
        backtest(df, models={"last": Naive()}, freq=1, h=1, n_windows=1)
    assert error.value.context == dict(entity_id="B", model="last", stage="score_mae")
    assert error.value.__cause__ is problem


def test_mse_24_to_48_switches_winner_and_keeps_entire_native_path():
    # The last-value errors start [0, 4], seasonal [3, 2]; all others are zero.
    y = [3, 2] + [0] * 22 + [0, 4] + [0] * 22
    df = pd.DataFrame(dict(unique_id="A", ds=range(48), y=y))
    opts = dict(models={"last": Naive(), "mse": SeasonalNaive(24)}, freq=1, levels=[90])
    mae = backtest(df, h=24, n_windows=1, **opts)
    assert mae.scores.selected.tolist() == [True, False]
    res = select_forecast(df, h=48, backtest_h=np.int64(24), n_windows=1, metric="mse", **opts)
    bt = backtest(df, h=24, n_windows=1, metric="mse", **opts)
    for attr in ("history", "scores", "history_intervals"):
        pd.testing.assert_frame_equal(getattr(res, attr), getattr(bt, attr))
    assert res.scores.columns.tolist() == ["unique_id", "model", "n", "mse", "selected"]
    assert res.scores.mse.tolist() == [16 / 24, 13 / 24]
    assert res.scores.selected.tolist() == [False, True]
    assert res.history.step.tolist() == list(range(1, 25))
    assert res.selected.ds.tolist() == list(range(48, 96))
    assert res.selected.model.tolist() == ["mse"] * 48
    assert res.selected.y_hat.tolist() == res.future.mse.tolist() == y[24:] * 2
    solo = forecast(df, h=48, **opts)
    expected = solo.future_intervals.query("model == 'mse'").reset_index(drop=True)
    assert len(expected) == 48
    pd.testing.assert_frame_equal(res.selected_intervals, expected)


@pytest.mark.parametrize("b,h,required", [(2, 5, 11), (5, 2, 17)])
def test_asymmetric_calibration_visible_history_and_precheck(monkeypatch, b, h, required):
    import batchforecast.api as api

    calls, shapes = [], []
    real_point = batchforecast_baselines.forecast_series
    real_calibrate = api.calibrate_intervals

    def point(y, spec, h):
        calls.append((y.tolist(), h))
        return real_point(y, spec, h)

    def calibrate(points, errors, levels):
        shapes.append((points.shape, errors.shape))
        return real_calibrate(points, errors, levels)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", point)
    monkeypatch.setattr(api, "calibrate_intervals", calibrate)
    y = list(range(required))
    df = pd.DataFrame(dict(unique_id="A", ds=y, y=y))
    short = pd.concat([df, df.iloc[:-1].assign(unique_id="Z")], ignore_index=True)
    opts = dict(models={"last": Naive()}, freq=1, h=h, backtest_h=b, n_windows=2,
                levels=[90], calibration_windows=2, metric="mse")
    _assert_short_history(lambda: select_forecast(short, **opts), "Z", "last", required, required-1)
    assert not calls
    res = select_forecast(df, **opts)
    origins = [(required-b-1, b), (required-b, b), (required, h)]
    assert calls == [(y[:end], width) for t, width in origins
                     for end in (t, t-2*width, t-width)]
    assert shapes == [((width,), (2, width)) for _, width in origins]
    assert len(res.history_intervals) == 2*b
    assert res.scores.n.tolist() == [2*b]
    assert len(res.selected_intervals) == h
    pd.testing.assert_frame_equal(res.future_intervals, res.selected_intervals)


def test_metric_and_backtest_h_validation_and_future_precheck(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("model called before prechecks")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail)
    last = (1 << 63) - 2
    df = pd.DataFrame(dict(unique_id=["A", "A", "Z", "Z"], ds=[1, 2, last-1, last], y=0.))
    opts = dict(models={"last": Naive()}, freq=1, h=2, n_windows=1)
    for entry in (backtest, select_forecast):
        for bad in (None, True, [], "MSE", "rmse", np.array(["mae"])):
            _assert_coded_value_error(lambda: entry(df, metric=bad, **opts),
                                      code="invalid_option", expected_context={"parameter": "metric"})
    for bad in (0, -1, True, 1., np.timedelta64(1, "ns")):
        _assert_coded_value_error(lambda: select_forecast(df, backtest_h=bad, **opts),
                                  code="invalid_option", expected_context={"parameter": "backtest_h"})
    _assert_coded_value_error(lambda: select_forecast(df, backtest_h=1, **opts),
                              code="time_overflow", expected_context={"entity_id": "Z", "last_time": last})


@pytest.mark.parametrize("y,stage,cause,times", [
    ([0., 1e155], "score_squared_error", batchforecast_eval.NonFiniteSquaredError, dict(cutoff=0, target=1)),
    ([0., 1e154, 1e154], "score_mse", batchforecast_eval.MSEOverflow, {}),
])
def test_mse_score_failure(y, stage, cause, times):
    df = pd.DataFrame(dict(unique_id="A", ds=range(len(y)), y=y))
    with pytest.raises(RuntimeError) as exc:
        select_forecast(df, models={"last": Naive()}, freq=1, h=3,
                        backtest_h=len(y)-1, n_windows=1, metric="mse")
    assert exc.value.code == "computation_failed"
    assert exc.value.context == dict(entity_id="A", model="last", stage=stage, **times)
    assert isinstance(exc.value.__cause__, cause)


@pytest.mark.parametrize("calibration", [None, 2])
def test_backtest_revision_only_visible_from_next_origin(calibration):
    df = pd.concat([
        pd.DataFrame(dict(unique_id=uid, ds=range(1, 10),
                          y=np.array([2, 4, 7, 1, 8, 3, 5, 9, 0]) + offset))
        for uid, offset in [("B", 100), ("A", 0)]
    ]).sample(frac=1, random_state=19, ignore_index=True)
    opts = dict(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1,
                h=2, n_windows=2, levels=[80], calibration_windows=calibration)
    before = backtest(df, **opts)
    df.loc[(df.unique_id == "A") & (df.ds == 7), "y"] = 50
    after = backtest(df, **opts)

    # At cutoff 6 only the observed target changes; B never sees the revision.
    for result, value in [(before, 5), (after, 50)]:
        early = result.history.query("unique_id == 'A' and cutoff == 6")
        assert early.ds.tolist() == [7, 8]
        assert early.y.tolist() == [value, 9]
        assert early["last"].tolist() == [3, 3]
        assert early.cycle.tolist() == [8, 3]
        late = result.history.query("unique_id == 'A' and cutoff == 7")
        assert late["last"].tolist() == [value, value]
        assert late.cycle.tolist() == [3, value]
    control = "unique_id == 'B' or cutoff == 6"
    pd.testing.assert_frame_equal(
        before.history.query(control).drop(columns="y"),
        after.history.query(control).drop(columns="y"), check_exact=True,
    )
    left, right = before.history_intervals, after.history_intervals
    assert len(left.query(control)) == 12
    pd.testing.assert_frame_equal(left.query(control), right.query(control), check_exact=True)
    late_last = "unique_id == 'A' and cutoff == 7 and model == 'last'"
    old, new = left.query(late_last), right.query(late_last)
    assert new.step.tolist() == [1, 2]
    assert (new.upper - new.lower).iloc[1] > (old.upper - old.lower).iloc[1]


@pytest.mark.parametrize("first", ["season", "last"])
def test_selected_values_when_points_coincide_but_native_bounds_differ(first):
    # One two-step holdout: MAE (season, last) = (3,6), (4.5,0), (3,3).
    # Both methods then predict 10 throughout A and B, with different widths.
    sales = {"A": [10, 4, 10, 10], "B": [19, 10, 10, 10], "C": [6, 14, 10, 12]}
    df = pd.concat([pd.DataFrame(dict(unique_id=k, ds=range(1, 5), y=v))
                    for k, v in sales.items()]).sample(frac=1, random_state=8)
    models = {"season": SeasonalNaive(2), "last": Naive()}
    if first == "last":
        models = dict(reversed(models.items()))
    result = select_forecast(df, models=models, freq=1, n_windows=1,
                             backtest_h=2, h=3, levels=[95, 50])

    # Hand-computed lag-difference mean squares, not from the candidate tables.
    expected = {"A": ("season", [10]*3, 18), "B": ("last", [10]*3, 27),
                "C": (first, [10, 12, 10] if first == "season" else [12]*3,
                      10 if first == "season" else 28)}
    points, keys, bounds = [], [], []
    for uid, (model, path, variance) in expected.items():
        for step, point in enumerate(path, 1):
            points.append((uid, 4 + step, model, point))
            periods = (step + 1) // 2 if model == "season" else step
            for level in (50, 95):
                keys.append((uid, 4, 4 + step, step, model, level))
                width = NormalDist().inv_cdf(0.5 + level / 200) * np.sqrt(variance * periods)
                bounds.append((point - width, point + width))
    assert list(result.selected.itertuples(index=False, name=None)) == points
    chosen = result.selected_intervals
    assert list(chosen.drop(columns=["lower", "upper"]).itertuples(index=False, name=None)) == keys
    # Equivalent square-root products can round differently.
    np.testing.assert_allclose(chosen[["lower", "upper"]], bounds, rtol=0, atol=1e-12)
