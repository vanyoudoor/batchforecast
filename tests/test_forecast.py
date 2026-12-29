import sys
from datetime import date
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

import batchforecast._core as core
from batchforecast._input import InvalidDataError
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import ForecastError, Forecaster
import batchforecast_baselines
import batchforecast_eval
import batchforecast_series_plan


def test_models_exports_without_optional_packages(monkeypatch):
    import types

    namespace = {}
    exec("from batchforecast.models import *", namespace)
    assert set(namespace) - {"__builtins__"} == {
        "CrostonClassic", "CrostonSBA", "Naive", "SeasonalNaive", "TSB", "WindowAverage",
    }
    import batchforecast.models as bf_models
    assert "AutoTheta" in dir(bf_models)

    df = _two_store_shuffled()
    for legacy_mod, cls_name, target_mod in (
        ("ts_arima", "AutoARIMA", "batchforecast_models.arima"),
        ("ts_ets", "AutoETS", "batchforecast_models.ets"),
        ("ts_theta", "AutoTheta", "batchforecast_models.theta"),
        ("batchforecast_arima", "AutoARIMA", "batchforecast_models.arima"),
        ("batchforecast_ets", "AutoETS", "batchforecast_models.ets"),
        ("batchforecast_theta", "AutoTheta", "batchforecast_models.theta"),
    ):
        fake_mod = types.ModuleType(legacy_mod)
        fake_cls = type(cls_name, (), {"__module__": f"{legacy_mod}.models"})
        setattr(fake_mod, cls_name, fake_cls)
        monkeypatch.setitem(sys.modules, legacy_mod, fake_mod)
        with pytest.raises(ForecastError) as err:
            Forecaster(models={"m": fake_cls()}, freq=1)
        assert err.value.code == "invalid_option"
        assert f"legacy module {legacy_mod!r}" in str(err.value)
        assert target_mod in str(err.value)
        assert "batchforecast[models]" in str(err.value)

    impostor_arima = type("AutoARIMA", (), {"__module__": "other_pkg.models"})()
    with pytest.raises(ForecastError, match="installed batchforecast-models package"):
        Forecaster(models={"a": impostor_arima}, freq=1)
    impostor_ets = type("AutoETS", (), {"__module__": "other_pkg.models"})()
    with pytest.raises(ForecastError, match="installed batchforecast-models package"):
        Forecaster(models={"e": impostor_ets}, freq=1)
    impostor_theta = type("AutoTheta", (), {"__module__": "other_pkg.models"})()
    with pytest.raises(ForecastError, match="installed batchforecast-models package"):
        Forecaster(models={"t": impostor_theta}, freq=1)

    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "batchforecast_models", None)
        for cls_name, pkg_name, submod in (
            ("AutoARIMA", "batchforecast_models.arima", "batchforecast_models.arima.models"),
            ("AutoETS", "batchforecast_models.ets", "batchforecast_models.ets.models"),
            ("AutoTheta", "batchforecast_models.theta", "batchforecast_models.theta.models"),
        ):
            ctx.delitem(sys.modules, pkg_name, raising=False)
            with pytest.raises(ImportError, match=r"batchforecast\[models\]"):
                getattr(__import__("batchforecast.models", fromlist=[cls_name]), cls_name)
            fake_new = type(cls_name, (), {"__module__": submod})()
            with pytest.raises(ForecastError, match=r"batchforecast\[models\]"):
                Forecaster(models={"m": fake_new}, freq=1)

    # Partial/broken batchforecast_models missing a submodule must propagate verbatim.
    with monkeypatch.context() as ctx:
        pkg = types.ModuleType("batchforecast_models")
        pkg.__path__ = []
        ctx.setitem(sys.modules, "batchforecast_models", pkg)
        for mod_name, cls_name in (
            ("batchforecast_models.arima", "AutoARIMA"),
            ("batchforecast_models.ets", "AutoETS"),
            ("batchforecast_models.theta", "AutoTheta"),
        ):
            ctx.delitem(sys.modules, mod_name, raising=False)
            with pytest.raises(ModuleNotFoundError) as info:
                getattr(__import__("batchforecast.models", fromlist=[cls_name]), cls_name)
            assert info.value.name == mod_name

    for mod_name, cls_name, dep_name in (
        ("batchforecast_models.arima", "AutoARIMA", "coreforecast"),
        ("batchforecast_models.ets", "AutoETS", "scipy"),
        ("batchforecast_models.theta", "AutoTheta", "statsmodels"),
    ):
        with monkeypatch.context() as ctx:
            pkg = types.ModuleType("batchforecast_models")
            pkg.__path__ = []
            ctx.setitem(sys.modules, "batchforecast_models", pkg)
            broken = types.ModuleType(mod_name)

            def _missing_dep(name, _dep=dep_name):
                raise ModuleNotFoundError(f"No module named {_dep!r}", name=_dep)

            broken.__getattr__ = _missing_dep
            ctx.setitem(sys.modules, mod_name, broken)
            with pytest.raises(ModuleNotFoundError, match=dep_name) as info:
                getattr(__import__("batchforecast.models", fromlist=[cls_name]), cls_name)
            assert info.value.name == dep_name

        with monkeypatch.context() as ctx:
            pkg = types.ModuleType("batchforecast_models")
            pkg.__path__ = []
            ctx.setitem(sys.modules, "batchforecast_models", pkg)
            stub = types.ModuleType(mod_name)
            ctx.setitem(sys.modules, mod_name, stub)
            with pytest.raises(AttributeError, match=cls_name) as info:
                getattr(__import__("batchforecast.models", fromlist=[cls_name]), cls_name)
            assert "batchforecast[models]" not in str(info.value)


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


def test_two_store_select_and_three_entry_consistency():
    shuffled = _two_store_shuffled()
    snapshot = shuffled.copy(deep=True)
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1)

    res = fc.select(shuffled, h=2, windows=2, step=1)
    bt = fc.backtest(shuffled, h=2, windows=2, step=1)
    fut = fc.forecast(shuffled, h=2)

    expected_history = pd.DataFrame(
        {
            "unique_id": ["A"] * 8 + ["B"] * 8,
            "cutoff": [3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 3, 3, 4, 4, 4, 4],
            "ds": [4, 4, 5, 5, 5, 5, 6, 6, 4, 4, 5, 5, 5, 5, 6, 6],
            "step": [1, 1, 2, 2, 1, 1, 2, 2] * 2,
            "y": [8., 8., 2., 2., 2., 2., 8., 8., 4., 4., 5., 5., 5., 5., 6., 6.],
            "model": ["last", "cycle"] * 8,
            "forecast": [2., 8., 2., 2., 8., 2., 8., 8., 3., 2., 3., 3., 4., 3., 4., 4.],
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
    expected_candidates = pd.DataFrame(
        {
            "unique_id": ["A"] * 4 + ["B"] * 4,
            "ds": [7, 7, 8, 8, 7, 7, 8, 8],
            "step": [1, 1, 2, 2, 1, 1, 2, 2],
            "model": ["last", "cycle"] * 4,
            "forecast": [8., 2., 8., 8., 6., 5., 6., 6.],
        }
    )
    expected_forecast = pd.DataFrame(
        {
            "unique_id": ["A", "A", "B", "B"],
            "ds": [7, 8, 7, 8],
            "forecast": [2.0, 8.0, 6.0, 6.0],
            "model": ["cycle", "cycle", "last", "last"],
        }
    )

    pd.testing.assert_frame_equal(res.history, expected_history)
    pd.testing.assert_frame_equal(res.scores, expected_scores)
    pd.testing.assert_frame_equal(res.candidates, expected_candidates)
    pd.testing.assert_frame_equal(res.forecast, expected_forecast)

    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(bt.scores, res.scores)
    pd.testing.assert_frame_equal(fut.candidates, res.candidates)
    pd.testing.assert_frame_equal(shuffled, snapshot)


def test_daily_different_end_dates_and_leap_day():
    df = pd.DataFrame(
        {
            "unique_id": ["A"] * 6 + ["B"] * 3,
            "ds": list(pd.date_range("2024-02-25", periods=6, freq="D"))
            + list(pd.date_range("2024-03-08", periods=3, freq="D")),
            "y": [5, 5, 5, 5, 5, 5, 10, 20, 30],
        }
    )
    cand = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq="D").forecast(df, h=2).candidates
    assert list(cand["unique_id"]) == ["A"] * 4 + ["B"] * 4
    assert list(cand["ds"]) == [
        pd.Timestamp("2024-03-02"), pd.Timestamp("2024-03-02"),
        pd.Timestamp("2024-03-03"), pd.Timestamp("2024-03-03"),
        pd.Timestamp("2024-03-11"), pd.Timestamp("2024-03-11"),
        pd.Timestamp("2024-03-12"), pd.Timestamp("2024-03-12"),
    ]
    assert list(cand.loc[cand["model"] == "last", "forecast"]) == [5.0, 5.0, 30.0, 30.0]
    assert list(cand.loc[cand["model"] == "cycle", "forecast"]) == [5.0, 5.0, 20.0, 30.0]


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
    Forecaster(models={"last": Naive()}, freq=1).select(df, h=2, windows=2, step=1)
    assert seen_histories == [[2.0, 8.0, 2.0], [2.0, 8.0, 2.0, 8.0], [2.0, 8.0, 2.0, 8.0, 2.0, 8.0]]


def test_two_store_native_intervals_alignment_and_winner_source(monkeypatch):
    shuffled = _two_store_shuffled()
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1)
    plain = fc.select(shuffled, h=2, windows=2, step=1)

    seen_calls = []
    real_iv_fn = batchforecast_baselines.forecast_with_intervals

    def spy_iv(y, spec, h, *, levels=None):
        assert not isinstance(y, pd.DataFrame)
        assert y.ndim == 1
        seen_calls.append((type(spec).__name__, y.tolist(), levels))
        return real_iv_fn(y, spec, h, levels=levels)

    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", spy_iv)

    res = fc.select(shuffled, h=2, windows=2, step=1, levels=[95, 80])
    assert len(seen_calls) == 12
    assert all(lv == (80, 95) for _, _, lv in seen_calls)
    assert seen_calls[0] == ("Naive", [2.0, 8.0, 2.0], (80, 95))
    assert seen_calls[1] == ("SeasonalNaive", [2.0, 8.0, 2.0], (80, 95))

    bt = fc.backtest(shuffled, h=2, windows=2, step=1, levels=[95, 80])
    fut = fc.forecast(shuffled, h=2, levels=[95, 80])

    pd.testing.assert_frame_equal(res.history[list(plain.history)], plain.history)
    pd.testing.assert_frame_equal(res.scores, plain.scores)
    pd.testing.assert_frame_equal(res.candidates[list(plain.candidates)], plain.candidates)
    pd.testing.assert_frame_equal(res.forecast[list(plain.forecast)], plain.forecast)
    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(fut.candidates, res.candidates)

    assert list(res.history) == [
        "unique_id", "cutoff", "ds", "step", "y", "model", "forecast",
        "lower_80", "upper_80", "lower_95", "upper_95",
    ]
    assert list(res.candidates) == [
        "unique_id", "ds", "step", "model", "forecast",
        "lower_80", "upper_80", "lower_95", "upper_95",
    ]
    assert list(res.forecast) == [
        "unique_id", "ds", "forecast", "lower_80", "upper_80", "lower_95", "upper_95", "model"
    ]

    overlap = res.history.loc[
        (res.history["unique_id"] == "A")
        & (res.history["ds"] == 5)
        & (res.history["model"] == "last")
    ]
    assert list(overlap["cutoff"]) == [3, 4]
    assert list(overlap["step"]) == [2, 1]
    z80 = NormalDist().inv_cdf(0.9)
    z95 = NormalDist().inv_cdf(0.975)
    assert np.allclose(
        overlap["lower_80"].to_numpy(),
        [2.0 - z80 * 6.0 * np.sqrt(2.0), 8.0 - z80 * 6.0],
        atol=1e-12,
    )

    expected_forecast = pd.DataFrame(
        {
            "unique_id": ["A", "A", "B", "B"],
            "ds": [7, 8, 7, 8],
            "forecast": [2.0, 8.0, 6.0, 6.0],
            "lower_80": [2.0, 8.0, 6.0 - z80 * 1.0, 6.0 - z80 * np.sqrt(2.0)],
            "upper_80": [2.0, 8.0, 6.0 + z80 * 1.0, 6.0 + z80 * np.sqrt(2.0)],
            "lower_95": [2.0, 8.0, 6.0 - z95 * 1.0, 6.0 - z95 * np.sqrt(2.0)],
            "upper_95": [2.0, 8.0, 6.0 + z95 * 1.0, 6.0 + z95 * np.sqrt(2.0)],
            "model": ["cycle", "cycle", "last", "last"],
        }
    )
    pd.testing.assert_frame_equal(res.forecast, expected_forecast)

    # Zero-width interval at minimum history for SeasonalNaive(2).
    daily_df = pd.DataFrame(
        {
            "unique_id": ["A"] * 2 + ["B"] * 3,
            "ds": list(pd.date_range("2024-02-28", periods=2, freq="D"))
            + list(pd.date_range("2024-03-08", periods=3, freq="D")),
            "y": [2, 8, 10, 20, 30],
        }
    )
    a_cand = Forecaster(models={"cycle": SeasonalNaive(2)}, freq="D").forecast(
        daily_df, h=2, levels=[80]
    ).candidates.loc[lambda d: d["unique_id"] == "A"]
    assert np.array_equal(a_cand["lower_80"].to_numpy(), np.array([2.0, 8.0]))
    assert np.array_equal(a_cand["upper_80"].to_numpy(), np.array([2.0, 8.0]))


def test_eleven_point_calibrated_intervals_no_leakage_and_short_history(monkeypatch):
    sales = [1, 4, 5, 9, 7, 10, 20, 21, 16, 9, 12]
    df = pd.DataFrame({"unique_id": ["S1"] * 11, "ds": list(range(1, 12)), "y": sales})
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1)
    plain = fc.select(df, h=2, windows=2, step=1)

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

    res = fc.select(df, h=2, windows=2, step=1, levels=[80, 1, 20], calibration_windows=3)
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

    bt = fc.backtest(df, h=2, windows=2, step=1, levels=[80, 1, 20], calibration_windows=3)
    fut = fc.forecast(df, h=2, levels=[80, 1, 20], calibration_windows=3)
    assert point_calls == expected_calls
    assert planned_lengths == [8, 9, 11]

    pd.testing.assert_frame_equal(res.history[list(plain.history)], plain.history)
    pd.testing.assert_frame_equal(res.scores, plain.scores)
    pd.testing.assert_frame_equal(bt.history, res.history)
    pd.testing.assert_frame_equal(fut.candidates, res.candidates)

    sub = res.history.loc[(res.history["cutoff"] == 8) & (res.history["model"] == "last")]
    assert list(sub["lower_20"]) == [19.0, 16.0]
    assert list(sub["upper_20"]) == [23.0, 26.0]

    sub11 = res.candidates.loc[res.candidates["model"] == "cycle"]
    assert list(sub11["lower_80"]) == [-3.0, -1.0]
    assert list(sub11["upper_80"]) == [21.0, 25.0]

    options = dict(h=2, levels=[80], calibration_windows=3)
    _assert_short_history(
        lambda: Forecaster(models={"last": Naive()}, freq=1).forecast(df.iloc[:6], **options),
        "S1", "last", 7, 6,
    )
    _assert_short_history(
        lambda: Forecaster(models={"cycle": SeasonalNaive(2)}, freq=1).backtest(df.iloc[:10], windows=2, step=1, **options),
        "S1", "cycle", 11, 10,
    )

    for bad_k in (0, 1, -2, True, 2.5, "3"):
        with pytest.raises(ForecastError, match="calibration_windows"):
            Forecaster(models={"last": Naive()}, freq=1).forecast(df, h=2, levels=[80], calibration_windows=bad_k)
    with pytest.raises(ForecastError, match="levels"):
        Forecaster(models={"last": Naive()}, freq=1).forecast(df, h=2, calibration_windows=3)
    with pytest.raises(ForecastError, match="levels"):
        Forecaster(models={"last": Naive()}, freq=1).backtest(df, h=2, windows=1, calibration_windows=3)
    with pytest.raises(ForecastError, match="levels"):
        Forecaster(models={"last": Naive()}, freq=1).select(df, h=2, windows=1, calibration_windows=3)


def _assert_invalid_data(fn, *, field: str, position: int | None = None):
    with pytest.raises(ForecastError) as exc_info:
        fn()
    err = exc_info.value
    assert err.code == "invalid_data"
    assert isinstance(err.__cause__, InvalidDataError)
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
    fc = Forecaster(models={"last": Naive()}, freq=1)

    dup_col_df = pd.DataFrame([["A", 1, 1.0, 2.0]], columns=["unique_id", "ds", "y", "y"])
    bad_tables = [
        None,
        pd.DataFrame({"unique_id": pd.Series([], dtype="str"), "ds": pd.Series([], dtype="int64"), "y": pd.Series([], dtype="float64")}),
        pd.DataFrame({"unique_id": ["A"], "ds": [1]}),
        pd.DataFrame({"unique_id": ["A"], "ds": [1], "y": [1.0], "extra": [0]}),
        dup_col_df,
    ]
    for bad_df in bad_tables:
        expected_field = "data" if bad_df is None else "df"
        _assert_invalid_data(lambda d=bad_df: fc.forecast(d, h=1), field=expected_field)
        _assert_invalid_data(lambda d=bad_df: fc.backtest(d, h=1, windows=1), field=expected_field)
        _assert_invalid_data(lambda d=bad_df: fc.select(d, h=1, windows=1), field=expected_field)


def test_invalid_unique_id_and_y_rejected_with_row_position(monkeypatch):
    def fail_model(*args, **kwargs):
        raise AssertionError("model must not be called for invalid input data")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_model)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_model)
    fc = Forecaster(models={"last": Naive()}, freq=1)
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
            {"unique_id": pd.Series(uid_col.array, index=idx, dtype=uid_col.dtype),
             "ds": [1, 2, 1, 2], "y": [1.0, 2.0, 3.0, 4.0]}, index=idx,
        )
        _assert_invalid_data(lambda d=bad_df: fc.forecast(d, h=1), field="unique_id", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc.backtest(d, h=1, windows=1), field="unique_id", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc.select(d, h=1, windows=1), field="unique_id", position=expected_pos)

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
        (pd.Series(["1.0", "2.0", "3.0", "4.0"], dtype=object), None),
        (pd.Series([1.0, "2.0", 3.0, 4.0], dtype=object), 1),
    ]
    for y_col, expected_pos in bad_y_cases:
        bad_df = pd.DataFrame(
            {"unique_id": ["A", "A", "B", "B"], "ds": [1, 2, 1, 2],
             "y": pd.Series(y_col.array, index=idx, dtype=y_col.dtype)}, index=idx,
        )
        _assert_invalid_data(lambda d=bad_df: fc.forecast(d, h=1), field="y", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc.backtest(d, h=1, windows=1), field="y", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc.select(d, h=1, windows=1), field="y", position=expected_pos)


def test_valid_nullable_unicode_and_boundary_integers_preserved():
    fc = Forecaster(models={"last": Naive()}, freq=1)
    idx_num = [50, 50, 1, 1]
    df_nullable = pd.DataFrame(
        {
            "y": pd.Series([-(2**53), 2**53, 10, 20], index=idx_num, dtype="Int64"),
            "unique_id": pd.Series([2**63 - 1, 2**63 - 1, -(2**63), -(2**63)], index=idx_num, dtype="Int64"),
            "ds": [1, 2, 1, 2],
        },
        index=idx_num,
    )
    fut_num = fc.forecast(df_nullable, h=1).candidates
    assert list(fut_num["unique_id"]) == [-(2**63), 2**63 - 1]
    assert fut_num["unique_id"].dtype == np.dtype("int64")
    assert list(fut_num["forecast"]) == [20.0, float(2**53)]
    assert int(fut_num["forecast"].iloc[1]) == 2**53

    df_unicode = pd.DataFrame(
        {"unique_id": ["\u5e97", "α", "A", "\u5e97", "α", "A"], "ds": [1, 1, 1, 2, 2, 2], "y": [1, 2, 3, 4, 5, 6]},
        index=[8, 8, 2, 2, 0, 0],
    )
    res_uni = fc.select(df_unicode, h=1, windows=1, step=1)
    assert list(res_uni.candidates["unique_id"]) == ["A", "α", "\u5e97"]
    assert list(res_uni.forecast["forecast"]) == [6.0, 5.0, 4.0]
    assert list(res_uni.history["unique_id"]) == ["A", "α", "\u5e97"]
    assert list(res_uni.scores["unique_id"]) == ["A", "α", "\u5e97"]


def _assert_coded_error(fn, *, code: str, expected_context: dict):
    with pytest.raises(ForecastError) as exc_info:
        fn()
    err = exc_info.value
    assert err.code == code
    assert err.context == expected_context


def test_time_axis_validation_and_invalid_freq_across_entries(monkeypatch):
    def fail_model(*args, **kwargs):
        raise AssertionError("model must not be called for invalid freq or ds")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_model)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_model)

    for bad_freq in (True, 1.0, 2, "d", "1D", np.timedelta64(1, "ns"), None):
        _assert_coded_error(
            lambda f=bad_freq: Forecaster(models={"last": Naive()}, freq=f),
            code="invalid_option",
            expected_context={"parameter": "freq"},
        )

    idx = [99, 99, 42]
    fc_d = Forecaster(models={"last": Naive()}, freq="D")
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
        _assert_invalid_data(lambda d=bad_df: fc_d.forecast(d, h=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc_d.backtest(d, h=1, windows=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc_d.select(d, h=1, windows=1), field="ds", position=expected_pos)

    fc_i = Forecaster(models={"last": Naive()}, freq=1)
    bad_ds_int = [
        (pd.Series([1, pd.NA, 3], dtype="Int64"), 1),
        (pd.Series([1, 2**63, 3], dtype="uint64"), 1),
        (pd.Series([1, True, 3], dtype=object), 1),
        (pd.Series([1, np.timedelta64(2, "ns"), 3], dtype=object), 1),
        (pd.Series([1.0, 2.0, 3.0], dtype="float64"), None),
        (pd.Series(["1", "2", "3"], dtype="str"), None),
        (pd.Series(["1", "2", "3"], dtype=object), None),
        (pd.Series([1, "2", 3], dtype=object), 1),
        (pd.Series([True, False, True], dtype="bool"), None),
    ]
    for ds_col, expected_pos in bad_ds_int:
        bad_df = pd.DataFrame(
            {"unique_id": ["A", "A", "A"], "ds": pd.Series(ds_col.array, index=idx, dtype=ds_col.dtype), "y": [1.0, 2.0, 3.0]},
            index=idx,
        )
        _assert_invalid_data(lambda d=bad_df: fc_i.forecast(d, h=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc_i.backtest(d, h=1, windows=1), field="ds", position=expected_pos)
        _assert_invalid_data(lambda d=bad_df: fc_i.select(d, h=1, windows=1), field="ds", position=expected_pos)

    dup_df = pd.DataFrame({"unique_id": ["A", "A"], "ds": [2, 2], "y": [1.0, 2.0]})
    _assert_coded_error(
        lambda: fc_i.select(dup_df, h=1, windows=1),
        code="duplicate_time",
        expected_context={"entity_id": "A", "time": 2},
    )
    gap_df = pd.DataFrame(
        {"unique_id": ["A", "A"], "ds": pd.to_datetime(["2024-02-28", "2024-03-01"]).as_unit("us"), "y": [1.0, 2.0]}
    )
    _assert_coded_error(
        lambda: fc_d.forecast(gap_df, h=1),
        code="missing_time",
        expected_context={"entity_id": "A", "time": np.datetime64("2024-02-29", "us")},
    )


def test_last_store_future_overflow_prechecked_and_backtest_unaffected(monkeypatch):
    def fail_model(*args, **kwargs):
        raise AssertionError("model must not run before future overflow is caught")

    i64_max = (1 << 63) - 1
    df_int = pd.DataFrame(
        {
            "unique_id": ["A", "A", "A", "B", "B", "B"],
            "ds": pd.Series([1, 2, 3, i64_max - 2, i64_max - 1, i64_max], dtype="Int64"),
            "y": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    fc_i = Forecaster(models={"last": Naive()}, freq=1)
    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail_model)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail_model)
    _assert_coded_error(lambda: fc_i.forecast(df_int, h=1), code="time_overflow", expected_context={"entity_id": "B", "last_time": i64_max})
    _assert_coded_error(lambda: fc_i.select(df_int, h=1, windows=1, step=1), code="time_overflow", expected_context={"entity_id": "B", "last_time": i64_max})

    ns_max_day = np.datetime64("2262-04-11", "ns")
    df_ns = pd.DataFrame(
        {
            "unique_id": ["A", "A", "A", "B", "B", "B"],
            "ds": pd.Series(pd.to_datetime(["2024-02-27", "2024-02-28", "2024-02-29", "2262-04-09", "2262-04-10", "2262-04-11"]).as_unit("ns")),
            "y": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    fc_d = Forecaster(models={"last": Naive()}, freq="D")
    _assert_coded_error(lambda: fc_d.forecast(df_ns, h=1), code="time_overflow", expected_context={"entity_id": "B", "last_time": ns_max_day})
    _assert_coded_error(lambda: fc_d.select(df_ns, h=1, windows=1, step=1), code="time_overflow", expected_context={"entity_id": "B", "last_time": ns_max_day})

    monkeypatch.undo()
    bt_int = fc_i.backtest(df_int, h=1, windows=1, step=1)
    assert list(bt_int.history["unique_id"]) == ["A", "B"]
    assert list(bt_int.history["ds"]) == [3, i64_max]

    bt_ns = fc_d.backtest(df_ns, h=1, windows=1, step=1)
    assert list(bt_ns.history["ds"]) == [pd.Timestamp("2024-02-29").as_unit("ns"), pd.Timestamp("2262-04-11").as_unit("ns")]

    df_us = df_ns.copy()
    df_us["ds"] = df_us["ds"].dt.as_unit("us")
    fut_us = fc_d.forecast(df_us, h=1).candidates
    assert fut_us["ds"].iloc[0] == pd.Timestamp("2024-03-01").as_unit("us")
    assert fut_us["ds"].iloc[1] == pd.Timestamp("2262-04-12").as_unit("us")

    df_edge = pd.DataFrame({"unique_id": ["A", "A"], "ds": pd.Series([i64_max - 2, i64_max - 1], dtype="UInt64"), "y": [5.0, 6.0]})
    fut_edge = fc_i.forecast(df_edge, h=1).candidates
    assert list(fut_edge["ds"]) == [i64_max]
    assert fut_edge["ds"].dtype == np.dtype("int64")


def _assert_short_history(fn, entity, model, required, actual):
    _assert_coded_error(
        fn,
        code="insufficient_history",
        expected_context=dict(entity_id=entity, model=model, required=required, actual=actual),
    )


def test_short_history_binding_candidate_and_total_length():
    fc = Forecaster(models={"three": SeasonalNaive(3), "z": SeasonalNaive(5), "a": SeasonalNaive(5)}, freq=1)
    df = pd.DataFrame({"unique_id": [9] * 14, "ds": range(14), "y": range(14)})
    _assert_short_history(lambda: fc.forecast(df.iloc[:2], h=2), 9, "z", 5, 2)
    for fn in (fc.backtest, fc.select):
        _assert_short_history(lambda: fn(df.iloc[:2], h=2, windows=1), 9, "z", 7, 2)
        for step, total in [(1, 12), (3, 14)]:
            windows = dict(h=2, windows=2, step=step, levels=[80], calibration_windows=2)
            fn(df.iloc[:total], **windows)
            _assert_short_history(lambda: fn(df.iloc[:total - 1], **windows), 9, "z", total, total - 1)


def test_window_precheck_priority_without_model_calls(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("no prediction or window allocation before batch prechecks")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail)
    monkeypatch.setattr(batchforecast_series_plan, "plan_windows", fail)
    monkeypatch.setattr(batchforecast_series_plan, "plan_backtest", fail)
    last = (1 << 63) - 1
    df = pd.DataFrame({"unique_id": ["A"] * 4 + ["B"] * 2, "ds": [1, 2, 3, 4, last - 1, last], "y": range(6)})
    k = 10**5000
    fc2 = Forecaster(models={"cycle": SeasonalNaive(2)}, freq=1)
    opts = dict(h=2, levels=[80], calibration_windows=k)
    _assert_coded_error(lambda: fc2.select(df, windows=1, **opts), code="time_overflow", expected_context={"entity_id": "B", "last_time": last})
    _assert_short_history(lambda: fc2.backtest(df, windows=1, **opts), "B", "cycle", 2 * k + 4, 2)
    normal = df.assign(ds=[1, 2, 3, 4, 1, 2])
    fc3 = Forecaster(models={"cycle": SeasonalNaive(3)}, freq=1)
    for fn in (fc2.backtest, fc2.select):
        _assert_short_history(lambda: fn(normal, windows=1, **opts), "B", "cycle", 2 * k + 4, 2)
        _assert_short_history(lambda: fn(normal.iloc[:4], windows=1, **opts), "A", "cycle", 2 * k + 4, 4)
        _assert_short_history(lambda: fc3.select(normal, h=1, windows=k, step=3) if fn == fc2.select else fc3.backtest(normal, h=1, windows=k, step=3), "A", "cycle", 3 * k + 1, 4)
        _assert_short_history(lambda: fc3.select(normal, h=1, windows=1) if fn == fc2.select else fc3.backtest(normal, h=1, windows=1), "B", "cycle", 4, 2)
    _assert_short_history(lambda: fc3.forecast(normal, h=1), "B", "cycle", 3, 2)
    _assert_short_history(lambda: fc2.forecast(normal, **opts), "A", "cycle", 2 * k + 2, 4)


def test_integer_ds_first_error_before_models(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("invalid input reached prediction")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", fail)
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
        fc = Forecaster(models={"last": Naive()}, freq=freq)
        for fn in (fc.forecast, fc.backtest, fc.select):
            opts = {} if fn == fc.forecast else {"windows": 1}
            with pytest.raises(ForecastError, match=diagnostic) as error:
                fn(df, h=1, **opts)
            assert error.value.code == "invalid_data"
            assert error.value.context == expected


def test_integer_ds_uint64_no_narrowing_before_validation():
    last = 2**63 - 1
    fc = Forecaster(models={"last": Naive()}, freq=1)
    for dtype in ("UInt64", "uint64", object):
        times = pd.Series([last, last - 1], dtype=dtype)
        df = pd.DataFrame({"unique_id": ["A", "A"], "ds": times, "y": [1, 2]})
        before = df.copy(deep=True)
        result = fc.backtest(df, h=1, windows=1)
        assert result.history["ds"].tolist() == [last]
        assert result.history["cutoff"].tolist() == [last - 1]
        pd.testing.assert_frame_equal(df, before)


def test_candidate_validation_and_execution_order(monkeypatch):
    with pytest.raises(ForecastError, match="unsupported model spec for 'bad'"):
        Forecaster(models={"bad": object(), "ds": Naive()}, freq=1)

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
    with pytest.raises(ForecastError) as error:
        Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1).select(
            df, h=1, windows=1, levels=[80], calibration_windows=2,
        )
    assert calls == [(Naive, 7), (Naive, 5)]
    assert error.value.code == "computation_failed"
    assert error.value.context == dict(entity_id="A", model="last", stage="inner_point", cutoff=4, outer_cutoff=6)
    assert error.value.__cause__.__cause__ is failure


def test_computation_failed_extreme_intervals():
    fc = Forecaster(models={"last": Naive()}, freq=1)
    for y, k, stage, location in [
        ([-1e308, 1e308], None, "native", dict(cutoff=11)),
        ([0., 1e308, -1e308], 2, "absolute_error", dict(cutoff=11, outer_cutoff=12)),
        ([0., 1e308, 1e308], 2, "calibration", dict(cutoff=12)),
    ]:
        df = pd.DataFrame(dict(unique_id="B", ds=np.arange(len(y)) + 10, y=y))
        for policy in ("raise", "ignore"):
            with np.errstate(all=policy):
                before = np.geterr()
                with pytest.raises(ForecastError) as error:
                    fc.forecast(df, h=1, levels=[80], calibration_windows=k)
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
    with pytest.raises(ForecastError) as error:
        Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq="D").backtest(df, h=2, windows=2, step=1)
    assert calls == [(Naive, 2), (SeasonalNaive, 2), (Naive, 3)]
    assert error.value.code == "computation_failed"
    assert error.value.context == dict(entity_id="A", model="last", stage="point", cutoff=np.datetime64("2024-02-29"))


def test_invalid_options_locate_parameter_before_forecasting(monkeypatch):
    df = _two_store_shuffled()
    before = df.copy(deep=True)

    def unexpected(*args, **kwargs):
        pytest.fail("prediction ran before option validation")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", unexpected)
    duration = np.timedelta64(2, "ns")
    fc = Forecaster(models={"last": Naive()}, freq=1)
    for fn in (fc.forecast, fc.backtest, fc.select):
        opts = dict(h=1)
        if fn != fc.forecast:
            opts["windows"] = 1

        def check(parameter, value, **context):
            with pytest.raises(ForecastError) as error:
                fn(df, **(opts | {parameter: value}))
            assert error.value.code == "invalid_option"
            assert error.value.context == {"parameter": parameter, **context}

        check("levels", memoryview(np.array([[80]])))
        check("calibration_windows", 2)
        for levels in ([], [80, 80], [0], [100], [80.5], "80", {80}, np.array([[80]])):
            check("levels", levels)
        opts["levels"] = [80]
        for bad in (True, np.bool_(True), duration, np.timedelta64(2, "D"), np.timedelta64("NaT", "ns")):
            check("h", bad)
            check("levels", [bad])
            check("calibration_windows", bad)
            if fn != fc.forecast:
                check("windows", bad)
                check("step", bad)
    pd.testing.assert_frame_equal(df, before)


def test_numpy_integer_options_match_python_integers():
    df = _two_store_shuffled()

    def run(integer):
        return Forecaster(models={"cycle": SeasonalNaive(integer(2))}, freq=integer(1)).select(
            df, h=integer(1), windows=integer(2), step=integer(1),
            levels=[integer(95), integer(80)], calibration_windows=integer(2),
        )

    expected = run(int)
    actual = run(np.uint64)
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(actual, name), getattr(expected, name))


@pytest.mark.parametrize("method", ["backtest", "select"])
def test_score_failure_single_window(method):
    fc = Forecaster(models={"last": Naive()}, freq=1)
    for y, stage, cause, times in [
        ([-1e308, 1e308], "score_absolute_error", batchforecast_eval.NonFiniteAbsoluteError, dict(cutoff=-1, target=0)),
        ([0., 1e308, 1e308], "score_mae", batchforecast_eval.MAEOverflow, {}),
    ]:
        df = pd.DataFrame(dict(unique_id=17, ds=np.arange(len(y)) - 1, y=y))
        with pytest.raises(ForecastError) as error:
            getattr(fc, method)(df, h=len(y) - 1, windows=1)
        assert error.value.code == "computation_failed"
        ctx = error.value.context
        assert ctx == dict(entity_id=17, model="last", stage=stage, **times)
        assert all(type(ctx[k]) is int for k in times)
        assert isinstance(error.value.__cause__.__cause__, cause)
        if cause is batchforecast_eval.MAEOverflow:
            assert isinstance(error.value.__cause__.__cause__.__cause__, OverflowError)
        assert fc.forecast(df, h=len(y) - 1).candidates["forecast"].tolist() == [1e308] * (len(y) - 1)


def test_score_failure_second_candidate_overlapping_daily_targets(monkeypatch):
    ds = pd.date_range("2024-02-25", periods=6)
    df = pd.DataFrame(dict(unique_id="B", ds=ds, y=[1e308, -1e308] + [1e308] * 4)).iloc[::-1]
    calls = []
    original = batchforecast_baselines.forecast_series

    def observe(y, spec, h):
        calls.append((type(spec), len(y)))
        return original(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", observe)
    with pytest.raises(ForecastError) as error:
        Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq="D").select(
            df, h=2, windows=2, step=1,
        )
    assert calls == [(Naive, 3), (SeasonalNaive, 3), (Naive, 4), (SeasonalNaive, 4)]
    assert error.value.code == "computation_failed"
    assert error.value.context == dict(
        entity_id="B", model="cycle", stage="score_absolute_error",
        cutoff=ds.to_numpy()[2], target=ds.to_numpy()[4],
    )
    assert isinstance(error.value.__cause__.__cause__, batchforecast_eval.NonFiniteAbsoluteError)


def test_score_failure_only_translates_calculation_errors(monkeypatch):
    df = pd.DataFrame(dict(unique_id="B", ds=[1, 2], y=[0., 1.]))
    fc = Forecaster(models={"last": Naive()}, freq=1)

    def fail(*args, **kwargs):
        raise problem

    monkeypatch.setattr(batchforecast_eval, "evaluate_and_select", fail)
    for problem in (ValueError("missing pair"), OverflowError("bad input")):
        with pytest.raises(type(problem)) as error:
            fc.backtest(df, h=1, windows=1)
        assert error.value is problem

    problem = batchforecast_eval.NonFiniteMAE("last")
    with pytest.raises(ForecastError) as error:
        fc.backtest(df, h=1, windows=1)
    assert error.value.context == dict(entity_id="B", model="last", stage="score_mae")
    assert error.value.__cause__.__cause__ is problem


def test_mse_24_to_48_switches_winner_and_keeps_entire_native_path():
    y = [3, 2] + [0] * 22 + [0, 4] + [0] * 22
    df = pd.DataFrame(dict(unique_id="A", ds=range(48), y=y))
    fc = Forecaster(models={"last": Naive(), "mse": SeasonalNaive(24)}, freq=1)
    mae = fc.backtest(df, h=24, windows=1, levels=[90])
    assert mae.scores.selected.tolist() == [True, False]
    res = fc.select(df, h=48, backtest_h=np.int64(24), windows=1, metric="mse", levels=[90])
    bt = fc.backtest(df, h=24, windows=1, metric="mse", levels=[90])
    pd.testing.assert_frame_equal(res.history, bt.history)
    pd.testing.assert_frame_equal(res.scores, bt.scores)
    assert res.scores.columns.tolist() == ["unique_id", "model", "n", "mse", "selected"]
    assert res.scores.mse.tolist() == [16 / 24, 13 / 24]
    assert res.scores.selected.tolist() == [False, True]
    assert res.history[res.history.model == "last"].step.tolist() == list(range(1, 25))
    assert res.forecast.ds.tolist() == list(range(48, 96))
    assert res.forecast.model.tolist() == ["mse"] * 48
    assert res.forecast.forecast.tolist() == y[24:] * 2
    solo = fc.forecast(df, h=48, levels=[90])
    expected = solo.candidates.query("model == 'mse'")[["unique_id", "ds", "forecast", "lower_90", "upper_90", "model"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(res.forecast, expected)


@pytest.mark.parametrize("b,h,required", [(2, 5, 11), (5, 2, 17)])
def test_asymmetric_calibration_visible_history_and_precheck(monkeypatch, b, h, required):
    calls, shapes = [], []
    real_point = batchforecast_baselines.forecast_series
    real_calibrate = core.calibrate_intervals

    def point(y, spec, h):
        calls.append((y.tolist(), h))
        return real_point(y, spec, h)

    def calibrate(points, errors, levels):
        shapes.append((points.shape, errors.shape))
        return real_calibrate(points, errors, levels)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", point)
    monkeypatch.setattr(core, "calibrate_intervals", calibrate)
    y = list(range(required))
    df = pd.DataFrame(dict(unique_id="A", ds=y, y=y))
    short = pd.concat([df, df.iloc[:-1].assign(unique_id="Z")], ignore_index=True)
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=h, backtest_h=b, windows=2, step=1, levels=[90], calibration_windows=2, metric="mse")
    _assert_short_history(lambda: fc.select(short, **opts), "Z", "last", required, required - 1)
    assert not calls
    res = fc.select(df, **opts)
    origins = [(required - b - 1, b), (required - b, b), (required, h)]
    assert calls == [(y[:end], width) for t, width in origins for end in (t, t - 2 * width, t - width)]
    assert shapes == [((width,), (2, width)) for _, width in origins]
    assert len(res.history) == 2 * b
    assert res.scores.n.tolist() == [2 * b]
    assert len(res.forecast) == h


def test_metric_and_backtest_h_validation_and_future_precheck(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("model called before prechecks")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", fail)
    last = (1 << 63) - 2
    df = pd.DataFrame(dict(unique_id=["A", "A", "Z", "Z"], ds=[1, 2, last - 1, last], y=0.))
    fc = Forecaster(models={"last": Naive()}, freq=1)
    opts = dict(h=2, windows=1)
    for fn in (fc.backtest, fc.select):
        for bad in (None, True, [], "MSE", "rmse", np.array(["mae"])):
            _assert_coded_error(lambda: fn(df, metric=bad, **opts), code="invalid_option", expected_context={"parameter": "metric"})
    for bad in (0, -1, True, 1., np.timedelta64(1, "ns")):
        _assert_coded_error(lambda: fc.select(df, backtest_h=bad, **opts), code="invalid_option", expected_context={"parameter": "backtest_h"})
    _assert_coded_error(lambda: fc.select(df, backtest_h=1, **opts), code="time_overflow", expected_context={"entity_id": "Z", "last_time": last})


@pytest.mark.parametrize("y,stage,cause,times", [
    ([0., 1e155], "score_squared_error", batchforecast_eval.NonFiniteSquaredError, dict(cutoff=0, target=1)),
    ([0., 1e154, 1e154], "score_mse", batchforecast_eval.MSEOverflow, {}),
])
def test_mse_score_failure(y, stage, cause, times):
    df = pd.DataFrame(dict(unique_id="A", ds=range(len(y)), y=y))
    with pytest.raises(ForecastError) as exc:
        Forecaster(models={"last": Naive()}, freq=1).select(
            df, h=3, backtest_h=len(y) - 1, windows=1, metric="mse",
        )
    assert exc.value.code == "computation_failed"
    assert exc.value.context == dict(entity_id="A", model="last", stage=stage, **times)
    assert isinstance(exc.value.__cause__.__cause__, cause)


@pytest.mark.parametrize("calibration", [None, 2])
def test_backtest_revision_only_visible_from_next_origin(calibration):
    df = pd.concat([
        pd.DataFrame(dict(unique_id=uid, ds=range(1, 10),
                          y=np.array([2, 4, 7, 1, 8, 3, 5, 9, 0]) + offset))
        for uid, offset in [("B", 100), ("A", 0)]
    ]).sample(frac=1, random_state=19, ignore_index=True)
    fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1)
    opts = dict(h=2, windows=2, step=1, levels=[80], calibration_windows=calibration)
    before = fc.backtest(df, **opts)
    df.loc[(df.unique_id == "A") & (df.ds == 7), "y"] = 50
    after = fc.backtest(df, **opts)

    for result, value in [(before, 5), (after, 50)]:
        early_last = result.history.query("unique_id == 'A' and cutoff == 6 and model == 'last'")
        early_cyc = result.history.query("unique_id == 'A' and cutoff == 6 and model == 'cycle'")
        assert early_last.ds.tolist() == [7, 8]
        assert early_last.y.tolist() == [value, 9]
        assert early_last.forecast.tolist() == [3, 3]
        assert early_cyc.forecast.tolist() == [8, 3]
        late_last = result.history.query("unique_id == 'A' and cutoff == 7 and model == 'last'")
        late_cyc = result.history.query("unique_id == 'A' and cutoff == 7 and model == 'cycle'")
        assert late_last.forecast.tolist() == [value, value]
        assert late_cyc.forecast.tolist() == [3, value]
    control = "unique_id == 'B' or cutoff == 6"
    pd.testing.assert_frame_equal(
        before.history.query(control).drop(columns="y"),
        after.history.query(control).drop(columns="y"), check_exact=True,
    )
    late_last_q = "unique_id == 'A' and cutoff == 7 and model == 'last'"
    old, new = before.history.query(late_last_q), after.history.query(late_last_q)
    assert new.step.tolist() == [1, 2]
    assert (new.upper_80 - new.lower_80).iloc[1] > (old.upper_80 - old.lower_80).iloc[1]


@pytest.mark.parametrize("first", ["season", "last"])
def test_selected_values_when_points_coincide_but_native_bounds_differ(first):
    sales = {"A": [10, 4, 10, 10], "B": [19, 10, 10, 10], "C": [6, 14, 10, 12]}
    df = pd.concat([pd.DataFrame(dict(unique_id=k, ds=range(1, 5), y=v))
                    for k, v in sales.items()]).sample(frac=1, random_state=8)
    models = {"season": SeasonalNaive(2), "last": Naive()}
    if first == "last":
        models = dict(reversed(models.items()))
    result = Forecaster(models=models, freq=1).select(
        df, windows=1, backtest_h=2, h=3, levels=[95, 50],
    )

    expected = {"A": ("season", [10] * 3, 18), "B": ("last", [10] * 3, 27),
                "C": (first, [10, 12, 10] if first == "season" else [12] * 3,
                      10 if first == "season" else 28)}
    rows = []
    for uid, (model, path, variance) in expected.items():
        for step, point in enumerate(path, 1):
            periods = (step + 1) // 2 if model == "season" else step
            w50 = NormalDist().inv_cdf(0.75) * np.sqrt(variance * periods)
            w95 = NormalDist().inv_cdf(0.975) * np.sqrt(variance * periods)
            rows.append((uid, 4 + step, float(point), point - w50, point + w50, point - w95, point + w95, model))
    exp_df = pd.DataFrame(
        rows,
        columns=["unique_id", "ds", "forecast", "lower_50", "upper_50", "lower_95", "upper_95", "model"],
    )
    pd.testing.assert_frame_equal(result.forecast, exp_df, check_exact=False, atol=1e-12, rtol=0)
