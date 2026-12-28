"""Focused tests for onboarding defaults: bare model lists, window defaults, and datasets.sales."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import pandas as pd
from pandas.testing import assert_frame_equal as same
import pytest

import batchforecast as forecast_pkg
from batchforecast import (
    CrostonClassic,
    CrostonSBA,
    ForecastError,
    Forecaster,
    Naive,
    SeasonalNaive,
    TSB,
    WindowAverage,
    backtest,
    friendly_errors,
    select_forecast,
)


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    site = Path(sysconfig.get_path("purelib")).resolve()
    if Path(forecast_pkg.__file__).resolve().is_relative_to(site):
        return subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
    env = os.environ.copy()
    env.pop("PYTHONWARNINGS", None)
    src_paths = [str(Path(forecast_pkg.__file__).resolve().parents[1])]
    for mod_name in ("batchforecast_series_plan", "batchforecast_baselines", "batchforecast_calibration", "batchforecast_eval"):
        mod = sys.modules[mod_name]
        src_paths.append(str(Path(mod.__file__).resolve().parents[1]))
    existing = env.get("PYTHONPATH")
    if existing:
        src_paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(src_paths))
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )


def _panel(days: int = 56) -> pd.DataFrame:
    dates = pd.date_range("2026-01-05", periods=days, freq="D").as_unit("us")
    return pd.concat(
        [
            pd.DataFrame({"unique_id": "A", "ds": dates, "y": [10.0 + (i % 4) for i in range(days)]}),
            pd.DataFrame({"unique_id": "B", "ds": dates, "y": [10.0 + (i % 7) * 2.0 for i in range(days)]}),
        ],
        ignore_index=True,
    )


def test_bare_model_list_autonames_orders_and_snapshots():
    models = [Naive(), SeasonalNaive(7), WindowAverage(14)]
    fc = Forecaster(models=models, freq="D")
    models.clear()

    assert list(fc.models) == ["Naive", "SeasonalNaive", "WindowAverage"]
    assert isinstance(fc.models["Naive"], Naive)
    assert isinstance(fc.models["SeasonalNaive"], SeasonalNaive)
    assert fc.models["SeasonalNaive"].season_length == 7
    assert fc.models["WindowAverage"].window_size == 14

    with pytest.raises(TypeError):
        fc.models["Naive"] = SeasonalNaive(2)

    df = _panel()
    explicit = Forecaster(
        models={"Naive": Naive(), "SeasonalNaive": SeasonalNaive(7), "WindowAverage": WindowAverage(14)},
        freq="D",
    )
    r_bare = fc.select_forecast(df, h=7)
    r_dict = explicit.select_forecast(df, h=7)
    for name in ("scores", "history", "future", "points", "summary"):
        same(getattr(r_bare, name), getattr(r_dict, name))

    # Order determines tie-breaking for identical specs with distinct classes?
    # Check non-negative baseline instances auto-name cleanly too.
    fc_int = Forecaster(models=[CrostonClassic(), CrostonSBA(), TSB(0.2, 0.3)], freq=1)
    assert list(fc_int.models) == ["CrostonClassic", "CrostonSBA", "TSB"]

    # Order preserved for bare list vs reversed list
    fc_rev = Forecaster(models=[WindowAverage(14), SeasonalNaive(7), Naive()], freq="D")
    assert list(fc_rev.models) == ["WindowAverage", "SeasonalNaive", "Naive"]
    assert fc_rev.select_forecast(df, h=7).scores.model.tolist() == [
        "WindowAverage", "SeasonalNaive", "Naive",
    ] * 2


def test_bare_model_list_does_not_load_or_probe_optional_packages(monkeypatch):
    import types

    # Base models must not import optional ts_arima / ts_ets / batchforecast_arima / batchforecast_ets.
    proc = _run_python("""
import sys
from batchforecast import Forecaster, Naive, SeasonalNaive, WindowAverage
fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
assert "ts_arima" not in sys.modules
assert "ts_ets" not in sys.modules
assert "batchforecast_arima" not in sys.modules
assert "batchforecast_ets" not in sys.modules
assert list(fc.models) == ["Naive", "SeasonalNaive", "WindowAverage"]
""")
    assert proc.returncode == 0, proc.stderr

    # Even if same-named third-party/legacy modules are loaded, Forecaster rejects them clearly.
    fake_arima = types.ModuleType("ts_arima")
    fake_arima.AutoARIMA = type("AutoARIMA", (), {"__module__": "ts_arima.models"})
    fake_ets = types.ModuleType("ts_ets")
    fake_ets.AutoETS = type("AutoETS", (), {"__module__": "ts_ets.models"})
    other_arima = type("AutoARIMA", (), {"__module__": "other_pkg.models"})
    other_ets = type("AutoETS", (), {"__module__": "other_pkg.models"})
    monkeypatch.setitem(sys.modules, "ts_arima", fake_arima)
    monkeypatch.setitem(sys.modules, "ts_ets", fake_ets)

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[fake_arima.AutoARIMA()], freq=1)
    assert info.value.code == "invalid_option"
    assert "legacy module 'ts_arima'" in str(info.value)

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[other_arima()], freq=1)
    assert info.value.code == "invalid_option"
    assert "installed batchforecast-arima package" in str(info.value)

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[fake_ets.AutoETS()], freq=1)
    assert info.value.code == "invalid_option"
    assert "legacy module 'ts_ets'" in str(info.value)

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[other_ets()], freq=1)
    assert info.value.code == "invalid_option"
    assert "installed batchforecast-ets package" in str(info.value)


def test_no_legacy_top_level_aliases_when_installed():
    site = Path(sysconfig.get_path("purelib")).resolve()
    if not Path(forecast_pkg.__file__).resolve().is_relative_to(site):
        pytest.skip("runs against installed wheels")
    proc = _run_python("""
import importlib.util
import batchforecast
for old_name in ("forecast", "series_plan", "ts_baselines", "ts_calibration", "ts_eval", "ts_arima", "ts_ets"):
    assert importlib.util.find_spec(old_name) is None, f"unexpected old module {old_name}"
""")
    assert proc.returncode == 0, proc.stderr


def test_bare_model_list_rejections_and_messages():
    class NaiveFake:
        pass

    # Dynamically rename a non-built-in class to "Naive"
    FakeNaive = type("Naive", (), {})

    # Duplicate bare names -> readable hint about explicit aliases
    for bad in ([Naive(), Naive()], [SeasonalNaive(7), SeasonalNaive(14)]):
        with pytest.raises(ForecastError) as info:
            Forecaster(models=bad, freq="D")
        assert info.value.code == "invalid_option"
        assert info.value.context["parameter"] == "models"
        msg = str(info.value).lower()
        assert "duplicate" in msg and "alias" in msg

    # Mixed styles
    for bad in (
        [Naive(), ("week", SeasonalNaive(7))],
        [("last", Naive()), SeasonalNaive(7)],
        [("last", Naive()), object()],
    ):
        with pytest.raises(ForecastError) as info:
            Forecaster(models=bad, freq="D")
        assert info.value.code == "invalid_option"
        assert "mix" in str(info.value).lower()

    # Empty, classes, non-built-in, fake same-named class, tuple wrapper
    for bad in ([], {}, [Naive], [Naive, Naive], [object()], [object(), object()], [NaiveFake()], [FakeNaive()], (("last", Naive()),)):
        with pytest.raises(ForecastError) as info:
            Forecaster(models=bad, freq="D")
        assert info.value.code == "invalid_option"
        assert info.value.context["parameter"] == "models"

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[Naive], freq="D")
    assert "instantiate" in str(info.value).lower()

    # Tuple pair duplicate name message is distinct
    with pytest.raises(ForecastError) as info:
        Forecaster(models=[("a", Naive()), ("a", SeasonalNaive(7))], freq="D")
    assert "duplicate" in str(info.value).lower()


def test_legacy_functions_and_star_import_unchanged():
    df = _panel(20)
    # Legacy functions still reject bare lists
    with pytest.raises(ValueError, match="non-empty dict"):
        select_forecast(df, models=[Naive()], freq="D", h=2, n_windows=1)
    with pytest.raises(ValueError, match="non-empty dict"):
        backtest(df, models=[Naive()], freq="D", h=2, n_windows=1)

    # Star-import namespace must not expose datasets, sales, or Forecaster
    for name in ("Forecaster", "datasets", "sales", "friendly_errors"):
        assert name not in forecast_pkg.__all__


def test_window_defaults_select_backtest_session_match_explicit():
    df = _panel(56)
    fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")

    # 1. Omit both n_windows and step_size -> 4 non-overlapping windows of length h
    sel_short = fc.select_forecast(df, h=7)
    sel_full = fc.select_forecast(df, h=7, n_windows=4, step_size=7, metric="mae", score_unit="point")
    assert (sel_short.n_windows, sel_short.step_size, sel_short.overlap) == (4, 7, False)
    assert sel_short.metric == "mae" and sel_short.score_unit == "point"
    for name in ("scores", "history", "future", "points", "summary"):
        same(getattr(sel_short, name), getattr(sel_full, name))

    bt_short = fc.backtest(df, h=7)
    bt_full = fc.backtest(df, h=7, n_windows=4, step_size=7, metric="mae", score_unit="point")
    assert (bt_short.n_windows, bt_short.step_size, bt_short.overlap) == (4, 7, False)
    for name in ("scores", "history"):
        same(getattr(bt_short, name), getattr(bt_full, name))

    s_short = fc.session(h=7).update(df)
    assert (s_short.n_windows, s_short.step_size, s_short.overlap) == (4, 7, False)
    for name in ("scores", "history", "future", "points", "summary"):
        same(getattr(s_short, name), getattr(sel_full, name))

    # 2. Omit both with backtest_h != h -> 4 non-overlapping windows of length backtest_h
    sel_bh = fc.select_forecast(df, h=7, backtest_h=3)
    sel_bh_full = fc.select_forecast(df, h=7, backtest_h=3, n_windows=4, step_size=3)
    assert (sel_bh.n_windows, sel_bh.step_size, sel_bh.overlap, sel_bh.backtest_h) == (4, 3, False, 3)
    same(sel_bh.scores, sel_bh_full.scores)
    same(sel_bh.points, sel_bh_full.points)
    s_bh = fc.session(h=7, backtest_h=3).update(df)
    assert (s_bh.n_windows, s_bh.step_size, s_bh.overlap) == (4, 3, False)
    same(s_bh.points, sel_bh_full.points)

    # 3. Omit n_windows, pass explicit step_size -> n_windows=4, step_size=given
    sel_step = fc.select_forecast(df, h=7, step_size=1)
    sel_step_full = fc.select_forecast(df, h=7, n_windows=4, step_size=1)
    assert (sel_step.n_windows, sel_step.step_size, sel_step.overlap) == (4, 1, True)
    same(sel_step.scores, sel_step_full.scores)
    bt_step = fc.backtest(df, h=7, step_size=1)
    assert (bt_step.n_windows, bt_step.step_size, bt_step.overlap) == (4, 1, True)
    s_step = fc.session(h=7, step_size=1).update(df)
    assert (s_step.n_windows, s_step.step_size, s_step.overlap) == (4, 1, True)

    # 4. Compatibility: explicit n_windows with omitted step_size -> step_size=1
    sel_compat = fc.select_forecast(df, h=7, n_windows=2)
    sel_compat_full = fc.select_forecast(df, h=7, n_windows=2, step_size=1)
    assert (sel_compat.n_windows, sel_compat.step_size, sel_compat.overlap) == (2, 1, True)
    same(sel_compat.scores, sel_compat_full.scores)
    bt_compat = fc.backtest(df, h=7, n_windows=2)
    assert (bt_compat.n_windows, bt_compat.step_size, bt_compat.overlap) == (2, 1, True)
    s_compat = fc.session(h=7, n_windows=2).update(df)
    assert (s_compat.n_windows, s_compat.step_size, s_compat.overlap) == (2, 1, True)

    # 5. Works with score_unit="window_total", expected_ids, expected_cutoff, errors="isolate"
    cutoff = df["ds"].max()
    sel_total = fc.select_forecast(
        df, h=7, score_unit="window_total", expected_ids=["A", "B"], expected_cutoff=cutoff,
        errors="isolate",
    )
    sel_total_full = fc.select_forecast(
        df, h=7, n_windows=4, step_size=7, score_unit="window_total",
        expected_ids=["A", "B"], expected_cutoff=cutoff,
    )
    assert sel_total.status == "ok" and not sel_total.overlap
    same(sel_total.summary, sel_total_full.summary)

    # 6. Roster mismatch still raises globally with shorthand defaults
    with pytest.raises(ForecastError) as info:
        fc.select_forecast(df, h=7, expected_ids=["A", "B", "C"], errors="isolate")
    assert info.value.code == "roster_mismatch"

    # 7. Isolation still isolates single bad store with shorthand defaults
    bad = df.drop(index=5)
    part = fc.select_forecast(bad, h=7, errors="isolate")
    assert part.status == "partial" and part.failures[0].entity_id == "A"


def test_window_defaults_reject_invalid_explicit_values_and_preserve_order():
    df = _panel(56)
    fc = Forecaster(models=[Naive()], freq="D")

    for bad in (None, True, False, 0, -2, 1.5, "4"):
        for method_name in ("backtest", "select_forecast", "session"):
            method = getattr(fc, method_name)
            kwargs = {} if method_name == "session" else {"df": df}
            with pytest.raises(ForecastError) as info:
                method(**kwargs, h=7, n_windows=bad)
            assert info.value.code == "invalid_option" and info.value.context["parameter"] == "n_windows"

            with pytest.raises(ForecastError) as info:
                method(**kwargs, h=7, step_size=bad)
            assert info.value.code == "invalid_option" and info.value.context["parameter"] == "step_size"

    # Validation order: invalid h or backtest_h wins over invalid metric
    with pytest.raises(ForecastError) as info:
        fc.select_forecast(df, h=0, metric="bad")
    assert info.value.context["parameter"] == "h"

    with pytest.raises(ForecastError) as info:
        fc.select_forecast(df, h=7, backtest_h=0, metric="bad")
    assert info.value.context["parameter"] == "backtest_h"

    # help() / inspect.signature should not display raw object address
    sig = str(inspect.signature(fc.select_forecast))
    assert "0x" not in sig and "<default>" in sig


def test_insufficient_history_never_shrinks_and_gives_actionable_hint():
    short = _panel(28)
    fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")

    with pytest.raises(ForecastError) as info:
        fc.select_forecast(short, h=7)
    assert info.value.code == "insufficient_history"
    assert info.value.context["required"] == 42
    assert info.value.context["actual"] == 28
    assert "reduce n_windows" in str(info.value)

    with pytest.raises(SystemExit) as exited:
        with friendly_errors():
            fc.select_forecast(short, h=7)
    msg = str(exited.value)
    assert "insufficient_history" in msg
    assert "reduce n_windows" in msg
    assert "42" in msg and "28" in msg

    # forecast() has no windows: advice says add more history, not reduce n_windows
    with pytest.raises(ForecastError) as info:
        Forecaster(models=[WindowAverage(14)], freq="D").forecast(_panel(10), h=7)
    assert info.value.code == "insufficient_history"
    assert "add more history" in str(info.value)
    assert "reduce n_windows" not in str(info.value)


def test_friendly_errors_duplicate_and_mixed_models():
    with pytest.raises(SystemExit) as exited:
        with friendly_errors():
            Forecaster(models=[Naive(), Naive()], freq="D")
    assert "duplicate" in str(exited.value).lower()
    assert "alias" in str(exited.value).lower()

    with pytest.raises(SystemExit) as exited:
        with friendly_errors():
            Forecaster(models=[Naive(), ("w", SeasonalNaive(7))], freq="D")
    assert "mix" in str(exited.value).lower()


def test_datasets_sales_does_not_pollute_top_level_and_has_distinct_winners():
    proc = _run_python("""
import sys
import batchforecast
assert "batchforecast.datasets" not in sys.modules
assert not hasattr(batchforecast, "datasets")
assert not hasattr(batchforecast, "sales")
assert "datasets" not in batchforecast.__all__
assert "sales" not in batchforecast.__all__
from batchforecast.datasets import sales
assert len(sales) == 168
assert list(sales.columns) == ["unique_id", "ds", "y"]
""")
    assert proc.returncode == 0, proc.stderr

    from batchforecast.datasets import sales

    assert list(sales.columns) == ["unique_id", "ds", "y"]
    assert str(sales["unique_id"].dtype) == "str"
    assert str(sales["ds"].dtype) == "datetime64[us]"
    assert str(sales["y"].dtype) == "float64"
    assert sorted(sales["unique_id"].unique().tolist()) == ["A", "B", "C"]
    assert (sales.groupby("unique_id").size() == 56).all()
    assert (sales["y"] >= 0).all()

    # Consecutive daily dates per store, no duplicates or missing days
    expected_dates = pd.date_range("2026-01-05", periods=56, freq="D").as_unit("us")
    for uid, group in sales.groupby("unique_id"):
        assert group["ds"].reset_index(drop=True).equals(pd.Series(expected_dates, name="ds")), uid

    # Default onboarding flow yields at least two (actually three) distinct winners
    fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
    r = fc.select_forecast(sales, h=7)
    assert r.status == "ok"
    assert r.n_windows == 4 and r.step_size == 7 and not r.overlap
    winners = dict(zip(r.summary["unique_id"], r.summary["model"]))
    assert len(set(winners.values())) >= 2
    assert winners == {"A": "WindowAverage", "B": "SeasonalNaive", "C": "Naive"}

    # window_total mode also has distinct winners and flips B
    rt = fc.select_forecast(sales, h=7, score_unit="window_total")
    winners_t = dict(zip(rt.summary["unique_id"], rt.summary["model"]))
    assert len(set(winners_t.values())) >= 2
    assert winners_t["B"] == "WindowAverage"

    # Mutating a copy does not change the built-in sales table
    orig_first = float(sales.loc[0, "y"])
    copied = sales.copy()
    copied.loc[0, "y"] = -999.0
    assert float(sales.loc[0, "y"]) == orig_first


def test_weekly_demo():
    from batchforecast.datasets import weekly_sales

    fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
    plan = dict(h=2, n_windows=2, step_size=2)
    per_week = fc.select_forecast(weekly_sales, **plan)
    total = fc.select_forecast(weekly_sales, score_unit="window_total", **plan)
    assert per_week.summary.total.tolist() == [10, 4]
    assert total.summary.total.tolist() == [5, 4]
