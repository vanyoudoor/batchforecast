"""Focused tests for onboarding defaults: bare model lists, unified window defaults, and datasets."""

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
from batchforecast.models import (
    CrostonClassic,
    CrostonSBA,
    Naive,
    SeasonalNaive,
    TSB,
    WindowAverage,
)
from batchforecast.pro import ForecastError, Forecaster, friendly_errors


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
    r_bare = fc.select(df, h=7)
    r_dict = explicit.select(df, h=7)
    for name in ("scores", "history", "candidates", "forecast", "summary"):
        same(getattr(r_bare, name), getattr(r_dict, name))

    fc_int = Forecaster(models=[CrostonClassic(), CrostonSBA(), TSB(0.2, 0.3)], freq=1)
    assert list(fc_int.models) == ["CrostonClassic", "CrostonSBA", "TSB"]

    fc_rev = Forecaster(models=[WindowAverage(14), SeasonalNaive(7), Naive()], freq="D")
    assert list(fc_rev.models) == ["WindowAverage", "SeasonalNaive", "Naive"]
    assert fc_rev.select(df, h=7).scores.model.tolist() == [
        "WindowAverage", "SeasonalNaive", "Naive",
    ] * 2


def test_bare_model_list_does_not_load_or_probe_optional_packages(monkeypatch):
    import types

    proc = _run_python("""
import sys
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import Forecaster
fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
assert "ts_arima" not in sys.modules
assert "ts_ets" not in sys.modules
assert "batchforecast_arima" not in sys.modules
assert "batchforecast_ets" not in sys.modules
assert "batchforecast_models" not in sys.modules
assert list(fc.models) == ["Naive", "SeasonalNaive", "WindowAverage"]
""")
    assert proc.returncode == 0, proc.stderr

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
    assert "installed batchforecast-models package" in str(info.value)

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[fake_ets.AutoETS()], freq=1)
    assert info.value.code == "invalid_option"
    assert "legacy module 'ts_ets'" in str(info.value)

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[other_ets()], freq=1)
    assert info.value.code == "invalid_option"
    assert "installed batchforecast-models package" in str(info.value)


def test_bare_model_list_rejections_and_messages():
    class NaiveFake:
        pass

    FakeNaive = type("Naive", (), {})

    for bad in ([Naive(), Naive()], [SeasonalNaive(7), SeasonalNaive(14)]):
        with pytest.raises(ForecastError) as info:
            Forecaster(models=bad, freq="D")
        assert info.value.code == "invalid_option"
        assert info.value.context["parameter"] == "models"
        msg = str(info.value).lower()
        assert "duplicate" in msg and "alias" in msg

    # Tuple lists are no longer supported.
    for bad in (
        [("last", Naive())],
        [Naive(), ("week", SeasonalNaive(7))],
        [("last", Naive()), SeasonalNaive(7)],
        [("last", Naive()), object()],
    ):
        with pytest.raises(ForecastError) as info:
            Forecaster(models=bad, freq="D")
        assert info.value.code == "invalid_option"
        assert "tuple" in str(info.value).lower()

    for bad in ([], {}, [Naive], [Naive, Naive], [object()], [object(), object()], [NaiveFake()], [FakeNaive()], (("last", Naive()),)):
        with pytest.raises(ForecastError) as info:
            Forecaster(models=bad, freq="D")
        assert info.value.code == "invalid_option"
        assert info.value.context["parameter"] == "models"

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[Naive], freq="D")
    assert "instantiate" in str(info.value).lower()


def test_window_defaults_select_backtest_session_unified():
    df = _panel(56)
    fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")

    # 1. Omit both windows and step -> 4 non-overlapping windows of length h
    sel_short = fc.select(df, h=7)
    sel_full = fc.select(df, h=7, windows=4, step=7, metric="mae", score_unit="point")
    assert (sel_short.windows, sel_short.step, sel_short.overlap) == (4, 7, False)
    assert sel_short.metric == "mae" and sel_short.score_unit == "point"
    for name in ("scores", "history", "candidates", "forecast", "summary"):
        same(getattr(sel_short, name), getattr(sel_full, name))

    bt_short = fc.backtest(df, h=7)
    bt_full = fc.backtest(df, h=7, windows=4, step=7, metric="mae", score_unit="point")
    assert (bt_short.windows, bt_short.step, bt_short.overlap) == (4, 7, False)
    for name in ("scores", "history"):
        same(getattr(bt_short, name), getattr(bt_full, name))

    s_short = fc.session(h=7).update(df)
    assert (s_short.windows, s_short.step, s_short.overlap) == (4, 7, False)
    for name in ("scores", "history", "candidates", "forecast", "summary"):
        same(getattr(s_short, name), getattr(sel_full, name))

    # 2. Omit both with backtest_h != h -> 4 non-overlapping windows of length backtest_h
    sel_bh = fc.select(df, h=7, backtest_h=3)
    sel_bh_full = fc.select(df, h=7, backtest_h=3, windows=4, step=3)
    assert (sel_bh.windows, sel_bh.step, sel_bh.overlap, sel_bh.backtest_h) == (4, 3, False, 3)
    same(sel_bh.scores, sel_bh_full.scores)
    same(sel_bh.forecast, sel_bh_full.forecast)
    s_bh = fc.session(h=7, backtest_h=3).update(df)
    assert (s_bh.windows, s_bh.step, s_bh.overlap) == (4, 3, False)
    same(s_bh.forecast, sel_bh_full.forecast)

    # 3. Omit windows, pass explicit step -> windows=4, step=given
    sel_step = fc.select(df, h=7, step=1)
    sel_step_full = fc.select(df, h=7, windows=4, step=1)
    assert (sel_step.windows, sel_step.step, sel_step.overlap) == (4, 1, True)
    same(sel_step.scores, sel_step_full.scores)
    bt_step = fc.backtest(df, h=7, step=1)
    assert (bt_step.windows, bt_step.step, bt_step.overlap) == (4, 1, True)
    s_step = fc.session(h=7, step=1).update(df)
    assert (s_step.windows, s_step.step, s_step.overlap) == (4, 1, True)

    # 4. Explicit windows with omitted step STILL defaults step to backtest_h (or h)!
    sel_exp_w = fc.select(df, h=7, windows=2)
    sel_exp_w_full = fc.select(df, h=7, windows=2, step=7)
    assert (sel_exp_w.windows, sel_exp_w.step, sel_exp_w.overlap) == (2, 7, False)
    same(sel_exp_w.scores, sel_exp_w_full.scores)

    sel_exp_wb = fc.select(df, h=7, backtest_h=3, windows=2)
    assert (sel_exp_wb.windows, sel_exp_wb.step, sel_exp_wb.overlap) == (2, 3, False)

    bt_exp_w = fc.backtest(df, h=7, windows=2)
    assert (bt_exp_w.windows, bt_exp_w.step, bt_exp_w.overlap) == (2, 7, False)

    s_exp_w = fc.session(h=7, windows=2).update(df)
    assert (s_exp_w.windows, s_exp_w.step, s_exp_w.overlap) == (2, 7, False)

    # 5. Works with score_unit="window_total", expected_ids, expected_cutoff, errors="isolate"
    cutoff = df["ds"].max()
    sel_total = fc.select(
        df, h=7, score_unit="window_total", expected_ids=["A", "B"], expected_cutoff=cutoff,
        errors="isolate",
    )
    sel_total_full = fc.select(
        df, h=7, windows=4, step=7, score_unit="window_total",
        expected_ids=["A", "B"], expected_cutoff=cutoff,
    )
    assert sel_total.status == "ok" and not sel_total.overlap
    same(sel_total.summary, sel_total_full.summary)

    with pytest.raises(ForecastError) as info:
        fc.select(df, h=7, expected_ids=["A", "B", "C"], errors="isolate")
    assert info.value.code == "roster_mismatch"

    bad = df.drop(index=5)
    part = fc.select(bad, h=7, errors="isolate")
    assert part.status == "partial" and part.failures[0].entity_id == "A"


def test_window_defaults_reject_invalid_explicit_values_and_preserve_order():
    df = _panel(56)
    fc = Forecaster(models=[Naive()], freq="D")

    for bad in (None, True, False, 0, -2, 1.5, "4"):
        for method_name in ("backtest", "select", "session"):
            method = getattr(fc, method_name)
            kwargs = {} if method_name == "session" else {"data": df}
            with pytest.raises(ForecastError) as info:
                method(**kwargs, h=7, windows=bad)
            assert info.value.code == "invalid_option" and info.value.context["parameter"] == "windows"

            with pytest.raises(ForecastError) as info:
                method(**kwargs, h=7, step=bad)
            assert info.value.code == "invalid_option" and info.value.context["parameter"] == "step"

    with pytest.raises(ForecastError) as info:
        fc.select(df, h=0, metric="bad")
    assert info.value.context["parameter"] == "h"

    with pytest.raises(ForecastError) as info:
        fc.select(df, h=7, backtest_h=0, metric="bad")
    assert info.value.context["parameter"] == "backtest_h"

    sig = str(inspect.signature(fc.select))
    assert "0x" not in sig and "<default>" in sig


def test_insufficient_history_never_shrinks_and_gives_actionable_hint():
    short = _panel(28)
    fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")

    with pytest.raises(ForecastError) as info:
        fc.select(short, h=7)
    assert info.value.code == "insufficient_history"
    assert info.value.context["required"] == 42
    assert info.value.context["actual"] == 28
    assert "reduce windows" in str(info.value)

    with pytest.raises(SystemExit) as exited:
        with friendly_errors():
            fc.select(short, h=7)
    msg = str(exited.value)
    assert "insufficient_history" in msg
    assert "reduce windows" in msg
    assert "42" in msg and "28" in msg

    with pytest.raises(ForecastError) as info:
        Forecaster(models=[WindowAverage(14)], freq="D").forecast(_panel(10), h=7)
    assert info.value.code == "insufficient_history"
    assert "add more history" in str(info.value)
    assert "reduce windows" not in str(info.value)


def test_friendly_errors_duplicate_and_tuple_models():
    with pytest.raises(SystemExit) as exited:
        with friendly_errors():
            Forecaster(models=[Naive(), Naive()], freq="D")
    assert "duplicate" in str(exited.value).lower()
    assert "alias" in str(exited.value).lower()

    with pytest.raises(SystemExit) as exited:
        with friendly_errors():
            Forecaster(models=[Naive(), ("w", SeasonalNaive(7))], freq="D")
    assert "dict" in str(exited.value).lower()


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
    assert str(sales["unique_id"].dtype) == str(pd.Series(["a"]).dtype)
    assert str(sales["ds"].dtype) == "datetime64[us]"
    assert str(sales["y"].dtype) == "float64"
    assert sorted(sales["unique_id"].unique().tolist()) == ["A", "B", "C"]
    assert (sales.groupby("unique_id").size() == 56).all()
    assert (sales["y"] >= 0).all()

    expected_dates = pd.date_range("2026-01-05", periods=56, freq="D").as_unit("us")
    for uid, group in sales.groupby("unique_id"):
        assert group["ds"].reset_index(drop=True).equals(pd.Series(expected_dates, name="ds")), uid

    fc = Forecaster(models=[Naive(), SeasonalNaive(7), WindowAverage(14)], freq="D")
    r = fc.select(sales, h=7)
    assert r.status == "ok"
    assert r.windows == 4 and r.step == 7 and not r.overlap
    winners = dict(zip(r.summary["unique_id"], r.summary["model"]))
    assert winners == {"A": "WindowAverage", "B": "SeasonalNaive", "C": "Naive"}

    rt = fc.select(sales, h=7, score_unit="window_total")
    winners_t = dict(zip(rt.summary["unique_id"], rt.summary["model"]))
    assert winners_t["B"] == "WindowAverage"

    orig_first = float(sales.loc[0, "y"])
    copied = sales.copy()
    copied.loc[0, "y"] = -999.0
    assert float(sales.loc[0, "y"]) == orig_first


def test_weekly_demo():
    from batchforecast.datasets import weekly_sales

    fc = Forecaster(models=[Naive(), SeasonalNaive(3)], freq="W-MON")
    plan = dict(h=2, windows=2, step=2)
    per_week = fc.select(weekly_sales, **plan)
    total = fc.select(weekly_sales, score_unit="window_total", **plan)
    assert per_week.summary.total.tolist() == [10, 4]
    assert total.summary.total.tolist() == [5, 4]
