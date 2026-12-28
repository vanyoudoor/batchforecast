"""Contract tests for the split API: top-level forecast, pro, models, and removed legacy names."""

from __future__ import annotations

from importlib.util import find_spec
import inspect
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import batchforecast as bf
from batchforecast.datasets import sales, weekly_sales
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import (
    CacheReport,
    CalibrationMeta,
    EntityFailure,
    Evaluation,
    ForecastError,
    Forecaster,
    LevelRank,
    Prediction,
    Selection,
    friendly_errors,
)

HAS_ETS = find_spec("batchforecast_ets") is not None
HAS_ARIMA = find_spec("batchforecast_arima") is not None
HAS_BOTH = HAS_ETS and HAS_ARIMA


def _make_panel(freq: str | int, periods: int, *, ids=("A", "B")) -> pd.DataFrame:
    if freq == 1 or freq == "1":
        ds = np.arange(1, periods + 1, dtype=np.int64)
    else:
        ds = pd.date_range("2025-01-06", periods=periods, freq=freq).as_unit("us")
    frames = []
    for offset, uid in enumerate(ids):
        y = np.array([10.0 + offset * 5.0 + (i % 7) * 2.0 + 0.1 * i for i in range(periods)], dtype=np.float64)
        frames.append(pd.DataFrame({"unique_id": [uid] * periods, "ds": ds, "y": y}))
    return pd.concat(frames, ignore_index=True)


def test_top_level_and_pro_exports_and_removed_legacy_api():
    assert bf.__all__ == ["forecast"]
    assert list(inspect.signature(bf.forecast).parameters) == ["data", "h", "freq", "levels", "mode"]
    sig = inspect.signature(bf.forecast)
    assert sig.parameters["h"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["freq"].default == "D"
    assert sig.parameters["levels"].default is None
    assert sig.parameters["mode"].default == "fast"

    # Legacy symbols must not exist on top-level batchforecast.
    for old in (
        "backtest",
        "select_forecast",
        "select_forecast_batch",
        "SelectForecastSession",
        "Forecaster",
        "ForecastError",
        "friendly_errors",
        "Prediction",
        "Evaluation",
        "Selection",
        "ForecastResult",
        "BacktestResult",
        "SelectForecastResult",
        "SelectForecastBatchResult",
        "EntityFailure",
        "InvalidDataError",
        "Naive",
        "SeasonalNaive",
        "WindowAverage",
        "CrostonClassic",
        "CrostonSBA",
        "TSB",
        "AutoETS",
        "AutoARIMA",
        "sales",
    ):
        assert not hasattr(bf, old), f"legacy attribute {old!r} leaked on batchforecast"

    # Fresh process: bare `import batchforecast` does not bind `datasets` or `sales`.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import batchforecast as bf; "
                "assert bf.__all__ == ['forecast']; "
                "assert not hasattr(bf, 'datasets'); "
                "assert not hasattr(bf, 'sales')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    # Legacy batchforecast.api module must not exist.
    with pytest.raises(ModuleNotFoundError):
        __import__("batchforecast.api")

    # Forecaster has no read_csv or select_forecast.
    assert not hasattr(Forecaster, "read_csv")
    assert not hasattr(Forecaster, "select_forecast")

    # Result objects expose no duplicate aliases or to_frame().
    df = _make_panel(1, 20)
    fc = Forecaster(models=[Naive(), SeasonalNaive(2)], freq=1)
    pred = fc.forecast(df, h=2, levels=[80])
    bt = fc.backtest(df, h=2, windows=2, levels=[80])
    sel = fc.select(df, h=2, windows=2, levels=[80])
    for obj in (pred, bt, sel):
        for banned in ("points", "intervals", "future", "future_intervals", "history_intervals", "selected", "selected_intervals", "to_frame"):
            assert not hasattr(obj, banned), f"{type(obj).__name__} leaked {banned!r}"

    # pro exports expected symbols.
    for sym in (CacheReport, CalibrationMeta, EntityFailure, Evaluation, ForecastError, Forecaster, LevelRank, Prediction, Selection, friendly_errors):
        assert sym is not None


def test_fast_mode_never_probes_optional_packages(tmp_path):
    csv_path = tmp_path / "daily.csv"
    sales.assign(ds=sales["ds"].dt.strftime("%Y-%m-%d")).to_csv(csv_path, index=False)
    code = f"""
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("batchforecast_ets", "batchforecast_arima"):
            raise AssertionError("Optional package probed: " + fullname)
sys.meta_path.insert(0, Guard())
import batchforecast as bf
out = bf.forecast({str(csv_path)!r}, h=7, levels=[90])
assert list(out.columns) == ["unique_id", "ds", "forecast", "lower_90", "upper_90", "model"]
assert len(out) == 21
assert "batchforecast_ets" not in sys.modules
assert "batchforecast_arima" not in sys.modules
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


@pytest.mark.parametrize(
    "freq,periods,h,expected_models",
    [
        ("D", 56, 7, [Naive(), SeasonalNaive(7)]),
        ("h", 60, 4, [Naive(), SeasonalNaive(24)]),
        ("ME", 32, 3, [Naive(), SeasonalNaive(12)]),
        ("W-MON", 20, 2, [Naive()]),
        (1, 20, 2, [Naive()]),
        ("1", 20, 2, [Naive()]),
    ],
)
@pytest.mark.parametrize("levels", [None, [90, 80]])
def test_top_level_fast_matches_pro_for_all_freqs_and_inputs(tmp_path, freq, periods, h, expected_models, levels):
    df = _make_panel(freq, periods)
    csv_path = tmp_path / f"panel_{freq}.csv"
    if freq in (1, "1"):
        df.to_csv(csv_path, index=False)
    else:
        df.assign(ds=df["ds"].dt.strftime("%Y-%m-%dT%H:%M:%S")).to_csv(csv_path, index=False)

    out_df = bf.forecast(df, h=h, freq=freq, levels=levels, mode="fast")
    out_csv = bf.forecast(csv_path, h=h, freq=freq, levels=levels, mode="fast")
    pro = Forecaster(models=expected_models, freq=freq).select(df, h=h, levels=levels).forecast

    pd.testing.assert_frame_equal(out_df, pro, check_exact=True)
    pd.testing.assert_frame_equal(out_csv, pro, check_exact=True)

    if levels is None:
        assert list(out_df.columns) == ["unique_id", "ds", "forecast", "model"]
    else:
        assert list(out_df.columns) == ["unique_id", "ds", "forecast", "lower_80", "upper_80", "lower_90", "upper_90", "model"]


def test_top_level_csv_preserves_leading_zeros_and_na(tmp_path):
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    lines = ["unique_id,ds,y"]
    for uid, base in (("001", 10.0), ("01", 20.0), ("NA", 30.0)):
        for i, dt in enumerate(dates):
            lines.append(f"{uid},{dt.strftime('%Y-%m-%d')},{base + (i % 7)}")
    path = tmp_path / "ids.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = bf.forecast(path, h=7, levels=[80])
    assert out["unique_id"].unique().tolist() == ["001", "01", "NA"]
    assert len(out) == 21
    assert str(out["unique_id"].dtype) == str(pd.Series(["a"]).dtype)


def test_top_level_rejects_bad_mode_and_short_history():
    with pytest.raises(ForecastError) as err:
        bf.forecast(sales, h=7, mode="slow")
    assert err.value.code == "invalid_option" and err.value.context["parameter"] == "mode"

    # Default weekly_sales has only 7 weeks; h=2 requires 4*2 + 1 = 9 weeks.
    with pytest.raises(ForecastError) as err:
        bf.forecast(weekly_sales, h=2, freq="W-MON")
    assert err.value.code == "insufficient_history"
    assert err.value.context["required"] == 9 and err.value.context["actual"] == 7

    # Any bad entity rejects the entire batch.
    bad = sales.drop(index=10)
    with pytest.raises(ForecastError) as err:
        bf.forecast(bad, h=7)
    assert err.value.code == "missing_time" and err.value.context["entity_id"] == "A"


def test_accurate_mode_dependency_matrix():
    if HAS_BOTH:
        from batchforecast.models import AutoARIMA, AutoETS

        out = bf.forecast(sales, h=7, freq="D", levels=[90], mode="accurate")
        pro = Forecaster(
            models=[Naive(), SeasonalNaive(7), AutoETS(7), AutoARIMA(7)],
            freq="D",
        ).select(sales, h=7, levels=[90]).forecast
        pd.testing.assert_frame_equal(out, pro, check_exact=True)

        # Weekly (no preset seasonal period) uses [Naive(), AutoETS(1), AutoARIMA(1)].
        wdf = _make_panel("W-MON", 24)
        w_out = bf.forecast(wdf, h=2, freq="W-MON", levels=[80], mode="accurate")
        w_pro = Forecaster(
            models=[Naive(), AutoETS(1), AutoARIMA(1)],
            freq="W-MON",
        ).select(wdf, h=2, levels=[80]).forecast
        pd.testing.assert_frame_equal(w_out, w_pro, check_exact=True)
    else:
        with pytest.raises(ImportError) as err:
            bf.forecast(sales, h=7, freq="D", mode="accurate")
        msg = str(err.value)
        if not HAS_ETS:
            assert "batchforecast-ets" in msg
        if not HAS_ARIMA:
            assert "batchforecast-arima" in msg
        if not HAS_ETS and not HAS_ARIMA:
            assert "batchforecast[ets,arima]" in msg
        elif not HAS_ETS:
            assert "batchforecast[ets]" in msg
        else:
            assert "batchforecast[arima]" in msg


def test_calibration_does_not_hide_unrelated_value_errors(monkeypatch):
    import batchforecast._core as core

    def broken(*args):
        raise ValueError("non-finite input from an unexpected internal defect")

    monkeypatch.setattr(core, "calibrate_intervals", broken)
    fc = Forecaster(models=[Naive()], freq="D")
    for policy in ("raise", "isolate"):
        with pytest.raises(ValueError, match="unexpected internal defect"):
            fc.select(sales, h=7, levels=[80], calibration_windows=2, errors=policy)
