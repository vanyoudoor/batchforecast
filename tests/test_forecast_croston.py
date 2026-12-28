import numpy as np
import pandas as pd
import pytest

from batchforecast.models import CrostonClassic, Naive, SeasonalNaive
from batchforecast.pro import ForecastError, Forecaster
import batchforecast_baselines


def _make_intermittent_panel() -> pd.DataFrame:
    rows = [
        ("I", [0, 0, 5, 0, 0, 5, 0, 0]),
        ("S", [2, 8, 2, 8, 2, 8, 2, 8]),
        ("Z", [0, 0, 0, 0, 0, 0, 0, 0]),
    ]
    df = pd.concat(
        [pd.DataFrame({"unique_id": uid, "ds": range(1, len(y) + 1), "y": y}) for uid, y in rows],
        ignore_index=True,
    )
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


def test_croston_native_intervals_rejected_globally_across_all_entries(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when native intervals are requested for CrostonClassic")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", unexpected)

    bad_df = pd.DataFrame({"bad": [1]})
    fc = Forecaster(models={"last": Naive(), "c1": CrostonClassic(), "c2": CrostonClassic()}, freq=1)

    for fn in (
        lambda: fc.forecast(bad_df, h=2, levels=[80]),
        lambda: fc.backtest(bad_df, h=2, windows=1, levels=[80]),
        lambda: fc.select(bad_df, h=2, windows=1, levels=[80]),
        lambda: fc.select(bad_df, h=2, windows=1, levels=[80], errors="isolate"),
        lambda: fc.session(h=2, windows=1, levels=[90, 80]),
    ):
        with pytest.raises(ForecastError) as error:
            fn()
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "levels", "model": "c1"}


def test_negative_sales_old_models_unchanged_and_global_invalid_preserved():
    df = pd.DataFrame({"unique_id": ["A"] * 6, "ds": range(1, 7), "y": [-1, 2, -3, 4, -5, 6]})
    res = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(2)}, freq=1).select(
        df, h=2, windows=1, levels=[80],
    )
    assert res.forecast["model"].tolist() == ["cycle", "cycle"]
    assert res.forecast["forecast"].tolist() == [-5.0, 6.0]

    df_nan = df.copy()
    df_nan.loc[5, "y"] = np.nan
    with pytest.raises(ForecastError) as error:
        Forecaster(models={"croston": CrostonClassic()}, freq=1).select(df_nan, h=2, windows=1)
    assert error.value.code == "invalid_data"
    assert error.value.context == {"field": "y", "position": 5}


def test_negative_sales_rejected_before_fit_including_backtest_final_and_inner(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when negative observation fails precheck")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", unexpected)

    models = {"last": Naive(), "c1": CrostonClassic(), "c2": CrostonClassic()}

    df_final = pd.DataFrame({
        "unique_id": ["A"] * 6 + ["B"] * 6,
        "ds": list(range(1, 7)) * 2,
        "y": [0, 2, 0, 1, 0, 3, 0, 2, 0, 1, 0, -1],
    }).iloc[::-1]
    with pytest.raises(ForecastError) as error:
        Forecaster(models=models, freq=1).backtest(df_final, h=2, windows=1)
    assert error.value.code == "negative_observation"
    assert error.value.context == {"entity_id": "B", "model": "c1", "time": 6}
    assert type(error.value.context["time"]) is int

    dates = pd.date_range("2025-01-01", periods=10, freq="D", unit="s")
    y = [0.0, 2.0, 0.0, -0.5, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0]
    df_inner = pd.DataFrame({"unique_id": "D1", "ds": dates, "y": y}).iloc[::-1]
    fc_d = Forecaster(models=models, freq="D")
    for fn in (
        lambda: fc_d.forecast(df_inner, h=2, levels=[80], calibration_windows=2),
        lambda: fc_d.backtest(df_inner, h=2, windows=1, levels=[80], calibration_windows=2),
        lambda: fc_d.select(df_inner, h=2, windows=1, levels=[80], calibration_windows=2),
    ):
        with pytest.raises(ForecastError) as error:
            fn()
        assert error.value.code == "negative_observation"
        assert error.value.context == {
            "entity_id": "D1", "model": "c1", "time": np.datetime64("2025-01-04", "s"),
        }


def test_croston_mixed_selection_calibrated_intervals_and_winner_source(monkeypatch):
    native_called = []
    point_calls = []
    real_point = batchforecast_baselines.forecast_series
    real_native = batchforecast_baselines.forecast_with_intervals

    def track_point(y, spec, h):
        point_calls.append((type(spec).__name__, len(y), h))
        return real_point(y, spec, h)

    def track_native(*args, **kwargs):
        native_called.append(True)
        return real_native(*args, **kwargs)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", track_point)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", track_native)

    df = _make_intermittent_panel()
    models = {"croston": CrostonClassic(), "last": Naive(), "cycle": SeasonalNaive(2)}
    res = Forecaster(models=models, freq=1).select(
        df, h=2, backtest_h=2, windows=1, step=1,
        levels=[90, 80], calibration_windows=2, metric="mae",
    )
    assert not native_called
    assert len(point_calls) > 0

    winners = res.scores.loc[res.scores["selected"]].set_index("unique_id")["model"].to_dict()
    assert winners == {"I": "croston", "S": "cycle", "Z": "croston"}

    i_fc = res.forecast.loc[res.forecast["unique_id"] == "I"].reset_index(drop=True)
    assert i_fc["model"].tolist() == ["croston", "croston"]
    np.testing.assert_allclose(i_fc["forecast"].to_numpy(), [5.0 / 3.0, 5.0 / 3.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(i_fc["lower_80"].to_numpy(), [0.0, -5.0 / 3.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(i_fc["upper_80"].to_numpy(), [10.0 / 3.0, 5.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(i_fc["lower_90"].to_numpy(), [0.0, -5.0 / 3.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(i_fc["upper_90"].to_numpy(), [10.0 / 3.0, 5.0], rtol=0, atol=1e-15)

    z_fc = res.forecast.loc[res.forecast["unique_id"] == "Z"]
    assert z_fc["forecast"].tolist() == [0.0, 0.0]
    assert not np.signbit(z_fc["forecast"].to_numpy()).any()

    for uid, winner in winners.items():
        chosen = res.forecast.loc[res.forecast["unique_id"] == uid].reset_index(drop=True)
        cand = res.candidates.loc[
            (res.candidates["unique_id"] == uid) & (res.candidates["model"] == winner)
        ].reset_index(drop=True)
        expected = cand[["unique_id", "ds", "forecast", "lower_80", "upper_80", "lower_90", "upper_90", "model"]]
        pd.testing.assert_frame_equal(chosen, expected, check_exact=True)


def test_croston_batch_isolation_repair_and_session_reuse(monkeypatch):
    calls = []
    real_point = batchforecast_baselines.forecast_series

    def track(y, spec, h):
        calls.append((type(spec).__name__, len(y)))
        return real_point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", track)

    base = _make_intermittent_panel()
    base["y"] = base["y"].astype(float)
    base.loc[(base["unique_id"] == "Z") & (base["ds"] == 2), "y"] = -0.0

    fc = Forecaster(models={"last": Naive(), "croston": CrostonClassic()}, freq=1)
    opts = dict(h=2, windows=1, levels=[80], calibration_windows=2)
    session = fc.session(**opts)

    b1 = session.update(base)
    assert b1.failures == () and set(b1.forecast["unique_id"]) == {"I", "S", "Z"}
    assert len(calls) > 0

    calls.clear()
    broken = base.copy()
    broken.loc[(broken["unique_id"] == "S") & (broken["ds"] == 5), "y"] = -2.0
    b2 = session.update(broken)
    assert calls == []
    fail, = b2.failures
    assert (fail.entity_id, fail.stage, fail.code) == ("S", "history", "negative_observation")
    assert fail.context == {"entity_id": "S", "model": "croston", "time": 5}
    assert set(b2.forecast["unique_id"]) == {"I", "Z"}

    cold_iz = fc.select(broken.loc[broken["unique_id"].isin(["I", "Z"])], **opts)
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(b2, name), getattr(cold_iz, name), check_exact=True)

    calls.clear()
    b3 = session.update(base)
    assert b3.failures == () and len(calls) == 12
    cold_all = fc.select(base, **opts)
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(b3, name), getattr(cold_all, name), check_exact=True)

    calls.clear()
    b4 = session.update(base.iloc[::-1])
    assert calls == [] and b4.failures == ()

    all_neg = base.copy()
    all_neg["y"] = -1.0
    b5 = session.update(all_neg)
    assert b5.status == "failed"
    assert [f.entity_id for f in b5.failures] == ["I", "S", "Z"]
    calls.clear()
    session.update(base)
    assert len(calls) == 36
