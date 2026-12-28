from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from batchforecast import (
    CrostonClassic,
    InvalidDataError,
    Naive,
    SeasonalNaive,
    SelectForecastResult,
    SelectForecastSession,
    backtest,
    forecast,
    select_forecast,
    select_forecast_batch,
)
import batchforecast_baselines


def _make_intermittent_panel() -> pd.DataFrame:
    # Store "I": intermittent non-negative series where CrostonClassic beats Naive.
    # Store "S": alternating 2/8 where SeasonalNaive(2) achieves MAE 0.
    # Store "Z": all zeros (CrostonClassic forecasts 0.0, ties Naive -> dict order wins).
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

    # Even with an empty/malformed DataFrame, option rejection runs before input checks and fitting.
    bad_df = pd.DataFrame({"bad": [1]})
    models = {"last": Naive(), "c1": CrostonClassic(), "c2": CrostonClassic()}

    for entry in (forecast, backtest, select_forecast, select_forecast_batch):
        opts = dict(models=models, freq=1, h=2, levels=[80])
        if entry is not forecast:
            opts["n_windows"] = 1
        with pytest.raises(ValueError) as error:
            entry(bad_df, **opts)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "levels", "model": "c1"}

    with pytest.raises(ValueError) as error:
        SelectForecastSession(models=models, freq=1, h=2, n_windows=1, levels=[90, 80])
    assert error.value.code == "invalid_option"
    assert error.value.context == {"parameter": "levels", "model": "c1"}


def test_negative_sales_old_models_unchanged_and_global_invalid_preserved():
    df = pd.DataFrame({"unique_id": ["A"] * 6, "ds": range(1, 7), "y": [-1, 2, -3, 4, -5, 6]})
    # Legacy baselines continue to accept negative values unchanged.
    res = select_forecast(
        df, models={"last": Naive(), "cycle": SeasonalNaive(2)},
        freq=1, h=2, n_windows=1, levels=[80],
    )
    # Cycle beats Naive on [-1, 2, -3, 4] -> [-5, 6] (MAE 2.0 vs 5.5).
    assert res.selected["model"].tolist() == ["cycle", "cycle"]
    assert res.selected["y_hat"].tolist() == [-5.0, 6.0]

    # Global invalid input (e.g. NaN) still raises InvalidDataError even when CrostonClassic is present.
    df_nan = df.copy()
    df_nan.loc[5, "y"] = np.nan
    with pytest.raises(InvalidDataError) as error:
        select_forecast(df_nan, models={"croston": CrostonClassic()}, freq=1, h=2, n_windows=1)
    assert error.value.code == "invalid_data"
    assert error.value.context == {"field": "y", "position": 5}


def test_negative_sales_rejected_before_fit_including_backtest_final_and_inner(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when negative observation fails precheck")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", unexpected)

    models = {"last": Naive(), "c1": CrostonClassic(), "c2": CrostonClassic()}

    # 1) Final period only serves as backtest target actual (not in training prefix).
    df_final = pd.DataFrame({
        "unique_id": ["A"] * 6 + ["B"] * 6,
        "ds": list(range(1, 7)) * 2,
        "y": [0, 2, 0, 1, 0, 3, 0, 2, 0, 1, 0, -1],
    }).iloc[::-1]
    with pytest.raises(ValueError) as error:
        backtest(df_final, models=models, freq=1, h=2, n_windows=1)
    assert error.value.code == "negative_observation"
    assert error.value.context == {"entity_id": "B", "model": "c1", "time": 6}
    assert type(error.value.context["time"]) is int

    # 2) Negative value inside an inner calibration window (daily freq preserves unit).
    dates = pd.date_range("2025-01-01", periods=10, freq="D", unit="s")
    y = [0.0, 2.0, 0.0, -0.5, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0]
    df_inner = pd.DataFrame({"unique_id": "D1", "ds": dates, "y": y}).iloc[::-1]
    for entry in (forecast, backtest, select_forecast):
        opts = dict(models=models, freq="D", h=2, levels=[80], calibration_windows=2)
        if entry is not forecast:
            opts["n_windows"] = 1
        with pytest.raises(ValueError) as error:
            entry(df_inner, **opts)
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
    models = {
        "croston": CrostonClassic(),
        "last": Naive(),
        "cycle": SeasonalNaive(2),
    }
    res = select_forecast(
        df, models=models, freq=1, h=2, backtest_h=2, n_windows=1, step_size=1,
        levels=[90, 80], calibration_windows=2, metric="mae",
    )
    assert not native_called
    assert len(point_calls) > 0

    winners = (
        res.scores.loc[res.scores["selected"]]
        .set_index("unique_id")["model"]
        .to_dict()
    )
    # I: at cutoff=6, [0,0,5,0,0,5] -> CrostonClassic predicts (0.1*5+0.9*5)/(0.1*3+0.9*3)=5/3;
    #    targets [0, 0] -> MAE 5/3 < Naive (5.0) and SeasonalNaive(2) (2.5).
    # S: SeasonalNaive(2) achieves MAE 0.0.
    # Z: all zeros -> CrostonClassic, Naive, SeasonalNaive all MAE 0.0 -> dict first ("croston") wins.
    assert winners == {"I": "croston", "S": "cycle", "Z": "croston"}

    # Hand-check I future point forecast on [0,0,5,0,0,5,0,0]: trailing zeros do not update -> 5/3.
    i_selected = res.selected.loc[res.selected["unique_id"] == "I"]
    assert i_selected["model"].tolist() == ["croston", "croston"]
    np.testing.assert_allclose(i_selected["y_hat"].to_numpy(), [5.0 / 3.0, 5.0 / 3.0], rtol=0, atol=1e-15)

    # Hand-check I calibrated intervals (K=2, inner windows [0:4]->[4:6] and [0:6]->[6:8]):
    # step 1 abs_errors=[5/3, 5/3] -> r=5/3; step 2 abs_errors=[10/3, 5/3] -> r=10/3.
    i_iv = res.selected_intervals.loc[res.selected_intervals["unique_id"] == "I"].reset_index(drop=True)
    assert i_iv["level"].tolist() == [80, 90, 80, 90]
    np.testing.assert_allclose(i_iv["lower"].to_numpy(), [0.0, 0.0, -5.0 / 3.0, -5.0 / 3.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(i_iv["upper"].to_numpy(), [10.0 / 3.0, 10.0 / 3.0, 5.0, 5.0], rtol=0, atol=1e-15)

    # All-zero store Z forecasts positive 0.0.
    z_selected = res.selected.loc[res.selected["unique_id"] == "Z"]
    assert z_selected["y_hat"].tolist() == [0.0, 0.0]
    assert not np.signbit(z_selected["y_hat"].to_numpy()).any()

    # Entire point path and calibrated intervals come from the exact same winning model.
    for uid, winner in winners.items():
        pts = res.selected.loc[res.selected["unique_id"] == uid]
        np.testing.assert_array_equal(
            pts["y_hat"].to_numpy(),
            res.future.loc[res.future["unique_id"] == uid, winner].to_numpy(),
        )
        sel_iv = res.selected_intervals.loc[res.selected_intervals["unique_id"] == uid].reset_index(drop=True)
        fut_iv = res.future_intervals.loc[
            (res.future_intervals["unique_id"] == uid) & (res.future_intervals["model"] == winner)
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(sel_iv, fut_iv, check_exact=True)


def test_croston_batch_isolation_repair_and_session_reuse(monkeypatch):
    calls = []
    real_point = batchforecast_baselines.forecast_series

    def track(y, spec, h):
        calls.append((type(spec).__name__, len(y)))
        return real_point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", track)

    base = _make_intermittent_panel()
    # Mark store Z with -0.0 in one cell (allowed as non-negative).
    base["y"] = base["y"].astype(float)
    base.loc[(base["unique_id"] == "Z") & (base["ds"] == 2), "y"] = -0.0

    opts = dict(
        models={"last": Naive(), "croston": CrostonClassic()},
        freq=1, h=2, n_windows=1, levels=[80], calibration_windows=2,
    )
    session = SelectForecastSession(**opts)

    # Batch 1: all three succeed.
    b1 = session.update(base)
    assert b1.failures == ()
    assert b1.success is not None
    assert set(b1.success.selected["unique_id"]) == {"I", "S", "Z"}
    assert len(calls) > 0

    # Batch 2: store S becomes negative at ds=5 -> isolated; I and Z hit cache (0 model calls).
    calls.clear()
    broken = base.copy()
    broken.loc[(broken["unique_id"] == "S") & (broken["ds"] == 5), "y"] = -2.0
    b2 = session.update(broken)
    assert calls == []
    assert len(b2.failures) == 1
    fail = b2.failures[0]
    assert (fail.entity_id, fail.stage, fail.code) == ("S", "history", "negative_observation")
    assert fail.context == {"entity_id": "S", "model": "croston", "time": 5}
    assert b2.success is not None
    assert set(b2.success.selected["unique_id"]) == {"I", "Z"}

    # Compare b2.success against cold strict run on I and Z.
    cold_iz = select_forecast(broken.loc[broken["unique_id"].isin(["I", "Z"])], **opts)
    for field in fields(SelectForecastResult):
        pd.testing.assert_frame_equal(
            getattr(b2.success, field.name), getattr(cold_iz, field.name), check_exact=True,
        )

    # Compare isolated batch call directly against session b2.
    iso_b2 = select_forecast_batch(broken, **opts)
    assert iso_b2.failures == b2.failures
    for field in fields(SelectForecastResult):
        pd.testing.assert_frame_equal(
            getattr(iso_b2.success, field.name), getattr(b2.success, field.name), check_exact=True,
        )

    # Batch 3: repair S back to original; only S recomputes (12 point calls = 2 models * 2 origins * 3 points).
    calls.clear()
    b3 = session.update(base)
    assert b3.failures == ()
    assert len(calls) == 12
    cold_all = select_forecast(base, **opts)
    for field in fields(SelectForecastResult):
        pd.testing.assert_frame_equal(
            getattr(b3.success, field.name), getattr(cold_all, field.name), check_exact=True,
        )

    # Batch 4: unchanged shuffled snapshot hits cache completely (0 model calls).
    calls.clear()
    b4 = session.update(base.iloc[::-1])
    assert calls == []
    assert b4.failures == ()
    for field in fields(SelectForecastResult):
        pd.testing.assert_frame_equal(
            getattr(b4.success, field.name), getattr(cold_all, field.name), check_exact=True,
        )

    # All-negative snapshot yields success=None and clears previously cached stores.
    all_neg = base.copy()
    all_neg["y"] = -1.0
    b5 = session.update(all_neg)
    assert b5.success is None
    assert [f.entity_id for f in b5.failures] == ["I", "S", "Z"]
    assert all(f.stage == "history" and f.code == "negative_observation" for f in b5.failures)
    calls.clear()
    b6 = session.update(base)
    assert len(calls) == 36
