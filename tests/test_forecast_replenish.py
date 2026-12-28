from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from batchforecast import (
    CrostonClassic,
    CrostonSBA,
    ForecastError,
    Forecaster,
    InvalidDataError,
    Naive,
    SeasonalNaive,
    SelectForecastResult,
    SelectForecastSession,
    TSB,
    WindowAverage,
    backtest,
    forecast,
    select_forecast,
    select_forecast_batch,
)
import batchforecast_baselines


def _make_replenish_panel() -> pd.DataFrame:
    # Store "I": intermittent non-negative series with trailing zeros.
    # Store "S": alternating 2/8 where SeasonalNaive(2) wins.
    # Store "Z": all zeros.
    rows = [
        ("I", [4, 0, 0, 10, 0, 0, 4, 0]),
        ("S", [2, 8, 2, 8, 2, 8, 2, 8]),
        ("Z", [0, 0, 0, 0, 0, 0, 0, 0]),
    ]
    df = pd.concat(
        [pd.DataFrame({"unique_id": uid, "ds": range(1, len(y) + 1), "y": y}) for uid, y in rows],
        ignore_index=True,
    )
    return df.sample(frac=1, random_state=7).reset_index(drop=True)


@pytest.mark.parametrize(
    ("name", "spec"),
    [
        ("WindowAverage", WindowAverage(2)),
        ("CrostonSBA", CrostonSBA()),
        ("TSB", TSB(alpha_d=0.1, alpha_p=0.1)),
    ],
)
def test_new_models_reject_native_intervals_before_input_and_fit(monkeypatch, name, spec):
    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when native intervals are requested")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", unexpected)

    bad_df = pd.DataFrame({"bad": [1]})
    models = {"last": Naive(), name: spec}

    for entry in (forecast, backtest, select_forecast, select_forecast_batch):
        opts = dict(models=models, freq=1, h=2, levels=[80])
        if entry is not forecast:
            opts["n_windows"] = 1
        with pytest.raises(ValueError) as error:
            entry(bad_df, **opts)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "levels", "model": name}

    with pytest.raises(ValueError) as error:
        SelectForecastSession(models=models, freq=1, h=2, n_windows=1, levels=[90, 80])
    assert error.value.code == "invalid_option"
    assert error.value.context == {"parameter": "levels", "model": name}

    fc = Forecaster(models=models, freq=1)
    with pytest.raises(ForecastError) as error:
        fc.forecast(bad_df, h=2, levels=[80])
    assert error.value.code == "invalid_option"
    assert error.value.stage == "options"
    assert error.value.context == {"parameter": "levels", "model": name}


def test_window_average_allows_negative_and_enforces_short_history(monkeypatch):
    # Negative values are allowed when only WindowAverage/Naive are present.
    df = pd.DataFrame({"unique_id": ["A"] * 9, "ds": range(1, 10), "y": [-2, 4, -6, 2, -4, 6, -3, 3, 6]})
    res = select_forecast(
        df,
        models={"MA3": WindowAverage(3), "last": Naive()},
        freq=1,
        h=2,
        n_windows=1,
        levels=[80],
        calibration_windows=2,
    )
    assert res.future["MA3"].tolist() == [2.0, 2.0]

    # Short history fails before model calls across strict, batch, session, and Forecaster.
    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when history is too short")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    short_df = pd.DataFrame({
        "unique_id": ["A"] * 4 + ["B"] * 6,
        "ds": list(range(1, 5)) + list(range(1, 7)),
        "y": [1, 2, 3, 4, 1, 2, 3, 4, 5, 6],
    }).iloc[::-1]
    models = {"last": Naive(), "MA3": WindowAverage(3)}

    # Pure forecast requires window_size=3 (A has 4 -> ok if h=1, fails if window_size=5).
    with pytest.raises(ValueError) as error:
        forecast(short_df, models={"last": Naive(), "MA5": WindowAverage(5)}, freq=1, h=2)
    assert error.value.code == "insufficient_history"
    assert error.value.context == {"entity_id": "A", "model": "MA5", "required": 5, "actual": 4}

    # Backtest (h=2, n_windows=1) requires 3 + 2 = 5 (A has 4).
    with pytest.raises(ValueError) as error:
        select_forecast(short_df, models=models, freq=1, h=2, n_windows=1)
    assert error.value.code == "insufficient_history"
    assert error.value.context == {"entity_id": "A", "model": "MA3", "required": 5, "actual": 4}

    # Calibration adds K*h: for h=2, n_windows=1, K=2 -> requires 3 + 2 + 4 = 9.
    fc = Forecaster(models=models, freq=1)
    with pytest.raises(ForecastError) as error:
        fc.select_forecast(short_df, h=2, n_windows=1, levels=[80], calibration_windows=2)
    assert error.value.code == "insufficient_history"
    assert error.value.stage == "history"
    assert error.value.context == {"entity_id": "A", "model": "MA3", "required": 9, "actual": 4}


@pytest.mark.parametrize(
    ("name", "spec"),
    [
        ("CrostonSBA", CrostonSBA()),
        ("TSB", TSB(alpha_d=0.1, alpha_p=0.1)),
    ],
)
def test_intermittent_models_reject_negative_before_fit(monkeypatch, name, spec):
    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when negative observation fails precheck")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    models = {"MA2": WindowAverage(2), name: spec}

    # Final period only serves as backtest target actual.
    df_final = pd.DataFrame({
        "unique_id": ["A"] * 6 + ["B"] * 6,
        "ds": list(range(1, 7)) * 2,
        "y": [0, 2, 0, 1, 0, 3, 0, 2, 0, 1, 0, -1],
    }).iloc[::-1]
    with pytest.raises(ValueError) as error:
        backtest(df_final, models=models, freq=1, h=2, n_windows=1)
    assert error.value.code == "negative_observation"
    assert error.value.context == {"entity_id": "B", "model": name, "time": 6}

    # Inner calibration window negative value (daily freq preserves unit).
    dates = pd.date_range("2025-01-01", periods=10, freq="D", unit="s")
    y = [0.0, 2.0, 0.0, -0.5, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0]
    df_inner = pd.DataFrame({"unique_id": "D1", "ds": dates, "y": y}).iloc[::-1]
    with pytest.raises(ValueError) as error:
        forecast(df_inner, models=models, freq="D", h=2, levels=[80], calibration_windows=2)
    assert error.value.code == "negative_observation"
    assert error.value.context == {
        "entity_id": "D1", "model": name, "time": np.datetime64("2025-01-04", "s"),
    }


def test_mixed_replenish_calibrated_selection_and_forecaster_window_total(monkeypatch):
    native_called = []
    real_native = batchforecast_baselines.forecast_with_intervals

    def track_native(*args, **kwargs):
        native_called.append(True)
        return real_native(*args, **kwargs)

    monkeypatch.setattr(batchforecast_baselines, "forecast_with_intervals", track_native)

    df = _make_replenish_panel()
    models = {
        "MA2": WindowAverage(2),
        "CrostonClassic": CrostonClassic(),
        "CrostonSBA": CrostonSBA(),
        "TSB": TSB(alpha_d=0.5, alpha_p=0.5),
        "SeasonalNaive": SeasonalNaive(2),
    }
    res = select_forecast(
        df, models=models, freq=1, h=2, n_windows=1,
        levels=[90, 80], calibration_windows=2, metric="mae",
    )
    assert not native_called
    assert list(res.future.columns) == [
        "unique_id", "ds", "MA2", "CrostonClassic", "CrostonSBA", "TSB", "SeasonalNaive",
    ]

    # Verify exact relationship on every row: CrostonSBA == 0.95 * CrostonClassic.
    np.testing.assert_array_equal(
        res.future["CrostonSBA"].to_numpy(),
        res.future["CrostonClassic"].to_numpy() * 0.95,
    )
    # Verify all-zero store Z yields +0.0 for all new models.
    z_fut = res.future.loc[res.future["unique_id"] == "Z"]
    for col in ("MA2", "CrostonClassic", "CrostonSBA", "TSB"):
        assert z_fut[col].tolist() == [0.0, 0.0]
        assert not np.signbit(z_fut[col].to_numpy()).any()

    # Verify hand-computed TSB for store I: [4, 0, 0, 10, 0, 0, 4, 0].
    # demands=[4, 10, 4]: 4 -> 7 -> 5.5
    # probs=[1,0,0,1,0,0,1,0]: 1 -> 0.5 -> 0.25 -> 0.625 -> 0.3125 -> 0.15625 -> 0.578125 -> 0.2890625
    expected_tsb = 0.2890625 * 5.5
    i_fut = res.future.loc[res.future["unique_id"] == "I"]
    np.testing.assert_allclose(i_fut["TSB"].to_numpy(), [expected_tsb, expected_tsb], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(i_fut["MA2"].to_numpy(), [2.0, 2.0])

    # Winner intervals come from exact same model.
    winners = (
        res.scores.loc[res.scores["selected"]]
        .set_index("unique_id")["model"]
        .to_dict()
    )
    for uid, winner in winners.items():
        sel_iv = res.selected_intervals.loc[res.selected_intervals["unique_id"] == uid].reset_index(drop=True)
        fut_iv = res.future_intervals.loc[
            (res.future_intervals["unique_id"] == uid) & (res.future_intervals["model"] == winner)
        ].reset_index(drop=True)
        pd.testing.assert_frame_equal(sel_iv, fut_iv, check_exact=True)

    # Verify Forecaster with expected_ids and score_unit="window_total".
    fc = Forecaster(models=models, freq=1)
    sel = fc.select_forecast(
        df, h=2, n_windows=1, levels=[80], calibration_windows=2,
        score_unit="window_total", expected_ids=["I", "S", "Z"],
    )
    assert set(sel.summary["unique_id"]) == {"I", "S", "Z"}
    for row in sel.summary.itertuples(index=False):
        expected_total = float(res.future.loc[res.future["unique_id"] == row.unique_id, row.model].sum())
        np.testing.assert_allclose(row.total, expected_total, rtol=0, atol=1e-15)


def test_session_isolation_cache_and_repair_with_new_models(monkeypatch):
    calls = []
    real_point = batchforecast_baselines.forecast_series

    def track(y, spec, h):
        calls.append((type(spec).__name__, len(y)))
        return real_point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", track)

    base = _make_replenish_panel()
    opts = dict(
        models={"MA2": WindowAverage(2), "CrostonSBA": CrostonSBA(), "TSB": TSB(0.2, 0.1)},
        freq=1, h=2, n_windows=1, levels=[80], calibration_windows=2,
    )
    session = SelectForecastSession(**opts)

    b1 = session.update(base)
    assert b1.failures == ()
    assert set(b1.success.selected["unique_id"]) == {"I", "S", "Z"}
    assert len(calls) > 0

    # Inject negative value into S and truncate Z to length 6 (requires 2 + 2 + 4 = 8).
    calls.clear()
    broken = base.copy()
    broken.loc[(broken["unique_id"] == "S") & (broken["ds"] == 5), "y"] = -1.0
    broken = broken.loc[~((broken["unique_id"] == "Z") & (broken["ds"] >= 7))]
    b2 = session.update(broken)
    assert calls == []  # Store I hits cache completely.
    assert [(f.entity_id, f.stage, f.code) for f in b2.failures] == [
        ("S", "history", "negative_observation"),
        ("Z", "history", "insufficient_history"),
    ]
    assert b2.failures[0].context == {"entity_id": "S", "model": "CrostonSBA", "time": 5}
    assert b2.failures[1].context == {"entity_id": "Z", "model": "MA2", "required": 8, "actual": 6}
    assert set(b2.success.selected["unique_id"]) == {"I"}

    # Matches isolated cold run identically.
    iso = select_forecast_batch(broken, **opts)
    assert iso.failures == b2.failures
    for field in fields(SelectForecastResult):
        pd.testing.assert_frame_equal(
            getattr(b2.success, field.name), getattr(iso.success, field.name), check_exact=True,
        )

    # Repair both; only S and Z recompute (2 stores * 3 models * 2 origins * 3 points = 36).
    calls.clear()
    b3 = session.update(base.iloc[::-1])
    assert b3.failures == ()
    assert len(calls) == 36
    cold_all = select_forecast(base, **opts)
    for field in fields(SelectForecastResult):
        pd.testing.assert_frame_equal(
            getattr(b3.success, field.name), getattr(cold_all, field.name), check_exact=True,
        )

    # Row-level NaN is isolated in session without corrupting other cached stores.
    nan_df = base.copy()
    nan_uid = nan_df.loc[0, "unique_id"]
    nan_df.loc[0, "y"] = np.nan
    calls.clear()
    b_nan = session.update(nan_df)
    assert calls == []
    assert len(b_nan.failures) == 1
    assert (b_nan.failures[0].entity_id, b_nan.failures[0].stage, b_nan.failures[0].code) == (
        nan_uid, "input", "invalid_data",
    )
    assert b_nan.failures[0].context == {"field": "y", "position": 0}
    # Global schema error still raises InvalidDataError without corrupting session state.
    with pytest.raises(InvalidDataError):
        session.update(base.drop(columns=["y"]))
    # Repairing the NaN store recomputes only that store; others remain cached.
    calls.clear()
    b4 = session.update(base)
    assert len(calls) == 18
    assert b4.failures == ()
