import numpy as np
import pandas as pd
import pytest

from batchforecast.models import CrostonClassic, CrostonSBA, Naive, SeasonalNaive, TSB, WindowAverage
from batchforecast.pro import ForecastError, Forecaster
import batchforecast_baselines


def _make_replenish_panel() -> pd.DataFrame:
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
    fc = Forecaster(models={"last": Naive(), name: spec}, freq=1)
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
        assert error.value.stage == "options"
        assert error.value.context == {"parameter": "levels", "model": name}


def test_window_average_allows_negative_and_enforces_short_history(monkeypatch):
    df = pd.DataFrame({"unique_id": ["A"] * 9, "ds": range(1, 10), "y": [-2, 4, -6, 2, -4, 6, -3, 3, 6]})
    res = Forecaster(models={"MA3": WindowAverage(3), "last": Naive()}, freq=1).select(
        df, h=2, windows=1, levels=[80], calibration_windows=2,
    )
    assert res.candidates.loc[res.candidates["model"] == "MA3", "forecast"].tolist() == [2.0, 2.0]

    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when history is too short")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    short_df = pd.DataFrame({
        "unique_id": ["A"] * 4 + ["B"] * 6,
        "ds": list(range(1, 5)) + list(range(1, 7)),
        "y": [1, 2, 3, 4, 1, 2, 3, 4, 5, 6],
    }).iloc[::-1]
    models = {"last": Naive(), "MA3": WindowAverage(3)}

    with pytest.raises(ForecastError) as error:
        Forecaster(models={"last": Naive(), "MA5": WindowAverage(5)}, freq=1).forecast(short_df, h=2)
    assert error.value.code == "insufficient_history"
    assert error.value.context == {"entity_id": "A", "model": "MA5", "required": 5, "actual": 4}

    fc = Forecaster(models=models, freq=1)
    with pytest.raises(ForecastError) as error:
        fc.select(short_df, h=2, windows=1)
    assert error.value.code == "insufficient_history"
    assert error.value.context == {"entity_id": "A", "model": "MA3", "required": 5, "actual": 4}

    with pytest.raises(ForecastError) as error:
        fc.select(short_df, h=2, windows=1, levels=[80], calibration_windows=2)
    assert error.value.code == "insufficient_history"
    assert error.value.stage == "history"
    assert error.value.context == {"entity_id": "A", "model": "MA3", "required": 9, "actual": 4}


@pytest.mark.parametrize(
    ("name", "spec"),
    [("CrostonSBA", CrostonSBA()), ("TSB", TSB(alpha_d=0.1, alpha_p=0.1))],
)
def test_intermittent_models_reject_negative_before_fit(monkeypatch, name, spec):
    def unexpected(*args, **kwargs):
        pytest.fail("model should not be called when negative observation fails precheck")

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", unexpected)
    models = {"MA2": WindowAverage(2), name: spec}

    df_final = pd.DataFrame({
        "unique_id": ["A"] * 6 + ["B"] * 6,
        "ds": list(range(1, 7)) * 2,
        "y": [0, 2, 0, 1, 0, 3, 0, 2, 0, 1, 0, -1],
    }).iloc[::-1]
    with pytest.raises(ForecastError) as error:
        Forecaster(models=models, freq=1).backtest(df_final, h=2, windows=1)
    assert error.value.code == "negative_observation"
    assert error.value.context == {"entity_id": "B", "model": name, "time": 6}

    dates = pd.date_range("2025-01-01", periods=10, freq="D", unit="s")
    y = [0.0, 2.0, 0.0, -0.5, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0]
    df_inner = pd.DataFrame({"unique_id": "D1", "ds": dates, "y": y}).iloc[::-1]
    with pytest.raises(ForecastError) as error:
        Forecaster(models=models, freq="D").forecast(df_inner, h=2, levels=[80], calibration_windows=2)
    assert error.value.code == "negative_observation"
    assert error.value.context == {
        "entity_id": "D1", "model": name, "time": np.datetime64("2025-01-04", "s"),
    }


def test_mixed_replenish_calibrated_selection_and_window_total(monkeypatch):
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
    fc = Forecaster(models=models, freq=1)
    res = fc.select(df, h=2, windows=1, levels=[90, 80], calibration_windows=2, metric="mae")
    assert not native_called
    assert list(res.candidates) == [
        "unique_id", "ds", "step", "model", "forecast",
        "lower_80", "upper_80", "lower_90", "upper_90",
    ]

    cc = res.candidates.loc[res.candidates["model"] == "CrostonClassic", "forecast"].to_numpy()
    csba = res.candidates.loc[res.candidates["model"] == "CrostonSBA", "forecast"].to_numpy()
    np.testing.assert_array_equal(csba, cc * 0.95)

    z_cand = res.candidates.loc[res.candidates["unique_id"] == "Z"]
    for m in ("MA2", "CrostonClassic", "CrostonSBA", "TSB"):
        vals = z_cand.loc[z_cand["model"] == m, "forecast"].to_numpy()
        assert vals.tolist() == [0.0, 0.0]
        assert not np.signbit(vals).any()

    expected_tsb = 0.2890625 * 5.5
    i_cand = res.candidates.loc[res.candidates["unique_id"] == "I"]
    np.testing.assert_allclose(
        i_cand.loc[i_cand["model"] == "TSB", "forecast"].to_numpy(),
        [expected_tsb, expected_tsb], rtol=0, atol=1e-15,
    )
    np.testing.assert_array_equal(
        i_cand.loc[i_cand["model"] == "MA2", "forecast"].to_numpy(),
        [2.0, 2.0],
    )

    winners = res.scores.loc[res.scores["selected"]].set_index("unique_id")["model"].to_dict()
    for uid, winner in winners.items():
        chosen = res.forecast.loc[res.forecast["unique_id"] == uid].reset_index(drop=True)
        cand = res.candidates.loc[
            (res.candidates["unique_id"] == uid) & (res.candidates["model"] == winner)
        ].reset_index(drop=True)
        expected = cand[["unique_id", "ds", "forecast", "lower_80", "upper_80", "lower_90", "upper_90", "model"]]
        pd.testing.assert_frame_equal(chosen, expected, check_exact=True)

    sel = fc.select(
        df, h=2, windows=1, levels=[80], calibration_windows=2,
        score_unit="window_total", expected_ids=["I", "S", "Z"],
    )
    assert set(sel.summary["unique_id"]) == {"I", "S", "Z"}
    for row in sel.summary.itertuples(index=False):
        expected_total = float(
            res.candidates.loc[
                (res.candidates["unique_id"] == row.unique_id) & (res.candidates["model"] == row.model),
                "forecast",
            ].sum()
        )
        np.testing.assert_allclose(row.total, expected_total, rtol=0, atol=1e-15)


def test_session_isolation_cache_and_repair_with_new_models(monkeypatch):
    calls = []
    real_point = batchforecast_baselines.forecast_series

    def track(y, spec, h):
        calls.append((type(spec).__name__, len(y)))
        return real_point(y, spec, h)

    monkeypatch.setattr(batchforecast_baselines, "forecast_series", track)

    base = _make_replenish_panel()
    fc = Forecaster(models={"MA2": WindowAverage(2), "CrostonSBA": CrostonSBA(), "TSB": TSB(0.2, 0.1)}, freq=1)
    opts = dict(h=2, windows=1, levels=[80], calibration_windows=2)
    session = fc.session(**opts)

    b1 = session.update(base)
    assert b1.failures == () and set(b1.forecast["unique_id"]) == {"I", "S", "Z"}
    assert len(calls) > 0

    calls.clear()
    broken = base.copy()
    broken.loc[(broken["unique_id"] == "S") & (broken["ds"] == 5), "y"] = -1.0
    broken = broken.loc[~((broken["unique_id"] == "Z") & (broken["ds"] >= 7))]
    b2 = session.update(broken)
    assert calls == []
    assert [(f.entity_id, f.stage, f.code) for f in b2.failures] == [
        ("S", "history", "negative_observation"),
        ("Z", "history", "insufficient_history"),
    ]
    assert b2.failures[0].context == {"entity_id": "S", "model": "CrostonSBA", "time": 5}
    assert b2.failures[1].context == {"entity_id": "Z", "model": "MA2", "required": 8, "actual": 6}
    assert set(b2.forecast["unique_id"]) == {"I"}

    iso = fc.select(broken, errors="isolate", **opts)
    assert iso.failures == b2.failures
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(b2, name), getattr(iso, name), check_exact=True)

    calls.clear()
    b3 = session.update(base.iloc[::-1])
    assert b3.failures == () and len(calls) == 36
    cold_all = fc.select(base, **opts)
    for name in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(b3, name), getattr(cold_all, name), check_exact=True)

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
    with pytest.raises(ForecastError) as err:
        session.update(base.drop(columns=["y"]))
    assert err.value.code == "invalid_data"
    calls.clear()
    b4 = session.update(base)
    assert len(calls) == 18 and b4.failures == ()
