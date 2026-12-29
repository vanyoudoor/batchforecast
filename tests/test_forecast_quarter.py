from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import batchforecast as bf
from batchforecast.models import Naive, SeasonalNaive, WindowAverage
from batchforecast.pro import ForecastError, Forecaster, friendly_errors


def _make_qe_dates(start: str, periods: int, unit: str = "us") -> np.ndarray:
    range_unit = "us" if unit in ("s", "ms", "us") else "ns"
    return pd.date_range(start, periods=periods, freq="QE", unit=range_unit).to_numpy(
        dtype=f"datetime64[{unit}]"
    )


def _make_panel(
    specs: list[tuple[str, str, list[float]]],
    *,
    unit: str = "us",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    q_rows = []
    i_rows = []
    for uid, start, values in specs:
        dates = _make_qe_dates(start, len(values), unit=unit)
        for idx, (d, y) in enumerate(zip(dates, values), start=1):
            q_rows.append({"unique_id": uid, "ds": d, "y": float(y)})
            i_rows.append({"unique_id": uid, "ds": idx, "y": float(y)})
    q_df = pd.DataFrame(q_rows)
    q_df["ds"] = q_df["ds"].astype(f"datetime64[{unit}]")
    i_df = pd.DataFrame(i_rows)
    i_df["ds"] = i_df["ds"].astype(np.int64)
    return q_df, i_df


def _assert_table_matches_int(q_tbl: pd.DataFrame, i_tbl: pd.DataFrame, time_cols: tuple[str, ...]) -> None:
    assert list(q_tbl.columns) == list(i_tbl.columns)
    assert len(q_tbl) == len(i_tbl)
    drop_cols = list(time_cols)
    pd.testing.assert_frame_equal(
        q_tbl.drop(columns=drop_cols).reset_index(drop=True),
        i_tbl.drop(columns=drop_cols).reset_index(drop=True),
        check_exact=True,
    )


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_simple_forecast_qe_matches_int_and_preserves_unit(unit, tmp_path):
    y_a = [10.0 + (i % 4) * 3.0 + 0.5 * i for i in range(16)]
    y_b = [20.0 + (i % 4) * 2.0 + 0.25 * i for i in range(18)]
    q_df, i_df = _make_panel(
        [("B", "2020-03-31", y_b), ("A", "2020-09-30", y_a)],
        unit=unit,
    )
    # Shuffle rows to verify independent per-entity sorting.
    q_shuffled = q_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

    q_out = bf.forecast(q_shuffled, h=2, freq="QE", levels=[80, 95], mode="fast")
    i_out = bf.forecast(i_df, h=2, freq=1, levels=[80, 95], mode="fast")

    assert q_out["ds"].dtype == np.dtype(f"datetime64[{unit}]")
    assert set(q_out["model"]) == {"Naive"}
    _assert_table_matches_int(q_out, i_out, ("ds",))
    np.testing.assert_array_equal(
        q_out.loc[q_out["unique_id"] == "A", "ds"].to_numpy(),
        np.array(["2024-09-30", "2024-12-31"], dtype=f"datetime64[{unit}]"),
    )
    np.testing.assert_array_equal(
        q_out.loc[q_out["unique_id"] == "B", "ds"].to_numpy(),
        np.array(["2024-09-30", "2024-12-31"], dtype=f"datetime64[{unit}]"),
    )

    # CSV path round-trip matches DataFrame (always datetime64[us]).
    csv_path = tmp_path / "quarterly.csv"
    csv_df = q_shuffled.assign(ds=q_shuffled["ds"].dt.strftime("%Y-%m-%d"))
    csv_df.to_csv(csv_path, index=False)
    csv_out = bf.forecast(csv_path, h=2, freq="QE", levels=[80, 95], mode="fast")
    assert csv_out["ds"].dtype == np.dtype("datetime64[us]")
    _assert_table_matches_int(csv_out, i_out, ("ds",))


def test_simple_forecast_qe_minimum_history_no_season_length_inference():
    # For h=2, freq="QE" has no preset season_length: requires 4*h + 1 = 9 (same as freq=1).
    q_ok, _ = _make_panel([("A", "2022-03-31", [float(i + 1) for i in range(9)])])
    out = bf.forecast(q_ok, h=2, freq="QE", mode="fast")
    assert len(out) == 2
    assert list(out["model"]) == ["Naive", "Naive"]

    q_short, _ = _make_panel([("A", "2022-03-31", [float(i + 1) for i in range(8)])])
    with pytest.raises(ForecastError) as exc:
        bf.forecast(q_short, h=2, freq="QE", mode="fast")
    assert exc.value.code == "insufficient_history"
    assert exc.value.context["actual"] == 8
    assert exc.value.context["required"] == 9


def test_pro_forecaster_qe_matches_int_across_all_tables_and_csv(tmp_path):
    y_a = [5.0 + (i % 4) * 4.0 + i for i in range(20)]
    y_b = [12.0 + (i % 4) * 1.5 + 0.5 * i for i in range(22)]
    q_df, i_df = _make_panel(
        [("A", "2020-03-31", y_a), ("B", "2019-09-30", y_b)],
        unit="us",
    )
    models = {
        "naive": Naive(),
        "s4": SeasonalNaive(4),
        "w4": WindowAverage(4),
    }
    q_fc = Forecaster(models=models, freq="QE")
    i_fc = Forecaster(models=models, freq=1)

    q_sel = q_fc.select(q_df, h=2, windows=3, step=1, levels=[80], calibration_windows=2)
    i_sel = i_fc.select(i_df, h=2, windows=3, step=1, levels=[80], calibration_windows=2)

    _assert_table_matches_int(q_sel.forecast, i_sel.forecast, ("ds",))
    _assert_table_matches_int(q_sel.candidates, i_sel.candidates, ("ds",))
    _assert_table_matches_int(q_sel.history, i_sel.history, ("cutoff", "ds"))
    _assert_table_matches_int(q_sel.scores, i_sel.scores, ())
    _assert_table_matches_int(q_sel.summary, i_sel.summary, ())

    # Backtest and reselect match point-for-point too.
    q_eval = q_fc.backtest(q_df, h=2, windows=3, step=1, metric="mse")
    i_eval = i_fc.backtest(i_df, h=2, windows=3, step=1, metric="mse")
    _assert_table_matches_int(q_eval.history, i_eval.history, ("cutoff", "ds"))
    _assert_table_matches_int(q_eval.scores, i_eval.scores, ())

    q_resel = q_sel.reselect(metric="mse", score_unit="window_total")
    i_resel = i_sel.reselect(metric="mse", score_unit="window_total")
    _assert_table_matches_int(q_resel.scores, i_resel.scores, ())
    _assert_table_matches_int(q_resel.forecast, i_resel.forecast, ("ds",))

    # CSV select with expected_cutoff and expected_ids matches DataFrame select.
    csv_path = tmp_path / "pro_qe.csv"
    q_df.assign(ds=q_df["ds"].dt.strftime("%Y-%m-%d")).to_csv(csv_path, index=False)
    cutoff = pd.Timestamp("2024-12-31")
    csv_sel = q_fc.select(
        csv_path,
        h=2,
        windows=3,
        step=1,
        levels=[80],
        calibration_windows=2,
        expected_ids=["A", "B"],
        expected_cutoff=cutoff,
    )
    pd.testing.assert_frame_equal(csv_sel.forecast, q_sel.forecast)
    pd.testing.assert_frame_equal(csv_sel.history, q_sel.history)


def test_qe_strict_validation_and_friendly_hints(tmp_path):
    # Invalid aliases rejected.
    for bad_freq in ("Q", "q", "qe", "QE-DEC", "QE-MAR", "QS", "Q-DEC", "1QE"):
        with pytest.raises(ForecastError) as exc:
            Forecaster(models=[Naive()], freq=bad_freq)
        assert exc.value.code == "invalid_option"
        assert exc.value.context["parameter"] == "freq"
        msg = str(exc.value)
        assert "'QE'" in msg

    # Non-anchor dates rejected (including non-quarter month-ends).
    for bad_date in ("2024-01-31", "2024-02-29", "2024-04-30", "2024-04-01", "2024-03-31 01:00:00"):
        df = pd.DataFrame({
            "unique_id": ["A", "A"],
            "ds": np.array(["2024-03-31", bad_date], dtype="datetime64[us]"),
            "y": [1.0, 2.0],
        })
        with pytest.raises(ForecastError) as exc:
            bf.forecast(df, h=1, freq="QE")
        assert exc.value.code == "invalid_data"
        assert exc.value.context["field"] == "ds"
        assert exc.value.context["position"] == 1
        with friendly_errors():
            try:
                bf.forecast(df, h=1, freq="QE")
            except ForecastError as fe:
                assert "quarter-end" in str(fe).lower() or "'QE'" in str(fe)

    # Wrong dtypes and PeriodIndex rejected (pandas preserves tz, period, timedelta, str, int, NaT).
    bad_frames = [
        pd.DataFrame({"unique_id": ["A"], "ds": pd.to_timedelta(["1D"]), "y": [1.0]}),
        pd.DataFrame({"unique_id": ["A"], "ds": pd.to_datetime(["2024-03-31"], utc=True), "y": [1.0]}),
        pd.DataFrame({"unique_id": ["A"], "ds": pd.period_range("2024Q1", periods=1, freq="Q"), "y": [1.0]}),
        pd.DataFrame({"unique_id": ["A"], "ds": ["2024-03-31"], "y": [1.0]}),
        pd.DataFrame({"unique_id": ["A"], "ds": [1], "y": [1.0]}),
        pd.DataFrame({"unique_id": ["A"], "ds": np.array(["NaT"], dtype="datetime64[us]"), "y": [1.0]}),
    ]
    for bad_df in bad_frames:
        with pytest.raises(ForecastError) as exc:
            bf.forecast(bad_df, h=1, freq="QE")
        assert exc.value.code == "invalid_data"

    # CSV non-anchor, missing quarter, duplicate quarter, and tz suffix rejected.
    for label, ds_vals, code in [
        ("non_anchor", ["2024-02-29", "2024-03-31"], "invalid_data"),
        ("missing_q", ["2024-03-31", "2024-09-30"], "missing_time"),
        ("dup_q", ["2024-03-31", "2024-03-31"], "duplicate_time"),
        ("tz_csv", ["2024-03-31Z", "2024-06-30Z"], "invalid_data"),
    ]:
        p = tmp_path / f"{label}.csv"
        pd.DataFrame({"unique_id": ["A", "A"], "ds": ds_vals, "y": [1.0, 2.0]}).to_csv(p, index=False)
        with pytest.raises(ForecastError) as exc:
            bf.forecast(p, h=1, freq="QE")
        assert exc.value.code == code

    # Future overflow at ns boundary: backtest succeeds, forecast raises time_overflow.
    ns_dates = _make_qe_dates("2260-06-30", 8, unit="ns")
    assert ns_dates[-1] == np.datetime64("2262-03-31", "ns")
    ov_df = pd.DataFrame({"unique_id": ["A"] * 8, "ds": ns_dates, "y": np.arange(8, dtype=float)})
    fc_qe = Forecaster(models=[Naive()], freq="QE")
    bt = fc_qe.backtest(ov_df, h=1, windows=2, step=1)
    assert len(bt.history) == 2
    with pytest.raises(ForecastError) as exc:
        fc_qe.forecast(ov_df, h=1)
    assert exc.value.code == "time_overflow"

    # expected_cutoff rejects non-anchor, tz-aware, and string values.
    for bad_cut in (pd.Timestamp("2024-02-29"), pd.Timestamp("2024-03-31", tz="UTC"), "2024-03-31"):
        with pytest.raises(ForecastError) as exc:
            fc_qe.select(ov_df.iloc[:6], h=1, windows=1, expected_cutoff=bad_cut)
        assert exc.value.code == "invalid_option"
        assert exc.value.context["parameter"] == "expected_cutoff"

    # freq=1 with QE datetime64 mentions 'QE' in hint.
    qe_df, _ = _make_panel([("A", "2024-03-31", [1.0, 2.0])])
    with pytest.raises(ForecastError) as exc:
        bf.forecast(qe_df, h=1, freq=1)
    assert exc.value.code == "invalid_data"
    assert "'QE'" in str(exc.value)


def test_qe_isolation_keeps_valid_entity():
    good_dates = _make_qe_dates("2022-03-31", 10, unit="us")
    bad_dates = np.delete(_make_qe_dates("2022-03-31", 11, unit="us"), 4)  # missing 2023-03-31
    df = pd.concat([
        pd.DataFrame({"unique_id": "GOOD", "ds": good_dates, "y": np.arange(10, dtype=float)}),
        pd.DataFrame({"unique_id": "BAD", "ds": bad_dates, "y": np.arange(10, dtype=float)}),
    ], ignore_index=True)
    sel = Forecaster(models=[Naive(), SeasonalNaive(4)], freq="QE").select(
        df, h=2, windows=2, step=1, errors="isolate"
    )
    assert sel.status == "partial"
    assert set(sel.forecast["unique_id"]) == {"GOOD"}
    assert len(sel.failures) == 1
    assert sel.failures[0].entity_id == "BAD"
    assert sel.failures[0].code == "missing_time"


def test_qe_session_update_patch_validation_and_window_reuse():
    y_a = [10.0 + (i % 4) * 3.0 + i for i in range(12)]  # 2021-03-31 .. 2023-12-31
    y_b = [20.0 + (i % 4) * 2.0 + 0.5 * i for i in range(12)]
    base_df, _ = _make_panel([("A", "2021-03-31", y_a), ("B", "2021-03-31", y_b)], unit="us")

    models = {"naive": Naive(), "s4": SeasonalNaive(4), "w4": WindowAverage(4)}
    fc = Forecaster(models=models, freq="QE")
    sess = fc.session(h=1, windows=4, step=1)

    s0 = sess.update(base_df, expected_ids=["A", "B"], expected_cutoff=pd.Timestamp("2023-12-31"))
    assert s0.cache_report is not None
    assert s0.cache_report.reused_windows == 0

    # Single-step append crossing into leap year 2024 (2023-12-31 -> 2024-03-31) via update().
    ext_df, _ = _make_panel(
        [("A", "2021-03-31", y_a + [25.0]), ("B", "2021-03-31", y_b + [30.0])],
        unit="us",
    )
    s1 = sess.update(ext_df, expected_ids=["A", "B"], expected_cutoff=pd.Timestamp("2024-03-31"))
    assert s1.cache_report is not None
    assert s1.cache_report.reused_windows == 8  # 2 entities * 4 reused windows
    fresh1 = fc.select(ext_df, h=1, windows=4, step=1)
    for tbl in ("forecast", "candidates", "history", "scores", "summary"):
        pd.testing.assert_frame_equal(getattr(s1, tbl), getattr(fresh1, tbl), check_exact=True)

    # Single-step append via patch() using lossless datetime64[s] unit conversion.
    app_df = pd.DataFrame({
        "unique_id": ["A", "B"],
        "ds": np.array(["2024-06-30", "2024-06-30"], dtype="datetime64[s]"),
        "y": [27.0, 32.0],
    })
    s2 = sess.patch(append=app_df, expected_cutoff=pd.Timestamp("2024-06-30"))
    assert s2.cache_report is not None
    assert s2.cache_report.reused_windows == 8
    full2, _ = _make_panel(
        [("A", "2021-03-31", y_a + [25.0, 27.0]), ("B", "2021-03-31", y_b + [30.0, 32.0])],
        unit="us",
    )
    fresh2 = fc.select(full2, h=1, windows=4, step=1)
    for tbl in ("forecast", "candidates", "history", "scores", "summary"):
        pd.testing.assert_frame_equal(getattr(s2, tbl), getattr(fresh2, tbl), check_exact=True)

    # Atomic failure checks: invalid anchor, non-quarter month-end, missing quarter, duplicate, bad dtype.
    for bad_patch, code in [
        (pd.DataFrame({"unique_id": ["A"], "ds": np.array(["2024-07-31"], dtype="datetime64[us]"), "y": [1.0]}), "invalid_data"),
        (pd.DataFrame({"unique_id": ["A"], "ds": np.array(["2024-09-30T01"], dtype="datetime64[us]"), "y": [1.0]}), "invalid_data"),
        (pd.DataFrame({"unique_id": ["A"], "ds": np.array(["NaT"], dtype="datetime64[us]"), "y": [1.0]}), "invalid_data"),
        (pd.DataFrame({"unique_id": ["A"], "ds": pd.period_range("2024Q3", periods=1, freq="Q"), "y": [1.0]}), "invalid_data"),
        (pd.DataFrame({"unique_id": ["A"], "ds": np.array(["2024-12-31"], dtype="datetime64[us]"), "y": [1.0]}), "missing_time"),
        (pd.DataFrame({"unique_id": ["A"], "ds": np.array(["2024-06-30"], dtype="datetime64[us]"), "y": [1.0]}), "patch_conflict"),
        (pd.DataFrame({"unique_id": ["A"], "ds": np.array(["2024-03-31"], dtype="datetime64[us]"), "y": [1.0]}), "patch_conflict"),
    ]:
        with pytest.raises(ForecastError) as exc:
            sess.patch(append=bad_patch)
        assert exc.value.code == code

    # Invalid anchor on correct and add are also rejected atomically.
    with pytest.raises(ForecastError) as exc:
        sess.patch(correct=pd.DataFrame({
            "unique_id": ["A"],
            "ds": np.array(["2024-02-29"], dtype="datetime64[us]"),
            "y": [99.0],
        }))
    assert exc.value.code == "invalid_data"
    assert exc.value.context["operation"] == "correct"

    with pytest.raises(ForecastError) as exc:
        sess.patch(add=pd.DataFrame({
            "unique_id": ["C"] * 2,
            "ds": np.array(["2024-03-31", "2024-04-30"], dtype="datetime64[us]"),
            "y": [1.0, 2.0],
        }))
    assert exc.value.code == "invalid_data"
    assert exc.value.context["operation"] == "add"

    # Session state remained intact after all rejected patches: valid correct + add + remove works cleanly.
    c_dates = _make_qe_dates("2021-03-31", 14, unit="us")
    s3 = sess.patch(
        correct=pd.DataFrame({
            "unique_id": ["A"],
            "ds": np.array(["2024-03-31"], dtype="datetime64[us]"),
            "y": [26.0],
        }),
        add=pd.DataFrame({
            "unique_id": ["C"] * 14,
            "ds": c_dates,
            "y": [float(100 + i) for i in range(14)],
        }),
        remove=["B"],
        expected_ids=["A", "C"],
        expected_cutoff=pd.Timestamp("2024-06-30"),
    )
    assert set(s3.forecast["unique_id"]) == {"A", "C"}
    assert s3.cache_report is not None
    assert s3.cache_report.evicted == ("B",)
    assert s3.cache_report.recomputed == ("A", "C")
    assert s3.cache_report.reused_windows == 0
