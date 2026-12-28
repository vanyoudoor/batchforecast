"""Opt-in future-fit diagnostics for Forecaster.forecast / select_forecast / session."""

from __future__ import annotations

from dataclasses import fields
import gc
from importlib.util import find_spec
import inspect
import math
import sys
import weakref

import numpy as np
import pandas as pd
import pytest

from batchforecast import (
    CrostonClassic,
    Forecaster,
    ForecastError,
    Naive,
    SeasonalNaive,
    SelectForecastResult,
    SelectForecastSession,
    Selection,
    WindowAverage,
    backtest,
    forecast,
    select_forecast,
    select_forecast_batch,
)
import batchforecast._forecaster as fc_mod

HAS_BOTH = find_spec("batchforecast_ets") is not None and find_spec("batchforecast_arima") is not None
DIAG_COLUMNS = ["unique_id", "model", "structure", "aicc"]


def _assert_empty_diag(df: pd.DataFrame | None, uid_dtype: str) -> None:
    assert isinstance(df, pd.DataFrame)
    assert df.columns.tolist() == DIAG_COLUMNS
    assert len(df) == 0
    assert str(df["unique_id"].dtype) == uid_dtype
    assert str(df["model"].dtype) == "str"
    assert str(df["structure"].dtype) == "str"
    assert str(df["aicc"].dtype) == "float64"


def _simple_panel(*uids: str | int, length: int = 8) -> pd.DataFrame:
    frames = []
    for i, uid in enumerate(uids):
        y = np.arange(1, length + 1, dtype=np.float64) + i * 10.0
        frames.append(pd.DataFrame({"unique_id": [uid] * length, "ds": np.arange(1, length + 1), "y": y}))
    return pd.concat(frames, ignore_index=True)


def _dual_panel(length: int = 32) -> pd.DataFrame:
    t = np.arange(length)
    y_a = 40.0 + t * 0.2 + np.array([3.0, -2.0, 1.0, -2.0])[t % 4] + np.random.default_rng(7).normal(0, 0.5, length)
    y_b = 10.0 + t * 0.5 + np.array([-1.0, 2.0, -0.5, -0.5])[t % 4] + np.random.default_rng(19).normal(0, 0.4, length)
    return pd.concat(
        [
            pd.DataFrame({"unique_id": ["B"] * length, "ds": np.arange(1, length + 1), "y": y_b}),
            pd.DataFrame({"unique_id": ["A"] * length, "ds": np.arange(1, length + 1), "y": y_a}),
        ],
        ignore_index=True,
    )


def _check_diag_values(df: pd.DataFrame, expected: list[tuple[str | int, str, str, float]], uid_dtype: str) -> None:
    assert df.columns.tolist() == DIAG_COLUMNS
    assert len(df) == len(expected)
    assert str(df["unique_id"].dtype) == uid_dtype
    assert str(df["model"].dtype) == "str"
    assert str(df["structure"].dtype) == "str"
    assert str(df["aicc"].dtype) == "float64"
    for row_idx, (uid, model, structure, aicc) in enumerate(expected):
        assert df.iloc[row_idx]["unique_id"] == uid
        assert df.iloc[row_idx]["model"] == model
        assert df.iloc[row_idx]["structure"] == structure
        got_aicc = float(df.iloc[row_idx]["aicc"])
        if math.isnan(aicc):
            assert math.isnan(got_aicc)
        elif math.isinf(aicc):
            assert math.isinf(got_aicc) and math.copysign(1.0, got_aicc) == math.copysign(1.0, aicc)
        else:
            assert got_aicc == pytest.approx(aicc, abs=1e-12, rel=0.0)


# ---------------------------------------------------------------------------
# Base tests (run with or without optional ETS / ARIMA packages)
# ---------------------------------------------------------------------------


def test_default_off_and_legacy_signatures_unchanged():
    df = _simple_panel("A", "B")
    fc_one = Forecaster(models=[Naive()], freq=1)
    fc_two = Forecaster(models=[Naive(), SeasonalNaive(2)], freq=1)

    p1 = fc_one.forecast(df, h=2)
    p2 = fc_two.forecast(df, h=2, levels=[80])
    s = fc_two.select_forecast(df, h=2, n_windows=1)
    sess = fc_two.session(h=2, n_windows=1)
    su = sess.update(df)
    re = su.reselect(metric="mse")

    for obj in (p1, p2, s, su, re):
        assert obj.diagnostics is None
    assert "diagnostics" not in repr(p1)
    assert "diagnostics" not in repr(s)

    # Legacy functions and Forecaster.backtest do not accept include_diagnostics.
    for fn in (forecast, backtest, select_forecast, select_forecast_batch, SelectForecastSession, fc_two.backtest):
        assert "include_diagnostics" not in inspect.signature(fn).parameters
    assert "diagnostics" not in {f.name for f in fields(SelectForecastResult)}


@pytest.mark.parametrize("bad", [None, 0, 1, "true", "false", np.bool_(True), np.bool_(False), []])
def test_include_diagnostics_strict_bool(bad):
    df = _simple_panel("A")
    fc = Forecaster(models=[Naive()], freq=1)
    bad_df = pd.DataFrame({"wrong": [1]})

    with pytest.raises(ForecastError) as e1:
        fc.forecast(bad_df, h=2, include_diagnostics=bad)
    assert (e1.value.code, e1.value.stage, e1.value.context["parameter"]) == (
        "invalid_option", "options", "include_diagnostics",
    )

    with pytest.raises(ForecastError) as e2:
        fc.select_forecast(bad_df, h=2, n_windows=1, include_diagnostics=bad)
    assert (e2.value.code, e2.value.stage, e2.value.context["parameter"]) == (
        "invalid_option", "options", "include_diagnostics",
    )

    with pytest.raises(ForecastError) as e3:
        fc.session(h=2, n_windows=1, include_diagnostics=bad)
    assert (e3.value.code, e3.value.stage, e3.value.context["parameter"]) == (
        "invalid_option", "options", "include_diagnostics",
    )


@pytest.mark.parametrize("uids,uid_dtype", [(("B", "A"), "str"), ((20, 10), "int64")])
def test_baseline_only_and_all_failed_return_empty_schema(uids, uid_dtype):
    df = _simple_panel(*uids, length=8)
    fc_one = Forecaster(models={"last": Naive()}, freq=1)
    fc_mix = Forecaster(
        models={"last": Naive(), "win": WindowAverage(2), "c": CrostonClassic()},
        freq=1,
    )

    p_one = fc_one.forecast(df, h=2, include_diagnostics=True)
    p_mix = fc_mix.forecast(df, h=2, include_diagnostics=True)
    s_ok = fc_mix.select_forecast(df, h=2, n_windows=1, include_diagnostics=True)
    s_re = s_ok.reselect(metric="mse")
    sess = fc_mix.session(h=2, n_windows=1, include_diagnostics=True)
    s_up = sess.update(df)

    for obj in (p_one, p_mix, s_ok, s_re, s_up):
        _assert_empty_diag(obj.diagnostics, uid_dtype)
    assert "diagnostics" in repr(p_one)
    assert "diagnostics" in repr(s_ok)

    # All entities fail via insufficient history.
    short_df = _simple_panel(*uids, length=2)
    s_fail = fc_mix.select_forecast(short_df, h=2, n_windows=1, errors="isolate", include_diagnostics=True)
    assert s_fail.status == "failed"
    _assert_empty_diag(s_fail.diagnostics, uid_dtype)
    _assert_empty_diag(s_fail.reselect(score_unit="window_total").diagnostics, uid_dtype)

    su_fail = sess.update(short_df)
    assert su_fail.status == "failed"
    _assert_empty_diag(su_fail.diagnostics, uid_dtype)
    assert su_fail.cache_report.evicted == tuple(sorted(uids))

    # Mutating empty diagnostics table does not pollute subsequent reselect calls.
    s_ok.diagnostics["extra"] = 1
    s_ok.diagnostics.columns = ["a", "b", "c", "d", "e"]
    _assert_empty_diag(s_ok.reselect(metric="mae").diagnostics, uid_dtype)


def test_baseline_only_does_not_import_optional_packages():
    df = _simple_panel("A")
    fc = Forecaster(models=[Naive(), SeasonalNaive(2)], freq=1)
    before = {name for name in sys.modules if name.startswith(("batchforecast_ets", "batchforecast_arima"))}
    sel = fc.select_forecast(df, h=2, n_windows=1, include_diagnostics=True)
    _assert_empty_diag(sel.diagnostics, "str")
    after = {name for name in sys.modules if name.startswith(("batchforecast_ets", "batchforecast_arima"))}
    assert after == before


def test_baseline_diagnostics_session_rollback_on_view_failure():
    df = _simple_panel("A", "B")
    fc = Forecaster(models=[Naive(), SeasonalNaive(2)], freq=1)
    s = fc.session(h=2, n_windows=1, include_diagnostics=True)
    r1 = s.update(df)
    _assert_empty_diag(r1.diagnostics, "str")
    assert r1.cache_report.recomputed == ("A", "B")

    def boom(batch, report):
        raise RuntimeError("injected view failure")

    with pytest.raises(RuntimeError, match="injected view failure"):
        s._engine._update_view(df.assign(y=df["y"] + 1.0), boom)

    r2 = s.update(df)
    assert r2.cache_report.reused == ("A", "B")
    assert r2.cache_report.recomputed == ()
    assert r2.cache_report.evicted == ()
    _assert_empty_diag(r2.diagnostics, "str")


# ---------------------------------------------------------------------------
# Dual optional-package tests (AutoETS + AutoARIMA)
# ---------------------------------------------------------------------------


def _spy_fits(monkeypatch):
    import batchforecast_arima
    import batchforecast_arima.models as arima_models
    import batchforecast_ets
    import batchforecast_ets.models as ets_models

    calls: list[tuple[str, int, tuple[int, ...] | None]] = []
    for pkg_name, pkg, mod in (
        ("arima", batchforecast_arima, arima_models),
        ("ets", batchforecast_ets, ets_models),
    ):
        orig = mod.fit_and_forecast

        def spy(y, spec, h, *, levels=None, _orig=orig, _pkg=pkg_name):
            calls.append((_pkg, len(y), None if levels is None else tuple(levels)))
            return _orig(y, spec, h) if levels is None else _orig(y, spec, h, levels=levels)

        # Patch both the submodule binding (used by forecast_series) and package re-export
        # (used by _Candidate.native); both call the saved original directly to avoid double-counting.
        monkeypatch.setattr(mod, "fit_and_forecast", spy)
        monkeypatch.setattr(pkg, "fit_and_forecast", spy)
    return calls


def _expected_ets_row(uid, alias, y, spec, h):
    import batchforecast_ets

    r = batchforecast_ets.fit_and_forecast(y, spec, h)
    return (uid, alias, f"{r.model} components={r.components} m={int(r.season_length)}", float(r.aicc))


def _expected_arima_row(uid, alias, y, spec, h):
    import batchforecast_arima

    r = batchforecast_arima.fit_and_forecast(y, spec, h)
    o = r.order
    s = (
        f"ARIMA({o.p},{o.d},{o.q})({o.P},{o.D},{o.Q})[{o.m}] "
        f"drift={'true' if r.has_drift else 'false'} intercept={'true' if r.has_intercept else 'false'}"
    )
    return (uid, alias, s, float(r.aicc))


@pytest.mark.skipif(not HAS_BOTH, reason="requires both batchforecast-ets and batchforecast-arima")
def test_dual_forecast_zero_extra_fits_and_exact_match(monkeypatch):
    import batchforecast_arima
    import batchforecast_ets

    df = _dual_panel(length=32)
    y_a = df.loc[df["unique_id"] == "A", "y"].to_numpy()
    y_b = df.loc[df["unique_id"] == "B", "y"].to_numpy()

    # Deliberately non-alphabetical candidate order and duplicate class aliases.
    models = {
        "z_arima": batchforecast_arima.AutoARIMA(4),
        "base": SeasonalNaive(4),
        "m_ets": batchforecast_ets.AutoETS(4),
        "a_arima": batchforecast_arima.AutoARIMA(1),
    }
    expected = [
        _expected_arima_row("A", "z_arima", y_a, models["z_arima"], 4),
        _expected_ets_row("A", "m_ets", y_a, models["m_ets"], 4),
        _expected_arima_row("A", "a_arima", y_a, models["a_arima"], 4),
        _expected_arima_row("B", "z_arima", y_b, models["z_arima"], 4),
        _expected_ets_row("B", "m_ets", y_b, models["m_ets"], 4),
        _expected_arima_row("B", "a_arima", y_b, models["a_arima"], 4),
    ]
    # Ensure ARIMA structure always prints full seasonal order, period, drift, and intercept.
    for _, alias, structure, _ in expected:
        if "arima" in alias:
            assert ")[" in structure
            assert "drift=" in structure
            assert "intercept=" in structure
        else:
            assert structure.startswith("ETS(")
            assert "components=" in structure
            assert " m=" in structure

    calls = _spy_fits(monkeypatch)
    fc = Forecaster(models=models, freq=1)

    for mode_kwargs in (
        {},
        {"levels": [80, 95]},
        {"levels": [80], "calibration_windows": 2},
    ):
        calls.clear()
        off = fc.forecast(df, h=4, include_diagnostics=False, **mode_kwargs)
        off_calls = list(calls)

        calls.clear()
        on = fc.forecast(df, h=4, include_diagnostics=True, **mode_kwargs)
        on_calls = list(calls)

        assert on_calls == off_calls
        # 2 entities * (2 arima + 1 ets) * (1 + K)
        k = mode_kwargs.get("calibration_windows", 0)
        assert len(on_calls) == 2 * 3 * (1 + k)
        assert off.diagnostics is None
        pd.testing.assert_frame_equal(on.future, off.future, check_exact=True)
        if off.future_intervals is None:
            assert on.future_intervals is None
        else:
            pd.testing.assert_frame_equal(on.future_intervals, off.future_intervals, check_exact=True)
        _check_diag_values(on.diagnostics, expected, "str")


@pytest.mark.skipif(not HAS_BOTH, reason="requires both batchforecast-ets and batchforecast-arima")
def test_dual_single_model_forecast_and_aicc_nan_inf(monkeypatch):
    import batchforecast_arima
    import batchforecast_ets

    # Constant series produces NaN AICc in AutoARIMA.
    df_const = pd.DataFrame({"unique_id": ["C"] * 16, "ds": np.arange(1, 17), "y": np.full(16, 5.0)})
    y_c = df_const["y"].to_numpy()
    fc_a = Forecaster(models={"const_arima": batchforecast_arima.AutoARIMA(1)}, freq=1)
    p_a = fc_a.forecast(df_const, h=2, include_diagnostics=True)
    assert p_a.mode == "single"
    exp_a = _expected_arima_row("C", "const_arima", y_c, batchforecast_arima.AutoARIMA(1), 2)
    assert math.isnan(exp_a[3])
    assert exp_a[2] == "ARIMA(0,0,0)(0,0,0)[1] drift=false intercept=true"
    _check_diag_values(p_a.diagnostics, [exp_a], "str")

    # Preserve +inf and -inf AICc verbatim.
    orig_ets = batchforecast_ets.fit_and_forecast
    orig_arima = batchforecast_arima.fit_and_forecast

    def ets_pos_inf(y, spec, h, *, levels=None):
        r = orig_ets(y, spec, h) if levels is None else orig_ets(y, spec, h, levels=levels)
        return batchforecast_ets.EtsForecastResult(
            mean=r.mean, model=r.model, components=r.components, error=r.error,
            trend=r.trend, season=r.season, damped=r.damped, season_length=r.season_length,
            aicc=float("inf"), levels=r.levels, lower=r.lower, upper=r.upper,
        )

    def arima_neg_inf(y, spec, h, *, levels=None):
        r = orig_arima(y, spec, h) if levels is None else orig_arima(y, spec, h, levels=levels)
        return batchforecast_arima.ArimaForecastResult(
            mean=r.mean, model=r.model, order=r.order, aicc=float("-inf"),
            has_drift=r.has_drift, has_intercept=r.has_intercept,
            levels=r.levels, lower=r.lower, upper=r.upper,
        )

    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", ets_pos_inf)
    monkeypatch.setattr(batchforecast_arima, "fit_and_forecast", arima_neg_inf)

    fc = Forecaster(
        models={"e": batchforecast_ets.AutoETS(1), "a": batchforecast_arima.AutoARIMA(1)},
        freq=1,
    )
    pred = fc.forecast(df_const, h=2, include_diagnostics=True)
    assert math.isinf(pred.diagnostics.loc[0, "aicc"]) and pred.diagnostics.loc[0, "aicc"] > 0
    assert math.isinf(pred.diagnostics.loc[1, "aicc"]) and pred.diagnostics.loc[1, "aicc"] < 0


@pytest.mark.skipif(not HAS_BOTH, reason="requires both batchforecast-ets and batchforecast-arima")
def test_dual_select_forecast_only_future_fits_and_reselect(monkeypatch):
    import batchforecast_arima
    import batchforecast_ets

    df = _dual_panel(length=36)
    y_a = df.loc[df["unique_id"] == "A", "y"].to_numpy()
    y_b = df.loc[df["unique_id"] == "B", "y"].to_numpy()
    models = {
        "naive": Naive(),
        "ets": batchforecast_ets.AutoETS(4),
        "arima": batchforecast_arima.AutoARIMA(4),
    }
    expected = [
        _expected_ets_row("A", "ets", y_a, models["ets"], 4),
        _expected_arima_row("A", "arima", y_a, models["arima"], 4),
        _expected_ets_row("B", "ets", y_b, models["ets"], 4),
        _expected_arima_row("B", "arima", y_b, models["arima"], 4),
    ]

    calls = _spy_fits(monkeypatch)
    fc = Forecaster(models=models, freq=1)

    for mode_kwargs in (
        {"h": 4, "n_windows": 2, "step_size": 4},
        {"h": 4, "n_windows": 1, "levels": [80]},
        {"h": 4, "n_windows": 1, "levels": [80], "calibration_windows": 2},
    ):
        calls.clear()
        off = fc.select_forecast(df, include_diagnostics=False, **mode_kwargs)
        off_calls = list(calls)

        calls.clear()
        on = fc.select_forecast(df, include_diagnostics=True, **mode_kwargs)
        on_calls = list(calls)

        assert on_calls == off_calls
        w = mode_kwargs["n_windows"]
        k = mode_kwargs.get("calibration_windows", 0)
        assert len(on_calls) == 2 * 2 * (w + 1) * (1 + k)

        for name in ("history", "scores", "future", "points", "summary"):
            pd.testing.assert_frame_equal(getattr(on, name), getattr(off, name), check_exact=True)
        _check_diag_values(on.diagnostics, expected, "str")

        # Verify reselect preserves diagnostics with zero fits.
        calls.clear()
        re_tot = on.reselect(score_unit="window_total")
        re_mse = re_tot.reselect(metric="mse")
        assert calls == []
        _check_diag_values(re_tot.diagnostics, expected, "str")
        _check_diag_values(re_mse.diagnostics, expected, "str")


@pytest.mark.skipif(not HAS_BOTH, reason="requires both batchforecast-ets and batchforecast-arima")
def test_diagnostics_aicc_never_overrides_backtest_selection(monkeypatch):
    import batchforecast_ets

    df = _dual_panel(length=24).loc[lambda d: d["unique_id"] == "A"].reset_index(drop=True)
    orig = batchforecast_ets.fit_and_forecast

    def force_aicc(y, spec, h, *, levels=None):
        r = orig(y, spec, h) if levels is None else orig(y, spec, h, levels=levels)
        # Assign dramatically worse AICc to the first model, better AICc to the second.
        aicc = 1e6 if spec.season_length == 1 else -1e6
        return batchforecast_ets.EtsForecastResult(
            mean=r.mean, model=r.model, components=r.components, error=r.error,
            trend=r.trend, season=r.season, damped=r.damped, season_length=r.season_length,
            aicc=aicc, levels=r.levels, lower=r.lower, upper=r.upper,
        )

    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", force_aicc)
    fc = Forecaster(
        models={"e1": batchforecast_ets.AutoETS(1), "e4": batchforecast_ets.AutoETS(4)},
        freq=1,
    )
    sel_off = fc.select_forecast(df, h=2, n_windows=1, include_diagnostics=False)
    sel_on = fc.select_forecast(df, h=2, n_windows=1, include_diagnostics=True)
    pd.testing.assert_frame_equal(sel_on.scores, sel_off.scores, check_exact=True)
    pd.testing.assert_frame_equal(sel_on.summary, sel_off.summary, check_exact=True)
    assert sel_on.diagnostics["model"].tolist() == ["e1", "e4"]
    assert sel_on.diagnostics["aicc"].tolist() == [1e6, -1e6]
    # Even if e1 wins backtest with much worse AICc, selection follows backtest score only.
    best_model = sel_on.scores.loc[sel_on.scores["selected"], "model"].item()
    assert sel_on.summary["model"].item() == best_model


@pytest.mark.skipif(not HAS_BOTH, reason="requires both batchforecast-ets and batchforecast-arima")
def test_dual_isolation_no_leaks_and_session_cache_reuse(monkeypatch):
    import batchforecast_arima
    import batchforecast_ets

    df = _dual_panel(length=32)
    y_a = df.loc[df["unique_id"] == "A", "y"].to_numpy()
    y_b = df.loc[df["unique_id"] == "B", "y"].to_numpy()
    models = {
        "ets": batchforecast_ets.AutoETS(4),
        "arima": batchforecast_arima.AutoARIMA(4),
    }
    fc = Forecaster(models=models, freq=1)
    expected_ab = [
        _expected_ets_row("A", "ets", y_a, models["ets"], 4),
        _expected_arima_row("A", "arima", y_a, models["arima"], 4),
        _expected_ets_row("B", "ets", y_b, models["ets"], 4),
        _expected_arima_row("B", "arima", y_b, models["arima"], 4),
    ]
    expected_b = expected_ab[2:]

    # Case 1: entity A fails in AutoARIMA future fit AFTER AutoETS succeeded.
    orig_arima = batchforecast_arima.fit_and_forecast

    def fail_a_future(y, spec, h, *, levels=None):
        if len(y) == 32 and abs(float(y[0]) - float(y_a[0])) < 1e-9:
            raise RuntimeError("boom on A arima future")
        return orig_arima(y, spec, h) if levels is None else orig_arima(y, spec, h, levels=levels)

    monkeypatch.setattr(batchforecast_arima, "fit_and_forecast", fail_a_future)
    part = fc.select_forecast(df, h=4, n_windows=1, errors="isolate", include_diagnostics=True)
    assert part.status == "partial"
    assert [f.entity_id for f in part.failures] == ["A"]
    assert part.failures[0].code == "computation_failed"
    _check_diag_values(part.diagnostics, expected_b, "str")
    monkeypatch.setattr(batchforecast_arima, "fit_and_forecast", orig_arima)

    # Case 2: entity A fails future_total overflow AFTER both ETS and ARIMA succeeded.
    orig_total = fc_mod.api._total

    def fail_a_total(values, horizon, uid, model, cutoff, stage):
        if uid == "A" and stage == "future_total":
            raise fc_mod.api._ComputationFailed(uid, model, stage, cutoff=cutoff) from FloatingPointError(
                "injected total overflow"
            )
        return orig_total(values, horizon, uid, model, cutoff, stage)

    monkeypatch.setattr(fc_mod.api, "_total", fail_a_total)
    part2 = fc.select_forecast(df, h=4, n_windows=1, errors="isolate", include_diagnostics=True)
    assert part2.status == "partial"
    assert [f.entity_id for f in part2.failures] == ["A"]
    _check_diag_values(part2.diagnostics, expected_b, "str")
    monkeypatch.setattr(fc_mod.api, "_total", orig_total)

    # Case 3: session cache reuse, eviction, mutation isolation, and reselect.
    calls = _spy_fits(monkeypatch)
    s = fc.session(h=4, n_windows=1, include_diagnostics=True)

    calls.clear()
    r1 = s.update(df)
    assert r1.cache_report.recomputed == ("A", "B")
    assert len(calls) == 2 * 2 * 2
    _check_diag_values(r1.diagnostics, expected_ab, "str")

    # Tamper with returned diagnostics table; must not corrupt session cache or reselect.
    r1.diagnostics.iloc[0, 2] = "TAMPERED"
    r1.diagnostics.iloc[0, 3] = 999999.0
    r1.diagnostics.columns = ["u", "m", "s", "a"]
    _check_diag_values(r1.reselect(metric="mse").diagnostics, expected_ab, "str")

    # Reordered rows + changed index -> cache hit, 0 fits, clean diagnostics.
    calls.clear()
    r2 = s.update(df.iloc[::-1].set_axis(range(100, 100 + len(df))))
    assert r2.cache_report.reused == ("A", "B")
    assert r2.cache_report.recomputed == ()
    assert calls == []
    _check_diag_values(r2.diagnostics, expected_ab, "str")
    assert r2.reselect(score_unit="window_total").cache_report == r2.cache_report
    _check_diag_values(r2.reselect(score_unit="window_total").diagnostics, expected_ab, "str")

    # Revise B: A reused (0 fits), B recomputed (only B's 4 fits).
    df_rev = df.copy()
    df_rev.loc[df_rev["unique_id"] == "B", "y"] += 5.0
    y_b2 = df_rev.loc[df_rev["unique_id"] == "B", "y"].to_numpy()
    expected_rev = expected_ab[:2] + [
        _expected_ets_row("B", "ets", y_b2, models["ets"], 4),
        _expected_arima_row("B", "arima", y_b2, models["arima"], 4),
    ]
    calls.clear()
    r3 = s.update(df_rev)
    assert r3.cache_report.reused == ("A",)
    assert r3.cache_report.recomputed == ("B",)
    assert len(calls) == 2 * 2
    _check_diag_values(r3.diagnostics, expected_rev, "str")

    # Drop A: A evicted, B reused (0 fits).
    calls.clear()
    r4 = s.update(df_rev.loc[df_rev["unique_id"] == "B"].copy())
    assert r4.cache_report.reused == ("B",)
    assert r4.cache_report.evicted == ("A",)
    assert calls == []
    _check_diag_values(r4.diagnostics, expected_rev[2:], "str")


@pytest.mark.skipif(not HAS_BOTH, reason="requires both batchforecast-ets and batchforecast-arima")
def test_diagnostics_does_not_retain_fit_objects(monkeypatch):
    import batchforecast_ets

    refs: list[weakref.ReferenceType] = []

    class _TrackedEtsResult:
        def __init__(self, r):
            self.mean = r.mean
            self.model = r.model
            self.components = r.components
            self.error = r.error
            self.trend = r.trend
            self.season = r.season
            self.damped = r.damped
            self.season_length = r.season_length
            self.aicc = r.aicc
            self.levels = r.levels
            self.lower = r.lower
            self.upper = r.upper

    orig = batchforecast_ets.fit_and_forecast

    def tracked(y, spec, h, *, levels=None):
        raw = orig(y, spec, h) if levels is None else orig(y, spec, h, levels=levels)
        wrapped = _TrackedEtsResult(raw)
        refs.append(weakref.ref(wrapped))
        return wrapped

    monkeypatch.setattr(batchforecast_ets, "fit_and_forecast", tracked)
    df = _dual_panel(length=24)
    fc = Forecaster(models={"ets": batchforecast_ets.AutoETS(4)}, freq=1)
    pred = fc.forecast(df, h=2, include_diagnostics=True)
    sel = fc.select_forecast(df, h=2, n_windows=1, include_diagnostics=True)
    sess = fc.session(h=2, n_windows=1, include_diagnostics=True)
    up = sess.update(df)
    re = up.reselect(metric="mse")
    gc.collect()
    assert refs and all(ref() is None for ref in refs)
    assert len(pred.diagnostics) == 2
    assert len(sel.diagnostics) == 2
    assert len(up.diagnostics) == 2
    assert len(re.diagnostics) == 2


@pytest.mark.skipif(not HAS_BOTH, reason="requires both batchforecast-ets and batchforecast-arima")
def test_dual_int_ids_and_calendar_freq():
    import batchforecast_arima
    import batchforecast_ets

    dates = pd.date_range("2026-01-01", periods=24, freq="D")
    y = 20.0 + np.arange(24, dtype=np.float64) * 0.3 + np.array([1.0, -1.0] * 12)
    df = pd.DataFrame({"unique_id": [101] * 24, "ds": dates, "y": y})
    fc = Forecaster(
        models={"ets": batchforecast_ets.AutoETS(1), "arima": batchforecast_arima.AutoARIMA(1)},
        freq="D",
    )
    sel = fc.select_forecast(df, h=3, n_windows=1, include_diagnostics=True)
    expected = [
        _expected_ets_row(101, "ets", y, batchforecast_ets.AutoETS(1), 3),
        _expected_arima_row(101, "arima", y, batchforecast_arima.AutoARIMA(1), 3),
    ]
    _check_diag_values(sel.diagnostics, expected, "int64")
