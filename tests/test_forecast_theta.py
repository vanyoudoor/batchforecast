"""Integration tests for optional batchforecast-models (AutoTheta) wiring."""

from importlib.util import find_spec
import subprocess
import sys
import types

import numpy as np
import pandas as pd
import pytest

if find_spec("batchforecast_models") is None:
    pytest.skip("batchforecast-models not installed", allow_module_level=True)

from batchforecast.models import AutoTheta, Naive, SeasonalNaive
from batchforecast.pro import ForecastError, Forecaster
from batchforecast_calibration import calibrate_intervals
from batchforecast_models import theta as batchforecast_theta

HAS_ETS = True
HAS_ARIMA = True


def _reference_df(length: int = 64, *, entity_id: str = "S1", offset: float = 0.0) -> pd.DataFrame:
    t = np.arange(length)
    y = (
        40.0
        + offset
        + t * 0.15
        + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
        + np.random.default_rng(17).normal(size=len(t))
    )
    return pd.DataFrame({"unique_id": [entity_id] * length, "ds": np.arange(1, length + 1), "y": y})


def _quarterly_df(length: int = 24, *, entity_id: str = "Q1", offset: float = 0.0) -> pd.DataFrame:
    t = np.arange(length)
    ds = pd.date_range("2018-03-31", periods=length, freq="QE").as_unit("us")
    y = 20.0 + offset + 0.5 * t + np.array([2.5, -1.5, 0.5, -1.5])[t % 4]
    return pd.DataFrame({"unique_id": [entity_id] * length, "ds": ds, "y": y})


_NATIVE_STR_DTYPE = str(pd.Series(["a"]).dtype)


def _assert_empty_diag(df: pd.DataFrame | None, uid_dtype: str = "str") -> None:
    expected_uid_dtype = _NATIVE_STR_DTYPE if uid_dtype == "str" else uid_dtype
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["unique_id", "model", "structure", "aicc"]
    assert len(df) == 0
    assert str(df["unique_id"].dtype) == expected_uid_dtype
    assert str(df["model"].dtype) == _NATIVE_STR_DTYPE
    assert str(df["structure"].dtype) == _NATIVE_STR_DTYPE
    assert str(df["aicc"].dtype) == "float64"


def test_fast_and_accurate_never_probe_theta():
    has_both = HAS_ETS and HAS_ARIMA
    code = f"""
import sys
import numpy as np
import pandas as pd

class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "batchforecast_models.theta" or fullname.startswith("batchforecast_models.theta."):
            raise AssertionError("batchforecast_models.theta probed: " + fullname)

sys.meta_path.insert(0, Guard())
import batchforecast as bf
ds = pd.date_range("2025-01-01", periods=40, freq="D").as_unit("us")
df = pd.DataFrame({{"unique_id": ["A"] * 40, "ds": ds, "y": np.linspace(10.0, 20.0, 40)}})
out_fast = bf.forecast(df, h=7, freq="D", mode="fast")
assert "batchforecast_models.theta" not in sys.modules
assert set(out_fast["model"]).issubset({{"Naive", "SeasonalNaive"}})
if {has_both!r}:
    out_acc = bf.forecast(df, h=7, freq="D", mode="accurate")
    assert "batchforecast_models.theta" not in sys.modules
    assert "AutoTheta" not in set(out_acc["model"])
else:
    try:
        bf.forecast(df, h=7, freq="D", mode="accurate")
    except ImportError as exc:
        assert "batchforecast-theta" not in str(exc)
    else:
        raise AssertionError("expected ImportError for missing accurate deps")
print("THETA_ISOLATION_OK")
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "THETA_ISOLATION_OK" in proc.stdout


def test_single_and_mixed_candidates_match_standalone_public_api():
    assert AutoTheta is batchforecast_theta.AutoTheta
    df = _reference_df()
    y = df["y"].to_numpy()
    spec = batchforecast_theta.AutoTheta(4)

    fc_single = Forecaster(models={"theta": spec}, freq=1)
    pred = fc_single.forecast(df, h=4)
    bt = fc_single.backtest(df, h=4, windows=2, step=4)
    sel = fc_single.select(df, h=4, windows=2, step=4)

    expected_fut = batchforecast_theta.forecast_series(y, spec, 4)
    expected_w1 = batchforecast_theta.forecast_series(y[:56], spec, 4)
    expected_w2 = batchforecast_theta.forecast_series(y[:60], spec, 4)

    np.testing.assert_array_equal(pred.candidates["forecast"].to_numpy(), expected_fut)
    np.testing.assert_array_equal(
        bt.history.loc[bt.history["cutoff"] == 56, "forecast"].to_numpy(), expected_w1
    )
    np.testing.assert_array_equal(
        bt.history.loc[bt.history["cutoff"] == 60, "forecast"].to_numpy(), expected_w2
    )
    pd.testing.assert_frame_equal(bt.history, sel.history, check_exact=True)
    pd.testing.assert_frame_equal(bt.scores, sel.scores, check_exact=True)
    pd.testing.assert_frame_equal(pred.candidates, sel.candidates, check_exact=True)
    np.testing.assert_array_equal(sel.forecast["forecast"].to_numpy(), expected_fut)

    fc_mix = Forecaster(models=[SeasonalNaive(4), AutoTheta(4)], freq=1)
    assert list(fc_mix.models) == ["SeasonalNaive", "AutoTheta"]
    mix_sel = fc_mix.select(df, h=4, windows=2, step=4)
    cold_mse = fc_mix.select(df, h=4, windows=2, step=4, metric="mse")
    resel_mse = mix_sel.reselect(metric="mse")
    for attr in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(resel_mse, attr), getattr(cold_mse, attr), check_exact=True)


def test_negative_observations_accepted():
    df = pd.DataFrame({
        "unique_id": ["N1"] * 24,
        "ds": np.arange(1, 25),
        "y": np.array([-15.0 + 0.4 * i + (i % 4) * 2.0 for i in range(24)], dtype=np.float64),
    })
    spec = AutoTheta(4)
    expected = batchforecast_theta.forecast_series(df["y"].to_numpy(), spec, 3)

    fc = Forecaster(models={"theta": spec, "naive": Naive()}, freq=1)
    pred = fc.forecast(df, h=3)
    theta_pred = pred.candidates.loc[pred.candidates["model"] == "theta", "forecast"].to_numpy()
    np.testing.assert_array_equal(theta_pred, expected)

    sel = fc.select(df, h=3, windows=2, step=3)
    assert sel.status == "ok"


def test_short_history_and_calibration_precheck():
    spec = AutoTheta(4)
    fc = Forecaster(models={"theta": spec}, freq=1)

    short3 = pd.DataFrame({"unique_id": ["A"] * 3, "ds": [1, 2, 3], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(ForecastError) as err:
        fc.forecast(short3, h=2)
    assert err.value.code == "insufficient_history"
    assert err.value.context["required"] == 4
    assert err.value.context["actual"] == 3

    # windows=2, h=3 => outer_span=6; required=6+4=10.
    short9 = pd.DataFrame({"unique_id": ["A"] * 9, "ds": range(1, 10), "y": np.arange(9.0)})
    with pytest.raises(ForecastError) as err:
        fc.select(short9, h=3, windows=2, step=3)
    assert err.value.code == "insufficient_history"
    assert err.value.context["required"] == 10
    assert err.value.context["actual"] == 9

    # calibration_windows=2, h=3 => cal_span=6; required=6+4=10.
    with pytest.raises(ForecastError) as err:
        fc.forecast(short9, h=3, levels=[80], calibration_windows=2)
    assert err.value.code == "insufficient_history"
    assert err.value.context["required"] == 10
    assert err.value.context["actual"] == 9

    exact4 = pd.DataFrame({"unique_id": ["A"] * 4, "ds": [1, 2, 3, 4], "y": [2.0, 4.0, 3.0, 5.0]})
    pred = fc.forecast(exact4, h=2)
    expected = batchforecast_theta.forecast_series(exact4["y"].to_numpy(), spec, 2)
    np.testing.assert_array_equal(pred.candidates["forecast"].to_numpy(), expected)


def test_invalid_specs_impostors_and_bad_parameters(monkeypatch):
    for bad in (0, -1, True, False, 1.5, "4", np.timedelta64(4, "D")):
        with pytest.raises(ValueError) as err:
            AutoTheta(bad)
        assert getattr(err.value, "code", None) == "invalid_option"
        assert err.value.context["parameter"] == "season_length"

    with pytest.raises(ForecastError) as err:
        Forecaster(models=[AutoTheta], freq=1)
    assert err.value.code == "invalid_option"
    assert "instantiate" in str(err.value)

    with pytest.raises(ForecastError) as err:
        Forecaster(models=[AutoTheta(1), AutoTheta(4)], freq=1)
    assert err.value.code == "invalid_option"

    impostor_same_mod = type("AutoTheta", (), {"__module__": "batchforecast_models.theta.models"})()
    with pytest.raises(ForecastError) as err:
        Forecaster(models=[impostor_same_mod], freq=1)
    assert err.value.code == "invalid_option"
    assert "installed batchforecast-models package" in str(err.value)

    impostor_other = type("AutoTheta", (), {"__module__": "other_pkg.models"})()
    with pytest.raises(ForecastError) as err:
        Forecaster(models={"theta": impostor_other}, freq=1)
    assert err.value.code == "invalid_option"
    assert "installed batchforecast-models package" in str(err.value)

    legacy = type("AutoTheta", (), {"__module__": "ts_theta.models"})()
    with pytest.raises(ForecastError) as err:
        Forecaster(models={"theta": legacy}, freq=1)
    assert err.value.code == "invalid_option"
    assert "legacy module 'ts_theta'" in str(err.value)

    pkg = types.ModuleType("batchforecast_models")
    pkg.__path__ = []
    broken = types.ModuleType("batchforecast_models.theta")

    def _missing_dep(name):
        raise ModuleNotFoundError("No module named 'statsmodels'", name="statsmodels")

    broken.__getattr__ = _missing_dep
    monkeypatch.setitem(sys.modules, "batchforecast_models", pkg)
    monkeypatch.setitem(sys.modules, "batchforecast_models.theta", broken)
    from batchforecast._models import _resolve_candidate

    with pytest.raises(ModuleNotFoundError, match="statsmodels") as info:
        _resolve_candidate("theta", impostor_same_mod)
    assert info.value.name == "statsmodels"


def test_non_native_intervals_refused_and_calibrated_works(monkeypatch):
    df = _reference_df()
    y = df["y"].to_numpy()
    spec = AutoTheta(4)
    fc = Forecaster(models={"theta": spec}, freq=1)

    for method, kwargs in (
        ("forecast", dict(h=2, levels=[80])),
        ("backtest", dict(h=2, windows=2, levels=[80])),
        ("select", dict(h=2, windows=2, levels=[80])),
        ("session", dict(h=2, windows=2, levels=[80])),
    ):
        with pytest.raises(ForecastError) as err:
            if method == "session":
                fc.session(**kwargs)
            else:
                getattr(fc, method)(df, **kwargs)
        assert err.value.code == "invalid_option"
        assert err.value.context["parameter"] == "levels"
        assert err.value.context["model"] == "theta"

    calls = []
    real_pt = batchforecast_theta.forecast_series

    def spy_pt(arr, sp, h):
        calls.append((len(arr), sp.season_length, h))
        return real_pt(arr, sp, h)

    def fail_fit(*args, **kwargs):
        raise AssertionError("fit_and_forecast must not be called for calibrated AutoTheta")

    monkeypatch.setattr(batchforecast_theta, "forecast_series", spy_pt)
    monkeypatch.setattr(batchforecast_theta, "fit_and_forecast", fail_fit)

    pred = fc.forecast(df, h=2, levels=[90, 80], calibration_windows=3)
    assert calls == [(64, 4, 2), (58, 4, 2), (60, 4, 2), (62, 4, 2)]

    point = real_pt(y, spec, 2)
    abs_err = np.vstack([
        np.abs(y[58:60] - real_pt(y[:58], spec, 2)),
        np.abs(y[60:62] - real_pt(y[:60], spec, 2)),
        np.abs(y[62:64] - real_pt(y[:62], spec, 2)),
    ])
    expected_cal = calibrate_intervals(point, abs_err, (80, 90))
    np.testing.assert_array_equal(pred.candidates["forecast"].to_numpy(), point)
    for lv in (80, 90):
        np.testing.assert_array_equal(pred.candidates[f"lower_{lv}"].to_numpy(), expected_cal.lower[lv])
        np.testing.assert_array_equal(pred.candidates[f"upper_{lv}"].to_numpy(), expected_cal.upper[lv])
    assert pred.calibration_meta is not None
    assert pred.calibration_meta.calibration_windows == 3


def test_diagnostics_omits_theta_and_never_calls_fit_and_forecast(monkeypatch):
    df = _reference_df()

    def fail_fit(*args, **kwargs):
        raise AssertionError("batchforecast_models.theta.fit_and_forecast must not be called")

    monkeypatch.setattr(batchforecast_theta, "fit_and_forecast", fail_fit)

    fc = Forecaster(models={"theta": AutoTheta(4), "naive": Naive()}, freq=1)
    pred = fc.forecast(df, h=2, include_diagnostics=True)
    sel = fc.select(df, h=2, windows=2, include_diagnostics=True)
    sess = fc.session(h=2, windows=2, include_diagnostics=True)
    upd = sess.update(df)

    for obj in (pred, sel, upd, sel.reselect(metric="mse")):
        _assert_empty_diag(obj.diagnostics, "str")


def test_quarterly_qe_season_length_4_lifecycle():
    q_a = _quarterly_df(20, entity_id="Q1", offset=0.0)
    q_b = _quarterly_df(20, entity_id="Q2", offset=10.0)
    df = pd.concat([q_a, q_b], ignore_index=True)

    fc = Forecaster(models={"theta": AutoTheta(4), "naive": Naive()}, freq="QE")
    pred = fc.forecast(df, h=4)
    bt = fc.backtest(df, h=4, windows=2, step=4)
    sel = fc.select(df, h=4, windows=2, step=4)

    expected_q1 = batchforecast_theta.forecast_series(q_a["y"].to_numpy(), AutoTheta(4), 4)
    theta_q1 = pred.candidates.loc[
        (pred.candidates["unique_id"] == "Q1") & (pred.candidates["model"] == "theta"),
        "forecast",
    ].to_numpy()
    np.testing.assert_array_equal(theta_q1, expected_q1)
    pd.testing.assert_frame_equal(bt.history, sel.history, check_exact=True)
    pd.testing.assert_frame_equal(pred.candidates, sel.candidates, check_exact=True)

    sess = fc.session(h=4, windows=2, step=4)
    r1 = sess.update(df)
    assert r1.status == "ok"
    assert r1.cache_report.recomputed == ("Q1", "Q2")

    q_a_ext = _quarterly_df(21, entity_id="Q1", offset=0.0).iloc[[-1]]
    r2 = sess.patch(append=q_a_ext)
    assert r2.status == "ok"
    assert r2.cache_report.reused == ("Q2",)
    assert r2.cache_report.recomputed == ("Q1",)

    df_ext = pd.concat([df, q_a_ext], ignore_index=True)
    cold = fc.select(df_ext, h=4, windows=2, step=4)
    for attr in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(r2, attr), getattr(cold, attr), check_exact=True)

    q_b_rep = q_b.iloc[[-1]].assign(y=q_b["y"].iloc[-1] + 5.0)
    r3 = sess.patch(correct=q_b_rep)
    assert r3.cache_report.reused == ("Q1",)
    assert r3.cache_report.recomputed == ("Q2",)

    r4 = sess.patch(remove=["Q2"])
    assert r4.cache_report.reused == ("Q1",)
    assert r4.cache_report.evicted == ("Q2",)


def test_single_step_append_window_reuse_and_call_counts(monkeypatch):
    calls = []
    real_pt = batchforecast_theta.forecast_series

    def spy_pt(arr, sp, h):
        calls.append((len(arr), float(arr[0]), h))
        return real_pt(arr, sp, h)

    monkeypatch.setattr(batchforecast_theta, "forecast_series", spy_pt)

    df0 = _reference_df(20, entity_id="A")
    df1 = _reference_df(21, entity_id="A")
    fc = Forecaster(models={"theta": AutoTheta(4)}, freq=1)
    sess = fc.session(h=1, backtest_h=1, windows=3, step=1)

    r0 = sess.update(df0)
    assert r0.status == "ok"
    assert len(calls) == 4  # 3 backtest origins + 1 future origin
    assert r0.cache_report.reused_windows == 0

    calls.clear()
    r1 = sess.update(df1)
    assert r1.status == "ok"
    assert r1.cache_report.reused == ()
    assert r1.cache_report.recomputed == ("A",)
    assert r1.cache_report.reused_windows == 3
    assert len(calls) == 1  # only the new future origin
    assert calls[0][0] == 21

    cold = fc.select(df1, h=1, backtest_h=1, windows=3, step=1)
    for attr in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(r1, attr), getattr(cold, attr), check_exact=True)

    # Interior modification breaks append prefix and recomputes all 4 origins.
    df2 = _reference_df(22, entity_id="A")
    df2.loc[5, "y"] += 1.0
    calls.clear()
    r2 = sess.update(df2)
    assert r2.cache_report.reused_windows == 0
    assert len(calls) == 4

    # Diagnostics mode disables window reuse.
    sess_diag = fc.session(h=1, backtest_h=1, windows=3, step=1, include_diagnostics=True)
    calls.clear()
    sess_diag.update(df0)
    assert len(calls) == 4
    calls.clear()
    rd1 = sess_diag.update(df1)
    assert rd1.cache_report.reused_windows == 0
    assert len(calls) == 4


def test_fit_failure_strict_isolate_and_non_expected_not_swallowed(monkeypatch):
    bad = pd.DataFrame({
        "unique_id": ["A"] * 12,
        "ds": np.arange(1, 13),
        "y": np.linspace(1e200, 2e200, 12, dtype=np.float64),
    })
    good = _reference_df(20, entity_id="B")
    fc = Forecaster(models={"theta": AutoTheta(4)}, freq=1)

    with pytest.raises(ForecastError) as err:
        fc.forecast(bad, h=2)
    assert err.value.code == "computation_failed"
    assert err.value.context["entity_id"] == "A"
    assert err.value.context["model"] == "theta"
    assert isinstance(err.value.__cause__.__cause__, RuntimeError)

    batch = fc.select(pd.concat([bad, good], ignore_index=True), h=2, windows=1, errors="isolate")
    assert batch.status == "partial"
    failure, = batch.failures
    assert (failure.entity_id, failure.code, failure.stage) == ("A", "computation_failed", "point")
    assert failure.context["model"] == "theta"

    strict_good = fc.select(good, h=2, windows=1)
    for attr in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(batch, attr), getattr(strict_good, attr), check_exact=True)

    # Missing C++ extension error must NOT be swallowed by errors="isolate".
    import batchforecast_models.theta.models as theta_models

    def broken_loader():
        raise ImportError("batchforecast_models.theta C++ extension (_lib) is not available")

    monkeypatch.setattr(theta_models, "_load_kernel", broken_loader)
    with pytest.raises(ImportError, match="_lib"):
        fc.select(good, h=2, windows=1, errors="isolate")


def test_unexpected_value_error_not_swallowed_in_isolate(monkeypatch):
    good = _reference_df(20, entity_id="B")
    fc = Forecaster(models={"theta": AutoTheta(4)}, freq=1)

    def bug_defect(*args, **kwargs):
        raise ValueError("injected programming bug")

    monkeypatch.setattr(batchforecast_theta, "forecast_series", bug_defect)
    with pytest.raises(ValueError, match="injected programming bug"):
        fc.select(good, h=2, windows=1, errors="isolate")


def test_output_tampering_and_session_rollback_and_cold_consistency():
    df = pd.concat([_reference_df(20, entity_id="A"), _reference_df(20, entity_id="B", offset=5.0)], ignore_index=True)
    fc = Forecaster(models={"theta": AutoTheta(4), "naive": Naive()}, freq=1)
    cold = fc.select(df, h=2, windows=2, step=2)

    sess = fc.session(h=2, windows=2, step=2)
    r1 = sess.update(df)
    r1.forecast["forecast"] = -999.0
    r1.candidates["forecast"] = -999.0
    r1.history["forecast"] = -999.0

    r1_resel = r1.reselect(metric="mae")
    for attr in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(r1_resel, attr), getattr(cold, attr), check_exact=True)

    r2 = sess.update(df)
    assert r2.cache_report.reused == ("A", "B")
    assert r2.cache_report.recomputed == ()
    for attr in ("history", "scores", "candidates", "forecast", "summary"):
        pd.testing.assert_frame_equal(getattr(r2, attr), getattr(cold, attr), check_exact=True)

    # Transactional patch rollback on bad entity conflict.
    with pytest.raises(ForecastError) as err:
        sess.patch(remove=["NO_SUCH_ID"])
    assert err.value.code == "patch_conflict"

    r3 = sess.update(df)
    assert r3.cache_report.reused == ("A", "B")
    assert r3.cache_report.recomputed == ()

    # Injected view failure rolls back snapshot.
    def boom(batch, report):
        raise RuntimeError("injected view failure")

    with pytest.raises(RuntimeError, match="injected view failure"):
        sess._engine._update_view(df.assign(y=df["y"] + 1.0), boom)

    r4 = sess.update(df)
    assert r4.cache_report.reused == ("A", "B")
    assert r4.cache_report.recomputed == ()


def test_session_detects_batchforecast_theta_implementation_change(monkeypatch):
    df = _reference_df(20, entity_id="A")
    sess = Forecaster(models={"theta": AutoTheta(4)}, freq=1).session(h=2, windows=1)
    assert sess.update(df).failures == ()

    real_pt = batchforecast_theta.forecast_series
    with monkeypatch.context() as ctx:
        ctx.setattr(batchforecast_theta, "forecast_series", lambda *a, **kw: real_pt(*a, **kw))
        with pytest.raises(RuntimeError, match=r"implementation changed at batchforecast_models\.theta\.forecast_series"):
            sess.update(df)

    real_fit = batchforecast_theta.fit_and_forecast
    with monkeypatch.context() as ctx:
        ctx.setattr(batchforecast_theta, "fit_and_forecast", lambda *a, **kw: real_fit(*a, **kw))
        with pytest.raises(RuntimeError, match=r"implementation changed at batchforecast_models\.theta\.fit_and_forecast"):
            sess.update(df)


@pytest.mark.skipif(not (HAS_ETS and HAS_ARIMA), reason="requires batchforecast-models")
def test_coexistence_with_ets_and_arima():
    from batchforecast.models import AutoARIMA, AutoETS

    df = _reference_df(64, entity_id="S1")
    y = df["y"].to_numpy()

    fc = Forecaster(
        models={"theta": AutoTheta(4), "ets": AutoETS(4), "arima": AutoARIMA(4)},
        freq=1,
    )
    sel = fc.select(df, h=4, windows=2, step=4, levels=[80], calibration_windows=2, include_diagnostics=True)
    assert sel.status == "ok"
    assert set(sel.diagnostics["model"]) == {"ets", "arima"}
    assert "theta" not in set(sel.diagnostics["model"])

    expected_theta = batchforecast_theta.forecast_series(y, AutoTheta(4), 4)
    got_theta = sel.candidates.loc[sel.candidates["model"] == "theta", "forecast"].to_numpy()
    np.testing.assert_array_equal(got_theta, expected_theta)

    resel = sel.reselect(metric="mse")
    assert set(resel.diagnostics["model"]) == {"ets", "arima"}

    sess = fc.session(h=4, windows=2, step=4, include_diagnostics=True)
    r1 = sess.update(df)
    assert r1.status == "ok"
    assert set(r1.diagnostics["model"]) == {"ets", "arima"}
