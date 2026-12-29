from __future__ import annotations

import array
import datetime
from decimal import Decimal
from fractions import Fraction
import math
import random
import warnings

import numpy as np
import pytest

import batchforecast_models.theta as bft
from batchforecast_models.theta import (
    AutoTheta,
    CandidateDiagnostic,
    ThetaForecastResult,
    fit_and_forecast,
    forecast_series,
    required_history,
)
from batchforecast_models.theta._kernel import _lib as kernel_lib
from batchforecast_models.theta._kernel import theta as kernel_theta

_MAX_SAFE_INT = 1 << 53


def _seasonal_positive(n: int = 64, m: int = 4) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    pattern = np.array([3.0, -2.0, 1.0, -2.0])
    return 40.0 + 0.15 * t + pattern[t.astype(int) % m]


def _trend_series(n: int = 40, start: float = 10.0, slope: float = 0.5) -> np.ndarray:
    t = np.arange(n, dtype=np.float64)
    return start + slope * t + 0.3 * np.sin(t * 0.9)


def test_public_api_and_surface():
    assert set(bft.__all__) == {
        "AutoTheta",
        "CandidateDiagnostic",
        "ThetaForecastResult",
        "fit_and_forecast",
        "forecast_series",
        "required_history",
    }
    spec = AutoTheta()
    assert spec.season_length == 1
    assert required_history(spec) == 4

    y = _trend_series(24)
    with pytest.raises(TypeError):
        fit_and_forecast(y, spec, h=4, levels=[80])  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        fit_and_forecast(y, {"season_length": 1}, h=4)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        forecast_series(y, {"season_length": 1}, h=4)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        required_history({"season_length": 1})  # type: ignore[arg-type]

    # Only validated C++ entry points are exposed.
    theta_mod = kernel_lib.theta
    for name in ("optimize", "pegels_resid", "forecast", "ModelType", "TOL", "MAX_ITER", "MAX_NMSE"):
        assert hasattr(theta_mod, name)
    for removed in ("init_state", "calc", "update", "optimize_dist", "target_fn_dist"):
        assert not hasattr(theta_mod, removed)


def test_parameter_validation_rejects_pseudo_integers():
    class IndexOnly:
        def __index__(self) -> int:
            return 4

    spec = AutoTheta(np.uint64(4))
    assert type(spec.season_length) is int and spec.season_length == 4
    y = _trend_series(16)

    bad_values = [
        0,
        -1,
        True,
        False,
        np.bool_(True),
        1.0,
        np.float64(4.0),
        "4",
        4 + 0j,
        None,
        np.timedelta64(4, "ns"),
        np.timedelta64(4, "D"),
        np.timedelta64("NaT", "ns"),
        Fraction(4, 1),
        Decimal(4),
        IndexOnly(),
    ]
    for bad in bad_values:
        with pytest.raises(ValueError) as exc_s:
            AutoTheta(season_length=bad)  # type: ignore[arg-type]
        assert exc_s.value.code == "invalid_option"
        assert exc_s.value.context == {"parameter": "season_length"}

        with pytest.raises(ValueError) as exc_h:
            fit_and_forecast(y, spec, h=bad)  # type: ignore[arg-type]
        assert exc_h.value.code == "invalid_option"
        assert exc_h.value.context == {"parameter": "h"}

        with pytest.raises(ValueError) as exc_fh:
            forecast_series(y, spec, h=bad)  # type: ignore[arg-type]
        assert exc_fh.value.code == "invalid_option"
        assert exc_fh.value.context == {"parameter": "h"}


@pytest.mark.parametrize(
    "bad_y",
    [
        # 1) timedelta64 / datetime64 / Python date-time durations
        np.array([1, 2, 3, 4], dtype="timedelta64[ns]"),
        np.array([1, 2, 3, 4], dtype="timedelta64[D]"),
        np.array([1, 2, "NaT", 4], dtype="timedelta64[ns]"),
        np.array([1, 2, 3, 4], dtype="datetime64[D]"),
        [np.timedelta64(1, "s"), np.timedelta64(2, "s"), np.timedelta64(3, "s"), np.timedelta64(4, "s")],
        [1.0, 2.0, np.timedelta64("NaT", "ns"), 4.0],
        [1.0, 2.0, np.datetime64("NaT", "ns"), 4.0],
        [datetime.timedelta(days=1), datetime.timedelta(days=2), datetime.timedelta(days=3), datetime.timedelta(days=4)],
        [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2), datetime.date(2024, 1, 3), datetime.date(2024, 1, 4)],
        # 2) mixed bool/integer/float lists and boolean arrays
        [True, 1, 2, 3],
        [1, False, 2, 3],
        [1.0, True, 2.0, 3.0],
        [1.0, np.bool_(False), 2.0, 3.0],
        np.array([True, False, True, False], dtype=np.bool_),
        np.array([1.0, True, 2.0, 3.0], dtype=object),
        # 3) integers exceeding exact float64 range +-2**53
        np.array([_MAX_SAFE_INT + 1, 1, 2, 3], dtype=np.int64),
        np.array([-(_MAX_SAFE_INT + 1), 1, 2, 3], dtype=np.int64),
        np.array([_MAX_SAFE_INT + 1, 1, 2, 3], dtype=np.uint64),
        [_MAX_SAFE_INT + 1, 1, 2, 3],
        [-(_MAX_SAFE_INT + 1), 1, 2, 3],
        [1.0, _MAX_SAFE_INT + 1, 2.0, 3.0],
        [1.0, np.int64(_MAX_SAFE_INT + 1), 2.0, 3.0],
        [10**400, 1.0, 2.0, 3.0],
        range(_MAX_SAFE_INT, _MAX_SAFE_INT + 5),
        array.array("q", [_MAX_SAFE_INT + 1, 1, 2, 3]),
        # 4) masked arrays (nomask, all-False, with True, masked element in list)
        np.ma.array([1.0, 2.0, 3.0, 4.0]),
        np.ma.array([1.0, 2.0, 3.0, 4.0], mask=[False, False, False, False]),
        np.ma.array([1.0, 2.0, 3.0, 4.0], mask=[False, True, False, False]),
        [1.0, np.ma.masked, 3.0, 4.0],
        # Complex, object, string, bytes, non-1D, non-finite, scalar, short
        np.array([1 + 0j, 2 + 0j, 3 + 0j, 4 + 0j]),
        [1.0, 2 + 1j, 3.0, 4.0],
        np.array(["1", "2", "3", "4"]),
        np.array([1.0, "2", 3.0, 4.0], dtype=object),
        "1234",
        b"1234",
        {"a": 1, "b": 2, "c": 3, "d": 4},
        None,
        np.array(1.0),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        [[1.0, 2.0], [3.0, 4.0]],
        [1.0, np.array(2.0), 3.0, 4.0],
        [1.0, np.nan, 3.0, 4.0],
        [1.0, np.inf, 3.0, 4.0],
        [1.0, -np.inf, 3.0, 4.0],
        [1.0, 2.0, None, 4.0],
        [],
        [1.0],
        [1.0, 2.0],
        [1.0, 2.0, 3.0],
        range(3),
        memoryview(np.array([[1.0, 2.0], [3.0, 4.0]])),
    ],
)
def test_bad_inputs_rejected(bad_y):
    spec = AutoTheta(season_length=1)
    with pytest.raises(ValueError):
        fit_and_forecast(bad_y, spec, h=2)
    with pytest.raises(ValueError):
        forecast_series(bad_y, spec, h=2)


def test_longdouble_rejected_when_wider_than_float64():
    if np.dtype(np.longdouble).itemsize > 8:
        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.longdouble)
        with pytest.raises(ValueError, match="extended-precision"):
            fit_and_forecast(arr, AutoTheta(), h=2)
        with pytest.raises(ValueError, match="extended-precision"):
            fit_and_forecast([1.0, np.longdouble(2.0), 3.0, 4.0], AutoTheta(), h=2)


def test_exact_safe_int_boundary_and_memoryview_accepted():
    spec = AutoTheta(season_length=1)
    y_bound = [float(_MAX_SAFE_INT), -float(_MAX_SAFE_INT), 0.0, 1.0]
    y_int = [_MAX_SAFE_INT, -_MAX_SAFE_INT, 0, 1]
    r1 = fit_and_forecast(y_int, spec, h=2)
    r2 = fit_and_forecast(y_bound, spec, h=2)
    np.testing.assert_array_equal(r1.mean, r2.mean)

    # Constant at exact safe int boundary
    r_const = fit_and_forecast([_MAX_SAFE_INT] * 6, spec, h=2)
    assert r_const.model == "STM"
    assert r_const.fallback_reason == "constant_series"

    # Valid memoryview, array.array, range
    mv = memoryview(np.arange(1.0, 11.0, dtype=np.float64))
    assert np.all(np.isfinite(forecast_series(mv, spec, h=3)))
    arr = array.array("d", [float(i) + 1.0 for i in range(10)])
    assert np.all(np.isfinite(forecast_series(arr, spec, h=3)))
    assert np.all(np.isfinite(forecast_series(range(10), spec, h=3)))


def test_immutability_no_aliasing_no_rng_and_non_contiguous():
    raw = _seasonal_positive(64, 4)
    snapshot = raw.copy()
    raw.flags.writeable = False

    py_state = random.getstate()
    np_state = np.random.get_state()

    spec = AutoTheta(season_length=4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = fit_and_forecast(raw, spec, h=4)
    assert not caught
    assert random.getstate() == py_state
    assert np_state[0] == np.random.get_state()[0]
    np.testing.assert_array_equal(np_state[1], np.random.get_state()[1])
    assert np_state[2:] == np.random.get_state()[2:]

    np.testing.assert_array_equal(raw, snapshot)
    assert not res.mean.flags.writeable
    assert not np.shares_memory(res.mean, raw)
    with pytest.raises(TypeError):
        res.params["alpha"] = 0.2  # type: ignore[index]
    with pytest.raises(TypeError):
        res.candidates[0].params["alpha"] = 0.2  # type: ignore[index]

    pts = forecast_series(raw, spec, h=4)
    assert pts.dtype == np.float64
    assert pts.flags.writeable
    assert not np.shares_memory(pts, res.mean)
    assert not np.shares_memory(pts, raw)
    pts[0] += 100.0
    np.testing.assert_array_equal(res.mean, fit_and_forecast(raw, spec, h=4).mean)

    # Non-contiguous slice and reversed view
    mat = np.column_stack([raw, np.arange(len(raw), dtype=np.float64)])
    col_view = mat[:, 0][::2]
    assert not col_view.flags.c_contiguous
    assert np.all(np.isfinite(forecast_series(col_view, AutoTheta(1), h=3)))
    rev_view = raw[::-1]
    assert np.all(np.isfinite(forecast_series(rev_view, AutoTheta(4), h=3)))


def test_diagnostics_and_decomposition_branches():
    # Positive seasonal -> multiplicative
    y_pos = _seasonal_positive(64, 4)
    res_pos = fit_and_forecast(y_pos, AutoTheta(4), h=8)
    assert isinstance(res_pos, ThetaForecastResult)
    assert res_pos.decompose is True
    assert res_pos.requested_decomposition == "multiplicative"
    assert res_pos.decomposition_type == "multiplicative"
    assert res_pos.fallback_reason is None
    assert res_pos.seasonal_stat is not None and res_pos.seasonal_stat > 1.6
    assert res_pos.model in {"STM", "OTM", "DSTM", "DOTM"}
    assert len(res_pos.candidates) == 4
    assert all(isinstance(c, CandidateDiagnostic) for c in res_pos.candidates)
    assert all(c.converged for c in res_pos.candidates)
    assert not hasattr(res_pos, "aicc")

    # Verify objective != working_mse distinction on non-seasonal series
    y_ns = _trend_series(30)
    res_ns = fit_and_forecast(y_ns, AutoTheta(1), h=4)
    assert res_ns.decompose is False
    assert res_ns.decomposition_type == "none"
    denom = max(float(np.mean(np.abs(y_ns))), 1e-10)
    expected_obj = res_ns.working_mse * (len(y_ns) - 3) / denom
    assert math.isclose(res_ns.objective, expected_obj, rel_tol=1e-12, abs_tol=1e-12)

    # Non-positive seasonal -> additive fallback
    y_neg = _seasonal_positive(64, 4) - 45.0
    res_neg = fit_and_forecast(y_neg, AutoTheta(4), h=8)
    assert res_neg.decompose is True
    assert res_neg.requested_decomposition == "multiplicative"
    assert res_neg.decomposition_type == "additive"
    assert res_neg.fallback_reason == "non_positive_data"

    # Small multiplicative seasonal component (< 0.01) -> additive fallback
    y_small_seas = np.tile([0.01, 133.0, 133.0, 134.0], 10)
    res_ss = fit_and_forecast(y_small_seas, AutoTheta(4), h=4)
    assert res_ss.decompose is True
    assert res_ss.requested_decomposition == "multiplicative"
    assert res_ss.decomposition_type == "additive"
    assert res_ss.fallback_reason == "small_seasonal_component"


def test_constant_zero_small_scale_sentinel_and_min_history():
    # Constants: normal, zero, tiny, huge (no warnings, fixed STM)
    for val in (5.0, 0.0, 1e-20, 1e20, -42.0):
        y = np.full(12, val, dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = fit_and_forecast(y, AutoTheta(4), h=4)
        assert not caught
        assert res.model == "STM"
        assert res.decompose is False
        assert res.decomposition_type == "none"
        assert res.fallback_reason == "constant_series"
        if val == 0.0:
            assert res.working_mse == 0.0
            assert res.objective == 0.0
        else:
            assert res.working_mse <= (1e-14 * abs(val)) ** 2
            assert res.objective <= (1e-14 * abs(val)) ** 2 * len(y) / max(abs(val), 1e-10)
        assert res.candidates[0].model == "STM"
        assert res.candidates[0].converged is True
        np.testing.assert_allclose(res.mean, np.full(4, val), rtol=1e-12, atol=1e-30)

    # Small-scale non-constant series
    for scale in (1e-12, 1e-20):
        y = _trend_series(24) * scale
        res = fit_and_forecast(y, AutoTheta(1), h=4)
        assert np.all(np.isfinite(res.mean))
        assert np.all(np.isfinite([res.objective, res.working_mse]))

    # Negative linear series crossing legacy -99999.0 sentinel
    y_sent = -99990.0 - np.arange(20, dtype=np.float64)
    res_sent = fit_and_forecast(y_sent, AutoTheta(1), h=4)
    assert np.all(np.isfinite(res_sent.mean))
    assert res_sent.mean[0] < y_sent[-1]
    assert np.all(np.diff(res_sent.mean) < 0)
    assert res_sent.mean[0] > y_sent[-1] - 2.0

    # Minimum history n=4 works
    y4 = np.array([1.0, 2.0, 3.0, 4.0])
    res4 = fit_and_forecast(y4, AutoTheta(1), h=2)
    assert res4.mean.shape == (2,)
    assert np.all(np.isfinite(res4.mean))


def test_overflow_and_non_converged_best_candidate_rejected(monkeypatch):
    # Extreme overflow series fail with RuntimeError listing all 4 candidates
    for scale in (1e160, 1e308):
        y = (1.0 + 0.01 * np.arange(20, dtype=np.float64)) * scale
        assert np.all(np.isfinite(y))
        with pytest.raises(RuntimeError, match="no Theta model able to be fitted") as exc_info:
            fit_and_forecast(y, AutoTheta(1), h=2)
        msg = str(exc_info.value)
        for m in ("STM", "OTM", "DSTM", "DOTM"):
            assert m in msg

    # Large-scale 1e100 hits upstream box constraint [-1e10, 1e10] -> DOTM nit=1001
    y_1e100 = 1e100 * (10.0 + np.linspace(0.0, 5.0, 24))
    with pytest.raises(RuntimeError, match="did not converge") as exc_nc:
        fit_and_forecast(y_1e100, AutoTheta(1), h=4)
    msg_nc = str(exc_nc.value)
    assert "DOTM" in msg_nc
    assert "converged=False" in msg_nc
    assert "refusing to fall back" in msg_nc

    # Synthetic verification: lowest-objective candidate unconverged MUST NOT fall back
    real_fit = kernel_theta.thetamodel_normal

    def fake_fit(y, m, modeltype, **kwargs):
        out = real_fit(y, m, modeltype, **kwargs)
        if modeltype == "DOTM":
            out = dict(out)
            out["objective"] = 1e-30
            out["converged"] = False
            out["nit"] = kernel_theta._MAX_ITER + 1
        else:
            out = dict(out)
            out["objective"] = 100.0
            out["converged"] = True
        return out

    monkeypatch.setattr(kernel_theta, "thetamodel_normal", fake_fit)
    with pytest.raises(RuntimeError, match="best Theta candidate DOTM did not converge"):
        fit_and_forecast(_trend_series(24), AutoTheta(1), h=3)


def test_programming_and_resource_errors_not_swallowed(monkeypatch):
    def boom_memory(y, m, modeltype, **kwargs):
        raise MemoryError("simulated OOM")

    def boom_type(y, m, modeltype, **kwargs):
        raise TypeError("simulated bug")

    monkeypatch.setattr(kernel_theta, "thetamodel_normal", boom_memory)
    with pytest.raises(MemoryError, match="simulated OOM"):
        fit_and_forecast(_trend_series(20), AutoTheta(1), h=2)

    monkeypatch.setattr(kernel_theta, "thetamodel_normal", boom_type)
    with pytest.raises(TypeError, match="simulated bug"):
        fit_and_forecast(_trend_series(20), AutoTheta(1), h=2)


def test_cpp_binding_boundary_validation():
    tmod = kernel_lib.theta
    y = np.arange(1.0, 11.0, dtype=np.float64)
    states_ok = np.zeros((10, 5), dtype=np.float64)
    f_ok = np.zeros(3, dtype=np.float64)

    # forecast checks
    with pytest.raises(ValueError):
        tmod.forecast(np.zeros((10, 4)), 1, tmod.ModelType.STM, f_ok, 0.5, 2.0)
    with pytest.raises(ValueError):
        tmod.forecast(np.zeros((10, 6)), 1, tmod.ModelType.STM, f_ok, 0.5, 2.0)
    with pytest.raises(ValueError):
        tmod.forecast(states_ok, 0, tmod.ModelType.STM, f_ok, 0.5, 2.0)
    with pytest.raises(ValueError):
        tmod.forecast(states_ok, 11, tmod.ModelType.STM, f_ok, 0.5, 2.0)
    states_nan = states_ok.copy()
    states_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        tmod.forecast(states_nan, 1, tmod.ModelType.STM, f_ok, 0.5, 2.0)
    with pytest.raises(ValueError):
        tmod.forecast(states_ok, 1, tmod.ModelType.STM, f_ok, 0.0, 2.0)
    with pytest.raises(ValueError):
        tmod.forecast(states_ok, 1, tmod.ModelType.STM, f_ok, 1.1, 2.0)
    with pytest.raises(ValueError):
        tmod.forecast(states_ok, 1, tmod.ModelType.STM, f_ok, 0.5, 0.9)
    f_ro = np.zeros(3, dtype=np.float64)
    f_ro.flags.writeable = False
    with pytest.raises(TypeError):
        tmod.forecast(states_ok, 1, tmod.ModelType.STM, f_ro, 0.5, 2.0)

    # pegels_resid checks
    with pytest.raises(ValueError):
        tmod.pegels_resid(y[:3], tmod.ModelType.STM, 0.5, 0.5, 2.0, 3)
    y_nan = y.copy()
    y_nan[0] = np.nan
    with pytest.raises(ValueError):
        tmod.pegels_resid(y_nan, tmod.ModelType.STM, 0.5, 0.5, 2.0, 3)
    with pytest.raises(ValueError):
        tmod.pegels_resid(y, tmod.ModelType.STM, np.inf, 0.5, 2.0, 3)
    with pytest.raises(ValueError):
        tmod.pegels_resid(y, tmod.ModelType.STM, 0.5, 0.5, 2.0, 0)
    with pytest.raises(ValueError):
        tmod.pegels_resid(y, tmod.ModelType.STM, 0.5, 0.5, 2.0, 31)

    # optimize checks (including flag-to-x0 dimension mismatch)
    with pytest.raises(ValueError):
        tmod.optimize(
            np.array([0.5]),
            np.array([0.1]),
            np.array([0.99]),
            0.5,
            0.5,
            2.0,
            True,
            True,
            True,
            y,
            tmod.ModelType.DOTM,
            3,
        )
    with pytest.raises(ValueError):
        tmod.optimize(
            np.array([0.5]),
            np.array([0.9]),
            np.array([0.1]),
            0.5,
            0.5,
            2.0,
            False,
            True,
            False,
            y,
            tmod.ModelType.STM,
            3,
        )
    with pytest.raises(ValueError):
        tmod.optimize(
            np.array([0.5]),
            np.array([0.0]),
            np.array([0.99]),
            0.5,
            0.5,
            2.0,
            False,
            True,
            False,
            y,
            tmod.ModelType.STM,
            3,
        )
    with pytest.raises(ValueError):
        tmod.optimize(
            np.array([2.0]),
            np.array([0.5]),
            np.array([10.0]),
            0.5,
            0.5,
            2.0,
            False,
            False,
            True,
            y,
            tmod.ModelType.OTM,
            3,
        )
    with pytest.raises(ValueError):
        tmod.optimize(
            np.array([0.5]),
            np.array([0.1]),
            np.array([0.99]),
            0.5,
            0.5,
            2.0,
            False,
            True,
            False,
            y,
            tmod.ModelType.STM,
            31,
        )
