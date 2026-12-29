# Source: Nixtla/statsforecast (Apache-2.0) commit 16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d
# File: python/statsforecast/theta.py (with minimal helpers from arima.py and utils.py)
# Modifications in batchforecast-models (theta subpackage):
#   1) Added this provenance and modification header.
#   2) Retained only normal-path point forecasting (STM/OTM/DSTM/DOTM selection
#      by upstream MSE-based objective); dropped non-normal distributions,
#      prediction intervals, simulation, and forward_theta.
#   3) Removed all statsforecast, utilsforecast, arima, distributions, and
#      simulation imports; inlined is_constant, results namedtuple,
#      _repeat_val_seas, and _seasonal_naive_tail.
#   4) Fixed missing `return` on constant-series fast path (returning fixed STM
#      with fallback_reason="constant_series" and no acf divide-by-zero warning).
#   5) Added warning isolation around statsmodels acf, finiteness guards on
#      seasonal decomposition, deseasonalization, residuals, and forecasts,
#      and structured per-candidate diagnostics separating `objective` from
#      `working_mse` (never reporting `objective` as AICc).
#   6) Rejected non-converged best candidates explicitly instead of silently
#      falling back to another candidate; restricted candidate exception
#      handling to expected numerical/fitting errors so programming and
#      resource errors are never swallowed.

from __future__ import annotations

from collections import namedtuple
import math
import warnings

import numpy as np
from scipy.stats import norm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

from ._lib import theta as _theta

_results = namedtuple("results", "x fn nit simplex")
_MODEL_TYPES = ("STM", "OTM", "DSTM", "DOTM")
_Z_95 = float(norm.ppf(0.95))
_MAX_ITER = int(_theta.MAX_ITER)
_MAX_NMSE = int(_theta.MAX_NMSE)


def _is_constant(x: np.ndarray) -> bool:
    return bool(np.all(x[0] == x))


def _repeat_val_seas(season_vals: np.ndarray, h: int) -> np.ndarray:
    repeats = math.ceil(h / season_vals.size)
    return np.tile(season_vals, repeats)[:h]


def _seasonal_naive_tail(y: np.ndarray, season_length: int) -> np.ndarray:
    if y.size < season_length:
        raise ValueError(
            f"seasonal component length ({y.size}) < season_length ({season_length})"
        )
    return np.array(y[-season_length:], dtype=np.float64, copy=True)


def _switch_theta(model: str) -> _theta.ModelType:
    if model == "STM":
        return _theta.ModelType.STM
    if model == "OTM":
        return _theta.ModelType.OTM
    if model == "DSTM":
        return _theta.ModelType.DSTM
    if model == "DOTM":
        return _theta.ModelType.DOTM
    raise ValueError(f"Invalid model type: {model!r}.")


def _init_params(
    initial_smoothed: float,
    alpha: float,
    theta: float,
    y: np.ndarray,
    modeltype: _theta.ModelType,
) -> tuple[dict[str, float], dict[str, bool]]:
    if math.isnan(initial_smoothed):
        initial_smoothed = float(y[0]) / 2.0
        opt_level = True
    else:
        opt_level = False

    if math.isnan(alpha):
        alpha = 0.5
        opt_alpha = True
    else:
        opt_alpha = False

    if modeltype in (_theta.ModelType.STM, _theta.ModelType.DSTM):
        theta = 2.0
        opt_theta = False
    else:
        if math.isnan(theta):
            theta = 2.0
            opt_theta = True
        else:
            opt_theta = False

    par = {
        "initial_smoothed": float(initial_smoothed),
        "alpha": float(alpha),
        "theta": float(theta),
    }
    opt = {
        "initial_smoothed": opt_level,
        "alpha": opt_alpha,
        "theta": opt_theta,
    }
    return par, opt


def _optimize_normal(
    init_par: dict[str, float],
    optimize_params: dict[str, bool],
    y: np.ndarray,
    modeltype: _theta.ModelType,
    nmse: int,
):
    lower_bounds = {"initial_smoothed": -1e10, "alpha": 0.1, "theta": 1.0}
    upper_bounds = {"initial_smoothed": 1e10, "alpha": 0.99, "theta": 1e10}

    x0_list: list[float] = []
    lb_list: list[float] = []
    ub_list: list[float] = []
    for key in ("initial_smoothed", "alpha", "theta"):
        if optimize_params[key]:
            x0_list.append(init_par[key])
            lb_list.append(lower_bounds[key])
            ub_list.append(upper_bounds[key])
    if not x0_list:
        return None

    x0 = np.asarray(x0_list, dtype=np.float64)
    lower = np.asarray(lb_list, dtype=np.float64)
    upper = np.asarray(ub_list, dtype=np.float64)
    if not (
        np.all(np.isfinite(x0))
        and np.all(np.isfinite(lower))
        and np.all(np.isfinite(upper))
    ):
        raise RuntimeError("non-finite initial parameters or bounds")

    opt_res = _theta.optimize(
        x0,
        lower,
        upper,
        init_par["initial_smoothed"],
        init_par["alpha"],
        init_par["theta"],
        optimize_params["initial_smoothed"],
        optimize_params["alpha"],
        optimize_params["theta"],
        y,
        modeltype,
        nmse,
    )
    return _results(*opt_res)


def thetamodel_normal(
    y: np.ndarray,
    m: int,
    modeltype: str,
    *,
    initial_smoothed: float = math.nan,
    alpha: float = math.nan,
    theta: float = math.nan,
    nmse: int = 3,
) -> dict:
    model_type = _switch_theta(modeltype)
    par, optimize_params = _init_params(
        initial_smoothed=initial_smoothed,
        alpha=alpha,
        theta=theta,
        y=y,
        modeltype=model_type,
    )

    fred = _optimize_normal(
        init_par=par,
        optimize_params=optimize_params,
        y=y,
        modeltype=model_type,
        nmse=nmse,
    )
    if fred is not None:
        fit_par = fred.x
        if not np.all(np.isfinite(fit_par)):
            raise RuntimeError(f"{modeltype} optimizer returned non-finite parameters")
        j = 0
        for key in ("initial_smoothed", "alpha", "theta"):
            if optimize_params[key]:
                par[key] = float(fit_par[j])
                j += 1
        nit = int(fred.nit)
        converged = bool(nit <= _MAX_ITER)
    else:
        nit = 0
        converged = True

    amse, e, states, objective = _theta.pegels_resid(
        y,
        model_type,
        par["initial_smoothed"],
        par["alpha"],
        par["theta"],
        nmse,
    )
    if not np.isfinite(objective):
        raise RuntimeError(f"{modeltype} produced non-finite objective")
    if not np.all(np.isfinite(e)):
        raise RuntimeError(f"{modeltype} produced non-finite residuals")
    if not np.all(np.isfinite(states)):
        raise RuntimeError(f"{modeltype} produced non-finite states")

    with np.errstate(over="ignore", invalid="ignore"):
        working_mse = float(np.mean(np.square(e[3:])))
    if not np.isfinite(working_mse):
        raise RuntimeError(f"{modeltype} produced non-finite working-series MSE")

    return {
        "objective": float(objective),
        "working_mse": working_mse,
        "amse": amse,
        "nit": nit,
        "converged": converged,
        "residuals": e,
        "m": int(m),
        "states": states,
        "par": par,
        "n": int(len(y)),
        "modeltype": modeltype,
    }


def auto_theta_normal(
    y: np.ndarray,
    m: int,
    *,
    nmse: int = 3,
    decomposition_type: str = "multiplicative",
) -> dict:
    if nmse < 1 or nmse > _MAX_NMSE:
        raise ValueError(f"nmse must be in [1, {_MAX_NMSE}], got {nmse!r}")
    if decomposition_type not in ("multiplicative", "additive"):
        raise ValueError(f"invalid decomposition_type: {decomposition_type!r}")
    if len(y) <= 3:
        raise ValueError(f"AutoTheta requires at least 4 observations, got {len(y)}")

    requested_decomp = decomposition_type

    # Constant-series fast path (fixes upstream missing `return` in auto_theta).
    if _is_constant(y):
        fit = thetamodel_normal(
            y=y,
            m=m,
            modeltype="STM",
            initial_smoothed=float(y[0]) / 2.0,
            alpha=0.5,
            theta=2.0,
            nmse=nmse,
        )
        fit.update(
            decompose=False,
            requested_decomposition=requested_decomp,
            decomposition_type="none",
            fallback_reason="constant_series",
            seasonal_stat=None,
            seas_forecast=None,
            candidates=[
                {
                    "model": "STM",
                    "status": "selected",
                    "objective": fit["objective"],
                    "working_mse": fit["working_mse"],
                    "nit": fit["nit"],
                    "converged": fit["converged"],
                    "reason": "constant_series_fixed_stm",
                    "params": dict(fit["par"]),
                }
            ],
        )
        return fit

    decompose = False
    seasonal_stat: float | None = None
    fallback_reason: str | None = None
    active_decomp = "none"
    seas_forecast: np.ndarray | None = None
    y_decompose: np.ndarray | None = None
    y_work = y

    if m >= 4 and len(y) >= 2 * m:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = acf(y, nlags=m, fft=False)[1:]
        stat = float(np.sqrt((1.0 + 2.0 * np.sum(r[:-1] ** 2)) / len(y)))
        if np.isfinite(stat) and stat > 0.0 and np.isfinite(r[-1]):
            seasonal_stat = float(abs(r[-1]) / stat)
            decompose = bool(seasonal_stat > _Z_95)
        else:
            fallback_reason = "non_finite_acf"

    if decompose:
        active_decomp = decomposition_type
        if active_decomp == "multiplicative" and float(np.min(y)) <= 0.0:
            active_decomp = "additive"
            fallback_reason = "non_positive_data"
        y_decompose = np.asarray(
            seasonal_decompose(y, model=active_decomp, period=m).seasonal,
            dtype=np.float64,
        )
        if active_decomp == "multiplicative" and (
            not np.all(np.isfinite(y_decompose)) or bool(np.any(y_decompose < 0.01))
        ):
            active_decomp = "additive"
            fallback_reason = "small_seasonal_component"
            y_decompose = np.asarray(
                seasonal_decompose(y, model="additive", period=m).seasonal,
                dtype=np.float64,
            )
        if not np.all(np.isfinite(y_decompose)):
            raise RuntimeError("seasonal decomposition produced non-finite values")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                y_work = y - y_decompose if active_decomp == "additive" else y / y_decompose
            except FloatingPointError as exc:
                raise RuntimeError(f"deseasonalization overflow: {exc}") from exc
        if not np.all(np.isfinite(y_work)):
            raise RuntimeError("deseasonalized series contains non-finite values")
        seas_forecast = _seasonal_naive_tail(y_decompose, season_length=m)

    candidates: list[dict] = []
    best: dict | None = None
    best_obj = math.inf
    errors: list[str] = []

    for mtype in _MODEL_TYPES:
        try:
            fit = thetamodel_normal(y=y_work, m=m, modeltype=mtype, nmse=nmse)
        except (RuntimeError, ValueError, FloatingPointError, OverflowError) as exc:
            msg = str(exc)
            errors.append(f"{mtype}: {msg}")
            candidates.append(
                {
                    "model": mtype,
                    "status": "failed",
                    "objective": math.nan,
                    "working_mse": math.nan,
                    "nit": 0,
                    "converged": False,
                    "reason": msg,
                    "params": None,
                }
            )
            continue
        reason = (
            None
            if fit["converged"]
            else f"optimizer did not converge (nit={fit['nit']}, max_iter={_MAX_ITER})"
        )
        candidates.append(
            {
                "model": mtype,
                "status": "ok",
                "objective": fit["objective"],
                "working_mse": fit["working_mse"],
                "nit": fit["nit"],
                "converged": fit["converged"],
                "reason": reason,
                "params": dict(fit["par"]),
            }
        )
        if fit["objective"] < best_obj:
            best = fit
            best_obj = fit["objective"]

    if best is None:
        detail = "; ".join(errors) if errors else "no valid objective"
        raise RuntimeError(f"no Theta model able to be fitted ({detail})")

    if not best["converged"]:
        summary = "; ".join(
            f"{c['model']}(status={c['status']}, objective={c['objective']:.6g}, "
            f"nit={c['nit']}, converged={c['converged']})"
            for c in candidates
        )
        raise RuntimeError(
            f"best Theta candidate {best['modeltype']} did not converge "
            f"(nit={best['nit']}, max_iter={_MAX_ITER}, objective={best['objective']:.6g}); "
            f"refusing to fall back to another candidate [{summary}]"
        )

    if decompose and y_decompose is not None:
        with np.errstate(over="raise", invalid="raise"):
            try:
                best["residuals"] = (
                    best["residuals"] * y_decompose
                    if active_decomp == "multiplicative"
                    else best["residuals"] + y_decompose
                )
            except FloatingPointError as exc:
                raise RuntimeError(f"reseasonalizing residuals overflowed: {exc}") from exc

    best.update(
        decompose=decompose,
        requested_decomposition=requested_decomp,
        decomposition_type=active_decomp,
        fallback_reason=fallback_reason,
        seasonal_stat=seasonal_stat,
        seas_forecast=seas_forecast,
        candidates=candidates,
    )
    return best


def forecast_theta_normal(obj: dict, h: int) -> np.ndarray:
    fcst = np.empty(h, dtype=np.float64)
    _theta.forecast(
        obj["states"],
        obj["n"],
        _switch_theta(obj["modeltype"]),
        fcst,
        obj["par"]["alpha"],
        obj["par"]["theta"],
    )
    if not np.all(np.isfinite(fcst)):
        raise RuntimeError(f"{obj['modeltype']} forecast produced non-finite values")
    if obj.get("decompose", False):
        active_decomp = obj["decomposition_type"]
        if active_decomp not in ("multiplicative", "additive"):
            raise RuntimeError(f"invalid active decomposition_type: {active_decomp!r}")
        seas = _repeat_val_seas(obj["seas_forecast"], h=h)
        with np.errstate(over="raise", invalid="raise"):
            try:
                fcst = fcst * seas if active_decomp == "multiplicative" else fcst + seas
            except FloatingPointError as exc:
                raise RuntimeError(f"reseasonalizing forecast overflowed: {exc}") from exc
    if not np.all(np.isfinite(fcst)):
        raise RuntimeError("reseasonalized forecast contains non-finite values")
    return fcst
