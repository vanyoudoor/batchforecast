"""Error-distribution definitions and helpers extracted privately for ETS.

Source: Nixtla/statsforecast (Apache-2.0), commit 16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d
  - python/statsforecast/distributions.py
  - python/statsforecast/utils.py (only results, Distribution, _VALID_DISTRIBUTIONS,
    _quantiles, _calculate_intervals)

Local modifications:
  - Inlined the 5 helper definitions from utils.py to drop utils.py and utilsforecast
    dependencies, kept strictly private inside batchforecast_models.ets (not shared with sibling subpackages).
"""

from collections import namedtuple
from enum import Enum

import numpy as np
from scipy import stats as _scipy_stats  # aliased to avoid collision with the Distribution enum

__all__ = [
    "results",
    "Distribution",
    "VALID_DISTRIBUTIONS",
    "_VALID_DISTRIBUTIONS",
    "distribution_n_extra_params",
    "switch_distribution",
    "dist_init_params",
    "dist_tail_bounds",
    "guard_dist_tail",
    "extract_dist_params",
    "dist_tail_from_params",
    "aic_bic_aicc",
    "error_params_from_model",
    "_quantiles",
    "_calculate_intervals",
    "frozen_error_distribution",
]

results = namedtuple("results", "x fn nit simplex")


class Distribution(str, Enum):
    NORMAL = "normal"
    LAPLACE = "laplace"
    T = "t"
    SKEW_NORMAL = "skew-normal"
    GED = "ged"

    def __str__(self):
        return self.value


_VALID_DISTRIBUTIONS = tuple(Distribution)
VALID_DISTRIBUTIONS = _VALID_DISTRIBUTIONS


def _quantiles(level, distribution="normal", dist_params=None):
    p = 0.5 + np.asarray(level) / 200
    return frozen_error_distribution(1.0, distribution, dist_params).ppf(p)


def _calculate_intervals(out, level, h, sigmah, distribution="normal", dist_params=None):
    z = _quantiles(np.asarray(level), distribution=distribution, dist_params=dist_params)
    zz = np.repeat(z, h)
    zz = zz.reshape(z.shape[0], h)
    lower = out["mean"] - zz * sigmah
    upper = out["mean"] + zz * sigmah
    pred_int = {
        **{f"lo-{lv}": lower[i] for i, lv in enumerate(level)},
        **{f"hi-{lv}": upper[i] for i, lv in enumerate(level)},
    }
    return pred_int


def distribution_n_extra_params(distribution: str) -> int:
    """Number of distribution params appended to the optimizer vector."""
    return 0 if distribution in ("laplace", "normal") else 2


def switch_distribution(distribution: str, module):
    """Map a distribution string to a C++ module's Distribution enum."""
    mapping = {
        "normal": "Normal",
        "laplace": "Laplace",
        "t": "StudentT",
        "skew-normal": "SkewNormal",
        "ged": "GED",
    }
    if distribution not in mapping:
        raise ValueError(f"Unknown distribution: {distribution!r}")
    return getattr(module.Distribution, mapping[distribution])


def dist_init_params(distribution: str, var_init: float):
    """Return (n_dist, dist_init) for the optimizer-vector tail."""
    if distribution == "t":
        return 2, [np.log(var_init), np.log(3.0)]
    if distribution == "skew-normal":
        return 2, [np.log(var_init), 0.0]
    if distribution == "ged":
        return 2, [0.5 * np.log(var_init), np.log(2.0)]
    return 0, []  # laplace / normal


_LOG_SCALE = (-250.0, 250.0)
_UNBOUNDED = ((-np.inf, np.inf), (-np.inf, np.inf))
_DIST_TAIL_BOUNDS = {
    "normal": _UNBOUNDED,
    "laplace": _UNBOUNDED,
    "t": (_LOG_SCALE, (-15.0, 7.0)),
    "skew-normal": (_LOG_SCALE, (-100.0, 100.0)),
    "ged": (_LOG_SCALE, (-3.0, 3.912023005428146)),
}


def dist_tail_bounds(distribution, n_dist: int = 2):
    """(lower, upper) arrays for the tail, for box-constrained solvers."""
    box = _DIST_TAIL_BOUNDS[str(distribution)][:n_dist]
    return np.array([lo for lo, _ in box]), np.array([hi for _, hi in box])


def guard_dist_tail(distribution, tail):
    """Project the optimizer tail into its safe box."""
    box = _DIST_TAIL_BOUNDS[str(distribution)]
    safe = []
    penalty = 0.0
    for value, (lo, hi) in zip(tail, box):
        value = float(value)
        if value < lo:
            penalty += (value - lo) ** 2
            value = lo
        elif value > hi:
            penalty += (value - hi) ** 2
            value = hi
        safe.append(value)
    return safe, penalty


def extract_dist_params(distribution: str, fit_par_dist, residuals=None) -> dict:
    """Convert the fitted optimizer tail into model-dict keys."""
    if distribution_n_extra_params(distribution):
        fit_par_dist, _ = guard_dist_tail(distribution, fit_par_dist)
    if distribution == "t":
        return {
            "nu": float(np.exp(fit_par_dist[1]) + 2.0),
            "sigma2": float(np.exp(fit_par_dist[0])),
        }
    if distribution == "skew-normal":
        return {
            "alpha_dist": float(fit_par_dist[1]),
            "sigma2": float(np.exp(fit_par_dist[0])),
        }
    if distribution == "ged":
        return {
            "beta_dist": float(np.exp(fit_par_dist[1])),
            "sigma2": float(np.exp(fit_par_dist[0])) ** 2,
        }
    if distribution == "laplace":
        b_hat = float(np.nanmean(np.abs(residuals)))
        return {"sigma2": 2.0 * b_hat ** 2}
    return {}


def dist_tail_from_params(distribution: str, params: dict) -> list:
    """Inverse of `extract_dist_params` for the distributions with a tail."""
    if distribution == "t":
        return [np.log(params["sigma2"]), np.log(params["nu"] - 2.0)]
    if distribution == "skew-normal":
        return [np.log(params["sigma2"]), params["alpha_dist"]]
    if distribution == "ged":
        return [0.5 * np.log(params["sigma2"]), np.log(params["beta_dist"])]
    return []  # laplace / normal


def error_params_from_model(model: dict):
    """Map a fitted model dict's distribution params to error distribution params."""
    dist = model.get("distribution", "normal")
    if dist == "t":
        return {"df": model["nu"]}
    if dist == "skew-normal":
        return {"skewness": model["alpha_dist"]}
    if dist == "ged":
        return {"shape": model["beta_dist"]}
    return None


def aic_bic_aicc(neg2logL: float, np_eff: int, n: int):
    """Standard information criteria from -2*logLik and effective param count."""
    aic = neg2logL + 2 * np_eff
    bic = neg2logL + np.log(n) * np_eff
    if n - np_eff - 1 != 0.0:
        aicc = aic + 2 * np_eff * (np_eff + 1) / (n - np_eff - 1)
    else:
        aicc = np.inf
    return aic, bic, aicc


def frozen_error_distribution(sigma: float, distribution: str, params=None):
    """Return a scipy frozen distribution with sigma as the scale parameter."""
    p = params or {}
    if distribution == "t":
        return _scipy_stats.t(df=p.get("df", 5.0), scale=sigma)
    if distribution == "laplace":
        return _scipy_stats.laplace(scale=sigma / np.sqrt(2))
    if distribution == "skew-normal":
        return _scipy_stats.skewnorm(a=p.get("skewness", 0.0), scale=sigma)
    if distribution == "ged":
        return _scipy_stats.gennorm(beta=p.get("shape", 2.0), scale=sigma)
    return _scipy_stats.norm(scale=sigma)
