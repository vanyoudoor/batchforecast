"""Resolve each candidate once per batch, loading only its model package."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import batchforecast_baselines

from .models import _is_missing_optional_package


def _ets_diagnostic(result: Any) -> tuple[str, float]:
    structure = f"{result.model} components={result.components} m={int(result.season_length)}"
    return structure, float(result.aicc)


def _arima_diagnostic(result: Any) -> tuple[str, float]:
    o = result.order
    drift = "true" if result.has_drift else "false"
    intercept = "true" if result.has_intercept else "false"
    structure = (
        f"ARIMA({int(o.p)},{int(o.d)},{int(o.q)})"
        f"({int(o.P)},{int(o.D)},{int(o.Q)})[{int(o.m)}] "
        f"drift={drift} intercept={intercept}"
    )
    return structure, float(result.aicc)


@dataclass(frozen=True)
class _Candidate:
    name: str
    spec: Any
    need: int
    point: Callable[[np.ndarray, Any, int], np.ndarray]
    native: Callable[..., Any]
    supports_native: bool = True
    non_negative: bool = False
    diagnostic: Callable[[Any], tuple[str, float]] | None = None

    def predict(
        self, values: np.ndarray, h: int, *, levels: tuple[int, ...] | None
    ) -> tuple[np.ndarray, Mapping[int, np.ndarray] | None, Mapping[int, np.ndarray] | None]:
        if levels is None:
            return self.point(values, self.spec, h), None, None
        result = self.native(values, self.spec, h, levels=levels)
        return result.mean, result.lower, result.upper

    def predict_with_diagnostic(
        self, values: np.ndarray, h: int, *, levels: tuple[int, ...] | None
    ) -> tuple[
        np.ndarray,
        Mapping[int, np.ndarray] | None,
        Mapping[int, np.ndarray] | None,
        tuple[str, float] | None,
    ]:
        if self.diagnostic is None:
            mean, lo, hi = self.predict(values, h, levels=levels)
            return mean, lo, hi, None
        if levels is None:
            result = self.native(values, self.spec, h)
            mean = np.array(result.mean, dtype=np.float64, copy=True)
            return mean, None, None, self.diagnostic(result)
        result = self.native(values, self.spec, h, levels=levels)
        return result.mean, result.lower, result.upper, self.diagnostic(result)


def _load_optional_submodule(module_name: str):
    try:
        return __import__(module_name, fromlist=["*"])
    except ModuleNotFoundError as exc:
        if _is_missing_optional_package(exc, module_name):
            return None
        raise


def _no_native_intervals(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("AutoTheta does not support native prediction intervals")


def _resolve_candidate(name: str, spec: Any) -> _Candidate | None:
    if isinstance(spec, (batchforecast_baselines.Naive, batchforecast_baselines.SeasonalNaive)):
        return _Candidate(
            name, spec, batchforecast_baselines.required_history(spec),
            batchforecast_baselines.forecast_series, batchforecast_baselines.forecast_with_intervals,
        )
    if isinstance(spec, batchforecast_baselines.WindowAverage):
        return _Candidate(
            name, spec, batchforecast_baselines.required_history(spec),
            batchforecast_baselines.forecast_series, batchforecast_baselines.forecast_with_intervals,
            supports_native=False, non_negative=False,
        )
    if isinstance(
        spec,
        (batchforecast_baselines.CrostonClassic, batchforecast_baselines.CrostonSBA, batchforecast_baselines.TSB),
    ):
        return _Candidate(
            name, spec, batchforecast_baselines.required_history(spec),
            batchforecast_baselines.forecast_series, batchforecast_baselines.forecast_with_intervals,
            supports_native=False, non_negative=True,
        )

    module = type(spec).__module__
    if module == "batchforecast_models.arima" or module.startswith("batchforecast_models.arima."):
        arima = _load_optional_submodule("batchforecast_models.arima")
        if arima is not None and isinstance(spec, arima.AutoARIMA):
            return _Candidate(
                name, spec, arima.required_history(spec), arima.forecast_series, arima.fit_and_forecast,
                diagnostic=_arima_diagnostic,
            )
    if module == "batchforecast_models.ets" or module.startswith("batchforecast_models.ets."):
        ets = _load_optional_submodule("batchforecast_models.ets")
        if ets is not None and isinstance(spec, ets.AutoETS):
            return _Candidate(
                name, spec, ets.required_history(spec), ets.forecast_series, ets.fit_and_forecast,
                diagnostic=_ets_diagnostic,
            )
    if module == "batchforecast_models.theta" or module.startswith("batchforecast_models.theta."):
        theta = _load_optional_submodule("batchforecast_models.theta")
        if theta is not None and isinstance(spec, theta.AutoTheta):
            return _Candidate(
                name, spec, theta.required_history(spec), theta.forecast_series, _no_native_intervals,
                supports_native=False, non_negative=False, diagnostic=None,
            )
    return None
