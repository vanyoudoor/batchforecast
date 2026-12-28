"""Resolve each built-in baseline candidate."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import batchforecast_baselines


@dataclass(frozen=True)
class _Candidate:
    name: str
    spec: Any
    need: int
    point: Callable[[np.ndarray, Any, int], np.ndarray]
    native: Callable[..., Any]
    supports_native: bool = True
    non_negative: bool = False

    def predict(
        self, values: np.ndarray, h: int, *, levels: tuple[int, ...] | None
    ) -> tuple[np.ndarray, Mapping[int, np.ndarray] | None, Mapping[int, np.ndarray] | None]:
        if levels is None:
            return self.point(values, self.spec, h), None, None
        result = self.native(values, self.spec, h, levels=levels)
        return result.mean, result.lower, result.upper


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
    return None
