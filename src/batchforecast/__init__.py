"""Batch time series forecasting with a single-call default entry point."""

from __future__ import annotations

from collections.abc import Sequence as _Sequence
import os as _os
from typing import Any as _Any

import pandas as _pd
from batchforecast_series_plan import validate_freq as _validate_freq

from . import _core as _core
from ._forecaster import Forecaster as _Forecaster, _boundary
from .models import (
    Naive as _Naive,
    SeasonalNaive as _SeasonalNaive,
    _OPTIONAL_PACKAGES,
    _import_optional,
)

__all__ = ["forecast"]

_DEFAULT_SEASON_LENGTH = {
    "D": 7,
    "h": 24,
    "ME": 12,
}


def _load_accurate_models() -> tuple[_Any, _Any]:
    loaded: dict[str, _Any] = {}
    missing: list[tuple[str, str, str]] = []
    for name in ("AutoETS", "AutoARIMA"):
        try:
            loaded[name] = _import_optional(name)
        except ImportError as exc:
            # Propagate broken optional installs / missing transitive deps verbatim.
            if isinstance(exc.__cause__, ModuleNotFoundError) and exc.__cause__.name == _OPTIONAL_PACKAGES[name][0]:
                missing.append((name, _OPTIONAL_PACKAGES[name][1], _OPTIONAL_PACKAGES[name][2]))
            else:
                raise
    if missing:
        names = ", ".join(m[0] for m in missing)
        dists = " and ".join(m[1] for m in missing)
        extras = ",".join(m[2] for m in missing)
        raise ImportError(
            f"mode='accurate' requires {names} from optional package(s) {dists}; "
            f"install with `batchforecast[{extras}]` from a matching package index or wheel directory; see the installation guide."
        )
    return loaded["AutoETS"], loaded["AutoARIMA"]


def forecast(
    data: str | _os.PathLike[str] | _pd.DataFrame,
    *,
    h: int,
    freq: int | str = "D",
    levels: _Sequence[int] | None = None,
    mode: str = "fast",
) -> _pd.DataFrame:
    """Forecast every entity in a three-column CSV file or DataFrame.

    Parameters
    ----------
    data : str, pathlib.Path, or pandas.DataFrame
        Local UTF-8 three-column CSV path or DataFrame with exact columns
        ``unique_id``, ``ds``, ``y``.
    h : int
        Positive forecast horizon.
    freq : 1, "1", or {"D", "h", "ME", "W-MON".."W-SUN"}, default "D"
        Explicit observation frequency (never inferred).
    levels : sequence of int, optional
        Distinct nominal interval percentages in 1..99 (native intervals).
        Omitting ``levels`` produces no interval columns.
    mode : {"fast", "accurate"}, default "fast"
        - ``"fast"``: ``[Naive(), SeasonalNaive(p)]`` when ``freq`` has a preset
          season length (``"D": 7``, ``"h": 24``, ``"ME": 12``), or ``[Naive()]``
          for ``"W-*"`` and integer periods (``1`` / ``"1"``).
        - ``"accurate"``: appends ``AutoETS(p)`` and ``AutoARIMA(p)`` (using
          ``p=1`` when ``freq`` has no preset season length). Requires both
          ``batchforecast-ets`` and ``batchforecast-arima``; never falls back.

    Returns
    -------
    pandas.DataFrame
        Columns ``unique_id, ds, forecast[, lower_L1, upper_L1, ...], model``
        sorted by ``unique_id``, ``ds`` ascending with levels ascending (``h``
        rows per entity). Uses 4 non-overlapping backtest windows, per-point
        MAE, per-entity selection, and strict batch validation.
    """
    with _boundary():
        if not isinstance(mode, str) or mode not in ("fast", "accurate"):
            raise _core._InvalidOption("mode", "mode must be 'fast' or 'accurate'")
        norm_freq = _validate_freq(freq)
        horizon = _core._validate_positive_int(h, "h")
        norm_levels = _core._validate_levels(levels)

    period = _DEFAULT_SEASON_LENGTH.get(norm_freq) if isinstance(norm_freq, str) else None
    models: list[_Any] = [_Naive()]
    if period is not None:
        models.append(_SeasonalNaive(period))

    if mode == "accurate":
        auto_ets, auto_arima = _load_accurate_models()
        auto_period = period if period is not None else 1
        models.extend((auto_ets(auto_period), auto_arima(auto_period)))

    return _Forecaster(models=models, freq=norm_freq).select(
        data, h=horizon, levels=norm_levels
    ).forecast
