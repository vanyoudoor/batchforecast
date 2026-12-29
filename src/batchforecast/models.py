"""Built-in baseline models and lazy optional AutoETS / AutoARIMA / AutoTheta exports."""

from __future__ import annotations

import sys

from batchforecast_baselines import (
    CrostonClassic,
    CrostonSBA,
    Naive,
    SeasonalNaive,
    TSB,
    WindowAverage,
)

__all__ = [
    "CrostonClassic",
    "CrostonSBA",
    "Naive",
    "SeasonalNaive",
    "TSB",
    "WindowAverage",
]

_OPTIONAL_PACKAGES = {
    "AutoARIMA": ("batchforecast_models.arima", "batchforecast-models", "models"),
    "AutoETS": ("batchforecast_models.ets", "batchforecast-models", "models"),
    "AutoTheta": ("batchforecast_models.theta", "batchforecast-models", "models"),
}


def _is_missing_optional_package(exc: ModuleNotFoundError, module_name: str) -> bool:
    return exc.name == "batchforecast_models" or (
        exc.name == module_name and sys.modules.get("batchforecast_models", False) is None
    )


def _import_optional(name: str):
    module_name, dist_name, extra = _OPTIONAL_PACKAGES[name]
    try:
        module = __import__(module_name, fromlist=[name])
    except ModuleNotFoundError as exc:
        if _is_missing_optional_package(exc, module_name):
            raise ImportError(
                f"{name} requires optional package {dist_name}; install it with "
                f"`batchforecast[{extra}]` from a matching package index or wheel directory; see the installation guide."
            ) from exc
        raise
    return getattr(module, name)


def __getattr__(name: str):
    if name in _OPTIONAL_PACKAGES:
        return _import_optional(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_OPTIONAL_PACKAGES))
