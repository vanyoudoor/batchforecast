"""Process-local full-snapshot updates for isolated batch selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import fields, replace
import os
import sys
from types import FunctionType, ModuleType
from typing import Any

import pandas as pd

from ._batch import SelectForecastBatchResult, _run_batch_report
from .api import _selection_options


def _implementation(packages: set[str]) -> dict[tuple[str, ...], object]:
    """Hold actual bindings (not versions or recyclable ids), including imported aliases."""
    bindings = {}

    def record(path, obj):
        bindings[path] = obj
        if isinstance(obj, FunctionType):
            bindings[(*path, "__code__")] = obj.__code__

    for name, module in sys.modules.copy().items():
        if name.partition(".")[0] not in packages or not isinstance(module, ModuleType):
            continue
        record((name,), module)
        for key, obj in vars(module).items():
            if callable(obj) or isinstance(obj, ModuleType):
                record((name, key), obj)
            if isinstance(obj, type) and obj.__module__ == name:
                for attr, method in vars(obj).items():
                    if isinstance(method, (classmethod, staticmethod)):
                        method = method.__func__
                    if callable(method):
                        record((name, key, attr), method)
    return bindings


def _check(previous, current):
    # New bindings are allowed: optional compiled kernels load on first use.
    for path, binding in previous.items():
        if current.get(path) is not binding:
            raise RuntimeError(f"implementation changed at {'.'.join(path)}; create a new session")


def _detach(batch: SelectForecastBatchResult) -> SelectForecastBatchResult:
    # Keep output ownership independent of how pandas wraps cached columns.
    # Failures are never cached. Output cells are scalars.
    if batch.success is None:
        return batch
    tables = {}
    for field in fields(batch.success):
        table = getattr(batch.success, field.name)
        if table is not None:
            out = table.copy(deep=True)
            out.columns = table.columns.copy(deep=True)
            out.index = table.index.copy(deep=True)
            tables[field.name] = out
    return SelectForecastBatchResult(type(batch.success)(**tables), batch.failures)


class SelectForecastSession:
    """Fixed selection options; submit a complete DataFrame on every update, serially."""

    __slots__ = ("_pid", "_options", "_packages", "_state")

    def __init__(
        self,
        *,
        models: Mapping[str, Any],
        freq: int | str,
        h: int,
        n_windows: int,
        step_size: int = 1,
        levels: Sequence[int] | None = None,
        calibration_windows: int | None = None,
        backtest_h: int | None = None,
        metric: str = "mae",
        expected_cutoff: int | pd.Timestamp | None = None,
    ):
        options = _selection_options(
            models=models, freq=freq, h=h, n_windows=n_windows, step_size=step_size,
            levels=levels, calibration_windows=calibration_windows, backtest_h=backtest_h,
            metric=metric, expected_cutoff=expected_cutoff,
        )
        self._start(options)

    @classmethod
    def _from_options(cls, options):
        session = cls.__new__(cls)
        session._start(options)
        return session

    def _start(self, options):
        self._pid = os.getpid()
        # Snapshot only validated specs, not the caller's mapping or bound model functions.
        candidates = tuple(replace(c, spec=deepcopy(c.spec)) for c in options.model_items)
        self._options = replace(options, model_items=candidates)
        self._packages = {
            "batchforecast",
            "batchforecast_series_plan",
            "batchforecast_baselines",
            "batchforecast_eval",
            "batchforecast_calibration",
        }
        self._packages.update(
            type(c.spec).__module__.partition(".")[0]
            for c in self._options.model_items
        )
        self._state = (_implementation(self._packages), {})

    def __reduce__(self):
        raise TypeError("selection sessions cannot be serialized or copied")

    def update(self, df: pd.DataFrame) -> SelectForecastBatchResult:
        """Replace the last snapshot on success, including when every entity failed."""
        return self._update_view(df, lambda batch, _: batch)

    def _update_view(self, df: pd.DataFrame, build):
        if os.getpid() != self._pid:
            raise RuntimeError("create a new session in this process")
        bindings, previous = self._state
        _check(bindings, _implementation(self._packages))
        batch, current, report = _run_batch_report(df, self._options, previous)
        result = _detach(batch)
        after = _implementation(self._packages)
        _check(bindings, after)
        built = build(result, report)
        self._state = (after, current)
        return built
