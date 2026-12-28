"""Task-oriented forecasting; only explicit sessions retain batch state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import os
import sys
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from batchforecast_series_plan import SeriesPlanError, validate_freq

from . import api
from ._batch import EntityFailure, SelectForecastBatchResult, _computation_reason, _run_batch
from ._csv import read_csv_table
from ._input import _RosterMismatch
from ._session import SelectForecastSession

_IDs = Sequence[str | int] | np.ndarray | pd.Index | pd.Series
_DEFAULT_N_WINDOWS = 4


class _UnsetType:
    def __repr__(self) -> str:
        return "<default>"


_UNSET: Any = _UnsetType()


def _resolve_windows(h, n_windows, step_size, backtest_h=None):
    """Apply onboarding defaults without hiding invalid explicit arguments.

    - Neither n_windows nor step_size passed: 4 non-overlapping windows
      (step_size = backtest_h, which defaults to h).
    - n_windows omitted, step_size passed: n_windows = 4 with caller's step_size.
    - n_windows passed, step_size omitted: keep legacy step_size = 1.
    - Explicit None/bool/non-positive values still fail validation.
    """
    if n_windows is _UNSET:
        eff_n = _DEFAULT_N_WINDOWS
        if step_size is _UNSET:
            horizon = api._validate_positive_int(h, "h")
            eff_step = horizon if backtest_h is None else api._validate_positive_int(backtest_h, "backtest_h")
        else:
            eff_step = step_size
    else:
        eff_n = n_windows
        eff_step = 1 if step_size is _UNSET else step_size
    return eff_n, eff_step


class ForecastError(Exception):
    """Expected refusal by Forecaster. Inspect code, stage, context and __cause__."""

    def __init__(self, code: str, stage: str, context: dict, message: str):
        self.code = code
        self.stage = stage
        self.context = context
        super().__init__(f"{code}: {message}")


@contextmanager
def _boundary():
    ambient = sys.exception()
    try:
        yield
    except (_RosterMismatch, api._InvalidOption, api.InvalidDataError, SeriesPlanError, api._CutoffMismatch,
            api._InsufficientHistory, api._NegativeObservation, api._ComputationFailed) as exc:
        if isinstance(exc, api._ComputationFailed):
            # The strict core chains even unexpected model errors. Apply the
            # same cause filter as isolation, not a blanket RuntimeError catch.
            _computation_reason(exc, ambient)
            stage = exc.context["stage"]
        else:
            stage = {
                "invalid_option": "options", "invalid_data": "input", "roster_mismatch": "roster",
                "cutoff_mismatch": "cutoff", "time_overflow": "future",
                "negative_observation": "history", "insufficient_history": "history",
            }.get(exc.code, "timeline")
        raise ForecastError(exc.code, stage, exc.context.copy(), str(exc)) from exc


def _score_unit(value):
    if not isinstance(value, str) or value not in ("point", "window_total"):
        raise api._InvalidOption("score_unit", "score_unit must be 'point' or 'window_total'")
    return "point" if value == "point" else "window_total"


def _models(models):
    if isinstance(models, list):
        if not models:
            raise api._InvalidOption(
                "models",
                "expected non-empty dict, list of (name, spec) tuples, or list of built-in "
                "model instances, e.g. [Naive(), SeasonalNaive(7)]",
            )
        if isinstance(models[0], tuple):
            result = {}
            for index, item in enumerate(models):
                if not isinstance(item, tuple):
                    raise api._InvalidOption(
                        "models",
                        f"cannot mix (name, spec) tuples and model instances at index {index}; "
                        "use explicit (name, spec) aliases for all entries",
                    )
                if len(item) != 2:
                    raise api._InvalidOption(
                        "models",
                        f"expected (name, spec) tuple at index {index}, e.g. [('last', Naive())]",
                    )
                name, spec = item
                if not isinstance(name, str):
                    raise api._InvalidOption("models", f"model name must be a non-empty string, got {name!r}", model=name)
                if name in result:
                    raise api._InvalidOption(
                        "models",
                        f"duplicate model name {name!r} at index {index}; use explicit unique aliases",
                        model=name,
                    )
                result[name] = spec
            models = result
        else:
            result = {}
            for index, item in enumerate(models):
                if isinstance(item, tuple):
                    raise api._InvalidOption(
                        "models",
                        f"cannot mix model instances and (name, spec) tuples at index {index}; "
                        "pass either all model instances or all (name, spec) tuples",
                    )
                if isinstance(item, type):
                    raise api._InvalidOption(
                        "models",
                        f"model spec at index {index} is a class ({item.__name__}); "
                        f"instantiate it (e.g. {item.__name__}())",
                        model=item.__name__,
                    )
                name = type(item).__name__
                candidate = api._resolve_candidate(name, item)
                if candidate is None:
                    raise api._InvalidOption(
                        "models",
                        api._unsupported_spec_message(name, item, index=index),
                        model=name,
                    )
                if name in result:
                    raise api._InvalidOption(
                        "models",
                        f"duplicate model name {name!r} at index {index}; "
                        f"pass explicit aliases via a dict or list of (name, spec) tuples, "
                        f"e.g. {{'m1': {name}(...), 'm2': {name}(...)}}",
                        model=name,
                    )
                result[name] = deepcopy(candidate.spec)
            return result
    if not isinstance(models, dict) or not models:
        raise api._InvalidOption(
            "models",
            "expected non-empty dict, list of (name, spec) tuples, or list of built-in "
            "model instances, e.g. {'last': Naive()}, [('last', Naive())], or [Naive()]",
        )
    candidates = api._validate_models(models)
    return {c.name: deepcopy(c.spec) for c in candidates}


def _short(value):
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="auto")
    try:
        text = str(value)
    except ValueError:  # Very large history requirement beyond decimal conversion limit.
        return "<see context>"
    return text if len(text) <= 60 else text[:57] + "..."


def _preview(frame):
    return frame.head(1).to_string(index=False, max_colwidth=32, max_cols=5)


@dataclass(frozen=True, slots=True)
class LevelRank:
    """1-based conformal order statistics selected for one nominal level."""

    level: int
    lower_rank: int
    upper_rank: int


@dataclass(frozen=True, slots=True)
class CalibrationMeta:
    """Read-only conformal rank-resolution metadata for calibrated intervals.

    Computed from the normalized ``calibration_windows`` (``K >= 2``) and sorted
    unique integer ``levels`` using the exact integer rank formula documented by
    ``batchforecast_calibration.calibrate_intervals``:

    - ``lower_rank = clamp(floor((2K + 1) * (100 - L) / 200), 1, 2K)``
    - ``upper_rank = clamp(ceil((2K + 1) * (100 + L) / 200), 1, 2K)``

    Reports rank identity only (not numeric equality of bounds, and not
    empirical or guaranteed coverage).
    """

    calibration_windows: int
    sample_count: int
    level_ranks: tuple[LevelRank, ...]
    shared_rank_groups: tuple[tuple[int, ...], ...]

    @property
    def has_shared_ranks(self) -> bool:
        """True when at least two nominal levels select the same (lower_rank, upper_rank) pair."""
        return bool(self.shared_rank_groups)


def _calibration_meta(
    calibration_windows: int | None,
    levels: tuple[int, ...] | None,
) -> CalibrationMeta | None:
    if calibration_windows is None or levels is None:
        return None
    k = calibration_windows
    n_samples = 2 * k
    denom = 200
    entries: list[LevelRank] = []
    groups: dict[tuple[int, int], list[int]] = {}
    for lv in levels:
        lo_rank = ((n_samples + 1) * (100 - lv)) // denom
        hi_rank = ((n_samples + 1) * (100 + lv) + (denom - 1)) // denom
        lo_rank = max(1, min(n_samples, lo_rank))
        hi_rank = max(1, min(n_samples, hi_rank))
        pair = (lo_rank, hi_rank)
        entries.append(LevelRank(lv, lo_rank, hi_rank))
        groups.setdefault(pair, []).append(lv)
    shared = tuple(tuple(lvs) for lvs in groups.values() if len(lvs) > 1)
    return CalibrationMeta(
        calibration_windows=k,
        sample_count=n_samples,
        level_ranks=tuple(entries),
        shared_rank_groups=shared,
    )


def _calibration_meta_from_spec(
    spec: tuple[int, tuple[int, ...]] | None,
) -> CalibrationMeta | None:
    if spec is None:
        return None
    return _calibration_meta(spec[0], spec[1])


def _attach_calibration_meta(obj: Any, meta: CalibrationMeta | None):
    object.__setattr__(obj, "_calibration_meta", meta)
    return obj


def _shared_rank_hint(meta: CalibrationMeta | None) -> str:
    if meta is None or not meta.shared_rank_groups:
        return ""
    groups = ", ".join("/".join(str(lv) for lv in group) for group in meta.shared_rank_groups)
    return f"\nnote: shared calibration ranks for levels {groups} (see .calibration_meta)"


@dataclass(frozen=True, repr=False)
class Prediction:
    """Single path or unranked candidates. Only single has points."""

    mode: str
    points: pd.DataFrame | None
    intervals: pd.DataFrame | None
    future: pd.DataFrame
    future_intervals: pd.DataFrame | None
    status: str = "ok"
    failures: tuple[EntityFailure, ...] = ()
    diagnostics: pd.DataFrame | None = None

    @property
    def calibration_meta(self) -> CalibrationMeta | None:
        """Read-only conformal rank-resolution metadata; ``None`` without calibration."""
        return getattr(self, "_calibration_meta", None)

    def __repr__(self):
        count = self.future.unique_id.nunique()
        header = f"{self.status} {count}/{count} {self.mode} h={len(self.future)//max(1,count)}"
        diag = "" if self.diagnostics is None else " | diagnostics"
        hint = _shared_rank_hint(self.calibration_meta)
        if self.points is None:
            return f"{header} (no selected path; points=None)\n{_preview(self.future)}\n→ future | future_intervals{diag}{hint}"
        bounds = "None" if self.intervals is None else self.intervals.level.unique().tolist()
        return f"{header} levels={_short(bounds)}\n{_preview(self.points)}\n→ points | intervals | future | future_intervals{diag}{hint}"


@dataclass(frozen=True, repr=False)
class Evaluation:
    """Expanding-window evidence; scores.selected marks the backtest winner."""

    status: str
    failures: tuple[EntityFailure, ...]
    history: pd.DataFrame
    history_intervals: pd.DataFrame | None
    scores: pd.DataFrame
    metric: str
    score_unit: str
    backtest_h: int
    n_windows: int
    step_size: int

    @property
    def overlap(self) -> bool:
        return self.n_windows > 1 and self.step_size < self.backtest_h

    @property
    def calibration_meta(self) -> CalibrationMeta | None:
        """Read-only conformal rank-resolution metadata; ``None`` without calibration."""
        return getattr(self, "_calibration_meta", None)

    def _header(self):
        count = self.scores.unique_id.nunique()
        bad = len(self.failures)
        lines = [f"{self.status} {count}/{count+bad}  {bad} failed"]
        if bad:
            e = self.failures[0]
            detail = " ".join(f"{k}={_short(v)}" for k, v in e.context.items() if k != "entity_id")
            lines.append(f"{_short(e.entity_id)} {e.code} {detail}")
            lines.append("→ check source and resubmit full batch")
        n = self.n_windows * (self.backtest_h if self.score_unit == "point" else 1)
        samples = f" n={_short(n)}" if count else ""
        lines.append(f"{self.metric.upper()} {self.score_unit}{samples} "
                     f"span={_short(self.backtest_h)} step={_short(self.step_size)} overlap={self.overlap}")
        return "\n".join(lines)

    def __repr__(self):
        hint = _shared_rank_hint(self.calibration_meta)
        return f"{self._header()}\n{_preview(self.scores)}\n→ scores | history | history_intervals{hint}"


@dataclass(frozen=True, slots=True)
class CacheReport:
    """Read-only per-entity cache outcome for one ``Forecaster.session().update()`` call.

    - ``reused``: succeeded entities served from the previous snapshot (no model calls).
    - ``recomputed``: succeeded entities computed in this update (new or changed).
    - ``evicted``: entities that succeeded in the previous snapshot but did not
      succeed in this update (absent or failed). A succeeded entity that was
      recomputed appears in ``recomputed``, not in ``evicted``.

    All three fields are immutable tuples sorted by entity ID ascending. Failed
    entities appear in ``Selection.failures`` (a failed entity may still have
    attempted fitting before failing). The report retains no reference to the
    session or result objects.
    """

    reused: tuple[str | int, ...]
    recomputed: tuple[str | int, ...]
    evicted: tuple[str | int, ...]


@dataclass(frozen=True, slots=True)
class _TableSnapshot:
    """Immutable column backing for detached Selection.reselect snapshots."""

    columns: tuple[str, ...]
    dtypes: dict[str, Any]
    arrays: dict[str, np.ndarray | tuple[Any, ...]]


@dataclass(frozen=True, slots=True)
class _ReselectState:
    """Shared read-only snapshot enabling zero-refit reselect without holding inputs or models."""

    status: str
    failures: tuple[EntityFailure, ...]
    model_names: tuple[str, ...]
    horizon: int
    backtest_h: int
    n_windows: int
    step_size: int
    entity_ids: tuple[str | int, ...]
    uid_dtype: Any
    model_dtype: Any
    ds_dtype: Any
    history: _TableSnapshot
    future: _TableSnapshot
    history_intervals: _TableSnapshot | None
    future_intervals: _TableSnapshot | None
    cache_report: CacheReport | None = None
    diagnostics: _TableSnapshot | None = None
    calibration_meta: CalibrationMeta | None = None


def _snapshot_table(df: pd.DataFrame | None) -> _TableSnapshot | None:
    if df is None:
        return None
    columns = tuple(df.columns.tolist())
    dtypes: dict[str, Any] = {}
    arrays: dict[str, np.ndarray | tuple[Any, ...]] = {}
    for col in columns:
        series = df[col]
        dtype = series.dtype
        dtypes[col] = dtype
        if isinstance(dtype, np.dtype) and dtype.kind in ("i", "u", "f", "b", "M"):
            arr = series.to_numpy(copy=True)
            arr.flags.writeable = False
            arrays[col] = arr
        else:
            arrays[col] = tuple(series.tolist())
    return _TableSnapshot(columns, dtypes, arrays)


def _materialize_table(snap: _TableSnapshot | None) -> pd.DataFrame | None:
    if snap is None:
        return None
    data: dict[str, Any] = {}
    for col in snap.columns:
        val = snap.arrays[col]
        dtype = snap.dtypes[col]
        if isinstance(val, np.ndarray):
            data[col] = pd.Series(val.copy(), dtype=dtype)
        else:
            data[col] = pd.Series(list(val), dtype=dtype)
    return pd.DataFrame(data)


def _copy_failures(failures: tuple[EntityFailure, ...]) -> tuple[EntityFailure, ...]:
    return tuple(
        EntityFailure(f.entity_id, f.stage, f.code, f.reason, deepcopy(f.context))
        for f in failures
    )


def _attach_reselect(selection: Selection, state: _ReselectState) -> Selection:
    object.__setattr__(selection, "_reselect_state", state)
    object.__setattr__(selection, "_cache_report", state.cache_report)
    object.__setattr__(selection, "_calibration_meta", state.calibration_meta)
    return selection


def _reselect(state: _ReselectState, *, score_unit: str, metric: str) -> Selection:
    window_total = score_unit == "window_total"
    history = _materialize_table(state.history)
    future = _materialize_table(state.future)
    history_intervals = _materialize_table(state.history_intervals)
    future_intervals = _materialize_table(state.future_intervals)
    diagnostics = _materialize_table(state.diagnostics)
    assert history is not None and future is not None

    if not state.entity_ids:
        scores = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "model": pd.Series([], dtype=state.model_dtype),
            "n": pd.Series([], dtype="int64"),
            metric: pd.Series([], dtype="float64"),
            "selected": pd.Series([], dtype="bool"),
        })
        points = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "ds": pd.Series(np.array([], dtype=state.ds_dtype), dtype=state.ds_dtype),
            "model": pd.Series([], dtype=state.model_dtype),
            "y_hat": pd.Series([], dtype="float64"),
        })
        summary = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "model": pd.Series([], dtype=state.model_dtype),
            "total": pd.Series([], dtype="float64"),
        })
        intervals = _materialize_table(state.future_intervals)
        return _attach_reselect(
            Selection(
                status=state.status, failures=_copy_failures(state.failures),
                history=history, history_intervals=history_intervals, scores=scores,
                metric=metric, score_unit=score_unit, backtest_h=state.backtest_h,
                n_windows=state.n_windows, step_size=state.step_size,
                points=points, intervals=intervals, future=future,
                future_intervals=future_intervals, summary=summary,
                diagnostics=diagnostics,
            ),
            state,
        )

    bh = state.backtest_h
    per_entity = state.n_windows * bh
    hist_cutoff = state.history.arrays["cutoff"]
    hist_ds = state.history.arrays["ds"]
    hist_y = state.history.arrays["y"]
    hist_preds = {name: state.history.arrays[name] for name in state.model_names}
    fut_preds = {name: state.future.arrays[name] for name in state.model_names}
    assert isinstance(hist_cutoff, np.ndarray) and isinstance(hist_ds, np.ndarray)
    assert isinstance(hist_y, np.ndarray)

    score_entities: list[str | int] = []
    score_models: list[str] = []
    score_n: list[int] = []
    score_values: list[float] = []
    score_selected: list[bool] = []

    for i, entity_id in enumerate(state.entity_ids):
        base = i * per_entity
        sample_keys: list[Any] = []
        actuals: list[float] = []
        cand_pairs: dict[str, list[tuple[Any, float]]] = {name: [] for name in state.model_names}
        for w in range(state.n_windows):
            start = base + w * bh
            stop = start + bh
            target_y = hist_y[start:stop]
            if window_total:
                cutoff = api._time_at(hist_cutoff, start)
                sample_keys.append(cutoff)
                actuals.append(api._total(target_y, bh, entity_id, None, cutoff, "actual_total"))
                for name in state.model_names:
                    preds = hist_preds[name][start:stop]
                    total = api._total(preds, bh, entity_id, name, cutoff, "prediction_total")
                    cand_pairs[name].append((cutoff, total))
            else:
                target_ds = hist_ds[start:stop]
                cutoff_raw = hist_cutoff[start]
                win_keys = [(cutoff_raw, t) for t in target_ds]
                sample_keys.extend(win_keys)
                actuals.extend(target_y.tolist())
                for name in state.model_names:
                    preds = hist_preds[name][start:stop]
                    cand_pairs[name].extend(zip(win_keys, preds.tolist(), strict=True))

        selection = api._evaluate_entity(
            entity_id, sample_keys, actuals, cand_pairs,
            model_names=state.model_names, metric=metric, window_total=window_total,
        )
        for item in selection.scores:
            score_entities.append(entity_id)
            score_models.append(item.model)
            score_n.append(item.n)
            score_values.append(getattr(item, metric))
            score_selected.append(item.selected)

    winners = api._winners({
        "unique_id": score_entities,
        "model": score_models,
        "selected": score_selected,
    })
    summary_models: list[str] = []
    summary_totals: list[float] = []
    for i, entity_id in enumerate(state.entity_ids):
        winner = winners[entity_id]
        start = i * state.horizon
        preds = fut_preds[winner][start : start + state.horizon]
        # The last backtest window ends at the final observation, even for overlapping windows.
        last_time = api._time_at(hist_ds, (i + 1) * per_entity - 1)
        total = api._total(preds, state.horizon, entity_id, winner, last_time, "future_total")
        summary_models.append(winner)
        summary_totals.append(total)

    scores = pd.DataFrame({
        "unique_id": pd.Series(score_entities, dtype=state.uid_dtype),
        "model": pd.Series(score_models, dtype=state.model_dtype),
        "n": np.asarray(score_n, dtype=np.int64),
        metric: np.asarray(score_values, dtype=np.float64),
        "selected": np.asarray(score_selected, dtype=bool),
    })
    fut_uids = state.future.arrays["unique_id"]
    fut_ds = state.future.arrays["ds"]
    assert isinstance(fut_ds, np.ndarray)
    names = [winners[uid] for uid in fut_uids]
    y_hat = np.fromiter(
        (fut_preds[name][idx] for idx, name in enumerate(names)),
        dtype=np.float64,
        count=len(names),
    )
    points = pd.DataFrame({
        "unique_id": pd.Series(list(fut_uids), dtype=state.uid_dtype),
        "ds": pd.Series(fut_ds.copy(), dtype=state.ds_dtype),
        "model": pd.Series(names, dtype=state.model_dtype),
        "y_hat": y_hat,
    })
    intervals = (
        api._build_selected_intervals(future_intervals, winners)
        if future_intervals is not None
        else None
    )
    summary = pd.DataFrame({
        "unique_id": pd.Series(list(state.entity_ids), dtype=state.uid_dtype),
        "model": pd.Series(summary_models, dtype=state.model_dtype),
        "total": np.asarray(summary_totals, dtype=np.float64),
    })
    return _attach_reselect(
        Selection(
            status=state.status, failures=_copy_failures(state.failures),
            history=history, history_intervals=history_intervals, scores=scores,
            metric=metric, score_unit=score_unit, backtest_h=state.backtest_h,
            n_windows=state.n_windows, step_size=state.step_size,
            points=points, intervals=intervals, future=future,
            future_intervals=future_intervals, summary=summary,
            diagnostics=diagnostics,
        ),
        state,
    )


@dataclass(frozen=True, repr=False)
class Selection(Evaluation):
    """Adopted points and intervals for successful entities only."""

    points: pd.DataFrame
    intervals: pd.DataFrame | None
    future: pd.DataFrame
    future_intervals: pd.DataFrame | None
    summary: pd.DataFrame
    mode: str = "selected"
    diagnostics: pd.DataFrame | None = None

    @property
    def cache_report(self) -> CacheReport | None:
        """Read-only cache outcome for session updates; ``None`` for non-session results.

        ``Selection.reselect()`` preserves the originating report (it does not
        represent a new session update).
        """
        return getattr(self, "_cache_report", None)

    def reselect(
        self,
        *,
        score_unit: str = _UNSET,
        metric: str = _UNSET,
    ) -> Selection:
        """Re-score and re-select using stored backtest and future forecasts without refitting.

        Parameters
        ----------
        score_unit : {"point", "window_total"}, optional
            New scoring unit. Omit to keep ``self.score_unit``.
            Explicit ``None`` or invalid values raise ``ForecastError``.
            ``"window_total"`` requires ``self.backtest_h == h``.
        metric : {"mae", "mse"}, optional
            New scoring metric. Omit to keep ``self.metric``.
            Explicit ``None`` or invalid values raise ``ForecastError``.

        Returns
        -------
        Selection
            Independent ``Selection`` sharing the read-only snapshot, supporting
            further ``reselect()`` calls without accumulating copies. Preserves
            ``status`` and ``failures`` without retrying failed entities.

        Raises
        ------
        ForecastError
            Invalid options, ``window_total`` with ``backtest_h != h``, or
            rescoring / ``future_total`` failure (never silently drops entities).
        RuntimeError
            Called on a ``Selection`` not created by ``Forecaster.select_forecast``
            or ``Forecaster.session().update``.
        """
        state = getattr(self, "_reselect_state", None)
        if state is None:
            raise RuntimeError(
                "reselect is only available on Selection objects returned by "
                "Forecaster.select_forecast or Forecaster.session().update"
            )
        with _boundary():
            unit = self.score_unit if score_unit is _UNSET else _score_unit(score_unit)
            eff_metric = self.metric if metric is _UNSET else api._validate_metric(metric)
            if unit == "window_total" and state.horizon != state.backtest_h:
                raise api._InvalidOption("backtest_h", "window_total requires backtest_h == h")
            return _reselect(state, score_unit=unit, metric=eff_metric)

    def __repr__(self):
        preview = "no deliverable rows" if self.points.empty else _preview(self.summary)
        intervals = "intervals=None" if self.intervals is None else "intervals"
        horizon = "" if self.points.empty else f" h={len(self.points)//self.points.unique_id.nunique()}"
        diag = "" if self.diagnostics is None else " | diagnostics"
        hint = _shared_rank_hint(self.calibration_meta)
        return (f"{self._header()}{horizon}\n{preview}\n→ summary | points | {intervals}\n"
                f"audit → failures | scores | history | history_intervals | future | future_intervals{diag}{hint}")


def _empty_result(df, freq, models, metric, bounded, include_diagnostics=False):
    """Same columns as the core when isolation leaves no successful series."""
    uid = "str" if isinstance(df.unique_id.iloc[0], str) else "int64"
    time = "int64" if freq == 1 else df.ds.dtype
    types = dict(unique_id=uid, ds=time, cutoff=time, step="int64", model="str",
                 structure="str", level="int64", n="int64", selected="bool")

    def table(*columns):
        return pd.DataFrame({c: pd.Series(dtype=types.get(c, "float64")) for c in columns})

    def intervals():
        if bounded:
            return table("unique_id", "cutoff", "ds", "step", "model", "level", "lower", "upper")
        return None

    # Candidate columns are always floats, even for aliases like "level".
    values = {name: pd.Series(dtype="float64") for name in models}
    return api._Summarized(
        summary=table("unique_id", "model", "total"),
        diagnostics=table("unique_id", "model", "structure", "aicc") if include_diagnostics else None,
        history=pd.concat([table("unique_id", "cutoff", "ds", "step", "y"), pd.DataFrame(values)], axis=1),
        scores=table("unique_id", "model", "n", metric, "selected"),
        future=pd.concat([table("unique_id", "ds"), pd.DataFrame(values)], axis=1),
        selected=table("unique_id", "ds", "model", "y_hat"),
        history_intervals=intervals(), future_intervals=intervals(), selected_intervals=intervals(),
    )


@dataclass(frozen=True, init=False, eq=False)
class Forecaster:
    """Reuse a model configuration without retaining data or fitted state.

    Parameters
    ----------
    models : dict, list of (name, spec) tuples, or list of built-in model instances
        Nonempty ordered candidates. Bare model lists are auto-named by class
        name (e.g. ``[Naive(), SeasonalNaive(7)]``); duplicate names require
        explicit aliases via a dict or ``(name, spec)`` tuples. Mixing styles,
        classes, or non-built-in objects is rejected. Exact score ties favor
        earlier entries.
    freq : 1, "1", or {"D", "h", "ME", "W-MON".."W-SUN"}
        Integer periods (1 or "1", normalized to 1) or timezone-naive calendar dates.
        Integer periods are not calendar dates; use "D" for daily CSV dates.

    Returns
    -------
    Forecaster
        Read-only configuration snapshot; every call uses a fresh complete table.

    Raises
    ------
    ForecastError
        Invalid frequency, unsupported candidate or conflicting alias.

    Methods
    -------
    read_csv
        Load a local UTF-8 (optional BOM) three-column CSV using ``self.freq``.
    forecast
        Future paths, with optional intervals.
    backtest
        Historical forecasts and scores.
    select_forecast
        One adopted future path per entity, strict by default.
    session
        Explicit serial updates of full snapshots, always with isolation.

    Examples
    --------
    >>> from batchforecast import Forecaster, Naive
    >>> import pandas as pd
    >>> df = pd.DataFrame(dict(unique_id=["A"]*4, ds=[1,2,3,4], y=[1,2,1,2]))
    >>> fc = Forecaster(models={"last": Naive()}, freq=1)
    >>> fc.forecast(df, h=2).points.y_hat.tolist()
    [2.0, 2.0]
    """

    _specs: dict[str, Any]
    freq: int | str

    def __init__(self, *, models: dict | list[tuple[str, Any]] | list[Any], freq: int | str):
        with _boundary():
            object.__setattr__(self, "_specs", _models(models))
            object.__setattr__(self, "freq", validate_freq(freq))

    @property
    def models(self) -> Mapping[str, Any]:
        """Detached read-only mapping in tie-breaking order."""
        return MappingProxyType(deepcopy(self._specs))

    def __repr__(self):
        return f"Forecaster(models={self._specs!r}, freq={self.freq!r})"

    def read_csv(self, path: str | os.PathLike[str]) -> pd.DataFrame:
        """Read a local UTF-8 (optional BOM) standard three-column CSV using ``self.freq``.

        Accepts ``str`` or ``pathlib.Path`` (including ``~``). Preserves
        ``unique_id`` verbatim as strings (e.g. ``"001"``, ``"NA"``), parses
        ``ds`` as strict ``int64`` periods for ``freq=1`` or timezone-naive
        ISO dates/datetimes (``datetime64[us]``) for calendar frequencies, and
        validates finite numeric ``y``. Rejects missing/permission/encoding
        errors, malformed rows, wrong columns, blank lines, and invalid values
        without dropping rows, filling zeros, or silently rounding.

        Timeline checks (missing/duplicate periods, cutoff, roster, history
        length, and model constraints) run later in ``forecast``, ``backtest``,
        ``select_forecast``, or ``session`` so isolation and ``expected_ids``
        contracts are not bypassed.

        Raises
        ------
        ForecastError
            File access, encoding, CSV structure, or cell validation error
            with ``code``, ``stage``, ``context`` (no raw row or private path).
        """
        return read_csv_table(path, freq=self.freq)

    def forecast(self, df: pd.DataFrame, *, h: int, levels: Sequence[int] | None = None,
                 calibration_windows: int | None = None,
                 include_diagnostics: bool = False) -> Prediction:
        """Forecast without ranking; adding intervals never changes the point access path.

        Parameters
        ----------
        df : DataFrame
            Exactly unique_id, ds, y; one row per entity and period.
        h : int
            Positive future length.
        levels : sequence of int, optional
            Distinct percentages 1..99; native unless calibrated.
        calibration_windows : int, optional
            At least two past windows; requires levels.
        include_diagnostics : bool, default False
            Strictly boolean. When True, populate ``Prediction.diagnostics``
            with future-fit structure and in-sample AICc for AutoETS and
            AutoARIMA candidates (empty table with matching schema when none).

        Returns
        -------
        Prediction
            Single: read points and intervals (None if omitted). Multiple:
            points and intervals are None; read future and future_intervals.
            ``diagnostics`` is a DataFrame when requested, else None.

        Raises
        ------
        ForecastError
            Invalid options, input or expected numerical failure, including
            unsupported native intervals for non-native baseline models.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import Forecaster, Naive
        >>> df = pd.DataFrame(dict(unique_id=["A"]*3, ds=[1,2,3], y=[2,3,4]))
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> fc.forecast(df, h=1, levels=[90]).points.y_hat.tolist()
        [4.0]
        """
        with _boundary():
            future, bounds, diagnostics, cal_spec = api._forecast(
                df, models=self._specs, freq=self.freq, h=h, levels=levels,
                calibration_windows=calibration_windows,
                include_diagnostics=include_diagnostics,
            )
        meta = _calibration_meta_from_spec(cal_spec)
        if len(self._specs) > 1:
            return _attach_calibration_meta(
                Prediction("candidates", None, None, future, bounds, diagnostics=diagnostics), meta
            )
        name, = self._specs
        points = future.rename(columns={name: "y_hat"})
        points.insert(2, "model", name)
        return _attach_calibration_meta(
            Prediction("single", points, bounds, future, bounds, diagnostics=diagnostics), meta
        )

    def backtest(self, df: pd.DataFrame, *, h: int, n_windows: int = _UNSET, step_size: int = _UNSET,
                 metric: str = "mae", levels: Sequence[int] | None = None,
                 calibration_windows: int | None = None, score_unit: str = "point") -> Evaluation:
        """Score expanding-window forecasts without producing future rows.

        Parameters
        ----------
        df : DataFrame
            Complete unique_id, ds, y table.
        h : int
            Positive window length.
        n_windows : int, optional
            Number of backtest windows (default 4). Explicit None/bool is rejected.
        step_size : int, optional
            Stride between window origins. When both n_windows and step_size are
            omitted, defaults to h (non-overlapping windows). When n_windows is
            given explicitly and step_size is omitted, defaults to 1 for
            compatibility. Explicit None/bool is rejected.
        metric : {"mae", "mse"}
            Equal weight per sample, exact ties in configuration order.
        score_unit : {"point", "window_total"}
            Score h points per window (default) or one pair of sums per
            window. Overlapping origins count separately. History stays
            pointwise. Totals use math.fsum; intermediate overflow fails.
        levels, calibration_windows : optional
            As in forecast, applied at each origin.

        Returns
        -------
        Evaluation
            Read scores, history and optional history_intervals.

        Raises
        ------
        ForecastError
            Invalid request, insufficient history or expected computation failure.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import Forecaster, Naive
        >>> df = pd.DataFrame(dict(unique_id=["A"]*3, ds=[1,2,3], y=[2,3,4]))
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> fc.backtest(df, h=1, n_windows=2).scores.mae.tolist()
        [1.0]
        """
        with _boundary():
            unit = _score_unit(score_unit)
            eff_n, eff_step = _resolve_windows(h, n_windows, step_size)
            result, cal_spec = api._backtest_with_spec(
                df, models=self._specs, freq=self.freq, h=h, n_windows=eff_n,
                step_size=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, score_unit=unit,
            )
        return _attach_calibration_meta(
            Evaluation("ok", (), result.history, result.history_intervals, result.scores,
                       metric, unit, int(h), int(eff_n), int(eff_step)),
            _calibration_meta_from_spec(cal_spec),
        )

    def select_forecast(self, df: pd.DataFrame, *, h: int, n_windows: int = _UNSET, step_size: int = _UNSET,
                        backtest_h: int | None = None, metric: str = "mae",
                        levels: Sequence[int] | None = None, calibration_windows: int | None = None,
                        expected_cutoff: int | pd.Timestamp | None = None,
                        errors: str = "raise", expected_ids: _IDs | None = None,
                        score_unit: str = "point",
                        include_diagnostics: bool = False) -> Selection:
        """Select one path per entity; any failure blocks delivery by default.

        Parameters
        ----------
        df : DataFrame
            Complete unique_id, ds, y table.
        h : int
            Positive future length.
        n_windows : int, optional
            Number of backtest windows (default 4). Explicit None/bool is rejected.
            Never shrunk silently when history is short; reduce n_windows or add data.
        step_size : int, optional
            Stride between window origins. When both n_windows and step_size are
            omitted, defaults to backtest_h (which defaults to h), giving
            non-overlapping windows. When n_windows is passed explicitly and
            step_size is omitted, defaults to 1 for compatibility. Explicit
            None/bool is rejected.
        backtest_h : int, optional
            Backtest horizon per window; defaults to h.
        metric : {"mae", "mse"}
            Minimum mean loss wins, exact ties in configuration order.
        score_unit : {"point", "window_total"}
            Score each forecast point (default) or each window's predicted
            vs observed total (requires backtest_h == h). No deduplication
            across origins. As in backtest, sums use math.fsum.
        levels, calibration_windows : optional
            As in forecast. Points and bounds come from the same winner.
        expected_cutoff : int or timezone-naive pandas.Timestamp, optional
            Require this last observation time for each present entity.
        errors : {"raise", "isolate"}
            Opt into per-entity isolation; global errors still raise.
        expected_ids : ordered sequence of str or int, optional
            Nonempty independent roster, unique nonempty strings or int64 IDs.
            Without it, absent entities cannot be detected. A mismatch always
            raises roster_mismatch with sorted missing and extra lists.
        include_diagnostics : bool, default False
            Strictly boolean. When True, populate ``Selection.diagnostics``
            with future-fit structure and in-sample AICc for succeeded entities'
            AutoETS and AutoARIMA candidates only (never backtest or inner
            calibration fits, and never used for model selection).

        Returns
        -------
        Selection
            Check status (ok, partial, failed) and failures before publishing
            summary (unique_id, model, total of h future points), points and
            pointwise intervals. No aggregate interval. All failed means
            empty tables. In either mode a winner total overflow fails the
            entity, even if only an intermediate sum overflows.

        Raises
        ------
        ForecastError
            Invalid request or strict failure. Inspect code, stage and context.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import ForecastError, Forecaster, Naive
        >>> df = pd.DataFrame(dict(unique_id=["A"]*5, ds=[1,2,3,4,5], y=[2,3,4,5,6]))
        >>> fc = Forecaster(models=[Naive()], freq=1)
        >>> r0 = fc.select_forecast(df, h=1)
        >>> r0.n_windows, r0.step_size, r0.overlap
        (4, 1, False)
        >>> try:
        ...     fc.select_forecast(df.drop(1), h=1, n_windows=1)
        ... except ForecastError as e:
        ...     print(e.code, e.context["time"])
        missing_time 2
        >>> fc.select_forecast(df, h=1, n_windows=1).status
        'ok'
        >>> from batchforecast import SeasonalNaive
        >>> fc = Forecaster(models={"last": Naive(), "cycle": SeasonalNaive(3)}, freq=1)
        >>> x = pd.DataFrame(dict(unique_id="A", ds=range(5), y=[0,6,4,3,3]))
        >>> fc.select_forecast(x, h=2, n_windows=1).scores.mae.tolist()
        [1.0, 3.0]
        >>> r = fc.select_forecast(x, h=2, n_windows=1, score_unit="window_total")
        >>> r.scores.mae.tolist(), r.summary.model.tolist(), r.summary.total.tolist()
        ([2.0, 0.0], ['cycle'], [7.0])
        """
        with _boundary():
            if not isinstance(errors, str) or errors not in ("raise", "isolate"):
                raise api._InvalidOption("errors", "errors must be 'raise' or 'isolate'")
            eff_n, eff_step = _resolve_windows(h, n_windows, step_size, backtest_h)
            options = api._selection_options(
                models=self._specs, freq=self.freq, h=h, n_windows=eff_n,
                step_size=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, backtest_h=backtest_h,
                expected_cutoff=expected_cutoff, expected_ids=expected_ids,
                score_unit=_score_unit(score_unit),
                include_diagnostics=include_diagnostics,
            )
            if errors == "raise":
                response = SelectForecastBatchResult(api._select_strict(df, options), ())
            else:
                response, _ = _run_batch(df, options)
        return _selection_view(df, options, response)

    def session(self, *, h: int, n_windows: int = _UNSET, step_size: int = _UNSET,
                backtest_h: int | None = None, metric: str = "mae",
                levels: Sequence[int] | None = None, calibration_windows: int | None = None,
                expected_cutoff: int | pd.Timestamp | None = None,
                expected_ids: _IDs | None = None, score_unit: str = "point",
                include_diagnostics: bool = False) -> _ForecastSession:
        """Create a fixed, isolated session for serial full-snapshot updates.

        Parameters
        ----------
        h, n_windows, step_size, backtest_h, metric, levels, calibration_windows
            As in select_forecast (including default 4 non-overlapping windows
            when n_windows and step_size are omitted, and step_size=1 when
            n_windows is passed explicitly). Isolation is mandatory.
        expected_cutoff : int or timezone-naive pandas.Timestamp, optional
            Fixed last observation. Create a new session to advance it.
        expected_ids : ordered sequence of str or int, optional
            Fixed independent roster. If omitted, absent entities are deleted.
        score_unit : {"point", "window_total"}
            As in select_forecast. Start a new session to switch units.
        include_diagnostics : bool, default False
            As in select_forecast. Fixed for the session; cache hits reuse
            stored diagnostics without refitting.

        Returns
        -------
        Session
            update(df) returns Selection. Only the preceding successful
            entities can be reused. Do not share across processes or threads.

        Raises
        ------
        ForecastError
            Invalid options. On update, global failures (including roster
            mismatch) do not replace the cache. Never republish an old batch.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import ForecastError, Forecaster, Naive
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> s = fc.session(h=1, n_windows=1, expected_ids=["A", "B"])
        >>> one = pd.DataFrame(dict(unique_id=["A","A"], ds=[1,2], y=[2,3]))
        >>> try:
        ...     s.update(one)
        ... except ForecastError as e:
        ...     print(e.code, e.context["missing"])
        roster_mismatch ['B']
        >>> s.update(pd.concat([one, one.assign(unique_id="B")])).status
        'ok'
        """
        with _boundary():
            eff_n, eff_step = _resolve_windows(h, n_windows, step_size, backtest_h)
            options = api._selection_options(
                models=self._specs, freq=self.freq, h=h, n_windows=eff_n,
                step_size=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, backtest_h=backtest_h,
                expected_cutoff=expected_cutoff, expected_ids=expected_ids,
                score_unit=_score_unit(score_unit),
                include_diagnostics=include_diagnostics,
            )
            return _ForecastSession(SelectForecastSession._from_options(options))


def _selection_view(
    df, options, batch: SelectForecastBatchResult, cache_report: CacheReport | None = None,
) -> Selection:
    r = batch.success
    status = "partial" if batch.failures else "ok"
    if r is None:
        status = "failed"
        names = [c.name for c in options.model_items]
        r = _empty_result(
            df, options.freq, names, options.metric, options.levels is not None,
            include_diagnostics=options.include_diagnostics,
        )
    assert isinstance(r, api._Summarized)
    model_names = tuple(c.name for c in options.model_items)
    hist_snap = _snapshot_table(r.history)
    fut_snap = _snapshot_table(r.future)
    assert hist_snap is not None and fut_snap is not None
    state = _ReselectState(
        status=status,
        failures=_copy_failures(batch.failures),
        model_names=model_names,
        horizon=options.horizon,
        backtest_h=options.window_h,
        n_windows=options.windows_count,
        step_size=options.step,
        entity_ids=tuple(r.summary["unique_id"].tolist()),
        uid_dtype=r.scores["unique_id"].dtype,
        model_dtype=r.scores["model"].dtype,
        ds_dtype=r.future["ds"].dtype,
        history=hist_snap,
        future=fut_snap,
        history_intervals=_snapshot_table(r.history_intervals),
        future_intervals=_snapshot_table(r.future_intervals),
        cache_report=cache_report,
        diagnostics=_snapshot_table(r.diagnostics),
        calibration_meta=_calibration_meta(options.cal_windows, options.levels),
    )
    return _attach_reselect(
        Selection(
            summary=r.summary, score_unit=options.score_unit,
            status=status, failures=batch.failures, history=r.history,
            history_intervals=r.history_intervals, scores=r.scores, metric=options.metric,
            backtest_h=options.window_h, n_windows=options.windows_count, step_size=options.step,
            points=r.selected, intervals=r.selected_intervals, future=r.future,
            future_intervals=r.future_intervals, diagnostics=r.diagnostics,
        ),
        state,
    )


@dataclass(frozen=True, repr=False, slots=True)
class _ForecastSession:
    """Explicit session returned by Forecaster.session; options are fixed."""

    _engine: SelectForecastSession

    def __reduce__(self):
        raise TypeError("selection sessions cannot be serialized or copied")

    def update(self, df: pd.DataFrame) -> Selection:
        """Replace a full snapshot, including when all entities fail.

        Parameters
        ----------
        df : DataFrame
            Complete unique_id, ds, y table, not a patch.

        Returns
        -------
        Selection
            Check status and failures before publishing only this batch.

        Raises
        ------
        ForecastError
            Global rejection. Repair and resubmit the full snapshot.
        RuntimeError
            Process or implementation changed. Start a new session.

        Examples
        --------
        >>> import pandas as pd
        >>> from batchforecast import Forecaster, Naive
        >>> fc = Forecaster(models={"last": Naive()}, freq=1)
        >>> s = fc.session(h=1, n_windows=1, expected_ids=["A"])
        >>> df = pd.DataFrame(dict(unique_id=["A","A"], ds=[1,2], y=[2,3]))
        >>> s.update(df).points.y_hat.tolist()
        [3.0]
        """
        with _boundary():
            return self._engine._update_view(
                df,
                lambda batch, report: _selection_view(
                    df, self._engine._options, batch, CacheReport(*report),
                ),
            )
