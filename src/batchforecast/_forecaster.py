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

from . import _core as core
from ._batch import EntityFailure, _BatchResult, _computation_reason, _run_batch
from ._combine import Combination, _combine_selection
from ._csv import read_csv_table
from ._input import InvalidDataError, _RosterMismatch
from ._session import _UNSET, _PatchConflict, _SessionEngine, _SessionNotReady

_IDs = Sequence[str | int] | np.ndarray | pd.Index | pd.Series
_Data = str | os.PathLike[str] | pd.DataFrame
_DEFAULT_WINDOWS = 4


def _resolve_step(h: int, step: Any, backtest_h: int | None = None) -> int:
    """Default step to backtest_h (which defaults to h) without masking explicit invalid values."""
    if step is _UNSET:
        if backtest_h is None:
            return core._validate_positive_int(h, "h")
        return core._validate_positive_int(backtest_h, "backtest_h")
    return step


def _load_data(data: Any, *, freq: int | str) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, (str, os.PathLike, bytes, bytearray)):
        return read_csv_table(data, freq=freq)
    raise InvalidDataError(
        f"data must be a pandas DataFrame or local CSV file path, got {type(data).__name__}",
        field="data",
    )


class ForecastError(Exception):
    """Expected refusal by forecast() or Forecaster. Inspect code, stage, context and __cause__."""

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
    except (_RosterMismatch, core._InvalidOption, InvalidDataError, SeriesPlanError, core._CutoffMismatch,
            core._InsufficientHistory, core._NegativeObservation, core._ComputationFailed,
            _PatchConflict, _SessionNotReady) as exc:
        if isinstance(exc, core._ComputationFailed):
            # The strict core chains even unexpected model errors. Apply the
            # same cause filter as isolation, not a blanket RuntimeError catch.
            _computation_reason(exc, ambient)
            stage = exc.context["stage"]
        else:
            stage = {
                "invalid_option": "options", "invalid_data": "input", "roster_mismatch": "roster",
                "cutoff_mismatch": "cutoff", "time_overflow": "future",
                "negative_observation": "history", "insufficient_history": "history",
                "patch_conflict": "patch", "session_not_ready": "session",
            }.get(exc.code, "timeline")
        raise ForecastError(exc.code, stage, exc.context.copy(), str(exc)) from exc


def _score_unit(value: Any) -> str:
    if not isinstance(value, str) or value not in ("point", "window_total"):
        raise core._InvalidOption("score_unit", "score_unit must be 'point' or 'window_total'")
    return "point" if value == "point" else "window_total"


def _models(models: Any) -> dict[str, Any]:
    if isinstance(models, list):
        if not models:
            raise core._InvalidOption(
                "models",
                "expected non-empty dict or list of built-in model instances, "
                "e.g. [Naive(), SeasonalNaive(7)] or {'m1': Naive(), 'm2': Naive()}",
            )
        result: dict[str, Any] = {}
        for index, item in enumerate(models):
            if isinstance(item, tuple):
                raise core._InvalidOption(
                    "models",
                    f"(name, spec) tuple lists are not supported (index {index}); "
                    "pass an ordered dict mapping instead, e.g. {'last': Naive()}",
                )
            if isinstance(item, type):
                raise core._InvalidOption(
                    "models",
                    f"model spec at index {index} is a class ({item.__name__}); "
                    f"instantiate it (e.g. {item.__name__}())",
                    model=item.__name__,
                )
            name = type(item).__name__
            candidate = core._resolve_candidate(name, item)
            if candidate is None:
                raise core._InvalidOption(
                    "models",
                    core._unsupported_spec_message(name, item, index=index),
                    model=name,
                )
            if name in result:
                raise core._InvalidOption(
                    "models",
                    f"duplicate model name {name!r} at index {index}; "
                    f"pass explicit aliases via a dict, "
                    f"e.g. {{'m1': {name}(...), 'm2': {name}(...)}}",
                    model=name,
                )
            result[name] = deepcopy(candidate.spec)
        return result
    if not isinstance(models, dict) or not models:
        raise core._InvalidOption(
            "models",
            "expected non-empty dict or list of built-in model instances, "
            "e.g. {'last': Naive()} or [Naive()]",
        )
    candidates = core._validate_models(models)
    return {c.name: deepcopy(c.spec) for c in candidates}


def _short(value: Any) -> str:
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="auto")
    try:
        text = str(value)
    except ValueError:  # Very large history requirement beyond decimal conversion limit.
        return "<see context>"
    return text if len(text) <= 60 else text[:57] + "..."


def _preview(frame: pd.DataFrame) -> str:
    return frame.head(1).to_string(index=False, max_colwidth=32, max_cols=6)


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
    """Outputs of ``Forecaster.forecast()``: candidate paths and optional diagnostics."""

    candidates: pd.DataFrame
    diagnostics: pd.DataFrame | None = None

    @property
    def calibration_meta(self) -> CalibrationMeta | None:
        """Read-only conformal rank-resolution metadata; ``None`` without calibration."""
        return getattr(self, "_calibration_meta", None)

    def __repr__(self) -> str:
        n_entities = self.candidates["unique_id"].nunique()
        n_models = self.candidates["model"].nunique()
        horizon = len(self.candidates) // max(1, n_entities * n_models)
        diag = "" if self.diagnostics is None else " | diagnostics"
        hint = _shared_rank_hint(self.calibration_meta)
        return (
            f"Prediction {n_entities} entities × {n_models} models h={horizon}\n"
            f"{_preview(self.candidates)}\n"
            f"→ candidates{diag}{hint}"
        )


@dataclass(frozen=True, repr=False)
class Evaluation:
    """Outputs of ``Forecaster.backtest()``: per-window history and model scores."""

    history: pd.DataFrame
    scores: pd.DataFrame
    metric: str
    score_unit: str
    backtest_h: int
    windows: int
    step: int

    @property
    def overlap(self) -> bool:
        return self.windows > 1 and self.step < self.backtest_h

    @property
    def calibration_meta(self) -> CalibrationMeta | None:
        """Read-only conformal rank-resolution metadata; ``None`` without calibration."""
        return getattr(self, "_calibration_meta", None)

    def _header(self) -> str:
        count = self.scores["unique_id"].nunique()
        n = self.windows * (self.backtest_h if self.score_unit == "point" else 1)
        samples = f" n={_short(n)}" if count else ""
        return (
            f"{self.metric.upper()} {self.score_unit}{samples} "
            f"span={_short(self.backtest_h)} step={_short(self.step)} overlap={self.overlap}"
        )

    def __repr__(self) -> str:
        count = self.scores["unique_id"].nunique()
        hint = _shared_rank_hint(self.calibration_meta)
        return (
            f"Evaluation {count} entities | {self._header()}\n"
            f"{_preview(self.scores)}\n"
            f"→ scores | history{hint}"
        )


@dataclass(frozen=True, slots=True)
class CacheReport:
    """Read-only cache outcome for one session ``update()`` or ``patch()`` call.

    - ``reused``: succeeded entities served wholly from the previous snapshot
      (no model calls; excluded from ``reused_windows``).
    - ``recomputed``: succeeded entities evaluated in this call (new, changed,
      or window-reused).
    - ``evicted``: entities that succeeded in the previous snapshot but did not
      succeed in this call (absent or failed). A succeeded entity that was
      recomputed appears in ``recomputed``, not in ``evicted``.
    - ``reused_windows``: number of overlapping backtest windows served from the
      previous snapshot for succeeded entities in ``recomputed``. Counted per
      entity-window (NOT multiplied by model count). Whole-entity hits in
      ``reused`` and failed entities in ``Selection.failures`` are excluded.
      For single-step point-only appends, each model skips ``reused_windows``
      backtest origin calls and executes
      ``len(recomputed) * (windows + 1) - reused_windows`` origin calls across
      succeeded entities.

    The three entity fields are immutable tuples sorted by entity ID ascending.
    Failed entities appear in ``Selection.failures`` (a failed entity may still
    have attempted fitting before failing). The report retains no reference to
    the session or result objects.
    """

    reused: tuple[str | int, ...]
    recomputed: tuple[str | int, ...]
    evicted: tuple[str | int, ...]
    reused_windows: int = 0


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
    levels: tuple[int, ...] | None
    horizon: int
    backtest_h: int
    windows: int
    step: int
    entity_ids: tuple[str | int, ...]
    uid_dtype: Any
    model_dtype: Any
    ds_dtype: Any
    history: _TableSnapshot
    candidates: _TableSnapshot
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
    candidates = _materialize_table(state.candidates)
    diagnostics = _materialize_table(state.diagnostics)
    assert history is not None and candidates is not None

    lv_cols = list(core._level_columns(state.levels))
    if not state.entity_ids:
        scores = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "model": pd.Series([], dtype=state.model_dtype),
            "n": pd.Series([], dtype="int64"),
            metric: pd.Series([], dtype="float64"),
            "selected": pd.Series([], dtype="bool"),
        })
        fc_data: dict[str, Any] = {
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "ds": pd.Series(np.array([], dtype=state.ds_dtype), dtype=state.ds_dtype),
            "forecast": pd.Series([], dtype="float64"),
        }
        for col in lv_cols:
            fc_data[col] = pd.Series([], dtype="float64")
        fc_data["model"] = pd.Series([], dtype=state.model_dtype)
        forecast = pd.DataFrame(fc_data)
        summary = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "model": pd.Series([], dtype=state.model_dtype),
            "total": pd.Series([], dtype="float64"),
        })
        return _attach_reselect(
            Selection(
                history=history, scores=scores, metric=metric, score_unit=score_unit,
                backtest_h=state.backtest_h, windows=state.windows, step=state.step,
                status=state.status, failures=_copy_failures(state.failures),
                forecast=forecast, candidates=candidates, summary=summary,
                diagnostics=diagnostics,
            ),
            state,
        )

    bh = state.backtest_h
    n_models = len(state.model_names)
    per_win = bh * n_models
    per_entity = state.windows * per_win
    hist_cutoff = state.history.arrays["cutoff"]
    hist_ds = state.history.arrays["ds"]
    hist_y = state.history.arrays["y"]
    hist_fc = state.history.arrays["forecast"]
    cand_fc = state.candidates.arrays["forecast"]
    assert isinstance(hist_cutoff, np.ndarray) and isinstance(hist_ds, np.ndarray)
    assert isinstance(hist_y, np.ndarray) and isinstance(hist_fc, np.ndarray)
    assert isinstance(cand_fc, np.ndarray)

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
        for w in range(state.windows):
            start = base + w * per_win
            stop = start + per_win
            target_y = hist_y[start:stop:n_models]
            if window_total:
                cutoff = core._time_at(hist_cutoff, start)
                sample_keys.append(cutoff)
                actuals.append(core._total(target_y, bh, entity_id, None, cutoff, "actual_total"))
                for m_idx, name in enumerate(state.model_names):
                    preds = hist_fc[start + m_idx : stop : n_models]
                    total = core._total(preds, bh, entity_id, name, cutoff, "prediction_total")
                    cand_pairs[name].append((cutoff, total))
            else:
                target_ds = hist_ds[start:stop:n_models]
                cutoff_raw = hist_cutoff[start]
                win_keys = [(cutoff_raw, t) for t in target_ds]
                sample_keys.extend(win_keys)
                actuals.extend(target_y.tolist())
                for m_idx, name in enumerate(state.model_names):
                    preds = hist_fc[start + m_idx : stop : n_models]
                    cand_pairs[name].extend(zip(win_keys, preds.tolist(), strict=True))

        selection = core._evaluate_entity(
            entity_id, sample_keys, actuals, cand_pairs,
            model_names=state.model_names, metric=metric, window_total=window_total,
        )
        for item in selection.scores:
            score_entities.append(entity_id)
            score_models.append(item.model)
            score_n.append(item.n)
            score_values.append(getattr(item, metric))
            score_selected.append(item.selected)

    winners = core._winners({
        "unique_id": score_entities,
        "model": score_models,
        "selected": score_selected,
    })
    model_index = {name: idx for idx, name in enumerate(state.model_names)}
    summary_models: list[str] = []
    summary_totals: list[float] = []
    cand_per_entity = state.horizon * n_models
    for i, entity_id in enumerate(state.entity_ids):
        winner = winners[entity_id]
        c_start = i * cand_per_entity
        c_stop = c_start + cand_per_entity
        preds = cand_fc[c_start + model_index[winner] : c_stop : n_models]
        # The last backtest window ends at the final observation, even for overlapping windows.
        last_time = core._time_at(hist_ds, (i + 1) * per_entity - 1)
        total = core._total(preds, state.horizon, entity_id, winner, last_time, "future_total")
        summary_models.append(winner)
        summary_totals.append(total)

    scores = pd.DataFrame({
        "unique_id": pd.Series(score_entities, dtype=state.uid_dtype),
        "model": pd.Series(score_models, dtype=state.model_dtype),
        "n": np.asarray(score_n, dtype=np.int64),
        metric: np.asarray(score_values, dtype=np.float64),
        "selected": np.asarray(score_selected, dtype=bool),
    })
    forecast = core._project_forecast(
        candidates, winners, state.entity_ids, state.model_names, state.levels, state.horizon
    )
    summary = pd.DataFrame({
        "unique_id": pd.Series(list(state.entity_ids), dtype=state.uid_dtype),
        "model": pd.Series(summary_models, dtype=state.model_dtype),
        "total": np.asarray(summary_totals, dtype=np.float64),
    })
    return _attach_reselect(
        Selection(
            history=history, scores=scores, metric=metric, score_unit=score_unit,
            backtest_h=state.backtest_h, windows=state.windows, step=state.step,
            status=state.status, failures=_copy_failures(state.failures),
            forecast=forecast, candidates=candidates, summary=summary,
            diagnostics=diagnostics,
        ),
        state,
    )


@dataclass(frozen=True, repr=False)
class Selection(Evaluation):
    """Outputs of ``Forecaster.select()`` and ``session.update()``."""

    status: str
    failures: tuple[EntityFailure, ...]
    forecast: pd.DataFrame
    candidates: pd.DataFrame
    summary: pd.DataFrame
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
        """Re-score and re-select using stored backtest and candidate forecasts without refitting.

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
            ``status``, ``failures``, ``cache_report``, ``calibration_meta``, and
            ``diagnostics`` without retrying failed entities.

        Raises
        ------
        ForecastError
            Invalid options, ``window_total`` with ``backtest_h != h``, or
            rescoring / ``future_total`` failure (never silently drops entities).
        RuntimeError
            Called on a ``Selection`` not created by ``Forecaster.select``
            or ``Forecaster.session().update``.
        """
        state = getattr(self, "_reselect_state", None)
        if state is None:
            raise RuntimeError(
                "reselect is only available on Selection objects returned by "
                "Forecaster.select or Forecaster.session().update"
            )
        with _boundary():
            unit = self.score_unit if score_unit is _UNSET else _score_unit(score_unit)
            eff_metric = self.metric if metric is _UNSET else core._validate_metric(metric)
            if unit == "window_total" and state.horizon != state.backtest_h:
                raise core._InvalidOption("backtest_h", "window_total requires backtest_h == h")
            return _reselect(state, score_unit=unit, metric=eff_metric)

    def combine(self) -> Combination:
        """Compute an explicit equal-weight point forecast combination without refitting.

        Averages all named candidates equally (one vote per candidate name,
        including distinct aliases of the same model) independently at each
        ``(unique_id, cutoff, ds)`` backtest point and each ``(unique_id, ds)``
        future point using the read-only snapshot captured when this
        ``Selection`` was created. Uses ``self.score_unit`` and ``self.metric``;
        call ``selection.reselect(...).combine()`` to switch scoring options.

        Returns
        -------
        Combination
            Detached point-only combination with ``forecast``, ``history``,
            ``scores``, ``summary``, ``model_names``, scoring metadata,
            ``status``, independent ``failures``, and originating
            ``cache_report``. Contains no intervals, calibration metadata,
            diagnostics, winner flag, or fake candidate name.

        Raises
        ------
        ForecastError
            Invalid scoring options on the source object, ``window_total`` with
            ``backtest_h != h``, non-finite inputs, or total/scoring overflow.
        RuntimeError
            Called on a ``Selection`` not created by ``Forecaster.select``
            or ``Forecaster.session().update`` / ``patch``.
        """
        state = getattr(self, "_reselect_state", None)
        if state is None:
            raise RuntimeError(
                "combine is only available on Selection objects returned by "
                "Forecaster.select or Forecaster.session().update"
            )
        with _boundary():
            unit = _score_unit(self.score_unit)
            eff_metric = core._validate_metric(self.metric)
            if unit == "window_total" and state.horizon != state.backtest_h:
                raise core._InvalidOption("backtest_h", "window_total requires backtest_h == h")
            return _combine_selection(
                state,
                score_unit=unit,
                metric=eff_metric,
                failures=_copy_failures(state.failures),
            )

    def __repr__(self) -> str:
        count = self.scores["unique_id"].nunique()
        bad = len(self.failures)
        lines = [f"{self.status} {count}/{count + bad}  {bad} failed"]
        if bad:
            e = self.failures[0]
            detail = " ".join(f"{k}={_short(v)}" for k, v in e.context.items() if k != "entity_id")
            lines.append(f"{_short(e.entity_id)} {e.code} {detail}")
            lines.append("→ check source and resubmit full batch")
        horizon = "" if self.forecast.empty else f" h={len(self.forecast) // self.forecast['unique_id'].nunique()}"
        lines.append(f"{self._header()}{horizon}")
        preview = "no deliverable rows" if self.forecast.empty else _preview(self.summary)
        diag = "" if self.diagnostics is None else " | diagnostics"
        hint = _shared_rank_hint(self.calibration_meta)
        return (
            f"{'\n'.join(lines)}\n{preview}\n"
            f"→ summary | forecast | candidates\n"
            f"audit → failures | scores | history{diag}{hint}"
        )


def _empty_result(
    df: pd.DataFrame,
    freq: int | str,
    metric: str,
    levels: tuple[int, ...] | None,
    include_diagnostics: bool = False,
) -> core._SelectionTables:
    """Exact column order and dtypes when isolation leaves no successful series."""
    uid = "str" if isinstance(df["unique_id"].iloc[0], str) else "int64"
    time = "int64" if freq == 1 else df["ds"].dtype
    types = dict(unique_id=uid, ds=time, cutoff=time, step="int64", model="str",
                 structure="str", n="int64", selected="bool")

    def table(*columns: str) -> pd.DataFrame:
        return pd.DataFrame({c: pd.Series(dtype=types.get(c, "float64")) for c in columns})

    lv_cols = core._level_columns(levels)
    return core._SelectionTables(
        history=table("unique_id", "cutoff", "ds", "step", "y", "model", "forecast", *lv_cols),
        scores=table("unique_id", "model", "n", metric, "selected"),
        candidates=table("unique_id", "ds", "step", "model", "forecast", *lv_cols),
        forecast=table("unique_id", "ds", "forecast", *lv_cols, "model"),
        summary=table("unique_id", "model", "total"),
        diagnostics=table("unique_id", "model", "structure", "aicc") if include_diagnostics else None,
    )


@dataclass(frozen=True, init=False, eq=False)
class Forecaster:
    """Reuse a model configuration without retaining data or fitted state.

    Parameters
    ----------
    models : dict or list of built-in model instances
        Non-empty ordered candidates. Bare model lists are auto-named by class
        name (e.g. ``[Naive(), SeasonalNaive(7)]``); duplicate names require
        explicit aliases via a ``dict`` mapping (e.g.
        ``{'m1': Naive(), 'm2': Naive()}``). Tuple lists, classes, and
        non-built-in objects are rejected. Exact score ties favor earlier
        entries.
    freq : 1, "1", or {"D", "h", "ME", "QE", "W-MON".."W-SUN"}
        Integer periods (1 or "1", normalized to 1) or timezone-naive calendar
        dates. Integer periods are not calendar dates; use "D" for daily CSV
        dates.

    Returns
    -------
    Forecaster
        Read-only configuration snapshot; every call uses a fresh complete table
        or local UTF-8 CSV file path.

    Raises
    ------
    ForecastError
        Invalid frequency, unsupported candidate, or conflicting alias.

    Methods
    -------
    forecast
        Future candidate paths, with optional native or calibrated intervals.
    backtest
        Historical expanding-window forecasts and scores.
    select
        Backtest, select one winner per entity, and return final + candidate paths.
    session
        Explicit serial updates of full snapshots, always with per-entity isolation.
    """

    _specs: dict[str, Any]
    freq: int | str

    def __init__(self, *, models: dict[str, Any] | list[Any], freq: int | str):
        with _boundary():
            object.__setattr__(self, "_specs", _models(models))
            object.__setattr__(self, "freq", validate_freq(freq))

    @property
    def models(self) -> Mapping[str, Any]:
        """Detached read-only mapping in tie-breaking order."""
        return MappingProxyType(deepcopy(self._specs))

    def __repr__(self) -> str:
        return f"Forecaster(models={self._specs!r}, freq={self.freq!r})"

    def forecast(
        self,
        data: _Data,
        *,
        h: int,
        levels: Sequence[int] | None = None,
        calibration_windows: int | None = None,
        include_diagnostics: bool = False,
    ) -> Prediction:
        """Forecast all candidates without ranking.

        Parameters
        ----------
        data : str, pathlib.Path, or pandas.DataFrame
            Local UTF-8 three-column CSV path or DataFrame with exact columns
            ``unique_id``, ``ds``, ``y``.
        h : int
            Positive future horizon.
        levels : sequence of int, optional
            Distinct percentages in 1..99; native unless calibrated.
        calibration_windows : int, optional
            At least two past windows; requires ``levels``.
        include_diagnostics : bool, default False
            Strictly boolean. When ``True``, populate ``Prediction.diagnostics``
            with future-fit structure and in-sample AICc for ``AutoETS`` and
            ``AutoARIMA`` candidates.

        Returns
        -------
        Prediction
            Read ``.candidates`` (``unique_id, ds, step, model, forecast,
            [lower_L, upper_L, ...]``), optional ``.diagnostics``, and read-only
            ``.calibration_meta``.
        """
        with _boundary():
            horizon = core._validate_positive_int(h, "h")
            sorted_levels = core._validate_levels(levels)
            cal_windows = core._validate_calibration_windows(calibration_windows, sorted_levels)
            model_items = core._validate_models(self._specs)
            core._validate_native_support(model_items, sorted_levels, cal_windows)
            include_diag = core._validate_include_diagnostics(include_diagnostics)
            frame = _load_data(data, freq=self.freq)
            candidates, diagnostics, cal_spec = core._forecast(
                frame, models=self._specs, freq=self.freq, h=horizon,
                levels=sorted_levels, calibration_windows=cal_windows,
                include_diagnostics=include_diag,
            )
        return _attach_calibration_meta(
            Prediction(candidates=candidates, diagnostics=diagnostics),
            _calibration_meta_from_spec(cal_spec),
        )

    def backtest(
        self,
        data: _Data,
        *,
        h: int,
        windows: int = _DEFAULT_WINDOWS,
        step: int = _UNSET,
        metric: str = "mae",
        score_unit: str = "point",
        levels: Sequence[int] | None = None,
        calibration_windows: int | None = None,
    ) -> Evaluation:
        """Score expanding-window forecasts without producing future rows.

        Parameters
        ----------
        data : str, pathlib.Path, or pandas.DataFrame
            Local UTF-8 three-column CSV path or DataFrame.
        h : int
            Positive backtest horizon per window.
        windows : int, default 4
            Number of backtest windows. Explicit ``None`` or bool is rejected.
        step : int, optional
            Stride between window origins. Defaults to ``h`` (non-overlapping
            windows), regardless of whether ``windows`` is passed explicitly.
            Explicit ``None`` or bool is rejected.
        metric : {"mae", "mse"}, default "mae"
            Equal weight per sample; exact ties follow candidate order.
        score_unit : {"point", "window_total"}, default "point"
            Score ``h`` points per window or one sum pair per window.
        levels, calibration_windows : optional
            As in ``forecast()``, applied at each origin.

        Returns
        -------
        Evaluation
            Read ``.history``, ``.scores``, and read-only ``.overlap`` /
            ``.calibration_meta``.
        """
        with _boundary():
            horizon = core._validate_positive_int(h, "h")
            eff_windows = core._validate_positive_int(windows, "windows")
            eff_step = _resolve_step(horizon, step)
            step_val = core._validate_positive_int(eff_step, "step")
            eff_metric = core._validate_metric(metric)
            unit = _score_unit(score_unit)
            sorted_levels = core._validate_levels(levels)
            cal_windows = core._validate_calibration_windows(calibration_windows, sorted_levels)
            model_items = core._validate_models(self._specs)
            core._validate_native_support(model_items, sorted_levels, cal_windows)
            frame = _load_data(data, freq=self.freq)
            history, scores, cal_spec = core._backtest(
                frame, models=self._specs, freq=self.freq, h=horizon,
                windows=eff_windows, step=step_val, metric=eff_metric,
                levels=sorted_levels, calibration_windows=cal_windows,
                score_unit=unit,
            )
        return _attach_calibration_meta(
            Evaluation(
                history=history, scores=scores, metric=eff_metric,
                score_unit=unit, backtest_h=horizon,
                windows=eff_windows, step=step_val,
            ),
            _calibration_meta_from_spec(cal_spec),
        )

    def select(
        self,
        data: _Data,
        *,
        h: int,
        windows: int = _DEFAULT_WINDOWS,
        step: int = _UNSET,
        backtest_h: int | None = None,
        metric: str = "mae",
        score_unit: str = "point",
        levels: Sequence[int] | None = None,
        calibration_windows: int | None = None,
        include_diagnostics: bool = False,
        expected_ids: _IDs | None = None,
        expected_cutoff: int | pd.Timestamp | None = None,
        errors: str = "raise",
    ) -> Selection:
        """Backtest, select one winner per entity, and forecast ``h`` future steps.

        Parameters
        ----------
        data : str, pathlib.Path, or pandas.DataFrame
            Local UTF-8 three-column CSV path or DataFrame.
        h : int
            Positive future horizon.
        windows : int, default 4
            Number of backtest windows. Never shrunk silently when history is
            short; reduce ``windows`` or add history.
        step : int, optional
            Stride between window origins. Defaults to ``backtest_h`` (which
            defaults to ``h``), regardless of whether ``windows`` is passed
            explicitly.
        backtest_h : int, optional
            Backtest horizon per window; defaults to ``h``.
        metric : {"mae", "mse"}, default "mae"
            Minimum mean loss wins; exact ties follow candidate order.
        score_unit : {"point", "window_total"}, default "point"
            Score each point (default) or each window's total (requires
            ``backtest_h == h``).
        levels, calibration_windows : optional
            As in ``forecast()``. Points and bounds come from the same winner.
        include_diagnostics : bool, default False
            Strictly boolean. Populates ``Selection.diagnostics`` for succeeded
            entities' ``AutoETS`` and ``AutoARIMA`` future fits only.
        expected_ids : ordered sequence of str or int, optional
            Non-empty independent roster. Any mismatch raises ``roster_mismatch``.
        expected_cutoff : int or timezone-naive pandas.Timestamp, optional
            Required last observation timestamp for every present entity.
        errors : {"raise", "isolate"}, default "raise"
            Opt into per-entity isolation; global errors still raise.

        Returns
        -------
        Selection
            Check ``.status`` (``"ok"``, ``"partial"``, ``"failed"``) and
            ``.failures`` before using ``.forecast``, ``.summary``,
            ``.candidates``, ``.scores``, and ``.history``.
        """
        with _boundary():
            if not isinstance(errors, str) or errors not in ("raise", "isolate"):
                raise core._InvalidOption("errors", "errors must be 'raise' or 'isolate'")
            eff_step = _resolve_step(h, step, backtest_h)
            options = core._selection_options(
                models=self._specs, freq=self.freq, h=h, windows=windows,
                step=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, backtest_h=backtest_h,
                expected_cutoff=expected_cutoff, expected_ids=expected_ids,
                score_unit=_score_unit(score_unit),
                include_diagnostics=include_diagnostics,
            )
            frame = _load_data(data, freq=self.freq)
            if errors == "raise":
                response = _BatchResult(core._select_strict(frame, options), ())
            else:
                response, _ = _run_batch(frame, options)
        return _selection_view(frame, options, response)

    def session(
        self,
        *,
        h: int,
        windows: int = _DEFAULT_WINDOWS,
        step: int = _UNSET,
        backtest_h: int | None = None,
        metric: str = "mae",
        score_unit: str = "point",
        levels: Sequence[int] | None = None,
        calibration_windows: int | None = None,
        include_diagnostics: bool = False,
        expected_ids: _IDs | None = None,
        expected_cutoff: int | pd.Timestamp | None = None,
    ) -> _ForecastSession:
        """Create a fixed, isolated session for serial full-snapshot updates.

        Options match ``select()`` with mandatory per-entity isolation.
        """
        with _boundary():
            eff_step = _resolve_step(h, step, backtest_h)
            options = core._selection_options(
                models=self._specs, freq=self.freq, h=h, windows=windows,
                step=eff_step, metric=metric, levels=levels,
                calibration_windows=calibration_windows, backtest_h=backtest_h,
                expected_cutoff=expected_cutoff, expected_ids=expected_ids,
                score_unit=_score_unit(score_unit),
                include_diagnostics=include_diagnostics,
            )
            return _ForecastSession(_SessionEngine(options))


def _selection_view(
    df: pd.DataFrame | None,
    options: core._SelectionOptions,
    batch: _BatchResult,
    cache_report: CacheReport | None = None,
) -> Selection:
    r = batch.success
    status = "partial" if batch.failures else "ok"
    if r is None:
        assert df is not None
        status = "failed"
        r = _empty_result(
            df, options.freq, options.metric, options.levels,
            include_diagnostics=options.include_diagnostics,
        )
    model_names = tuple(c.name for c in options.model_items)
    hist_snap = _snapshot_table(r.history)
    cand_snap = _snapshot_table(r.candidates)
    assert hist_snap is not None and cand_snap is not None
    state = _ReselectState(
        status=status,
        failures=_copy_failures(batch.failures),
        model_names=model_names,
        levels=options.levels,
        horizon=options.horizon,
        backtest_h=options.window_h,
        windows=options.windows_count,
        step=options.step,
        entity_ids=tuple(r.summary["unique_id"].tolist()),
        uid_dtype=r.scores["unique_id"].dtype,
        model_dtype=r.scores["model"].dtype,
        ds_dtype=r.candidates["ds"].dtype,
        history=hist_snap,
        candidates=cand_snap,
        cache_report=cache_report,
        diagnostics=_snapshot_table(r.diagnostics),
        calibration_meta=_calibration_meta(options.cal_windows, options.levels),
    )
    return _attach_reselect(
        Selection(
            history=r.history, scores=r.scores, metric=options.metric,
            score_unit=options.score_unit, backtest_h=options.window_h,
            windows=options.windows_count, step=options.step,
            status=status, failures=batch.failures,
            forecast=r.forecast, candidates=r.candidates,
            summary=r.summary, diagnostics=r.diagnostics,
        ),
        state,
    )


@dataclass(frozen=True, repr=False, slots=True)
class _ForecastSession:
    """Explicit session returned by Forecaster.session(); options are fixed."""

    _engine: _SessionEngine

    def __reduce__(self):
        raise TypeError("selection sessions cannot be serialized or copied")

    def update(
        self,
        data: _Data,
        *,
        expected_ids: _IDs | None = _UNSET,
        expected_cutoff: int | pd.Timestamp | None = _UNSET,
    ) -> Selection:
        """Replace the full snapshot, including when all entities fail.

        Parameters
        ----------
        data : str, pathlib.Path, or pandas.DataFrame
            Complete table or local UTF-8 CSV file path, not a patch.
        expected_ids : ordered sequence of str or int, optional
            Per-call roster guard checked against the full batch. Omit to
            inherit the session's fixed guard. Explicit ``None`` or a
            conflicting ID set cannot bypass a fixed guard. Does not persist
            to subsequent calls.
        expected_cutoff : int or timezone-naive pandas.Timestamp, optional
            Per-call cutoff guard checked against every entity in the batch
            (including unchanged cache hits). Omit to inherit the session's
            fixed guard. Explicit ``None`` or a conflicting value cannot bypass
            a fixed guard. Does not persist to subsequent calls.

        Returns
        -------
        Selection
            Check ``.status`` and ``.failures`` before publishing only this batch.

        Raises
        ------
        ForecastError
            Global rejection (including ``roster_mismatch`` and invalid or
            conflicting guard options; leaves previous session state untouched).
        RuntimeError
            Process or implementation changed. Start a new session.
        """
        with _boundary():
            turn_options = self._engine._resolve_guards(expected_ids, expected_cutoff)
            frame = _load_data(data, freq=turn_options.freq)
            return self._engine._update_view(
                frame,
                lambda batch, report: _selection_view(
                    frame, turn_options, batch, CacheReport(*report),
                ),
                turn_options=turn_options,
            )

    def patch(
        self,
        *,
        append: _Data | None = None,
        correct: _Data | None = None,
        add: _Data | None = None,
        remove: _IDs | None = None,
        expected_ids: _IDs | None = _UNSET,
        expected_cutoff: int | pd.Timestamp | None = _UNSET,
    ) -> Selection:
        """Apply an atomic incremental transaction on top of the last healthy snapshot.

        Parameters
        ----------
        append : str, pathlib.Path, or pandas.DataFrame, optional
            Three-column table containing only a contiguous new tail strictly after
            each existing entity's current last observation.
        correct : str, pathlib.Path, or pandas.DataFrame, optional
            Three-column table explicitly overwriting existing ``(unique_id, ds)``
            keys in the current snapshot (no optimistic version or stale-write
            check is performed). May target the same entity as ``append``.
        add : str, pathlib.Path, or pandas.DataFrame, optional
            Three-column table containing complete contiguous histories for new
            entities not in the current snapshot.
        remove : sequence of str or int, optional
            Non-empty 1D sequence of unique existing entity IDs to remove. Cannot
            remove all entities.
        expected_ids : ordered sequence of str or int, optional
            Per-call roster guard checked against the full merged snapshot. Omit
            to inherit the session's fixed guard. Explicit ``None`` or a
            conflicting ID set cannot bypass a fixed guard. Does not persist
            to subsequent calls.
        expected_cutoff : int or timezone-naive pandas.Timestamp, optional
            Per-call cutoff guard checked against every entity in the merged
            snapshot (including unmodified and cache-hit entities). Omit to
            inherit the session's fixed guard. Explicit ``None`` or a
            conflicting value cannot bypass a fixed guard. Does not persist
            to subsequent calls.

        At least one operation must be provided. Entities omitted from the patch
        are preserved and reused unchanged. All validation and entity checks run
        atomically: any failure rejects the entire transaction and leaves the
        previous snapshot intact for subsequent ``patch()`` or ``update()`` calls.

        Returns
        -------
        Selection
            Full selection across all entities in the merged snapshot (``status="ok"``
            and ``failures=()``), with ``cache_report`` reflecting reused,
            recomputed, and evicted entities.

        Raises
        ------
        ForecastError
            Session is uninitialized or follows a ``partial``/``failed`` update
            (``session_not_ready``), invalid options or data (``invalid_option``,
            ``invalid_data``), key/entity conflicts (``patch_conflict``), timeline
            issues (``duplicate_time``, ``missing_time``, ``time_overflow``),
            fixed or per-call guard violations (``roster_mismatch``,
            ``cutoff_mismatch``), history/model failures (``insufficient_history``,
            ``negative_observation``, ``computation_failed``), or CSV errors.
        RuntimeError
            Process or implementation changed. Start a new session.
        """
        with _boundary():
            return self._engine._patch_view(
                append=append,
                correct=correct,
                add=add,
                remove=remove,
                load_table=lambda raw: _load_data(raw, freq=self._engine._options.freq),
                build=lambda batch, report: _selection_view(
                    None, self._engine._options, batch, CacheReport(*report),
                ),
                expected_ids=expected_ids,
                expected_cutoff=expected_cutoff,
            )
