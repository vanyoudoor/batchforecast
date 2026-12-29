"""Zero-refit explicit equal-weight point forecast combination."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from . import _core as core
from ._batch import EntityFailure

if TYPE_CHECKING:
    from ._forecaster import CacheReport, _ReselectState

# Internal non-empty str key for batchforecast_eval.evaluate_and_select's
# Mapping[str, ...] / Sequence[str] contract; stripped before returning or raising.
_EVAL_KEY = "_combined"


def _short(value: Any) -> str:
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="auto")
    try:
        text = str(value)
    except ValueError:
        return "<see context>"
    return text if len(text) <= 60 else text[:57] + "..."


def _preview(frame: pd.DataFrame) -> str:
    return frame.head(1).to_string(index=False, max_colwidth=32, max_cols=6)


def _equal_weight_mean(values: np.ndarray | list[float] | tuple[float, ...]) -> float:
    """Compute a deterministic, overflow-safe equal-weight mean of finite floats.

    Never skips bad or non-finite values and never reweights. Uses ``math.fsum``
    divided by the candidate count on the normal path (preserving subnormals and
    avoiding catastrophic cancellation), and falls back to exact rational division
    via ``fractions.Fraction`` when ``math.fsum`` overflows while the true mean
    remains representable in ``float64``.
    """
    n = len(values)
    if n <= 0:
        raise ValueError("cannot average an empty candidate vector")
    vals: list[float] = []
    for raw in values:
        if isinstance(raw, (bool, np.bool_)):
            raise FloatingPointError("non-finite forecast value")
        val = float(raw)
        if not math.isfinite(val):
            raise FloatingPointError("non-finite forecast value")
        vals.append(val)
    if n == 1:
        return vals[0]
    try:
        total = math.fsum(vals)
    except OverflowError:
        exact_mean = sum((Fraction(v) for v in vals), Fraction(0)) / n
        mean = float(exact_mean)
    else:
        mean = total / n
    if not math.isfinite(mean):
        raise FloatingPointError("non-finite combined forecast")
    return mean


@dataclass(frozen=True, repr=False)
class Combination:
    """Equal-weight point forecast combination built by ``Selection.combine()``.

    Not a ``Selection`` or ``Evaluation``: carries no candidate table, no
    selected winner flag, no fake model name, no intervals, no calibration
    metadata, and no diagnostics, and does not support further ``reselect()``
    or ``combine()`` calls.
    """

    history: pd.DataFrame
    scores: pd.DataFrame
    forecast: pd.DataFrame
    summary: pd.DataFrame
    model_names: tuple[str, ...]
    metric: str
    score_unit: str
    backtest_h: int
    windows: int
    step: int
    status: str
    failures: tuple[EntityFailure, ...]
    cache_report: CacheReport | None = None

    def __repr__(self) -> str:
        count = len(self.summary)
        bad = len(self.failures)
        n_models = len(self.model_names)
        lines = [f"Combination {self.status} {count}/{count + bad}  {bad} failed  {n_models} models"]
        if bad:
            err = self.failures[0]
            detail = " ".join(
                f"{k}={_short(v)}" for k, v in err.context.items() if k != "entity_id"
            )
            lines.append(f"{_short(err.entity_id)} {err.code} {detail}")
        n = self.windows * (self.backtest_h if self.score_unit == "point" else 1)
        samples = f" n={_short(n)}" if count else ""
        overlap = self.windows > 1 and self.step < self.backtest_h
        horizon = "" if self.forecast.empty else f" h={len(self.forecast) // count}"
        lines.append(
            f"{self.metric.upper()} {self.score_unit}{samples} "
            f"span={_short(self.backtest_h)} step={_short(self.step)} overlap={overlap}{horizon}"
        )
        preview = "no deliverable rows" if self.forecast.empty else _preview(self.summary)
        return f"{'\n'.join(lines)}\n{preview}\n→ summary | forecast | scores | history"


def _combine_point(
    values: np.ndarray,
    entity_id: Any,
    cutoff: Any,
    target: Any,
) -> float:
    try:
        return _equal_weight_mean(values)
    except FloatingPointError as exc:
        raise core._ComputationFailed(
            entity_id, None, "point", cutoff=cutoff, target=target
        ) from exc


def _combine_selection(
    state: _ReselectState,
    *,
    score_unit: str,
    metric: str,
    failures: tuple[EntityFailure, ...],
) -> Combination:
    """Build a detached equal-weight point Combination from a read-only snapshot."""
    window_total = score_unit == "window_total"
    if not state.entity_ids:
        empty_ds = np.array([], dtype=state.ds_dtype)
        history = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "cutoff": pd.Series(empty_ds.copy(), dtype=state.ds_dtype),
            "ds": pd.Series(empty_ds.copy(), dtype=state.ds_dtype),
            "step": pd.Series([], dtype="int64"),
            "y": pd.Series([], dtype="float64"),
            "forecast": pd.Series([], dtype="float64"),
        })
        scores = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "n": pd.Series([], dtype="int64"),
            metric: pd.Series([], dtype="float64"),
        })
        forecast = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "ds": pd.Series(empty_ds.copy(), dtype=state.ds_dtype),
            "forecast": pd.Series([], dtype="float64"),
        })
        summary = pd.DataFrame({
            "unique_id": pd.Series([], dtype=state.uid_dtype),
            "total": pd.Series([], dtype="float64"),
        })
        return Combination(
            history=history,
            scores=scores,
            forecast=forecast,
            summary=summary,
            model_names=tuple(state.model_names),
            metric=metric,
            score_unit=score_unit,
            backtest_h=state.backtest_h,
            windows=state.windows,
            step=state.step,
            status=state.status,
            failures=failures,
            cache_report=state.cache_report,
        )

    bh = state.backtest_h
    n_models = len(state.model_names)
    per_win = bh * n_models
    per_entity = state.windows * per_win
    cand_per_entity = state.horizon * n_models

    hist_cutoff = state.history.arrays["cutoff"]
    hist_ds = state.history.arrays["ds"]
    hist_step = state.history.arrays["step"]
    hist_y = state.history.arrays["y"]
    hist_fc = state.history.arrays["forecast"]
    cand_ds = state.candidates.arrays["ds"]
    cand_fc = state.candidates.arrays["forecast"]
    assert isinstance(hist_cutoff, np.ndarray) and isinstance(hist_ds, np.ndarray)
    assert isinstance(hist_step, np.ndarray) and isinstance(hist_y, np.ndarray)
    assert isinstance(hist_fc, np.ndarray)
    assert isinstance(cand_ds, np.ndarray) and isinstance(cand_fc, np.ndarray)

    hist_uids: list[str | int] = []
    hist_cutoffs: list[np.ndarray] = []
    hist_ds_chunks: list[np.ndarray] = []
    hist_step_chunks: list[np.ndarray] = []
    hist_y_chunks: list[np.ndarray] = []
    hist_fc_values: list[float] = []

    score_entities: list[str | int] = []
    score_n: list[int] = []
    score_values: list[float] = []

    err_stage = "score_squared_error" if metric == "mse" else "score_absolute_error"

    for i, entity_id in enumerate(state.entity_ids):
        base = i * per_entity
        sample_keys: list[Any] = []
        actuals: list[float] = []
        cand_pairs: list[tuple[Any, float]] = []

        for w in range(state.windows):
            start = base + w * per_win
            stop = start + per_win
            target_cutoff = hist_cutoff[start:stop:n_models]
            target_ds = hist_ds[start:stop:n_models]
            target_step = hist_step[start:stop:n_models]
            target_y = hist_y[start:stop:n_models]
            cutoff_val = core._time_at(hist_cutoff, start)
            cutoff_raw = hist_cutoff[start]

            win_combined: list[float] = []
            for s in range(bh):
                pos = start + s * n_models
                target_val = core._time_at(hist_ds, pos)
                mean_pt = _combine_point(
                    hist_fc[pos : pos + n_models],
                    entity_id,
                    cutoff_val,
                    target_val,
                )
                win_combined.append(mean_pt)

            hist_uids.extend([entity_id] * bh)
            hist_cutoffs.append(target_cutoff.copy())
            hist_ds_chunks.append(target_ds.copy())
            hist_step_chunks.append(target_step.copy())
            hist_y_chunks.append(target_y.copy())
            hist_fc_values.extend(win_combined)

            if window_total:
                sample_keys.append(cutoff_val)
                actuals.append(
                    core._total(target_y, bh, entity_id, None, cutoff_val, "actual_total")
                )
                pred_total = core._total(
                    np.asarray(win_combined, dtype=np.float64),
                    bh,
                    entity_id,
                    None,
                    cutoff_val,
                    "prediction_total",
                )
                cand_pairs.append((cutoff_val, pred_total))
            else:
                for s in range(bh):
                    y_val = float(target_y[s])
                    if not math.isfinite(y_val):
                        pos = start + s * n_models
                        raise core._ComputationFailed(
                            entity_id,
                            None,
                            err_stage,
                            cutoff=cutoff_val,
                            target=core._time_at(hist_ds, pos),
                        ) from FloatingPointError("non-finite actual value")
                    key = (cutoff_raw, target_ds[s])
                    sample_keys.append(key)
                    actuals.append(y_val)
                    cand_pairs.append((key, win_combined[s]))

        try:
            evaluation = core._evaluate_entity(
                entity_id,
                sample_keys,
                actuals,
                {_EVAL_KEY: cand_pairs},
                model_names=(_EVAL_KEY,),
                metric=metric,
                window_total=window_total,
            )
        except core._ComputationFailed as exc:
            raise core._ComputationFailed(
                entity_id,
                None,
                exc.context["stage"],
                cutoff=exc.context.get("cutoff"),
                outer_cutoff=exc.context.get("outer_cutoff"),
                target=exc.context.get("target"),
            ) from exc.__cause__
        item = evaluation.scores[0]
        score_entities.append(entity_id)
        score_n.append(item.n)
        score_values.append(getattr(item, metric))

    fc_uids: list[str | int] = []
    fc_ds_chunks: list[np.ndarray] = []
    fc_values: list[float] = []
    summary_totals: list[float] = []

    for i, entity_id in enumerate(state.entity_ids):
        c_start = i * cand_per_entity
        c_stop = c_start + cand_per_entity
        # The last backtest window ends at the final observation, even for overlapping windows.
        last_time = core._time_at(hist_ds, (i + 1) * per_entity - 1)
        ent_future: list[float] = []
        for s in range(state.horizon):
            pos = c_start + s * n_models
            target_val = core._time_at(cand_ds, pos)
            mean_pt = _combine_point(
                cand_fc[pos : pos + n_models],
                entity_id,
                last_time,
                target_val,
            )
            ent_future.append(mean_pt)
        total = core._total(
            np.asarray(ent_future, dtype=np.float64),
            state.horizon,
            entity_id,
            None,
            last_time,
            "future_total",
        )
        fc_uids.extend([entity_id] * state.horizon)
        fc_ds_chunks.append(cand_ds[c_start:c_stop:n_models].copy())
        fc_values.extend(ent_future)
        summary_totals.append(total)

    history = pd.DataFrame({
        "unique_id": pd.Series(hist_uids, dtype=state.uid_dtype),
        "cutoff": pd.Series(np.concatenate(hist_cutoffs), dtype=state.ds_dtype),
        "ds": pd.Series(np.concatenate(hist_ds_chunks), dtype=state.ds_dtype),
        "step": np.concatenate(hist_step_chunks).astype(np.int64, copy=False),
        "y": np.concatenate(hist_y_chunks).astype(np.float64, copy=False),
        "forecast": np.asarray(hist_fc_values, dtype=np.float64),
    })
    scores = pd.DataFrame({
        "unique_id": pd.Series(score_entities, dtype=state.uid_dtype),
        "n": np.asarray(score_n, dtype=np.int64),
        metric: np.asarray(score_values, dtype=np.float64),
    })
    forecast = pd.DataFrame({
        "unique_id": pd.Series(fc_uids, dtype=state.uid_dtype),
        "ds": pd.Series(np.concatenate(fc_ds_chunks), dtype=state.ds_dtype),
        "forecast": np.asarray(fc_values, dtype=np.float64),
    })
    summary = pd.DataFrame({
        "unique_id": pd.Series(list(state.entity_ids), dtype=state.uid_dtype),
        "total": np.asarray(summary_totals, dtype=np.float64),
    })

    return Combination(
        history=history,
        scores=scores,
        forecast=forecast,
        summary=summary,
        model_names=tuple(state.model_names),
        metric=metric,
        score_unit=score_unit,
        backtest_h=state.backtest_h,
        windows=state.windows,
        step=state.step,
        status=state.status,
        failures=failures,
        cache_report=state.cache_report,
    )
