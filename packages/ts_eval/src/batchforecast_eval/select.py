"""Paired MAE/MSE evaluation and deterministic rule-based model selection.

This module knows nothing about time series preparation, forecasting models,
pandas DataFrames, or entity identifiers.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any


class NonFiniteAbsoluteError(ValueError):
    """A paired difference was non-finite despite finite inputs."""

    def __init__(self, model: str, sample_key: Hashable):
        self.model = model
        self.sample_key = sample_key
        super().__init__(f"non-finite error for model {model!r} at {sample_key!r}")


class MAEOverflow(OverflowError):
    """Summing the absolute errors overflowed."""

    def __init__(self, model: str):
        self.model = model
        super().__init__(f"MAE sum overflow for model {model!r}")


class NonFiniteMAE(ValueError):
    """The computed mean was non-finite."""

    def __init__(self, model: str):
        self.model = model
        super().__init__(f"non-finite MAE for model {model!r}")


class NonFiniteSquaredError(ValueError):
    """The absolute error was finite but its square was not."""

    def __init__(self, model: str, sample_key: Hashable):
        self.model = model
        self.sample_key = sample_key
        super().__init__(f"non-finite squared error for model {model!r} at {sample_key!r}")


class MSEOverflow(OverflowError):
    """Summing the squared errors overflowed."""

    def __init__(self, model: str):
        self.model = model
        super().__init__(f"MSE sum overflow for model {model!r}")


class NonFiniteMSE(ValueError):
    """The computed mean squared error was non-finite."""

    def __init__(self, model: str):
        self.model = model
        super().__init__(f"non-finite MSE for model {model!r}")


@dataclass(frozen=True)
class ModelScore:
    """Evaluation summary for one candidate model on a single sample set."""

    model: str
    n: int
    mae: float
    selected: bool


@dataclass(frozen=True)
class MSEScore:
    """Mean squared error for one candidate, without a redundant MAE."""

    model: str
    n: int
    mse: float
    selected: bool


@dataclass(frozen=True)
class SelectionResult:
    """Per-series candidate scores and winning model name."""

    scores: tuple[ModelScore | MSEScore, ...]
    winner: str


def _as_finite_float(value: Any, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be a finite number, not bool")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be a finite number, got {value!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"{context} must be finite, got {value!r}")
    return num


def _extract_aligned_predictions(
    model_name: str,
    raw_preds: Mapping[Hashable, Any] | Sequence[tuple[Hashable, Any]],
    sample_keys: tuple[Hashable, ...],
    key_set: frozenset[Hashable],
) -> list[float]:
    pairs = list(raw_preds.items()) if isinstance(raw_preds, Mapping) else list(raw_preds)

    by_key: dict[Hashable, float] = {}
    for item in pairs:
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(
                f"model {model_name!r} predictions must be (sample_key, value) pairs"
            )
        key, raw_val = item
        if key not in key_set:
            raise ValueError(f"model {model_name!r} has unexpected sample key {key!r}")
        if key in by_key:
            raise ValueError(f"model {model_name!r} has duplicate sample key {key!r}")
        by_key[key] = _as_finite_float(raw_val, f"prediction for {model_name!r} at {key!r}")

    if len(by_key) != len(sample_keys):
        missing = [k for k in sample_keys if k not in by_key]
        raise ValueError(f"model {model_name!r} is missing sample keys: {missing[:3]!r}")

    return [by_key[k] for k in sample_keys]


def evaluate_and_select(
    sample_keys: Sequence[Hashable],
    actuals: Sequence[Any],
    predictions: Mapping[str, Mapping[Hashable, Any] | Sequence[tuple[Hashable, Any]]],
    *,
    model_order: Sequence[str] | None = None,
    metric: str = "mae",
) -> SelectionResult:
    """Compute paired MAE or MSE for each candidate and select the winner.

    Parameters
    ----------
    sample_keys:
        Non-empty sequence of unique sample keys (for example ``(cutoff, target)`` pairs).
        The same target at different cutoffs has distinct keys and is never deduplicated.
    actuals:
        Finite actual values aligned 1-to-1 with ``sample_keys``.
    predictions:
        Non-empty mapping ``{model_name: pairs_or_mapping}`` where each candidate
        provides exactly one finite prediction for every key in ``sample_keys``.
    model_order:
        Optional explicit candidate order used for output ordering and exact tie-breaking.
        Defaults to ``predictions`` iteration order.
    metric:
        Equal-weight mean of absolute ("mae") or squared ("mse") errors.
    """
    if not isinstance(metric, str) or metric not in ("mae", "mse"):
        raise ValueError("metric must be 'mae' or 'mse'")
    squared = metric == "mse"
    keys = tuple(sample_keys)
    if len(keys) == 0:
        raise ValueError("sample_keys cannot be empty")
    key_set = frozenset(keys)
    if len(key_set) != len(keys):
        raise ValueError("sample_keys contains duplicate keys")

    actual_list = [_as_finite_float(v, f"actual at {k!r}") for k, v in zip(keys, actuals)]
    if len(actual_list) != len(keys) or len(actuals) != len(keys):
        raise ValueError("actuals must have the same length as sample_keys")

    if not isinstance(predictions, Mapping) or len(predictions) == 0:
        raise ValueError("predictions must be a non-empty mapping")

    if model_order is None:
        ordered_names = tuple(predictions.keys())
    else:
        ordered_names = tuple(model_order)
        if len(ordered_names) != len(set(ordered_names)) or set(ordered_names) != set(
            predictions.keys()
        ):
            raise ValueError("model_order must contain the exact candidate names without duplicates")

    n = len(keys)
    means: list[tuple[str, float]] = []
    for name in ordered_names:
        aligned_preds = _extract_aligned_predictions(name, predictions[name], keys, key_set)
        errors: list[float] = []
        for k, a, p in zip(keys, actual_list, aligned_preds, strict=True):
            err = abs(a - p)
            if not math.isfinite(err):
                raise NonFiniteAbsoluteError(name, k)
            if squared:
                err *= err
                if not math.isfinite(err):
                    raise NonFiniteSquaredError(name, k)
            errors.append(err)
        try:
            total = math.fsum(errors)
        except OverflowError as exc:
            if squared:
                raise MSEOverflow(name) from exc
            raise MAEOverflow(name) from exc
        mean = total / n
        if not math.isfinite(mean):
            if squared:
                raise NonFiniteMSE(name)
            raise NonFiniteMAE(name)
        means.append((name, mean))

    # min preserves the first candidate on exact ties.
    winner_name, _ = min(means, key=lambda pair: pair[1])
    score_type = MSEScore if squared else ModelScore
    scores = tuple(
        score_type(name, n, mean, selected=(name == winner_name))
        for name, mean in means
    )
    return SelectionResult(scores=scores, winner=winner_name)
