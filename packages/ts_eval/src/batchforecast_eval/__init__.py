"""Module F: independent paired forecast evaluation and rule-based selection."""

from .select import (
    MAEOverflow,
    ModelScore,
    MSEOverflow,
    MSEScore,
    NonFiniteMSE,
    NonFiniteSquaredError,
    NonFiniteAbsoluteError,
    NonFiniteMAE,
    SelectionResult,
    evaluate_and_select,
)

__all__ = [
    "MAEOverflow",
    "ModelScore",
    "MSEOverflow",
    "MSEScore",
    "NonFiniteMSE",
    "NonFiniteSquaredError",
    "NonFiniteAbsoluteError",
    "NonFiniteMAE",
    "SelectionResult",
    "evaluate_and_select",
]
