"""Built-in synthetic sample datasets (no network, no files, no randomness).

Import explicitly via ``from batchforecast.datasets import sales``.
For repeated experiments that modify the table in place, use ``sales.copy()``.
"""

from __future__ import annotations

import pandas as pd

_DATES = pd.date_range("2026-01-05", periods=56, freq="D").as_unit("us")

# Store A: stable demand around 20 with a 4-day oscillation (WindowAverage wins).
_STORE_A = [17.0, 23.0, 18.0, 22.0] * 14

# Store B: strong Mon-Sun weekly cycle with small week-to-week drift
# (SeasonalNaive wins on point MAE; WindowAverage wins on 7-day total MAE).
_BASE_WEEK = (10.0, 11.0, 10.0, 12.0, 18.0, 28.0, 25.0)
_WEEK_DRIFT = (0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0)
_STORE_B = [base + drift for drift in _WEEK_DRIFT for base in _BASE_WEEK]

# Store C: steady daily upward growth (Naive wins).
_STORE_C = [10.0 + float(day) for day in range(56)]

sales: pd.DataFrame = pd.DataFrame(
    {
        "unique_id": ["A"] * 56 + ["B"] * 56 + ["C"] * 56,
        "ds": _DATES.tolist() * 3,
        "y": _STORE_A + _STORE_B + _STORE_C,
    }
)
sales["ds"] = sales["ds"].astype("datetime64[us]")

# A short weekly panel for comparing per-week and two-week-total errors.
weekly_sales = pd.DataFrame({
    "unique_id": ["A"] * 7 + ["B"] * 7,
    "ds": list(pd.date_range("2026-01-05", periods=7, freq="W-MON")) * 2,
    "y": [0, 6, 4, 3, 3, 2, 5, 0, 0, 2, 2, 2, 2, 2],
})

__all__ = ["sales", "weekly_sales"]
