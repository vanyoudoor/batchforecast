"""Resubmit complete daily snapshots without reforecasting unchanged stores."""

import pandas as pd

from batchforecast.datasets import sales
from batchforecast.models import Naive, SeasonalNaive
from batchforecast.pro import ForecastError, Forecaster

# Both are supplied by the business, not inferred from the incoming file.
ROSTER = ["A", "B", "C"]
CLOSE = pd.Timestamp("2026-03-01")
fc = Forecaster(models=[Naive(), SeasonalNaive(7)], freq="D")
session = fc.session(h=7, expected_ids=ROSTER, expected_cutoff=CLOSE)


def process(snapshot):
    try:
        result = session.update(snapshot)
    except ForecastError as error:
        if error.code != "roster_mismatch":
            raise
        print("Rejected entire snapshot:", error.context)
        return
    print(result.status, result.cache_report)
    for failure in result.failures:
        print("Investigate:", failure.entity_id, failure.code)
    # Only successful stores appear here. Do not publish stale rows for failures.
    print(result.summary.to_string(index=False))


process(sales)  # First calculation.
process(sales[sales.unique_id != "B"])  # Rejected; keeps the previous cache.
process(sales.iloc[::-1])  # Same values in a different order: reuse all three.

missing_day = (sales.unique_id == "B") & (sales.ds == CLOSE - pd.Timedelta(days=1))
process(sales[~missing_day])  # Keep A and C, isolate and evict B.

corrected = sales.copy()
corrected.loc[(corrected.unique_id == "B") & (corrected.ds == CLOSE), "y"] += 5
process(corrected)  # Recompute just B.

# For a new closing date, start a new session with the new cutoff.
