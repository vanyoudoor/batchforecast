"""Submit full snapshots sequentially in one process. Only step 2 injects an error."""
import pandas as pd
from batchforecast import Naive, SeasonalNaive, SelectForecastSession

ROSTER = {"A", "B"}  # From the scheduling system; never infer from the incoming table


def check_and_update(session, snapshot):
    """Verify the roster, call session.update, and return the batch result (supports per-store delivery)."""
    actual = set(snapshot.unique_id)
    if actual != ROSTER:
        raise ValueError(f"Roster mismatch: missing {ROSTER - actual}, extra {actual - ROSTER}")
    batch = session.update(snapshot)
    for error in batch.failures:
        print("Paused entity", error.entity_id, error.stage, error.code, error.context)
    if batch.success is None:
        print("All entities failed; nothing delivered for this batch")
        return batch
    print("Available entities for this batch:")
    print(batch.success.selected.to_string(index=False))
    if batch.success.selected_intervals is not None:
        print("Intervals for available entities (first 2 rows):")
        print(batch.success.selected_intervals.head(2).to_string(index=False))
    return batch


def submit(session, snapshot):
    """Whole-batch delivery: return batch.success only when the roster matches and zero entities fail."""
    batch = check_and_update(session, snapshot)
    if batch.failures or batch.success is None:
        raise RuntimeError("Batch is incomplete; fix issues and resubmit the full snapshot")
    return batch.success


def make_session(expected_cutoff):
    return SelectForecastSession(
        models={"last": Naive(), "cycle": SeasonalNaive(2)},
        freq=1, expected_cutoff=expected_cutoff, h=3, levels=[90],
        backtest_h=2, n_windows=2, step_size=2, metric="mae",
    )


def main():
    session = make_session(expected_cutoff=8)
    complete = pd.DataFrame({
        "unique_id": ["A"] * 8 + ["B"] * 8,
        "ds": list(range(1, 9)) * 2,
        "y": [2, 8] * 4 + list(range(1, 9)),
    })
    print("1 First batch (whole-batch submit)")
    submit(session, complete)

    print("2 Remove period 3 from B; inspect success/failures per store without reusing stale B")
    broken = complete.loc[~((complete.unique_id == "B") & (complete.ds == 3))]
    # For demonstrating a known fault only: inspect the partial result directly rather than treating it as complete.
    partial = check_and_update(session, broken)
    if ([(e.entity_id, e.stage, e.code, e.context.get("time")) for e in partial.failures]
            != [("B", "timeline", "missing_time", 3)]
            or partial.success is None or set(partial.success.selected.unique_id) != {"A"}):
        raise RuntimeError("Unexpected failure state for store B; stopping demo")

    print("3 Restore period 3 for B from source records (whole-batch submit)")
    submit(session, complete)
    print("4 Revise store B period 8 from 8 to 9, submitting full history (A reused, B recomputed)")
    revised = complete.copy()
    revised.loc[(revised.unique_id == "B") & (revised.ds == 8), "y"] = 9
    submit(session, revised)

    print("5 Advance shared cutoff to period 9: open a new expected_cutoff=9 session and submit the full table")
    advanced = pd.concat(
        [revised, pd.DataFrame({"unique_id": ["A", "B"], "ds": [9, 9], "y": [2, 10]})],
        ignore_index=True,
    )
    next_session = make_session(expected_cutoff=9)
    submit(next_session, advanced)


if __name__ == "__main__":
    main()
