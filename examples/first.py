"""First batch: synthetic data for two stores over eight periods; prints only, writes no files."""
import pandas as pd
from batchforecast import Naive, SeasonalNaive, select_forecast

history = pd.DataFrame({
    "unique_id": ["A"] * 8 + ["B"] * 8,
    "ds": list(range(1, 9)) * 2,
    "y": [2, 8] * 4 + list(range(1, 9)),
})
if set(history.unique_id) != {"A", "B"}:
    raise ValueError("Check the store roster")

result = select_forecast(
    history, freq=1, expected_cutoff=8,
    models={"last": Naive(), "cycle": SeasonalNaive(2)},
    backtest_h=2, n_windows=2, step_size=2, metric="mae",
    h=3, levels=[90],
)
for name in ("history", "history_intervals", "scores", "future",
             "future_intervals", "selected", "selected_intervals"):
    print(f"\n{name}")
    print(getattr(result, name).to_string(index=False))
