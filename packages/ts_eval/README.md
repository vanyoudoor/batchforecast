# `batchforecast_eval`: Paired Evaluation and Rule-Based Selection

Distribution name: `batchforecast-eval`.

Standalone forecast evaluation and model selection module depending only on the Python standard library.

## Scope and Boundaries

- Given sample keys (such as `(cutoff, target)` or `cutoff`), matching actuals, keyed predictions for each candidate, and candidate ordering, validates pairing completeness, computes equal-weighted `MAE` or `MSE`, and selects the lowest-error candidate.
- Pairs strictly by full sample key and never deduplicates by target timestamp (the same target under different cutoffs represents distinct samples).
- Never skips `NaN` or non-finite values. Errors are summed with `math.fsum` and compared unrounded; exact ties pick the first candidate in input order.
- Knows nothing about window splitting, forecast models, entity keys, or `pandas.DataFrame`; does not import the main project or any sibling package.

## Quick Example

```python
from batchforecast_eval import evaluate_and_select

sample_keys = [(3, 4), (3, 5), (4, 5), (4, 6)]
actuals = [8.0, 2.0, 2.0, 8.0]
predictions = {
    "last": [((3, 4), 2.0), ((3, 5), 2.0), ((4, 5), 8.0), ((4, 6), 8.0)],
    "cycle": [((3, 4), 8.0), ((3, 5), 2.0), ((4, 5), 2.0), ((4, 6), 8.0)],
}

res = evaluate_and_select(sample_keys, actuals, predictions)
# res.winner == "cycle"
# res.scores == (
#     ModelScore(model="last", n=4, mae=3.0, selected=False),
#     ModelScore(model="cycle", n=4, mae=0.0, selected=True),
# )

res_mse = evaluate_and_select(sample_keys, actuals, predictions, metric="mse")
# res_mse.scores[0] == MSEScore(model="last", n=4, mse=18.0, selected=False)
```

## Public API

```text
evaluate_and_select(
    sample_keys,
    actuals,
    predictions,
    *,
    model_order=None,
    metric="mae",
) -> SelectionResult
```

### Return data structures

All return types are frozen dataclasses:

| Type | Fields |
|---|---|
| `SelectionResult` | `scores` (tuple of `ModelScore` or `MSEScore`), `winner` (`str`) |
| `ModelScore` (`metric="mae"`) | `model`, `n`, `mae`, `selected` |
| `MSEScore` (`metric="mse"`) | `model`, `n`, `mse`, `selected` |

## Parameter and Input Constraints

- `sample_keys`: Non-empty sequence of unique, hashable sample keys.
- `actuals`: Finite real numbers aligned 1-to-1 with `sample_keys` (booleans rejected).
- `predictions`: Non-empty mapping whose values are either `[(key, value), ...]` 2-tuple sequences or `{key: value}` mappings. Passing 2-tuple sequences additionally detects duplicate sample keys within a single candidate.
- `model_order`: Optional explicit candidate order (defaults to `predictions` iteration order), controlling output order and tie-breaking; must match `predictions.keys()` exactly with no duplicates.
- `metric`: Accepts only `"mae"` (default, mean absolute error) or `"mse"` (mean squared error, not square-rooted).

## Failure Semantics

Missing, duplicate, or unexpected paired keys, invalid arguments, and non-finite inputs raise plain `ValueError`. When finite inputs fail during computation, no winner is returned and one of the exported exceptions below is raised (each exposes `.model` identifying the candidate):

| Exception | Base class | Extra attribute | Trigger |
|---|---|---|---|
| `NonFiniteAbsoluteError` | `ValueError` | `.sample_key` | Absolute difference is non-finite |
| `NonFiniteSquaredError` | `ValueError` | `.sample_key` | Difference is finite but its square is non-finite |
| `MAEOverflow` | `OverflowError` | `__cause__` preserves original exception | `math.fsum` overflow while summing MAE errors |
| `NonFiniteMAE` | `ValueError` | None | Final MAE is non-finite |
| `MSEOverflow` | `OverflowError` | `__cause__` preserves original exception | `math.fsum` overflow while summing MSE errors |
| `NonFiniteMSE` | `ValueError` | None | Final MSE is non-finite |

Aggregation errors are never attributed to a single sample, retried, or recomputed with a fallback summation method.

## Current Limitations

- Supports only equal-weighted `MAE` and `MSE` with lowest-error and input-order tie-breaking; RMSE, sMAPE, interval coverage, and custom weights are not supported.
