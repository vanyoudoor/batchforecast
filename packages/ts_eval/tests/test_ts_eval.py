import math

import pytest

from batchforecast_eval import (
    MAEOverflow, MSEOverflow, MSEScore, ModelScore, NonFiniteAbsoluteError,
    NonFiniteMAE, NonFiniteMSE, NonFiniteSquaredError, evaluate_and_select,
)


def test_paired_mae_keeps_duplicate_target_across_cutoffs_and_selects_winner():
    # Target 5 appears twice under cutoffs 3 and 4; both must count (n=4).
    keys = [(3, 4), (3, 5), (4, 5), (4, 6)]
    actuals = [8.0, 2.0, 2.0, 8.0]
    predictions = {
        "last": [((3, 4), 2.0), ((3, 5), 2.0), ((4, 5), 8.0), ((4, 6), 8.0)],
        "cycle": [((3, 4), 8.0), ((3, 5), 2.0), ((4, 5), 2.0), ((4, 6), 8.0)],
    }

    res = evaluate_and_select(keys, actuals, predictions)
    assert res.winner == "cycle"
    assert res.scores == (
        ModelScore(model="last", n=4, mae=3.0, selected=False),
        ModelScore(model="cycle", n=4, mae=0.0, selected=True),
    )


def test_tie_breaks_by_given_model_order():
    keys = [(3, 4), (3, 5)]
    actuals = [5.0, 5.0]
    preds = {
        "first": {(3, 4): 5.0, (3, 5): 5.0},
        "second": {(3, 4): 5.0, (3, 5): 5.0},
    }

    res1 = evaluate_and_select(keys, actuals, preds, model_order=["first", "second"])
    res2 = evaluate_and_select(keys, actuals, preds, model_order=["second", "first"])
    assert res1.winner == "first"
    assert [s.model for s in res1.scores] == ["first", "second"]
    assert res2.winner == "second"
    assert [s.model for s in res2.scores] == ["second", "first"]


def test_rejects_missing_duplicate_extra_and_non_finite_predictions():
    keys = [(3, 4), (3, 5)]
    actuals = [1.0, 2.0]

    with pytest.raises(ValueError, match="missing"):
        evaluate_and_select(keys, actuals, {"m": [((3, 4), 1.0)]})
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_and_select(keys, actuals, {"m": [((3, 4), 1.0), ((3, 4), 1.0)]})
    with pytest.raises(ValueError, match="unexpected"):
        evaluate_and_select(keys, actuals, {"m": [((3, 4), 1.0), ((3, 5), 2.0), ((4, 5), 2.0)]})
    with pytest.raises(ValueError, match="finite"):
        evaluate_and_select(keys, actuals, {"m": [((3, 4), math.nan), ((3, 5), 2.0)]})


def test_non_finite_absolute_error_preserves_full_key_and_candidate():
    a, b = ("early", 5), ("late", 5)
    predictions = {"bad": [(b, -1e308), (a, 1e308)], "good": {a: 1e308, b: 1e308}}
    with pytest.raises(NonFiniteAbsoluteError) as error:
        evaluate_and_select([a, b], [1e308, 1e308], predictions, model_order=["good", "bad"])
    assert isinstance(error.value, ValueError)
    assert error.value.model == "bad"
    assert error.value.sample_key is b


def test_mae_sum_overflow_keeps_original_exception():
    predictions = {"good": {1: 1e308, 2: 1e308}, "bad": {1: 0., 2: 0.}}
    with pytest.raises(MAEOverflow) as error:
        evaluate_and_select([1, 2], [1e308, 1e308], predictions)
    assert isinstance(error.value, OverflowError)
    assert error.value.model == "bad"
    assert type(error.value.__cause__) is OverflowError


def test_non_finite_mae_guard(monkeypatch):
    # Simulate a non-finite return rather than fsum raising on overflow.
    monkeypatch.setattr(math, "fsum", lambda errors: math.inf)
    with pytest.raises(NonFiniteMAE) as error:
        evaluate_and_select([None], [1.], {"bad": {None: 1.}})
    assert isinstance(error.value, ValueError)
    assert error.value.model == "bad"


def test_mse_full_keys_change_winner_and_exact_ties_use_order():
    a, b = (3, 5), (4, 5)
    preds = {"spike": {b: 4., a: 0.}, "steady": {a: 3., b: 2.},
             "equal": {a: -2., b: -3.}}
    assert evaluate_and_select([a, b], [0., 0.], preds).winner == "spike"
    result = evaluate_and_select([a, b], [0., 0.], preds, metric="mse",
                                 model_order=["spike", "equal", "steady"])
    assert result.winner == "equal"
    assert result.scores == (
        MSEScore("spike", 2, 8., False), MSEScore("equal", 2, 6.5, True),
        MSEScore("steady", 2, 6.5, False),
    )
    shuffled = {"model": [(b, 4.), (a, 1.)]}
    paired = evaluate_and_select([a, b], [1., 6.], shuffled, metric="mse")
    assert paired.scores[0].mse == 2.
    near = {"first": {a: math.nextafter(1., 2.)}, "second": {a: 1.}}
    assert evaluate_and_select([a], [0.], near, metric="mse").winner == "second"
    with pytest.raises(ValueError, match="missing"):
        evaluate_and_select([a, b], [1., 1.], near, metric="mse")


def test_metric_validation_and_square_only_for_mse():
    for metric in (None, True, "MSE", "rmse", []):
        with pytest.raises(ValueError, match="metric"):
            evaluate_and_select([1], [0.], {"m": {1: 1.}}, metric=metric)
    a, b = (3, 5), (4, 5)
    preds = {"ok": {a: 1., b: 2.}, "bad": {b: 1e155, a: 0.}}
    assert evaluate_and_select([a, b], [0., 0.], preds).scores[1].mae == 5e154
    with pytest.raises(NonFiniteSquaredError) as error:
        evaluate_and_select([a, b], [0., 0.], preds, metric="mse")
    assert error.value.model == "bad"
    assert error.value.sample_key is b


def test_mse_sum_failures(monkeypatch):
    preds = {"bad": {1: 1e154, 2: 1e154}}
    with pytest.raises(MSEOverflow) as error:
        evaluate_and_select([1, 2], [0., 0.], preds, metric="mse")
    assert error.value.model == "bad"
    assert type(error.value.__cause__) is OverflowError
    monkeypatch.setattr(math, "fsum", lambda errors: math.nan)
    with pytest.raises(NonFiniteMSE) as error:
        evaluate_and_select([1, 2], [0., 0.], preds, metric="mse")
    assert error.value.model == "bad"


def test_mae_exact_tie_vs_one_float_apart():
    key = (4, 5)
    higher = math.nextafter(1.0, 2.0)
    for error, winner in [(1.0, "first"), (higher, "second")]:
        predictions = {"first": {key: -error}, "second": {key: 1.0}}
        result = evaluate_and_select([key], [0.0], predictions)
        assert result.winner == winner
        assert result.scores == (
            ModelScore("first", 1, error, winner == "first"),
            ModelScore("second", 1, 1.0, winner == "second"),
        )


def test_mae_preserves_small_errors_under_independent_key_reordering():
    a, b, c, d = (3, 4), (3, 5), (4, 5), (4, 6)
    keys = [a, b, c, d]
    actuals = [0, 10, 10, -20]
    large = 2**53
    predictions = {
        "off": [(d, -20), (c, 9), (a, large), (b, 11)],
        "closer": [(b, 10), (a, large), (d, -20), (c, 10)],
    }
    # The two unit errors on target 5 each round away if added one
    # at a time to 2**53. Together they change the MAE by exactly 0.5.
    for order in [(0, 1, 2, 3), (2, 3, 1, 0)]:
        result = evaluate_and_select(
            [keys[i] for i in order], [actuals[i] for i in order], predictions
        )
        assert result.winner == "closer"
        assert result.scores == (
            ModelScore("off", 4, 2**51 + 0.5, False),
            ModelScore("closer", 4, 2**51, True),
        )
