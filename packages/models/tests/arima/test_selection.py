"""Selection, normal intervals and failure boundaries. See README.md here."""

from statistics import NormalDist, mean, stdev

from pathlib import Path
from runpy import run_path
import numpy as np
import pytest

from batchforecast_models.arima import ArimaOrder, AutoARIMA, fit_and_forecast, forecast_series, required_history


def _check_normal(result, center, se):
    assert result.levels == (1, 99)
    np.testing.assert_allclose(result.mean, center, rtol=0, atol=1e-6)
    for level in result.levels:
        half = NormalDist().inv_cdf(0.5 + level / 200) * se
        np.testing.assert_allclose(result.lower[level], center - half, rtol=0, atol=1e-6)
        np.testing.assert_allclose(result.upper[level], center + half, rtol=0, atol=1e-6)


def test_nonseasonal_search_and_four_step_distribution():
    y = np.random.default_rng(17).normal(size=160)
    for i in range(1, len(y)):
        y[i] += 0.8 * y[i - 1]

    result = fit_and_forecast(y, AutoARIMA(), h=4, levels=[99, 1])
    # The generator has one AR lag; this sample's selected model does not.
    assert result.order == ArimaOrder(p=2, d=1, q=1, P=0, D=0, Q=0, m=1)
    assert result.model == "ARIMA(2,1,1)"
    assert result.has_intercept is False
    assert result.has_drift is False
    assert result.aicc == pytest.approx(469.0703354258154, abs=1e-6, rel=0)
    # Two independently filtered upstream fits, not per-step tolerances.
    # Match one entire reference (all horizons and both interval levels).
    references = [
        (
            np.array([0.7974854723, 0.7441105463, 0.7009045387, 0.6640750286]),
            np.array([1.0368930266, 1.2252753808, 1.3740133068, 1.4718018837]),
        ),
        (
            np.array([0.7974866849, 0.7441128848, 0.7009082359, 0.6640801161]),
            np.array([1.0368930123, 1.2252707063, 1.3740049162, 1.4717899119]),
        ),
    ]
    platform_refs = run_path(str(Path(__file__).with_name("platform_refs.py")))
    if platform_refs["run"] is not None:
        mean_ref, se_ref = platform_refs["run"][160]
        references = [(np.array(mean_ref), np.array(se_ref))]
    center, se = min(references, key=lambda ref: np.max(np.abs(result.mean - ref[0])))
    _check_normal(result, center, se)


def test_single_observation_is_sufficient_even_with_long_period():
    spec = AutoARIMA(12)
    assert required_history(spec) == 1
    with pytest.raises(ValueError):
        forecast_series([], spec, h=3)
    result = fit_and_forecast([4], spec, h=3, levels=[99])
    for values in (result.mean, result.lower[99], result.upper[99]):
        np.testing.assert_array_equal(values, [4, 4, 4])


@pytest.mark.parametrize("y,m", [([1, 2], 1), ([100] * 42 + [119, 525], 12)])
def test_intercept_only_fit_uses_all_observations(y, m):
    result = fit_and_forecast(y, AutoARIMA(m), h=3, levels=[1, 99])
    assert result.order == ArimaOrder(0, 0, 0, 0, 0, 0, m)
    assert result.model == "ARIMA(0,0,0) with non-zero mean"
    assert result.has_intercept is True
    assert result.has_drift is False
    # White noise about a fitted mean: n-1 residual degrees of freedom.
    _check_normal(result, np.full(3, mean(y)), stdev(y))
    assert np.all(result.lower[99] < 0)


def test_unfit_finite_history_does_not_fall_back_to_a_point_forecast():
    # Finite inputs, but squared errors exceed float64 range.
    with np.errstate(over="ignore"), pytest.raises(RuntimeError) as error:
        forecast_series([1e200, -1e200] * 5, AutoARIMA(), h=2)
    assert isinstance(error.value.__cause__, ValueError)
