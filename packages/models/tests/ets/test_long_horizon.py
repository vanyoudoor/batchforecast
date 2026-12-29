"""Public automatic fits only. Reference generation and limits: README.md."""

from statistics import NormalDist

import numpy as np
import pytest

from batchforecast_models.ets import AutoETS, fit_and_forecast, forecast_series


def _check_distribution(result, center, half):
    assert result.levels == (80,)
    assert result.season_length == 4
    np.testing.assert_allclose(result.mean, center, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result.lower[80], center - half, rtol=0, atol=1e-6)
    np.testing.assert_allclose(result.upper[80], center + half, rtol=0, atol=1e-6)


def test_multiplicative_seasonal_widths_do_not_repeat_after_one_season():
    t = np.arange(64)
    y = (10 + t) * np.array([1.6, 0.7, 1.2, 0.5])[t % 4]
    y += np.random.default_rng(17).normal(size=64)
    result = fit_and_forecast(y, AutoETS(4), h=13, levels=[80])
    assert result.components == "MAMN"
    assert result.model == "ETS(M,A,M)"
    assert result.damped is False

    # Each peak in this rising series is higher and less certain.
    width = result.upper[80] - result.lower[80]
    assert np.all(np.diff(width[::4]) > 0)
    assert np.corrcoef(width, result.mean)[0, 1] > 0.99
    center = np.array([
        118.680637105, 52.475174083, 89.567308762, 38.476106914,
        125.110975882, 55.280379295, 94.292230441, 40.479407390,
        131.541314659, 58.085584507, 99.017152119, 42.482707865,
        137.971653436,
    ])
    half = np.array([
        7.646912554, 3.381116560, 5.771063889, 2.479124163,
        8.061238609, 3.561869599, 6.075512029, 2.608224922,
        8.475571190, 3.742642788, 6.379974740, 2.737354943,
        8.889914499,
    ])
    _check_distribution(result, center, half)


def _seasonal_inputs():
    t = np.arange(64)
    shocks = np.random.default_rng(22).normal(size=64)
    # Random walk in each seasonal phase.
    seasonal = np.array([3, -2, 1, -2])[t % 4] + shocks.reshape(-1, 4).cumsum(axis=0).ravel()
    return t, seasonal, shocks


def test_damped_trend_with_multiplicative_error_and_additive_season():
    t, seasonal, shocks = _seasonal_inputs()
    y = np.round(40 + 20 * (1 - 0.94**t) + seasonal + 0.5 * shocks, 6)
    result = fit_and_forecast(y, AutoETS(4), h=13, levels=[80])
    assert result.components == "MAAD"
    assert result.model == "ETS(M,Ad,A)"
    assert (result.error, result.trend, result.season) == ("M", "A", "A")
    assert result.damped is True

    # Differencing four steps apart cancels seasonality. Successive
    # differences one step apart should then decay by the fitted phi.
    gains = result.mean[4:] - result.mean[:-4]
    assert np.all(gains > 0)
    assert np.all(np.diff(gains) < 0)
    np.testing.assert_allclose(gains[1:] / gains[:-1], 0.929314734, rtol=0, atol=1e-6)
    center = np.array([
        66.847167510, 51.641725081, 61.279734601, 64.535733676,
        66.896140008, 51.687235945, 61.322028517, 64.575038035,
        66.932666129, 51.721180207, 61.353573420, 64.604353178,
        66.959909123,
    ])
    half = np.array([
        2.804743389, 2.215255322, 2.638547000, 2.807129783,
        3.724677147, 2.973720408, 3.493683286, 3.692736283,
        4.490189740, 3.605081075, 4.206501453, 4.432084993,
        5.164314523,
    ])
    _check_distribution(result, center, half)


def test_signed_additive_fit_accumulates_seasonal_shocks():
    t, seasonal, _ = _seasonal_inputs()
    y = 0.15 * t + seasonal
    assert y.min() < 0
    result = fit_and_forecast(y, AutoETS(4), h=13, levels=[80])
    assert result.components == "AAAN"
    assert result.model == "ETS(A,A,A)"
    assert result.damped is False

    # Reference fit parameters. Sum squared responses to independent
    # innovations, including seasonal updates at lags 4, 8 and 12.
    alpha, beta, gamma = 0.12678200436507156, 0.0001, 0.8732155791321108
    variance = 1.4092331240503393
    response = [1.0]
    for lag in range(1, 13):
        response.append(alpha + lag * beta + (gamma if lag % 4 == 0 else 0))
    half = NormalDist().inv_cdf(0.9) * np.sqrt(variance * np.cumsum(np.square(response)))
    center = np.array([
        17.229876655, 2.120495794, 11.762159526, 15.211925374,
        18.011156912, 2.901776052, 12.543439783, 15.993205632,
        18.792437169, 3.683056309, 13.324720040, 16.774485889,
        19.573717426,
    ])
    _check_distribution(result, center, half)


def test_unfittable_and_tiny_histories_do_not_get_substitute_points():
    with pytest.raises(RuntimeError) as error:
        forecast_series([4], AutoETS(), h=2)
    assert isinstance(error.value.__cause__, RuntimeError)
    with pytest.raises(RuntimeError) as error:
        forecast_series([1] * 5 + [1.001], AutoETS(), h=2)
    assert isinstance(error.value.__cause__, NotImplementedError)


@pytest.mark.parametrize("y", [[0] * 6 + [1], [1] * 6 + [1.001]])
def test_seven_observations_with_one_change_are_not_constant(y):
    # A candidate can exhaust its residual degrees of freedom at n=7.
    with np.errstate(divide="ignore"):
        result = fit_and_forecast(y, AutoETS(), h=3, levels=[80])
    assert result.components == "ANNN"
    assert result.season_length == 1
    assert np.all(np.isfinite(result.lower[80])) and np.all(np.isfinite(result.upper[80]))
    assert np.all((y[0] < result.mean) & (result.mean < y[-1]))
    np.testing.assert_allclose(result.mean, result.mean[0], rtol=0, atol=1e-12)
    assert np.all(result.lower[80] < result.mean)
    assert np.all(result.upper[80] > result.mean)
    if y[0] == 0:
        assert np.all(result.lower[80] < 0)
