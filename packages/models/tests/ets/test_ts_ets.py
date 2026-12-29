import numpy as np
import pytest

from batchforecast_models.ets import AutoETS, fit_and_forecast, forecast_series, required_history
from batchforecast_models.ets._kernel import ets as kernel_ets


def _seasonal_series() -> np.ndarray:
    t = np.arange(64)
    return (
        40
        + t * 0.15
        + np.array([3.0, -2.0, 1.0, -2.0])[t % 4]
        + np.random.default_rng(17).normal(size=len(t))
    )


def _scale_series() -> np.ndarray:
    t = np.arange(64)
    noise = np.random.default_rng(17).normal(size=len(t))
    return (10 + t) * np.array([1.6, 0.7, 1.2, 0.5])[t % 4] + noise


def _signed_series() -> np.ndarray:
    return np.random.default_rng(17).normal(size=64).cumsum()


def test_auto_ets_matches_pinned_reference_cases():
    y_main = _seasonal_series()
    cases = [
        {
            "y": y_main[:56],
            "m": 4,
            "components": "MAMN",
            "model": "ETS(M,A,M)",
            "aicc": 249.65180475624885,
            "mean": [51.649489589425635, 45.99382941481756, 48.90338280850636, 46.687263957402344],
            "lo-95": [49.04463185632648, 43.674205674515164, 46.437020030503476, 44.33266672042005],
            "lo-80": [49.94626466682198, 44.47710897540777, 47.29071486956346, 45.147675577675166],
            "hi-80": [53.35271451202929, 47.51054985422735, 50.516050747449256, 48.22685233712952],
            "hi-95": [54.25434732252479, 48.31345315511996, 51.36974558650924, 49.04186119438464],
        },
        {
            "y": y_main[:60],
            "m": 4,
            "components": "MAMN",
            "model": "ETS(M,A,M)",
            "aicc": 267.47388544243984,
            "mean": [52.30606189094835, 46.505704786312656, 49.43435709371542, 47.25291768029896],
            "lo-95": [49.75244962045054, 44.23526931292046, 47.02094227660026, 44.94600053607282],
            "lo-80": [50.636344575291474, 45.02114682588841, 47.85630996551358, 45.744505637483556],
            "hi-80": [53.975779206605225, 47.9902627467369, 51.01240422191726, 48.76132972311436],
            "hi-95": [54.85967416144616, 48.77614025970485, 51.84777191083058, 49.55983482452509],
        },
        {
            "y": y_main[:64],
            "m": 4,
            "components": "AAAN",
            "model": "ETS(A,A,A)",
            "aicc": 285.6959658923931,
            "mean": [52.616531393800834, 47.250450451725534, 50.06196987109878, 48.082632078482966],
            "lo-95": [50.5126853030322, 45.14660430706597, 47.95812360546775, 45.978785598043004],
            "lo-80": [51.24090037580427, 45.87481939849159, 48.68633873876584, 46.70700080569402],
            "hi-80": [53.992162411797395, 48.62608150495948, 51.43760100343172, 49.45826335127191],
            "hi-95": [54.72037748456947, 49.3542965963851, 52.165816136729816, 50.18647855892293],
        },
        {
            "y": _scale_series(),
            "m": 4,
            "components": "MAMN",
            "model": "ETS(M,A,M)",
            "aicc": 341.1228788630445,
            "mean": [118.68063710516692, 52.47517408322561, 89.56730876151556, 38.47610691438455],
            "lo-95": [106.98569356767926, 47.30420253292837, 80.74122818906126, 34.684613694408675],
            "lo-80": [111.03372455083232, 49.09405752295109, 83.79624487234621, 35.99698275182904],
            "hi-80": [126.32754965950153, 55.85629064350013, 95.33837265068492, 40.955231076940066],
            "hi-95": [130.37558064265457, 57.64614563352285, 98.39338933396986, 42.26760013436043],
        },
        {
            "y": _signed_series(),
            "m": 1,
            "components": "AANN",
            "model": "ETS(A,A,N)",
            "aicc": 280.8798215453524,
            "mean": [-16.46630641202901, -16.74189775205928, -17.017489092089548, -17.293080432119815],
            "lo-95": [-18.585151778456822, -19.50469660193784, -20.300378166233614, -21.024355729033097],
            "lo-80": [-17.85174492922182, -18.548394820002894, -19.16405487884093, -19.73283021117469],
            "hi-80": [-15.080867894836198, -14.935400684115667, -14.870923305338167, -14.85333065306494],
            "hi-95": [-14.347461045601197, -13.97909890218072, -13.734600017945482, -13.561805135206535],
        },
    ]

    for ref in cases:
        sub = np.array(ref["y"], dtype=np.float64, copy=True)
        sub.flags.writeable = False
        spec = AutoETS(season_length=ref["m"])
        res = fit_and_forecast(sub, spec, h=4, levels=[95, 80])

        assert res.components == ref["components"]
        assert res.model == ref["model"]
        assert (res.error, res.trend, res.season) == tuple(ref["components"][:3])
        assert res.damped is (ref["components"][3] != "N")
        assert res.aicc == pytest.approx(ref["aicc"], abs=1e-6)
        assert np.allclose(res.mean, ref["mean"], atol=1e-6, rtol=0.0)
        assert not res.mean.flags.writeable

        assert res.levels == (80, 95)
        for lv in (80, 95):
            assert np.allclose(res.lower[lv], ref[f"lo-{lv}"], atol=1e-6, rtol=0.0)
            assert np.allclose(res.upper[lv], ref[f"hi-{lv}"], atol=1e-6, rtol=0.0)
            assert not res.lower[lv].flags.writeable
            assert not res.upper[lv].flags.writeable
        assert np.all(res.lower[95] < res.lower[80])
        assert np.all(res.lower[80] < res.mean)
        assert np.all(res.mean < res.upper[80])
        assert np.all(res.upper[80] < res.upper[95])


def test_constant_tiny_invalid_inputs_and_simulation_rejected():
    spec = AutoETS(season_length=4)
    assert required_history(spec) == 1

    const_res = fit_and_forecast([5.0] * 12, spec, h=2, levels=[80])
    assert const_res.components == "ANNN"
    assert const_res.model == "ETS(A,N,N)"
    assert const_res.levels == (80,)
    assert np.allclose(const_res.mean, [5.0, 5.0], atol=1e-12, rtol=0.0)
    assert np.allclose(const_res.lower[80], [5.0, 5.0], atol=1e-12, rtol=0.0)
    assert np.allclose(const_res.upper[80], [5.0, 5.0], atol=1e-12, rtol=0.0)

    pts = forecast_series([5.0] * 12, spec, h=2)
    assert pts.dtype == np.float64
    assert pts.flags.writeable
    assert np.allclose(pts, [5.0, 5.0], atol=1e-12, rtol=0.0)

    no_levels = fit_and_forecast([5.0] * 12, AutoETS(), h=2)
    assert no_levels.levels == ()
    assert len(no_levels.lower) == 0
    assert len(no_levels.upper) == 0

    with pytest.raises(RuntimeError, match="tiny datasets"):
        fit_and_forecast(np.arange(6.0), spec, h=2, levels=[80])

    with pytest.raises(ValueError, match="finite"):
        forecast_series([1.0, np.nan, 3.0], spec, h=2)
    with pytest.raises(ValueError, match="positive integer"):
        AutoETS(season_length=0)
    for bad in ([], [80, 80], [0], [100], [80.5], [True], "80"):
        with pytest.raises(ValueError):
            fit_and_forecast([5.0] * 12, AutoETS(), h=2, levels=bad)

    # Out-of-scope Class 4/5 combinations are rejected explicitly rather than simulated.
    with pytest.raises(ValueError, match="simulation-based intervals are disabled"):
        kernel_ets._compute_pred_intervals(
            {
                "sigma2": 0.01,
                "m": 4,
                "components": "MMMN",
                "states": np.ones((2, 6)),
                "par": [0.1, 0.01, 0.1, np.nan],
            },
            {"mean": np.ones(4)},
            h=4,
            level=[80],
        )


def test_integer_options_reject_durations():
    spec = AutoETS(np.uint64(2))
    assert type(spec.season_length) is int and spec.season_length == 2
    for bad in (True, 0, np.timedelta64(2, "ns"), np.timedelta64(2, "D"), np.timedelta64("NaT", "ns")):
        with pytest.raises(ValueError) as error:
            AutoETS(bad)
        assert error.value.code == "invalid_option"
        assert error.value.context == {"parameter": "season_length"}
        with pytest.raises(ValueError, match="h must"):
            forecast_series([1, 2], spec, h=bad)
        with pytest.raises(ValueError, match="level"):
            fit_and_forecast([1, 2], spec, h=1, levels=[bad])


def test_class_two_variance_near_perfect_fit():
    # Scalar and vector squares can differ by an ulp on some CPUs.
    pf = np.array([4.999999999999997, 7.96560443700367, 3.0])
    original = pf.copy()
    c = np.array([0.5, 0.25, 0.125])
    for sigma in (0., 1e-32, 0.01):
        a, b, d = original ** 2
        u = sigma * c[0] ** 2 * a
        v = sigma * (c[0] ** 2 * (b + u) + c[1] ** 2 * a)
        expected = [sigma * a, sigma * (b + u) + u, sigma * (d + v) + v]
        actual = kernel_ets._compute_sigmah(pf, 3, sigma, c)
        np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0)
        np.testing.assert_array_equal(pf, original)
