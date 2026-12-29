# Criteria for `test_long_horizon.py`

Requires only `batchforecast-models`, its declared runtime dependencies, and `pytest`. Inspired by the design of `intermitent_series`, `test_additive_seasonal_variance_matches_recursion`, and `test_class3_interval_width_tracks_forecast` in [Nixtla/statsforecast tests/test_ets.py](https://github.com/Nixtla/statsforecast/blob/16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d/tests/test_ets.py) (Apache-2.0; see `LICENSE` and `NOTICE.md`). No code, datasets, AirPassengers series, or forced model specs were copied; all inputs are synthetic and fitted through the public automatic API.

## Offline Reference

Generated in a separate environment with `statsforecast 2.1.1` (whose `models.py` and `ets.py` match the pinned commit above byte-for-byte; compiled extension parity was not assumed by version number). Environment: Linux x86_64, Python 3.13.18, NumPy 2.5.5, SciPy 1.18.1, statsmodels 0.15.0, single-threaded. For each 64-point series `y`:

```python
from statsforecast.models import AutoETS

m = AutoETS(season_length=4).fit(y)
f = m.model_
print(f["components"], f["method"], f["m"], f["par"][:4], f["sigma2"])
r = m.predict(h=13, level=[80])
print(r["mean"], (r["hi-80"] - r["lo-80"]) / 2)
```

Point forecasts and interval half-widths are stored to 9 decimal places and checked step-by-step against point and lower/upper bounds (AAAN half-widths are computed analytically rather than snapshotted). Absolute tolerance is `1e-6` to accommodate rounding and optimizer tail differences; switching selected model components is not allowed. These checks cover the environment above only; different compilers or optimizers are not guaranteed to select identical components.

- **MAMN**: Extends the rising seasonal series and checks that same-phase peak widths grow season-over-season and track forecast level (repeating a single season fails even though the first season and symmetry match). Thresholds apply to this specific synthetic input.
- **MAAD**: Accumulates distinct shocks per phase on top of a flattening trend (inputs rounded to 6 decimal places). The automatic search selects a damped trend; differencing 4 steps apart cancels additive seasonality and decays by the fitted `phi` (checked using the fitted `phi`, not the input decay rate). Class 2 variance is compared against the reference output without an independent re-derivation.
- **AAAN**: Contains negative values. Using the reference smoothing coefficients and innovation variance, derives per-step variance independently from the sum of squared responses to unit innovations, with a large `gamma` so seasonal jumps at lags 4, 8, and 12 are clearly visible. Independently checks forecast variance only (not optimizer optimality).
- **Short histories**: The pre-check minimum (`1`) does not guarantee fittability. Single-point constant input fails with no valid fit and 6-point near-constant input fails with `tiny datasets`; neither may return substitute points. Seven-point near-constant / intermittent-zero inputs return `ANNN` with finite non-zero-width bounds; only that test suppresses divide-by-zero warnings from exhausted candidate residual degrees of freedom. Extreme short constants, all failure causes, and other damped/seasonal combinations are not exhaustively tested.
