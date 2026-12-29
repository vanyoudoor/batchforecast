"""Optional standalone forecasting model subpackages (ets, arima, theta).

Subpackages are intentionally not imported eagerly so callers only load the
model implementation and native extension they import explicitly.
"""

__version__ = "0.6.0"
__all__ = ["__version__"]
