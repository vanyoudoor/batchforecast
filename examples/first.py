"""Run as shipped, or replace sales with the path to your three-column CSV."""

import batchforecast as bf
from batchforecast.datasets import sales

result = bf.forecast(sales, h=7, levels=[90])
print(result.to_string(index=False))
# result.to_csv("forecast.csv", index=False)
