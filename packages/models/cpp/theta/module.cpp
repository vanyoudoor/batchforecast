// Standalone pybind11 module for batchforecast_models.theta.
// Registers only theta::init(m); no ETS, ARIMA, or other model families.

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace theta {
void init(py::module_ &);
}

PYBIND11_MODULE(_lib, m) {
  theta::init(m);
}
