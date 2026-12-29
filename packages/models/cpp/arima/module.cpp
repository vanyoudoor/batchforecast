// Minimal pybind11 module exposing only the ARIMA C++ routines from
// Nixtla/statsforecast (Apache-2.0) commit 16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d.
// Modified locally for packages/models (arima): omits all non-ARIMA model families.

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace arima {
void init(py::module_ &);
}

PYBIND11_MODULE(_lib, m) {
  arima::init(m);
}
