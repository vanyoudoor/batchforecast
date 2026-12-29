// Minimal pybind11 module exposing only the ETS C++ routines from
// Nixtla/statsforecast (Apache-2.0) commit 16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d.
// Modified locally for packages/models (ets): omits all non-ETS model families.

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace ets {
void init(py::module_ &);
}

PYBIND11_MODULE(_lib, m) {
  ets::init(m);
}
