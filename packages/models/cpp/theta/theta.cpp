// Source: Nixtla/statsforecast (Apache-2.0) commit 16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d
// File: src/theta.cpp
// Modifications in batchforecast-theta:
//   1) Added this provenance and modification header.
//   2) Removed #include "distributions.h", target_fn_dist, optimize_dist, and
//      m.attr("ets").attr("Distribution") to drop ETS/non-normal dependencies.
//   3) Added py::module_local() to py::enum_<ModelType> for safe coexistence
//      with other pybind11 extensions in the same interpreter.
//   4) Exposed only validated entry points (optimize, pegels_resid, forecast);
//      unvalidated raw-buffer helpers (init_state, calc, update) are kept internal.
//   5) Added strict validation for array shapes, state columns/indices, capacity,
//      finiteness, parameter domains, nmse bounds [1, MAX_NMSE], optimizer flag-to-x0
//      dimension matching, and floating-point index arithmetic in init_state.
//   6) Fixed target_fn to return +inf (not -inf) on non-finite objective values
//      so the minimizer never prefers NaN/overflow candidates.
//   7) Removed legacy NA (-99999.0) forecast sentinel check that could corrupt
//      valid negative series whose one-step forecast crosses -99999.0.
//   8) Exposed TOL, MAX_ITER, and MAX_NMSE constants; numerical equations for
//      normal-path point forecasting remain otherwise unchanged.

#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <ranges>
#include <stdexcept>

#include "nelder_mead.h"

namespace theta {
namespace py = pybind11;
using Eigen::VectorXd;
using RowMajorMatrixXd =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

enum class ModelType { STM, OTM, DSTM, DOTM };
constexpr double TOL = 1e-10;
constexpr int MAX_ITER = 1'000;
constexpr int64_t MAX_NMSE = 30;
constexpr Eigen::Index STATE_COLS = 5;

inline void validate_params(double alpha, double theta) {
  if (!std::isfinite(alpha) || alpha <= 0.0 || alpha > 1.0) {
    throw std::invalid_argument("alpha must be finite and in (0, 1]");
  }
  if (!std::isfinite(theta) || theta < 1.0) {
    throw std::invalid_argument("theta must be finite and >= 1.0");
  }
}

inline size_t validate_nmse(int64_t nmse) {
  if (nmse < 1 || nmse > MAX_NMSE) {
    throw std::invalid_argument("nmse must be between 1 and MAX_NMSE");
  }
  return static_cast<size_t>(nmse);
}

Eigen::Vector<double, STATE_COLS> init_state(const Eigen::Ref<const VectorXd> &y,
                                             ModelType model_type,
                                             double initial_smoothed,
                                             double alpha, double theta) {
  if (y.size() < 2) {
    throw std::invalid_argument("init_state requires at least 2 observations");
  }
  if (!std::isfinite(initial_smoothed)) {
    throw std::invalid_argument("initial_smoothed must be finite");
  }
  validate_params(alpha, theta);
  double An, Bn, mu;
  if (model_type == ModelType::DSTM || model_type == ModelType::DOTM) {
    An = y[0];
    Bn = double{};
    mu = y[0];
  } else {
    double nd = static_cast<double>(y.size());
    double y_mean = y.array().mean();
    double weighted_avg = y.dot(VectorXd::LinSpaced(y.size(), 1, y.size())) / nd;
    Bn = (6.0 * (2.0 * weighted_avg - (nd + 1.0) * y_mean)) / (nd * nd - 1.0);
    An = y_mean - (nd + 1.0) * Bn / 2.0;
    mu = initial_smoothed + (1.0 - 1.0 / theta) * (An + Bn);
  }
  return {alpha * y[0] + (1.0 - alpha) * initial_smoothed, y[0], An, Bn, mu};
}

// One state transition, reading the previous row and writing the next one.
// `i` enters the equations only as the time index (must be >= 1).
void update_step(const double *prev, double *cur, size_t i,
                 ModelType model_type, double alpha, double theta, double y,
                 bool usemu) {
  double level = prev[0];
  double meany = prev[1];
  double An = prev[2];
  double Bn = prev[3];
  double id = static_cast<double>(i);
  double one_m_alpha_i = std::pow(1.0 - alpha, id);
  cur[4] = level +
           (1.0 - 1.0 / theta) *
               (An * one_m_alpha_i +
                Bn * (1.0 - one_m_alpha_i * (1.0 - alpha)) / alpha);
  if (usemu) {
    y = cur[4];
  }
  cur[0] = alpha * y + (1.0 - alpha) * level;
  cur[1] = (id * meany + y) / (id + 1.0);
  if (model_type == ModelType::DSTM || model_type == ModelType::DOTM) {
    cur[3] = ((id - 1.0) * Bn + 6.0 * (y - meany) / (id + 1.0)) / (id + 2.0);
    cur[2] = cur[1] - cur[3] * (id + 2.0) / 2.0;
  } else {
    cur[2] = An;
    cur[3] = Bn;
  }
}

void update_internal(Eigen::Ref<RowMajorMatrixXd> states, size_t i,
                     ModelType model_type, double alpha, double theta,
                     double y) {
  if (i == 0 || static_cast<Eigen::Index>(i) >= states.rows() ||
      states.cols() != STATE_COLS) {
    throw std::invalid_argument("update state index or shape out of range");
  }
  update_step(states.row(static_cast<Eigen::Index>(i) - 1).data(),
              states.row(static_cast<Eigen::Index>(i)).data(), i, model_type,
              alpha, theta, y, false);
}

void forecast_impl(const Eigen::Ref<const RowMajorMatrixXd> &states, int64_t i,
                   ModelType model_type, Eigen::Ref<VectorXd> f, double alpha,
                   double theta) {
  if (states.cols() != STATE_COLS) {
    throw std::invalid_argument("states must have exactly 5 columns");
  }
  if (i < 1 || i > states.rows()) {
    throw std::invalid_argument("forecast state index out of range");
  }
  validate_params(alpha, theta);
  size_t i_u = static_cast<size_t>(i);
  size_t h = static_cast<size_t>(f.size());
  if (h > std::numeric_limits<size_t>::max() - i_u) {
    throw std::invalid_argument("forecast horizon causes index overflow");
  }
  std::array<double, STATE_COLS> prev, cur;
  std::copy_n(states.row(static_cast<Eigen::Index>(i - 1)).data(), prev.size(),
              prev.data());
  for (size_t j = 0; j < h; ++j) {
    update_step(prev.data(), cur.data(), i_u + j, model_type, alpha, theta,
                double{}, true);
    f[static_cast<Eigen::Index>(j)] = cur[4];
    prev = cur;
  }
}

// Public Python-bound forecast entry point: adds strict finiteness check on the
// starting state row in addition to shape, index, horizon, and domain checks.
void forecast(const Eigen::Ref<const RowMajorMatrixXd> &states, int64_t i,
              ModelType model_type, Eigen::Ref<VectorXd> f, double alpha,
              double theta) {
  if (states.cols() != STATE_COLS) {
    throw std::invalid_argument("states must have exactly 5 columns");
  }
  if (i < 1 || i > states.rows()) {
    throw std::invalid_argument("forecast state index out of range");
  }
  if (!states.row(static_cast<Eigen::Index>(i - 1)).allFinite()) {
    throw std::invalid_argument("forecast state row must be finite");
  }
  forecast_impl(states, i, model_type, f, alpha, theta);
}

// Internal workhorse taking caller-owned scratch buffers (strictly sized).
double calc_buf(const Eigen::Ref<const VectorXd> &y,
                Eigen::Ref<RowMajorMatrixXd> states, ModelType model_type,
                double initial_smoothed, double alpha, double theta,
                Eigen::Ref<VectorXd> e, Eigen::Ref<VectorXd> amse, size_t nmse,
                Eigen::Ref<VectorXd> denom, Eigen::Ref<VectorXd> f) {
  if (y.size() <= 3) {
    throw std::invalid_argument("calc requires more than 3 observations");
  }
  if (nmse < 1 || nmse > static_cast<size_t>(MAX_NMSE)) {
    throw std::invalid_argument("nmse must be between 1 and MAX_NMSE");
  }
  Eigen::Index nmse_idx = static_cast<Eigen::Index>(nmse);
  if (states.rows() < y.size() || states.cols() != STATE_COLS ||
      e.size() < y.size() || amse.size() < nmse_idx ||
      denom.size() < nmse_idx || f.size() < nmse_idx) {
    throw std::invalid_argument("internal buffer capacity mismatch");
  }
  if (!std::isfinite(initial_smoothed)) {
    throw std::invalid_argument("initial_smoothed must be finite");
  }
  validate_params(alpha, theta);

  denom.setZero();
  auto init_states = init_state(y, model_type, initial_smoothed, alpha, theta);
  std::ranges::copy(init_states, states.row(0).begin());
  std::fill_n(amse.begin(), nmse, double{});
  e[0] = y[0] - states(0, 4);
  size_t n = static_cast<size_t>(y.size());
  for (size_t i = 1; i < n; ++i) {
    if (!states.row(static_cast<Eigen::Index>(i - 1)).allFinite()) {
      return std::numeric_limits<double>::infinity();
    }
    forecast_impl(states, static_cast<int64_t>(i), model_type, f, alpha, theta);
    e[static_cast<Eigen::Index>(i)] = y[static_cast<Eigen::Index>(i)] - f[0];
    for (size_t j = 0; j < nmse; ++j) {
      if (i + j < n) {
        Eigen::Index j_idx = static_cast<Eigen::Index>(j);
        denom[j_idx] += 1.0;
        double tmp = y[static_cast<Eigen::Index>(i + j)] - f[j_idx];
        amse[j_idx] =
            (amse[j_idx] * (denom[j_idx] - 1.0) + tmp * tmp) / denom[j_idx];
      }
    }
    update_internal(states, i, model_type, alpha, theta,
                    y[static_cast<Eigen::Index>(i)]);
  }
  double mean_y = y.array().abs().mean();
  if (mean_y < TOL) {
    mean_y = TOL;
  }
  return e.tail(e.size() - 3).array().square().sum() / mean_y;
}

std::tuple<VectorXd, VectorXd, RowMajorMatrixXd, double>
pegels_resid(const Eigen::Ref<const VectorXd> &y, ModelType model_type,
             double initial_smoothed, double alpha, double theta,
             int64_t nmse) {
  if (y.size() <= 3) {
    throw std::invalid_argument(
        "pegels_resid requires more than 3 observations");
  }
  if (!y.allFinite()) {
    throw std::invalid_argument("y must contain only finite values");
  }
  size_t nmse_u = validate_nmse(nmse);
  if (!std::isfinite(initial_smoothed)) {
    throw std::invalid_argument("initial_smoothed must be finite");
  }
  validate_params(alpha, theta);

  RowMajorMatrixXd states = RowMajorMatrixXd::Zero(y.size(), STATE_COLS);
  VectorXd e = VectorXd::Zero(y.size());
  VectorXd amse = VectorXd::Zero(static_cast<Eigen::Index>(nmse_u));
  VectorXd denom(static_cast<Eigen::Index>(nmse_u));
  VectorXd f(static_cast<Eigen::Index>(nmse_u));
  double mse = calc_buf(y, states, model_type, initial_smoothed, alpha, theta,
                        e, amse, nmse_u, denom, f);
  if (!std::isfinite(mse)) {
    mse = std::numeric_limits<double>::quiet_NaN();
  }
  return {amse, e, states, mse};
}

// Buffers shared by the objective evaluations of a single optimize() call.
struct Scratch {
  RowMajorMatrixXd states;
  VectorXd e, amse, denom, f;

  Scratch(Eigen::Index n, size_t nmse)
      : states(n, STATE_COLS), e(n),
        amse(static_cast<Eigen::Index>(nmse)),
        denom(static_cast<Eigen::Index>(nmse)),
        f(static_cast<Eigen::Index>(nmse)) {}
};

double target_fn(const Eigen::Ref<const VectorXd> &params, Scratch &ws,
                 double init_level, double init_alpha, double init_theta,
                 bool opt_level, bool opt_alpha, bool opt_theta,
                 const Eigen::Ref<const VectorXd> &y, ModelType model_type,
                 size_t nmse) {
  Eigen::Index j = 0;
  double level = opt_level ? params[j++] : init_level;
  double alpha = opt_alpha ? params[j++] : init_alpha;
  double theta = opt_theta ? params[j++] : init_theta;
  double mse = calc_buf(y, ws.states, model_type, level, alpha, theta, ws.e,
                        ws.amse, nmse, ws.denom, ws.f);
  if (!std::isfinite(mse)) {
    return std::numeric_limits<double>::infinity();
  }
  return mse;
}

nm::OptimResult optimize(const Eigen::Ref<const VectorXd> &x0,
                         const Eigen::Ref<const VectorXd> &lower,
                         const Eigen::Ref<const VectorXd> &upper,
                         double init_level, double init_alpha,
                         double init_theta, bool opt_level, bool opt_alpha,
                         bool opt_theta, const Eigen::Ref<const VectorXd> &y,
                         ModelType model_type, int64_t nmse) {
  if (y.size() <= 3) {
    throw std::invalid_argument("optimize requires more than 3 observations");
  }
  if (!y.allFinite()) {
    throw std::invalid_argument("y must contain only finite values");
  }
  size_t nmse_u = validate_nmse(nmse);

  Eigen::Index expected_dim = static_cast<Eigen::Index>(opt_level) +
                              static_cast<Eigen::Index>(opt_alpha) +
                              static_cast<Eigen::Index>(opt_theta);
  if (expected_dim < 1 || x0.size() != expected_dim ||
      lower.size() != expected_dim || upper.size() != expected_dim) {
    throw std::invalid_argument(
        "optimizer parameter vector and bounds must match active opt flags");
  }
  if (!x0.allFinite() || !lower.allFinite() || !upper.allFinite()) {
    throw std::invalid_argument("optimizer x0 and bounds must be finite");
  }
  if (!(lower.array() <= upper.array()).all()) {
    throw std::invalid_argument("optimizer lower bounds must be <= upper bounds");
  }

  Eigen::Index j = 0;
  if (opt_level) {
    ++j;
  } else if (!std::isfinite(init_level)) {
    throw std::invalid_argument("init_level must be finite");
  }
  if (opt_alpha) {
    if (lower[j] <= 0.0 || upper[j] > 1.0) {
      throw std::invalid_argument("alpha bounds must lie within (0, 1]");
    }
    ++j;
  } else if (!std::isfinite(init_alpha) || init_alpha <= 0.0 ||
             init_alpha > 1.0) {
    throw std::invalid_argument("init_alpha must be finite and in (0, 1]");
  }
  if (opt_theta) {
    if (lower[j] < 1.0) {
      throw std::invalid_argument("theta lower bound must be >= 1.0");
    }
    ++j;
  } else if (!std::isfinite(init_theta) || init_theta < 1.0) {
    throw std::invalid_argument("init_theta must be finite and >= 1.0");
  }

  double init_step = 0.05;
  double zero_pert = 1e-4;
  double alpha = 1.0;
  double gamma = 2.0;
  double rho = 0.5;
  double sigma = 0.5;
  double tol_std = 1e-4;
  bool adaptive = true;
  Scratch ws(y.size(), nmse_u);
  return nm::NelderMead(target_fn, x0, lower, upper, init_step, zero_pert,
                        alpha, gamma, rho, sigma, MAX_ITER, tol_std, adaptive,
                        ws, init_level, init_alpha, init_theta, opt_level,
                        opt_alpha, opt_theta, y, model_type, nmse_u);
}

void init(py::module_ &m) {
  py::module_ theta = m.def_submodule("theta");
  theta.attr("TOL") = TOL;
  theta.attr("MAX_ITER") = MAX_ITER;
  theta.attr("MAX_NMSE") = MAX_NMSE;
  py::enum_<ModelType>(theta, "ModelType", py::module_local())
      .value("STM", ModelType::STM)
      .value("OTM", ModelType::OTM)
      .value("DSTM", ModelType::DSTM)
      .value("DOTM", ModelType::DOTM);
  theta.def("forecast", &forecast);
  theta.def("optimize", &optimize);
  theta.def("pegels_resid", &pegels_resid);
}

} // namespace theta
