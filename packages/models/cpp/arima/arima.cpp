// Source: Nixtla/statsforecast (Apache-2.0) commit 16c33ee2bf9a4699e7fb1b57902d396a1fd9c08d
// File: src/arima.cpp
// Local modifications:
//   - Optimized arima_like() with thread-local scratch buffers (eliminating
//     per-call heap churn without enlarging the stack frame), sparse
//     phi/theta/delta traversal (skipping exact 0.0 coefficients for d > 0),
//     and unit-stride column-major mm/Pnew/P updates, preserving exact
//     IEEE-754 evaluation order and asymmetry (including the original d == 0
//     term order and grouping; bit-identical to original).
//   - Optimized getQ0() (p > 0) with sparse Givens elimination (inclu2) and
//     reverse back-substitution over thread-local scratch buffers (with dense
//     fallback for non-finite rotation factors), matching Gardner1980 bit-for-bit.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <span>
#include <vector>
#include <stdexcept>

#include <Eigen/Dense>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace arima {
namespace py = pybind11;
namespace {
template <typename T> std::span<T> make_span(py::array_t<T> &array) {
  // py::ssize_t to size_t is safe because the size of an array is non-negative
  return {array.mutable_data(), static_cast<size_t>(array.size())};
}

template <typename T>
std::span<const T> make_cspan(const py::array_t<T> &array) {
  // py::ssize_t to size_t is safe because the size of an array is non-negative
  return {array.data(), static_cast<size_t>(array.size())};
}

struct SparseTerm {
  size_t idx;
  double val;
};

struct SparseEntry {
  uint32_t col;
  double val;
};

struct LikeScratch {
  std::vector<double> anew;
  std::vector<double> M;
  std::vector<double> mm;
  std::vector<SparseTerm> nz_phi;
  std::vector<SparseTerm> nz_v;
  std::vector<SparseTerm> nz_delta;
};

struct Q0Scratch {
  std::vector<double> thetab;
  std::vector<double> xnext;
  std::vector<double> xrow;
  std::vector<std::vector<SparseEntry>> rows;
  std::vector<SparseEntry> new_row;
  std::vector<uint32_t> x_nz;
  std::vector<uint32_t> x_next_nz;
  std::vector<uint8_t> in_x;
};
} // namespace

void partrans(const uint32_t p, const std::span<const double> rawv,
              const std::span<double> newv) {
  assert(p <= rawv.size());
  assert(p <= newv.size());

  std::transform(rawv.begin(), rawv.begin() + p, newv.begin(),
                 [](double x) { return std::tanh(x); });

  std::vector<double> work(newv.begin(), newv.begin() + p);
  for (size_t j = 1; j < p; ++j) {
    for (size_t k = 0; k < j; ++k) {
      work[k] -= newv[j] * newv[j - k - 1];
    }
    std::copy(work.begin(), work.begin() + j, newv.begin());
  }
}

std::tuple<py::array_t<double>, py::array_t<double>>
arima_transpar(const py::array_t<double> params_inv,
               const py::array_t<int32_t> armav, bool trans) {
  assert(params_inv.ndim() == 1);
  assert(armav.ndim() == 1);

  const auto arma = make_cspan(armav);
  const auto params_in = make_cspan(params_inv);

  assert(arma.size() == 7);
  assert(arma[0] >= 0 && arma[1] >= 0 && arma[2] >= 0 && arma[3] >= 0 &&
         arma[4] >= 0 && arma[5] >= 0 && arma[6] >= 0);

  const auto mp = static_cast<size_t>(arma[0]);
  const auto mq = static_cast<size_t>(arma[1]);
  const auto msp = static_cast<size_t>(arma[2]);
  const auto msq = static_cast<size_t>(arma[3]);
  const auto ns = static_cast<size_t>(arma[4]);
  const uint32_t p = mp + ns * msp;
  const uint32_t q = mq + ns * msq;

  std::vector<double> params(params_in.begin(), params_in.end());

  py::array_t<double> phiv(p);
  py::array_t<double> thetav(q);
  const auto phi = make_span(phiv);
  const auto theta = make_span(thetav);

  if (trans) {
    if (mp > 0) {
      partrans(mp, params_in, params);
    }
    const uint32_t v = mp + mq;
    if (msp > 0) {
      partrans(msp, params_in.subspan(v), std::span(params).subspan(v));
    }
  }

  if (ns > 0) {
    std::copy(params.begin(), params.begin() + mp, phi.begin());
    std::fill(phi.begin() + mp, phi.begin() + p, 0.0);
    std::copy(params.begin() + mp, params.begin() + mp + mq, theta.begin());
    std::fill(theta.begin() + mq, theta.begin() + q, 0.0);

    for (size_t j = 0; j < msp; ++j) {
      phi[(j + 1) * ns - 1] += params[j + mp + mq];
      for (size_t i = 0; i < mp; ++i) {
        phi[(j + 1) * ns + i] -= params[i] * params[j + mp + mq];
      }
    }

    for (size_t j = 0; j < msq; ++j) {
      theta[(j + 1) * ns - 1] += params[j + mp + mq + msp];
      for (size_t i = 0; i < mq; ++i) {
        theta[(j + 1) * ns + i] += params[i + mp] * params[j + mp + mq + msp];
      }
    }
  } else {
    std::copy(params.begin(), params.begin() + mp, phi.begin());
    std::copy(params.begin() + mp, params.begin() + mp + mq, theta.begin());
  }

  return {phiv, thetav};
}

std::tuple<double, py::array_t<double>>
arima_css(const py::array_t<double> yv, const py::array_t<int32_t> armav,
          const py::array_t<double> phiv, const py::array_t<double> thetav) {
  assert(yv.ndim() == 1);
  assert(armav.ndim() == 1);
  assert(phiv.ndim() == 1);
  assert(thetav.ndim() == 1);

  // py::ssize_t to size_t is safe because the size of an array is non-negative
  const size_t n = static_cast<size_t>(yv.size());
  const size_t p = static_cast<size_t>(phiv.size());
  const size_t q = static_cast<size_t>(thetav.size());

  const auto y = make_cspan(yv);
  const auto arma = make_cspan(armav);
  const auto phi = make_cspan(phiv);
  const auto theta = make_cspan(thetav);

  assert(arma.size() == 7);
  assert(arma[0] >= 0 && arma[1] >= 0 && arma[2] >= 0 && arma[3] >= 0 &&
         arma[4] >= 0 && arma[5] >= 0 && arma[6] >= 0);

  const auto d = static_cast<size_t>(arma[5]);
  const auto D = static_cast<size_t>(arma[6]);
  const auto ncond =
      static_cast<size_t>(arma[0] + arma[5] + arma[4] * (arma[2] + arma[6]));
  uint32_t nu = 0;
  double ssq = 0.0;

  py::array_t<double> residv(n);
  const auto resid = make_span(residv);
  if (static_cast<size_t>(ncond) > resid.size()) {
     throw std::logic_error(
       "Internal error: resid length (" + std::to_string(resid.size()) +
       ") must be >= ncond (" + std::to_string(ncond) + ")"
     );
  }
  std::fill_n(resid.begin(), ncond, 0.0);

  std::vector<double> w(y.begin(), y.end());

  for (size_t _ = 0; _ < d; ++_) {
    for (size_t l = n - 1; l > 0; --l) {
      w[l] -= w[l - 1];
    }
  }

  const auto ns = static_cast<size_t>(arma[4]);
  for (size_t _ = 0; _ < D; ++_) {
    for (size_t l = n - 1; l >= ns; --l) {
      w[l] -= w[l - ns];
    }
  }

  for (size_t l = ncond; l < n; ++l) {
    double tmp = w[l];
    for (size_t j = 0; j < p; ++j) {
      tmp -= phi[j] * w[l - j - 1];
    }

    assert(l >= ncond);
    for (size_t j = 0; j < std::min(static_cast<size_t>(l - ncond), q); ++j) {
      if (l - j - 1 < 0) {
        continue;
      }
      tmp -= theta[j] * resid[l - j - 1];
    }

    resid[l] = tmp;
    if (!std::isnan(tmp)) {
      nu++;
      ssq += tmp * tmp;
    }
  }

  return {ssq / nu, residv};
}

std::tuple<double, double, int>
arima_like(const py::array_t<double> yv, const py::array_t<double> phiv,
           const py::array_t<double> thetav, const py::array_t<double> deltav,
           py::array_t<double> av, py::array_t<double> Pv,
           py::array_t<double> Pnewv, uint32_t up, bool use_resid,
           py::array_t<double> rsResidv) {
  // py::ssize_t to size_t is safe because the size of an array is non-negative
  const size_t n = static_cast<size_t>(yv.size());
  const size_t d = static_cast<size_t>(deltav.size());
  const size_t rd = static_cast<size_t>(av.size());
  const size_t p = static_cast<size_t>(phiv.size());
  const size_t q = static_cast<size_t>(thetav.size());

  const auto y = make_cspan(yv);
  const auto phi = make_cspan(phiv);
  const auto theta = make_cspan(thetav);
  const auto delta = make_cspan(deltav);
  const auto a = make_span(av);
  const auto P = make_span(Pv);
  const auto Pnew = make_span(Pnewv);
  const auto rsResid = make_span(rsResidv);

  // asserts for copies at the end
  assert(Pnew.size() >= rd * rd);
  assert(P.size() >= Pnew.size());

  double ssq = 0.0;
  double sumlog = 0.0;

  assert(rd >= d);
  const size_t r = rd - d;
  uint32_t nu = 0;

  // Single thread-local scratch struct (one TLS lookup) avoids per-call heap
  // allocations without enlarging the stack frame.
  thread_local LikeScratch ws;
  ws.anew.resize(rd);
  ws.M.resize(rd);
  if (d > 0) {
    ws.mm.resize(rd * rd);
  }
  double *__restrict anew = ws.anew.data();
  double *__restrict M = ws.M.data();
  double *__restrict mm = ws.mm.data();

  // Hoist sparse index lists for phi, v = [1, theta], and delta (exact 0.0 skipped).
  auto &nz_phi = ws.nz_phi;
  nz_phi.clear();
  for (size_t i = 0; i < p; ++i) {
    if (phi[i] != 0.0) {
      nz_phi.push_back({i, phi[i]});
    }
  }
  auto &nz_v = ws.nz_v;
  nz_v.clear();
  nz_v.push_back({0, 1.0});
  for (size_t i = 0; i < q; ++i) {
    if (theta[i] != 0.0) {
      nz_v.push_back({i + 1, theta[i]});
    }
  }
  auto &nz_delta = ws.nz_delta;
  nz_delta.clear();
  for (size_t i = 0; i < d; ++i) {
    if (delta[i] != 0.0) {
      nz_delta.push_back({i, delta[i]});
    }
  }
  const SparseTerm *__restrict nz_phi_p = nz_phi.data();
  const SparseTerm *__restrict nz_v_p = nz_v.data();
  const SparseTerm *__restrict nz_delta_p = nz_delta.data();
  const size_t n_nz_phi = nz_phi.size();
  const size_t n_nz_v = nz_v.size();
  const size_t n_nz_delta = nz_delta.size();
  double *__restrict a_p = a.data();
  double *__restrict P_p = P.data();
  double *__restrict Pnew_p = Pnew.data();

  double tmp;
  for (size_t l = 0; l < n; ++l) {
    const double a0 = a_p[0];
    for (size_t i = 0; i + 1 < r; ++i) {
      anew[i] = a_p[i + 1];
    }
    anew[r - 1] = 0.0;
    for (size_t k = 0; k < n_nz_phi; ++k) {
      anew[nz_phi_p[k].idx] += nz_phi_p[k].val * a0;
    }

    if (d > 0) {
      for (size_t i = r + 1; i < rd; ++i) {
        anew[i] = a_p[i - 1];
      }
      tmp = a0;
      for (size_t k = 0; k < n_nz_delta; ++k) {
        tmp += nz_delta_p[k].val * a_p[r + nz_delta_p[k].idx];
      }
      anew[r] = tmp;
    }

    if (l > up) {
      if (d == 0) {
        // Preserve exact original IEEE-754 term order, grouping, and signed
        // zeros for d == 0 (column-major j outer / i inner for unit stride):
        // vi*vj + (phi[i]*phi[j])*P[0] + P[i+1+r*(j+1)] + phi[i]*P[j+1] + phi[j]*P[i+1].
        const double p0 = P_p[0];
        for (size_t j = 0; j < r; ++j) {
          const double thj = (j > 0 && j - 1 < q) ? theta[j - 1] : 0.0;
          const bool j_has_phi = (j < p);
          const double phij = j_has_phi ? phi[j] : 0.0;
          const bool j_has_next = (j < r - 1);
          const double pj_next = j_has_next ? P_p[j + 1] : 0.0;
          double *__restrict Pnj = Pnew_p + r * j;
          const double *__restrict Pnext_col =
              j_has_next ? (P_p + r * (j + 1) + 1) : nullptr;
          for (size_t i = 0; i < r; ++i) {
            const double vi =
                (i == 0) ? 1.0 : ((i - 1 < q) ? theta[i - 1] : 0.0);
            tmp = 0.0;
            if (j == 0) {
              tmp = vi;
            } else if (j - 1 < q) {
              tmp = vi * thj;
            }
            if (i < p && j_has_phi) {
              tmp += phi[i] * phij * p0;
            }
            if (i < r - 1 && j_has_next) {
              tmp += Pnext_col[i];
            }
            if (i < p && j_has_next) {
              tmp += phi[i] * pj_next;
            }
            if (j_has_phi && i < r - 1) {
              tmp += phij * P_p[i + 1];
            }
            Pnj[i] = tmp;
          }
        }
      } else {
        // Step 1: mm = T * P, column-by-column (unit stride, exact IEEE-754 order).
        for (size_t j = 0; j < rd; ++j) {
          const double *__restrict Pj = P_p + j * rd;
          double *__restrict mj = mm + j * rd;
          const double p0 = Pj[0];
          for (size_t i = 0; i + 1 < r; ++i) {
            mj[i] = Pj[i + 1];
          }
          mj[r - 1] = 0.0;
          for (size_t k = 0; k < n_nz_phi; ++k) {
            mj[nz_phi_p[k].idx] += nz_phi_p[k].val * p0;
          }
          double sum = p0;
          for (size_t k = 0; k < n_nz_delta; ++k) {
            sum += nz_delta_p[k].val * Pj[r + nz_delta_p[k].idx];
          }
          mj[r] = sum;
          for (size_t i = 1; i < d; ++i) {
            mj[r + i] = Pj[r + i - 1];
          }
        }

        // Step 2: Pnew = mm * T^T, unit stride, exact IEEE-754 order.
        const double *__restrict m0 = mm;
        for (size_t i = 0; i < r; ++i) {
          double *__restrict Pi = Pnew_p + i * rd;
          const bool has_next = (i + 1 < r);
          const double phii = (i < p) ? phi[i] : 0.0;
          if (has_next && phii != 0.0) {
            const double *__restrict mn = mm + (i + 1) * rd;
            for (size_t j = 0; j < rd; ++j) {
              Pi[j] = phii * m0[j] + mn[j];
            }
          } else if (has_next) {
            const double *__restrict mn = mm + (i + 1) * rd;
            for (size_t j = 0; j < rd; ++j) {
              Pi[j] = mn[j];
            }
          } else if (phii != 0.0) {
            for (size_t j = 0; j < rd; ++j) {
              Pi[j] = phii * m0[j];
            }
          } else {
            for (size_t j = 0; j < rd; ++j) {
              Pi[j] = 0.0;
            }
          }
        }

        {
          double *__restrict Pr = Pnew_p + r * rd;
          for (size_t j = 0; j < rd; ++j) {
            Pr[j] = m0[j];
          }
          for (size_t k = 0; k < n_nz_delta; ++k) {
            const double dk = nz_delta_p[k].val;
            const double *__restrict mk = mm + (r + nz_delta_p[k].idx) * rd;
            for (size_t j = 0; j < rd; ++j) {
              Pr[j] += dk * mk[j];
            }
          }
        }

        for (size_t i = 1; i < d; ++i) {
          const double *__restrict ms = mm + (r + i - 1) * rd;
          double *__restrict Pd = Pnew_p + (r + i) * rd;
          for (size_t j = 0; j < rd; ++j) {
            Pd[j] = ms[j];
          }
        }

        // Step 3: sparse Q = v * v^T addition.
        for (size_t ia = 0; ia < n_nz_v; ++ia) {
          const size_t ri = nz_v_p[ia].idx;
          const double vi = nz_v_p[ia].val;
          for (size_t ib = 0; ib < n_nz_v; ++ib) {
            Pnew_p[ri + rd * nz_v_p[ib].idx] += vi * nz_v_p[ib].val;
          }
        }
      }
    }

    if (!std::isnan(y[l])) {
      double resid = y[l] - anew[0];
      for (size_t k = 0; k < n_nz_delta; ++k) {
        resid -= nz_delta_p[k].val * anew[r + nz_delta_p[k].idx];
      }

      for (size_t i = 0; i < rd; ++i) {
        M[i] = Pnew_p[i];
      }
      for (size_t k = 0; k < n_nz_delta; ++k) {
        const double dj = nz_delta_p[k].val;
        const double *__restrict Pcol = Pnew_p + (r + nz_delta_p[k].idx) * rd;
        for (size_t i = 0; i < rd; ++i) {
          M[i] += Pcol[i] * dj;
        }
      }

      double gain = M[0];
      for (size_t k = 0; k < n_nz_delta; ++k) {
        gain += nz_delta_p[k].val * M[r + nz_delta_p[k].idx];
      }

      if (gain < 1e4) {
        nu++;
        if (gain == 0) {
          ssq = std::numeric_limits<double>::infinity();
        } else {
          ssq += resid * resid / gain;
        }
        sumlog += std::log(gain);
      }

      if (use_resid) {
        if (gain == 0) {
          rsResid[l] = std::numeric_limits<double>::infinity();
        } else {
          rsResid[l] = resid / std::sqrt(gain);
        }
      }

      if (gain == 0) {
        for (size_t i = 0; i < rd; ++i) {
          a_p[i] = std::numeric_limits<double>::infinity();
          for (size_t j = 0; j < rd; ++j) {
            Pnew_p[i + j * rd] = std::numeric_limits<double>::infinity();
          }
        }
      } else {
        // Keep exact IEEE-754 evaluation order (including full P update without
        // mirroring) so diffuse cancellation (kappa = 1e6) matches bit-for-bit.
        for (size_t i = 0; i < rd; ++i) {
          a_p[i] = anew[i] + M[i] * resid / gain;
        }
        for (size_t j = 0; j < rd; ++j) {
          const double mj = M[j];
          const double *__restrict Pnj = Pnew_p + j * rd;
          double *__restrict Pj = P_p + j * rd;
          for (size_t i = 0; i < rd; ++i) {
            Pj[i] = Pnj[i] - M[i] * mj / gain;
          }
        }
      }

    } else {
      std::copy_n(anew, rd, a_p);
      std::copy_n(Pnew_p, rd * rd, P_p);
      if (use_resid) {
        rsResid[l] = std::numeric_limits<double>::quiet_NaN();
      }
    }
  }

  return {ssq, sumlog, nu};
}

void inclu2(const std::vector<double> &xnext, std::vector<double> &xrow,
            double ynext, std::span<double> d, std::vector<double> &rbar,
            std::vector<double> &thetab) {
  const size_t np = xnext.size();
  assert(xrow.size() == np);
  assert(thetab.size() == np);

  std::copy(xnext.begin(), xnext.end(), xrow.begin());
  size_t ithisr = 0;

  for (size_t i = 0; i < np; ++i) {
    const double xi = xrow[i];
    if (xi != 0.0) {
      const double di = d[i];
      if (di == 0.0) {
        const double dpi = xi * xi;
        d[i] = dpi;
        const double sbar =
            (dpi == 0.0) ? std::numeric_limits<double>::infinity() : (xi / dpi);
        const double * __restrict xr = xrow.data() + (i + 1);
        double * __restrict rb = rbar.data() + ithisr;
        const size_t len = np - (i + 1);
        for (size_t k = 0; k < len; ++k) {
          rb[k] = sbar * xr[k];
        }
        thetab[i] = sbar * ynext;
        return;
      }

      const double dpi = di + xi * xi;
      d[i] = dpi;

      const double cbar =
          (dpi == 0.0) ? std::numeric_limits<double>::infinity() : (di / dpi);
      const double sbar =
          (dpi == 0.0) ? std::numeric_limits<double>::infinity() : (xi / dpi);

      double * __restrict xr = xrow.data() + (i + 1);
      double * __restrict rb = rbar.data() + ithisr;
      const size_t len = np - (i + 1);
      for (size_t k = 0; k < len; ++k) {
        const double xk = xr[k];
        const double rbthis = rb[k];
        xr[k] = xk - xi * rbthis;
        rb[k] = cbar * rbthis + sbar * xk;
      }
      ithisr += len;

      const double xk = ynext;
      ynext = xk - xi * thetab[i];
      thetab[i] = cbar * thetab[i] + sbar * xk;
    } else {
      ithisr += np - i - 1;
    }
  }
}

void getQ0(const py::array_t<double> phiv, const py::array_t<double> thetav,
           py::array_t<double> resv) {
  assert(thetav.ndim() == 1);
  assert(phiv.ndim() == 1);
  assert(resv.ndim() == 1);

  const auto phi = make_cspan(phiv);
  const auto theta = make_cspan(thetav);
  const auto res = make_span(resv);

  const size_t p = phi.size();
  const size_t q = theta.size();
  const size_t r = std::max(p, q + 1);
  const size_t np = r * (r + 1) / 2;
  const size_t nrbar = np * (np - 1) / 2;

  std::vector<double> V(np);

  {
    size_t ind = 0;

    for (size_t j = 0; j < r; ++j) {
      double vj = 0.0;
      if (j == 0) {
        vj = 1.0;
      } else if (j - 1 < q) {
        vj = theta[j - 1];
      }

      for (size_t i = j; i < r; ++i) {
        double vi = 0.0;
        if (i == 0) {
          vi = 1.0;
        } else if (i - 1 < q) {
          vi = theta[i - 1];
        }
        V[ind++] = vi * vj;
      }
    }
  }

  if (r == 1) {
    if (p == 0) {
      res[0] = 1.0;
    } else {
      res[0] = 1.0 / (1 - phi[0] * phi[0]);
    }
    return;
  }

  if (p > 0) {
    // Sparse Givens elimination (Gardner1980) with thread-local warm buffers.
    // Falls back to the dense path only if non-finite rotation factors occur.
    thread_local Q0Scratch qws;
    auto &thetab = qws.thetab;
    auto &xnext = qws.xnext;
    auto &xrow = qws.xrow;
    auto &rows = qws.rows;
    auto &new_row = qws.new_row;
    auto &x_nz = qws.x_nz;
    auto &x_next_nz = qws.x_next_nz;
    auto &in_x = qws.in_x;

    std::fill_n(res.data(), np, 0.0);
    thetab.assign(np, 0.0);
    xnext.assign(np, 0.0);
    xrow.assign(np, 0.0);
    if (rows.size() < np) {
      rows.resize(np);
    }
    for (size_t i = 0; i < np; ++i) {
      rows[i].clear();
    }
    in_x.assign(np, 0);

    bool need_dense_fallback = false;
    size_t ind = 0;
    py::ssize_t ind1 = -1;

    const size_t npr = np - r;
    const size_t npr1 = npr + 1;
    size_t indj = npr;
    size_t ind2 = npr - 1;
    std::array<uint32_t, 8> act;

    for (size_t j = 0; j < r && !need_dense_fallback; ++j) {
      const double phij = j < p ? phi[j] : 0.0;
      size_t indi = npr1 + j;

      xnext[indj++] = 0.0;

      for (size_t i = j; i < r && !need_dense_fallback; ++i) {
        double ynext = V[ind++];
        const double phii = i < p ? phi[i] : 0.0;
        size_t n_act = 0;

        if (j != r - 1) {
          xnext[indj] = -phii;
          act[n_act++] = static_cast<uint32_t>(indj);
          if (i != r - 1) {
            xnext[indi] -= phij;
            act[n_act++] = static_cast<uint32_t>(indi);
            xnext[++ind1] = -1.0;
            act[n_act++] = static_cast<uint32_t>(ind1);
          }
        }

        xnext[npr] = -phii * phij;
        act[n_act++] = static_cast<uint32_t>(npr);

        if (++ind2 >= np) {
          ind2 = 0;
        }
        xnext[ind2] += 1.0;
        act[n_act++] = static_cast<uint32_t>(ind2);

        x_nz.clear();
        for (size_t k = 0; k < n_act; ++k) {
          const uint32_t idx = act[k];
          if (!in_x[idx] && xnext[idx] != 0.0) {
            in_x[idx] = 1;
            xrow[idx] = xnext[idx];
            x_nz.push_back(idx);
          }
        }
        std::sort(x_nz.begin(), x_nz.end());

        size_t cur = 0;
        while (cur < x_nz.size()) {
          const uint32_t ii = x_nz[cur++];
          const double xi = xrow[ii];
          xrow[ii] = 0.0;
          in_x[ii] = 0;
          if (xi == 0.0) {
            continue;
          }

          const double di = res[ii];
          if (di == 0.0) {
            const double dpi = xi * xi;
            if (dpi == 0.0 || !std::isfinite(dpi)) {
              need_dense_fallback = true;
              break;
            }
            res[ii] = dpi;
            const double sbar = xi / dpi;
            if (!std::isfinite(sbar)) {
              need_dense_fallback = true;
              break;
            }
            auto &row = rows[ii];
            row.clear();
            row.reserve(x_nz.size() - cur);
            for (size_t t = cur; t < x_nz.size(); ++t) {
              const uint32_t col = x_nz[t];
              const double xk = xrow[col];
              xrow[col] = 0.0;
              in_x[col] = 0;
              const double rv = sbar * xk;
              if (rv != 0.0) {
                row.push_back({col, rv});
              }
            }
            thetab[ii] = sbar * ynext;
            break;
          }

          const double dpi = di + xi * xi;
          if (dpi == 0.0 || !std::isfinite(dpi)) {
            need_dense_fallback = true;
            break;
          }
          res[ii] = dpi;
          const double cbar = di / dpi;
          const double sbar = xi / dpi;
          if (!std::isfinite(cbar) || !std::isfinite(sbar)) {
            need_dense_fallback = true;
            break;
          }

          auto &row = rows[ii];
          x_next_nz.clear();
          size_t a_i = 0;
          size_t b_i = cur;
          const size_t a_n = row.size();
          const size_t b_n = x_nz.size();
          new_row.clear();
          new_row.reserve(a_n + (b_n - b_i));

          while (a_i < a_n && b_i < b_n) {
            const uint32_t ca = row[a_i].col;
            const uint32_t cb = x_nz[b_i];
            if (ca < cb) {
              const double rb = row[a_i].val;
              const double nx = -xi * rb;
              const double nr = cbar * rb;
              xrow[ca] = nx;
              if (nx != 0.0) {
                in_x[ca] = 1;
                x_next_nz.push_back(ca);
              } else {
                in_x[ca] = 0;
              }
              if (nr != 0.0) {
                new_row.push_back({ca, nr});
              }
              ++a_i;
            } else if (cb < ca) {
              const double xk = xrow[cb];
              const double nr = sbar * xk;
              if (xk != 0.0) {
                in_x[cb] = 1;
                x_next_nz.push_back(cb);
              } else {
                in_x[cb] = 0;
              }
              if (nr != 0.0) {
                new_row.push_back({cb, nr});
              }
              ++b_i;
            } else {
              const double rb = row[a_i].val;
              const double xk = xrow[ca];
              const double nx = xk - xi * rb;
              const double nr = cbar * rb + sbar * xk;
              xrow[ca] = nx;
              if (nx != 0.0) {
                in_x[ca] = 1;
                x_next_nz.push_back(ca);
              } else {
                in_x[ca] = 0;
              }
              if (nr != 0.0) {
                new_row.push_back({ca, nr});
              }
              ++a_i;
              ++b_i;
            }
          }
          while (a_i < a_n) {
            const uint32_t ca = row[a_i].col;
            const double rb = row[a_i].val;
            const double nx = -xi * rb;
            const double nr = cbar * rb;
            xrow[ca] = nx;
            if (nx != 0.0) {
              in_x[ca] = 1;
              x_next_nz.push_back(ca);
            } else {
              in_x[ca] = 0;
            }
            if (nr != 0.0) {
              new_row.push_back({ca, nr});
            }
            ++a_i;
          }
          while (b_i < b_n) {
            const uint32_t cb = x_nz[b_i];
            const double xk = xrow[cb];
            const double nr = sbar * xk;
            if (xk != 0.0) {
              in_x[cb] = 1;
              x_next_nz.push_back(cb);
            } else {
              in_x[cb] = 0;
            }
            if (nr != 0.0) {
              new_row.push_back({cb, nr});
            }
            ++b_i;
          }
          row.swap(new_row);
          x_nz.swap(x_next_nz);
          cur = 0;

          const double xk = ynext;
          ynext = xk - xi * thetab[ii];
          thetab[ii] = cbar * thetab[ii] + sbar * xk;
        }

        xnext[ind2] = 0.0;
        if (i != r - 1) {
          xnext[indi++] = 0.0;
          xnext[ind1] = 0.0;
        }
      }
    }

    if (need_dense_fallback) {
      std::fill_n(res.data(), np, 0.0);
      std::vector<double> rbar_fb(nrbar, 0.0);
      thetab.assign(np, 0.0);
      xnext.assign(np, 0.0);
      xrow.resize(np);

      ind = 0;
      ind1 = -1;
      indj = npr;
      ind2 = npr - 1;
      for (size_t j = 0; j < r; ++j) {
        const double phij = j < p ? phi[j] : 0.0;
        size_t indi = npr1 + j;
        xnext[indj++] = 0.0;
        for (size_t i = j; i < r; ++i) {
          const double ynext = V[ind++];
          const double phii = i < p ? phi[i] : 0.0;
          if (j != r - 1) {
            xnext[indj] = -phii;
            if (i != r - 1) {
              xnext[indi] -= phij;
              xnext[++ind1] = -1.0;
            }
          }
          xnext[npr] = -phii * phij;
          if (++ind2 >= np) {
            ind2 = 0;
          }
          xnext[ind2] += 1.0;
          inclu2(xnext, xrow, ynext, res, rbar_fb, thetab);
          xnext[ind2] = 0.0;
          if (i != r - 1) {
            xnext[indi++] = 0.0;
            xnext[ind1] = 0.0;
          }
        }
      }

      size_t ithisr = nrbar - 1;
      size_t im = np - 1;
      for (size_t i = 0; i < np; ++i) {
        size_t jm = np - 1;
        double bi = thetab[im];
        for (size_t j = 0; j < i; ++j) {
          bi -= rbar_fb[ithisr--] * res[jm--];
        }
        res[im--] = bi;
      }
    } else {
      // Sparse back-substitution in exact reverse column order.
      for (size_t i = np; i-- > 0;) {
        double bi = thetab[i];
        const auto &row = rows[i];
        for (size_t k = row.size(); k-- > 0;) {
          bi -= row[k].val * res[row[k].col];
        }
        res[i] = bi;
      }
    }

    ind = npr;
    for (size_t i = 0; i < r; ++i) {
      xnext[i] = res[ind++];
    }

    ind = np - 1;
    ind1 = npr - 1;
    for (size_t i = 0; i < npr; ++i) {
      res[ind--] = res[ind1--];
    }
    std::copy(xnext.begin(), xnext.begin() + r, res.begin());
  } else {
    size_t ind = np;
    size_t indn = np;
    for (size_t i = 0; i < r; ++i) {
      for (size_t j = 0; j < i + 1; ++j) {
        --ind;
        res[ind] = V[ind];
        if (j != 0) {
          res[ind] += res[--indn];
        }
      }
    }
  }

  {
    size_t ind = np;

    for (size_t i = r - 1; i > 0; --i) {
      for (size_t j = r - 1; j > i - 1; --j) {
        res[r * i + j] = res[--ind];
      }
    }

    for (size_t i = 0; i < r - 1; ++i) {
      for (size_t j = i + 1; j < r; ++j) {
        res[i + r * j] = res[j + r * i];
      }
    }
  }
}

void getQ0bis(const py::array_t<double> phiv, const py::array_t<double> thetav,
              py::array_t<double> resv) {
  assert(thetav.ndim() == 1);
  assert(phiv.ndim() == 1);
  assert(resv.ndim() == 1);

  const auto phi = make_cspan(phiv);
  const auto theta = make_cspan(thetav);
  const auto res = make_span(resv);

  const Eigen::Index p = phi.size();
  const Eigen::Index q = theta.size();
  const Eigen::Index r = std::max(p, q + 1);
  assert(res.size() == static_cast<size_t>(r * r));

  Eigen::Map<Eigen::MatrixXd> Q0(res.data(), r, r);
  Eigen::VectorXd ttheta(q + 1);
  ttheta(0) = 1.0;
  for (Eigen::Index i = 0; i < q; ++i) {
    ttheta(i + 1) = theta[i];
  }

  for (Eigen::Index i = r - 1; i >= 0; --i) {
    for (Eigen::Index j = r - 1; j >= i; --j) {
      double v = i <= q && j <= q ? ttheta(i) * ttheta(j) : 0.0;
      if (j + 1 < r) {
        v += Q0(i + 1, j + 1);
      }
      Q0(i, j) = Q0(j, i) = v;
    }
  }
  if (p == 0) {
    return;
  }
  Eigen::MatrixXd A2 = Eigen::MatrixXd::Zero(r, q + 1);
  for (Eigen::Index j = 0; j < std::min(r, q + 1); ++j) {
    A2.row(j).head(q + 1 - j) = ttheta.tail(q + 1 - j).transpose();
  }

  Eigen::VectorXd tphi(p + 1);
  tphi(0) = 1.0;
  for (Eigen::Index i = 0; i < p; ++i) {
    tphi(i + 1) = -phi[i];
  }
  Eigen::MatrixXd gam = Eigen::MatrixXd::Zero(p + 1, p + 1);
  for (Eigen::Index i = 0; i <= p; ++i) {
    for (Eigen::Index j = 0; j <= i; ++j) {
      gam(i, j) += tphi(i - j);
    }
    for (Eigen::Index j = 1; j <= p - i; ++j) {
      gam(i, j) += tphi(i + j);
    }
  }
  Eigen::VectorXd u(std::max(p + q, p + 1));
  u.head(p + 1) = gam.partialPivLu().solve(Eigen::VectorXd::Unit(p + 1, 0));
  // an exactly singular system yields non-finite values, propagate them so
  // that the optimizer rejects the parameters instead of aborting the fit
  if (!u.head(p + 1).allFinite()) {
    Q0.setConstant(std::numeric_limits<double>::quiet_NaN());
    return;
  }
  for (Eigen::Index k = p + 1; k < u.size(); ++k) {
    u(k) = 0.0;
    for (Eigen::Index l = 1; l <= p; ++l) {
      u(k) += phi[l - 1] * u(k - l);
    }
  }

  Eigen::MatrixXd toep(p + q, p + q);
  for (Eigen::Index i = 0; i < p + q; ++i) {
    for (Eigen::Index j = 0; j < p + q; ++j) {
      toep(i, j) = u(std::abs(i - j));
    }
  }
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(p, p + q);
  for (Eigen::Index k = 0; k < p; ++k) {
    A.row(k).segment(k, q + 1) = ttheta.transpose();
  }
  Eigen::MatrixXd A1 = Eigen::MatrixXd::Zero(r, p);
  for (Eigen::Index i = 0; i < p; ++i) {
    for (Eigen::Index k = 0; k < p - i; ++k) {
      A1(i, k) = phi[i + k];
    }
  }
  const Eigen::MatrixXd SX = A * toep * A.transpose();
  Q0.noalias() += A1 * SX * A1.transpose();
  if (q == 0) {
    return;
  }

  Eigen::VectorXd rrz(q);
  for (Eigen::Index i = 0; i < q; ++i) {
    double v = ttheta(i);
    for (Eigen::Index j = std::max<Eigen::Index>(0, i - p); j < i; ++j) {
      v -= rrz(j) * tphi(i - j);
    }
    rrz(i) = v;
  }
  Eigen::MatrixXd SXZ = Eigen::MatrixXd::Zero(p, q + 1);
  for (Eigen::Index k = 0; k < p; ++k) {
    for (Eigen::Index L = k + 1; L <= q; ++L) {
      SXZ(k, L) = rrz(L - k - 1);
    }
  }
  const Eigen::MatrixXd M = A1 * (SXZ * A2.transpose());
  Q0 += M + M.transpose();
}

py::array_t<double> arima_gradtrans(const py::array_t<double> xv,
                                    const py::array_t<int32_t> armav) {
  assert(xv.ndim() == 1);
  assert(armav.ndim() == 1);

  constexpr double eps = 1e-3;
  const auto arma = make_cspan(armav);
  const auto x = make_cspan(xv);
  const size_t n = x.size();

  assert(arma.size() == 7);
  assert(arma[0] >= 0 && arma[1] >= 0 && arma[2] >= 0 && arma[3] >= 0 &&
         arma[4] >= 0 && arma[5] >= 0 && arma[6] >= 0);

  const auto mp = static_cast<size_t>(arma[0]);
  const auto mq = static_cast<size_t>(arma[1]);
  const auto msp = static_cast<size_t>(arma[2]);

  std::array<double, 100> w1;
  std::array<double, 100> w2;
  std::array<double, 100> w3;
  assert(mp < 100);

  py::array_t<double> outv({n, n});
  const auto out = make_span(outv);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) {
      out[i * n + j] = (i == j) ? 1.0 : 0.0;
    }
  }

  if (mp > 0) {
    std::copy(x.begin(), x.begin() + mp, w1.begin());
    partrans(mp, w1, w2);

    for (size_t i = 0; i < mp; ++i) {
      w1[i] += eps;
      partrans(mp, w1, w3);

      for (size_t j = 0; j < mp; ++j) {
        out[n * i + j] = (w3[j] - w2[j]) / eps;
      }
      w1[i] -= eps;
    }
  }

  if (msp > 0) {
    const size_t v = mp + mq;
    std::copy(x.begin() + v, x.begin() + v + msp, w1.begin());
    partrans(msp, w1, w2);

    for (size_t i = 0; i < msp; ++i) {
      w1[i] += eps;
      partrans(msp, w1, w3);

      for (size_t j = 0; j < msp; ++j) {
        out[n * (i + v) + j + v] = (w3[j] - w2[j]) / eps;
      }
      w1[i] -= eps;
    }
  }

  return outv;
}

py::array_t<double> arima_undopars(const py::array_t<double> xv,
                                   const py::array_t<int32_t> armav) {
  assert(xv.ndim() == 1);
  assert(armav.ndim() == 1);

  const auto x = make_cspan(xv);
  const auto arma = make_cspan(armav);

  assert(arma.size() == 7);
  assert(arma[0] >= 0 && arma[1] >= 0 && arma[2] >= 0 && arma[3] >= 0 &&
         arma[4] >= 0 && arma[5] >= 0 && arma[6] >= 0);

  const int32_t mp = arma[0];
  const int32_t mq = arma[1];
  const int32_t msp = arma[2];

  py::array_t<double> outv(xv.size());
  const auto out = make_span(outv);

  std::copy(x.begin(), x.end(), out.begin());

  if (mp > 0) {
    partrans(mp, x, out);
  }

  const size_t v = mp + mq;

  if (msp > 0) {
    partrans(msp, x.subspan(v), out.subspan(v));
  }

  return outv;
}

void invpartrans(const uint32_t p, const py::array_t<double> phiv,
                 py::array_t<double> outv) {
  assert(phiv.ndim() == 1);
  assert(outv.ndim() == 1);
  assert(p <= phiv.size());
  assert(p <= outv.size());

  const auto phi = make_cspan(phiv);
  const auto out = make_span(outv);

  std::copy(phi.begin(), phi.begin() + p, out.begin());

  std::vector<double> work(phi.begin(), phi.begin() + p);
  for (size_t j = p - 1; j > 0; --j) {
    const double a = out[j];
    for (size_t k = 0; k < j; ++k) {
      work[k] = (out[k] + a * out[j - k - 1]) / (1 - a * a);
    }
    std::copy(work.begin(), work.begin() + j, out.begin());
  }

  for (size_t j = 0; j < p; ++j) {
    out[j] = std::atanh(out[j]);
  }
}

void init(py::module_ &m) {
  py::module_ arima = m.def_submodule("arima");
  arima.def("arima_css", &arima_css);
  arima.def("arima_like", &arima_like);
  arima.def("getQ0", &getQ0);
  arima.def("getQ0bis", &getQ0bis);
  arima.def("arima_gradtrans", &arima_gradtrans);
  arima.def("arima_undopars", &arima_undopars);
  arima.def("invpartrans", &invpartrans);
  arima.def("arima_transpar", &arima_transpar);
}
} // namespace arima
