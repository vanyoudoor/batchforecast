"""Equivalence and safety checks for the optimized C++ ARIMA kernel routines."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from batchforecast_models.arima import AutoARIMA, fit_and_forecast
from batchforecast_models.arima._kernel import arima as _arima_mod
from batchforecast_models.arima._kernel._lib import arima as _lib_arima


def _ref_getQ0_dense(phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Reference dense Gardner1980 implementation (matching original arima.cpp)."""
    p = len(phi)
    q = len(theta)
    r = max(p, q + 1)
    res = np.zeros(r * r, dtype=np.float64)
    if r == 1:
        res[0] = 1.0 if p == 0 else 1.0 / (1.0 - phi[0] * phi[0])
        return res

    np_ = r * (r + 1) // 2
    nrbar = np_ * (np_ - 1) // 2
    V = np.zeros(np_, dtype=np.float64)
    ind = 0
    for j in range(r):
        vj = 1.0 if j == 0 else (theta[j - 1] if j - 1 < q else 0.0)
        for i in range(j, r):
            vi = 1.0 if i == 0 else (theta[i - 1] if i - 1 < q else 0.0)
            V[ind] = vi * vj
            ind += 1

    if p > 0:
        rbar = np.zeros(nrbar, dtype=np.float64)
        thetab = np.zeros(np_, dtype=np.float64)
        xnext = np.zeros(np_, dtype=np.float64)
        ind = 0
        ind1 = -1
        npr = np_ - r
        npr1 = npr + 1
        indj = npr
        ind2 = npr - 1
        for j in range(r):
            phij = phi[j] if j < p else 0.0
            indi = npr1 + j
            xnext[indj] = 0.0
            indj += 1
            for i in range(j, r):
                ynext = V[ind]
                ind += 1
                phii = phi[i] if i < p else 0.0
                if j != r - 1:
                    xnext[indj] = -phii
                    if i != r - 1:
                        xnext[indi] -= phij
                        ind1 += 1
                        xnext[ind1] = -1.0
                xnext[npr] = -phii * phij
                ind2 += 1
                if ind2 >= np_:
                    ind2 = 0
                xnext[ind2] += 1.0

                xrow = xnext.copy()
                ithisr = 0
                for ii in range(np_):
                    xi = xrow[ii]
                    if xi != 0.0:
                        di = res[ii]
                        dpi = di + xi * xi
                        res[ii] = dpi
                        cbar = np.inf if dpi == 0.0 else di / dpi
                        sbar = np.inf if dpi == 0.0 else xi / dpi
                        for k in range(ii + 1, np_):
                            xk = xrow[k]
                            rb = rbar[ithisr]
                            xrow[k] = xk - xi * rb
                            rbar[ithisr] = cbar * rb + sbar * xk
                            ithisr += 1
                        xk = ynext
                        ynext = xk - xi * thetab[ii]
                        thetab[ii] = cbar * thetab[ii] + sbar * xk
                        if di == 0.0:
                            break
                    else:
                        ithisr += np_ - ii - 1

                xnext[ind2] = 0.0
                if i != r - 1:
                    xnext[indi] = 0.0
                    indi += 1
                    xnext[ind1] = 0.0

        ithisr = nrbar - 1
        im = np_ - 1
        for i in range(np_):
            jm = np_ - 1
            bi = thetab[im]
            for _ in range(i):
                bi -= rbar[ithisr] * res[jm]
                ithisr -= 1
                jm -= 1
            res[im] = bi
            im -= 1

        tail = res[npr : npr + r].copy()
        ind = np_ - 1
        ind1 = npr - 1
        for _ in range(npr):
            res[ind] = res[ind1]
            ind -= 1
            ind1 -= 1
        res[:r] = tail
    else:
        ind = np_
        indn = np_
        for i in range(r):
            for j in range(i + 1):
                ind -= 1
                res[ind] = V[ind]
                if j != 0:
                    indn -= 1
                    res[ind] += res[indn]

    ind = np_
    for i in range(r - 1, 0, -1):
        for j in range(r - 1, i - 1, -1):
            ind -= 1
            res[r * i + j] = res[ind]
    for i in range(r - 1):
        for j in range(i + 1, r):
            res[i + r * j] = res[j + r * i]
    return res


def _ref_arima_like(
    y: np.ndarray,
    phi: np.ndarray,
    theta: np.ndarray,
    delta: np.ndarray,
    a_init: np.ndarray,
    P_init: np.ndarray,
    Pn_init: np.ndarray,
    up: int,
    use_resid: bool,
):
    """Reference Kalman filter matching original cpp/arima.cpp."""
    n = len(y)
    d = len(delta)
    rd = len(a_init)
    p = len(phi)
    q = len(theta)
    r = rd - d

    a = a_init.copy()
    P = P_init.copy()
    Pnew = Pn_init.copy()
    rs_resid = np.empty(n, dtype=np.float64) if use_resid else np.empty(0, dtype=np.float64)
    ssq = 0.0
    sumlog = 0.0
    nu = 0

    for l in range(n):
        anew = np.zeros(rd, dtype=np.float64)
        for i in range(r):
            tmp = a[i + 1] if i < r - 1 else 0.0
            if i < p:
                tmp += phi[i] * a[0]
            anew[i] = tmp
        if d > 0:
            for i in range(r + 1, rd):
                anew[i] = a[i - 1]
            tmp = a[0]
            for i in range(d):
                tmp += delta[i] * a[r + i]
            anew[r] = tmp

        if l > up:
            if d == 0:
                for i in range(r):
                    vi = 1.0 if i == 0 else (theta[i - 1] if i - 1 < q else 0.0)
                    for j in range(r):
                        tmp = vi if j == 0 else (vi * theta[j - 1] if j - 1 < q else 0.0)
                        if i < p and j < p:
                            tmp += phi[i] * phi[j] * P[0]
                        if i < r - 1 and j < r - 1:
                            tmp += P[i + 1 + r * (j + 1)]
                        if i < p and j < r - 1:
                            tmp += phi[i] * P[j + 1]
                        if j < p and i < r - 1:
                            tmp += phi[j] * P[i + 1]
                        Pnew[i + r * j] = tmp
            else:
                mm = np.zeros(rd * rd, dtype=np.float64)
                for i in range(r):
                    for j in range(rd):
                        tmp = 0.0
                        if i < p:
                            tmp += phi[i] * P[rd * j]
                        if i < r - 1:
                            tmp += P[i + 1 + rd * j]
                        mm[i + rd * j] = tmp
                for j in range(rd):
                    tmp = P[rd * j]
                    for k in range(d):
                        tmp += delta[k] * P[r + k + rd * j]
                    mm[r + rd * j] = tmp
                for i in range(1, d):
                    for j in range(rd):
                        mm[r + i + rd * j] = P[r + i - 1 + rd * j]

                for i in range(r):
                    for j in range(rd):
                        tmp = 0.0
                        if i < p:
                            tmp += phi[i] * mm[j]
                        if i < r - 1:
                            tmp += mm[rd * (i + 1) + j]
                        Pnew[j + rd * i] = tmp
                for j in range(rd):
                    tmp = mm[j]
                    for k in range(d):
                        tmp += delta[k] * mm[rd * (r + k) + j]
                    Pnew[rd * r + j] = tmp
                for i in range(1, d):
                    for j in range(rd):
                        Pnew[rd * (r + i) + j] = mm[rd * (r + i - 1) + j]
                for i in range(q + 1):
                    vi = 1.0 if i == 0 else theta[i - 1]
                    for j in range(q + 1):
                        Pnew[i + rd * j] += vi if j == 0 else vi * theta[j - 1]

        if not np.isnan(y[l]):
            resid = y[l] - anew[0]
            for i in range(d):
                resid -= delta[i] * anew[r + i]
            M = np.zeros(rd, dtype=np.float64)
            for i in range(rd):
                tmp = Pnew[i]
                for j in range(d):
                    tmp += Pnew[i + (r + j) * rd] * delta[j]
                M[i] = tmp
            gain = M[0]
            for j in range(d):
                gain += delta[j] * M[r + j]

            if gain < 1e4:
                nu += 1
                ssq = np.inf if gain == 0.0 else ssq + resid * resid / gain
                sumlog += np.log(gain)
            if use_resid:
                rs_resid[l] = np.inf if gain == 0.0 else resid / np.sqrt(gain)

            if gain == 0.0:
                a[:] = np.inf
                Pnew[:] = np.inf
            else:
                for i in range(rd):
                    a[i] = anew[i] + M[i] * resid / gain
                    for j in range(rd):
                        P[i + j * rd] = Pnew[i + j * rd] - M[i] * M[j] / gain
        else:
            a[:] = anew
            P[:] = Pnew
            if use_resid:
                rs_resid[l] = np.nan

    return ssq, sumlog, nu, a, P, Pnew, rs_resid


@pytest.mark.parametrize(
    "phi,theta",
    [
        (np.array([0.5]), np.array([])),  # r=1, p=1
        (np.array([]), np.array([])),  # r=1, p=0
        (np.array([]), np.array([-0.4, 0.2])),  # p=0, q=2
        (np.array([0.57, 0.17]), np.array([-0.96])),  # dense non-seasonal
        (
            np.array([0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0.15, 0.03]),
            np.array([-0.3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -0.5, 0.15]),
        ),  # sparse seasonal m=12
    ],
)
def test_sparse_getQ0_matches_dense_reference_exactly(phi, theta):
    phi = np.asarray(phi, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    r = max(len(phi), len(theta) + 1)
    actual = np.zeros(r * r, dtype=np.float64)
    _lib_arima.getQ0(phi, theta, actual)
    expected = _ref_getQ0_dense(phi, theta)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "phi,theta,delta,use_resid,with_nan",
    [
        (np.array([0.5, -0.2]), np.array([0.3]), np.array([]), False, False),
        (np.array([0.57, 0.17]), np.array([-0.96]), np.array([1.0]), True, True),
        (
            np.array([0.2, 0.0, 0.0, -0.15]),
            np.array([-0.3, 0.0, 0.0, -0.5]),
            np.array([1.0, 0.0, 0.0, 1.0, -1.0]),
            True,
            False,
        ),
    ],
)
def test_arima_like_matches_reference_exact_state(phi, theta, delta, use_resid, with_nan):
    rng = np.random.default_rng(7)
    y = rng.normal(size=24).astype(np.float64)
    if with_nan:
        y[5] = np.nan
        y[14] = np.nan

    r = max(len(phi), len(theta) + 1)
    d = len(delta)
    rd = r + d
    q0 = np.zeros(r * r, dtype=np.float64)
    _lib_arima.getQ0(phi, theta, q0)

    a0 = np.zeros(rd, dtype=np.float64)
    P0 = np.zeros(rd * rd, dtype=np.float64)
    Pn0 = np.zeros(rd * rd, dtype=np.float64)
    Pn_2d = Pn0.reshape(rd, rd)
    Pn_2d[:r, :r] = q0.reshape(r, r)
    for i in range(d):
        Pn_2d[r + i, r + i] = 1e6

    a_act = a0.copy()
    P_act = P0.copy()
    Pn_act = Pn0.copy()
    resid_act = np.empty(len(y), dtype=np.float64) if use_resid else np.empty(0, dtype=np.float64)
    ssq_a, sl_a, nu_a = _lib_arima.arima_like(
        y, phi, theta, delta, a_act, P_act, Pn_act, 0, use_resid, resid_act
    )
    ssq_e, sl_e, nu_e, a_exp, P_exp, Pn_exp, resid_exp = _ref_arima_like(
        y, phi, theta, delta, a0, P0, Pn0, 0, use_resid
    )

    assert ssq_a == ssq_e
    assert sl_a == sl_e
    assert nu_a == nu_e
    np.testing.assert_array_equal(a_act, a_exp)
    np.testing.assert_array_equal(P_act, P_exp)
    np.testing.assert_array_equal(Pn_act, Pn_exp)
    if use_resid:
        np.testing.assert_array_equal(resid_act, resid_exp)


def test_thread_local_scratch_is_isolated_across_threads():
    rng = np.random.default_rng(2026)
    t = np.arange(72)
    series_list = [
        20.0 + 0.2 * t + np.array([4.0, -1.0, -2.0, -1.0])[t % 4] + rng.normal(scale=0.8, size=len(t))
        for _ in range(4)
    ]
    spec = AutoARIMA(season_length=4)
    serial = [fit_and_forecast(s, spec, h=4, levels=[80]) for s in series_list]

    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(pool.map(lambda s: fit_and_forecast(s, spec, h=4, levels=[80]), series_list))

    for s_res, p_res in zip(serial, parallel):
        assert p_res.model == s_res.model
        assert p_res.order == s_res.order
        assert p_res.aicc == s_res.aicc
        np.testing.assert_array_equal(p_res.mean, s_res.mean)
        np.testing.assert_array_equal(p_res.lower[80], s_res.lower[80])
        np.testing.assert_array_equal(p_res.upper[80], s_res.upper[80])


@pytest.mark.parametrize(
    "order,seasonal,ssinit_arg,expected_ssinit,expect_q0,expect_q0bis",
    [
        # Normal Gardner1980 (r=2 <= 30)
        ((1, 0, 1), {"order": (0, 0, 0), "period": 1}, "Gardner1980", "Gardner1980", True, False),
        # Explicit Rossignol2011 with small r (r=2 <= 30)
        ((1, 0, 1), {"order": (0, 0, 0), "period": 1}, "Rossignol2011", "Rossignol2011", False, True),
        # Boundary AR side (r=30 stays Gardner1980)
        ((0, 0, 0), {"order": (1, 0, 0), "period": 30}, "Gardner1980", "Gardner1980", True, False),
        # Auto-switch AR side (r=31 > 30 switches to Rossignol2011)
        ((0, 0, 0), {"order": (1, 0, 0), "period": 31}, "Gardner1980", "Rossignol2011", False, True),
        # Boundary MA side (r=29+1=30 stays Gardner1980)
        ((0, 0, 0), {"order": (0, 0, 1), "period": 29}, "Gardner1980", "Gardner1980", True, False),
        # Auto-switch MA side (r=30+1=31 > 30 switches to Rossignol2011)
        ((0, 0, 0), {"order": (0, 0, 1), "period": 30}, "Gardner1980", "Rossignol2011", False, True),
    ],
)
def test_ssinit_dispatch_boundaries(
    monkeypatch, order, seasonal, ssinit_arg, expected_ssinit, expect_q0, expect_q0bis
):
    calls: Counter[str] = Counter()
    for key in ("getQ0", "getQ0bis"):
        orig_fn = getattr(_arima_mod._arima, key)

        def _traced(*args, _fn=orig_fn, _key=key):
            calls[_key] += 1
            return _fn(*args)

        monkeypatch.setattr(_arima_mod._arima, key, _traced)

    x = np.random.default_rng(37).normal(size=125)
    model = _arima_mod.arima(
        x,
        order=order,
        seasonal=seasonal,
        include_mean=False,
        method="ML",
        SSinit=ssinit_arg,
    )
    assert model["SSinit"] == expected_ssinit
    assert (calls["getQ0"] > 0) is expect_q0
    assert (calls["getQ0bis"] > 0) is expect_q0bis
    # Ensure upARIMA (not just make_arima's 2 calls) used the resolved routine
    if expected_ssinit == "Rossignol2011":
        assert calls["getQ0"] == 0
        assert calls["getQ0bis"] > 2
    else:
        assert calls["getQ0bis"] == 0
        assert calls["getQ0"] > 2


@pytest.mark.parametrize("kind", ["strided", "reversed", "fortran_row"])
@pytest.mark.parametrize("include_mean,use_xreg", [(False, False), (True, False), (False, True)])
def test_non_contiguous_input_matches_contiguous_ml(kind, include_mean, use_xreg):
    rng = np.random.default_rng(123)
    if kind == "strided":
        base = rng.normal(size=160)
        x = base[::2]
    elif kind == "reversed":
        base = rng.normal(size=80)
        x = base[::-1]
    else:
        base = np.asfortranarray(rng.normal(size=(4, 80)))
        x = base[1, :]

    assert not x.flags.c_contiguous
    x_orig = x.copy()
    x_contig = np.ascontiguousarray(x)
    xreg = rng.normal(size=(len(x), 1)) if use_xreg else None

    m_nc = _arima_mod.arima(
        x, order=(1, 0, 1), xreg=xreg, include_mean=include_mean, method="ML"
    )
    m_c = _arima_mod.arima(
        x_contig, order=(1, 0, 1), xreg=xreg, include_mean=include_mean, method="ML"
    )

    np.testing.assert_array_equal(x, x_orig)
    assert m_nc["loglik"] == m_c["loglik"]
    assert m_nc["aic"] == m_c["aic"]
    assert m_nc["sigma2"] == m_c["sigma2"]
    assert list(m_nc["coef"].keys()) == list(m_c["coef"].keys())
    for k in m_c["coef"]:
        assert m_nc["coef"][k] == m_c["coef"][k]
    np.testing.assert_array_equal(m_nc["residuals"], m_c["residuals"])


@pytest.mark.parametrize("with_nan", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("seed,r,p,q", [(60, 16, 12, 15), (220, 8, 8, 7), (420, 28, 9, 27)])
def test_arima_like_d0_exact_accumulation_order(seed, r, p, q, sparse, with_nan):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-0.8 / r, 0.8 / r, p)
    theta = rng.uniform(-0.7, 0.7, q)
    if sparse:
        phi[rng.random(p) < 0.77] = 0.0
        theta[rng.random(q) < 0.77] = 0.0
    delta = np.array([], dtype=np.float64)

    q0 = np.zeros(r * r, dtype=np.float64)
    _lib_arima.getQ0(phi, theta, q0)
    a0 = np.zeros(r, dtype=np.float64)
    P0 = np.zeros(r * r, dtype=np.float64)
    Pn0 = q0.copy()

    y = rng.normal(size=25).astype(np.float64)
    if with_nan:
        y[4:7] = np.nan

    a_act = a0.copy()
    P_act = P0.copy()
    Pn_act = Pn0.copy()
    resid_act = np.empty(len(y), dtype=np.float64)
    ssq_a, sl_a, nu_a = _lib_arima.arima_like(
        y, phi, theta, delta, a_act, P_act, Pn_act, 0, True, resid_act
    )
    ssq_e, sl_e, nu_e, a_exp, P_exp, Pn_exp, resid_exp = _ref_arima_like(
        y, phi, theta, delta, a0, P0, Pn0, 0, True
    )

    assert ssq_a == ssq_e
    assert sl_a == sl_e
    assert nu_a == nu_e
    np.testing.assert_array_equal(a_act, a_exp)
    np.testing.assert_array_equal(P_act, P_exp)
    np.testing.assert_array_equal(Pn_act, Pn_exp)
    np.testing.assert_array_equal(resid_act, resid_exp)
