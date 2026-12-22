"""Tests of breads.fit.fit_linear_sparse: same results as fitfm (fast unbounded path) up to the rounding errors."""
import numpy as np
import pytest
from scipy import sparse

from breads.fit import fitfm, fit_linear_sparse


def _problem(seed=0, n_data=3000, n_par=120, density=0.05, zero_cols=(3, 50)):
    rng = np.random.default_rng(seed)
    M = sparse.random(n_data, n_par, density=density, random_state=seed, format="csr")
    M = M.tolil()
    for j in zero_cols:
        M[:, j] = 0
    M = M.tocsr()
    phi = rng.normal(size=n_par)
    s = 0.5 + rng.random(n_data)
    d = M @ phi + s * rng.normal(size=n_data)
    d_reg = rng.normal(size=n_par)
    s_reg = np.full(n_par, 3.0)
    s_reg[::7] = np.nan  # no prior on some parameters
    return d, M, s, d_reg, s_reg


@pytest.mark.parametrize("regularized", [False, True])
@pytest.mark.parametrize("scale_noise", [False, True])
@pytest.mark.parametrize("as_sparse", [False, True])
def test_fit_linear_sparse_matches_fitfm(regularized, scale_noise, as_sparse):
    d, M, s, d_reg, s_reg = _problem()
    if not as_sparse:
        M = M.toarray()
    if regularized:
        fm = lambda nonlin_paras, dataobj: (d, M, s, {"regularization": (d_reg, s_reg)})
        kw = dict(d_reg=d_reg, s_reg=s_reg)
    else:
        fm = lambda nonlin_paras, dataobj: (d, M, s)
        kw = {}
    ref = fitfm([], None, fm, {}, scale_noise=scale_noise, return_covariance=True)
    out = fit_linear_sparse(d, M, s, scale_noise=scale_noise, return_covariance=True, **kw)
    np.testing.assert_allclose(out[0], ref[0], rtol=1e-9)  # log_prob
    np.testing.assert_allclose(out[1], ref[1], rtol=1e-9)  # rchi2
    np.testing.assert_array_equal(np.isfinite(out[2]), np.isfinite(ref[2]))
    assert np.sum(~np.isfinite(ref[2])) == 2  # the zero columns
    fin = np.isfinite(ref[2])
    np.testing.assert_allclose(out[2][fin], ref[2][fin], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(out[3][fin], ref[3][fin], rtol=1e-9)
    np.testing.assert_allclose(out[4][np.ix_(fin, fin)], ref[4][np.ix_(fin, fin)], rtol=1e-8, atol=1e-14)
    # without the full covariance: same parameters and errors
    out2 = fit_linear_sparse(d, M, s, scale_noise=scale_noise, **kw)
    assert len(out2) == 4
    np.testing.assert_array_equal(out2[3], out[3])


def test_fit_linear_sparse_fallback_rank_deficient():
    """A rank deficient problem (two identical columns, no prior) falls back to fitfm (lsq_linear): same outputs."""
    d, M, s, _, _ = _problem(zero_cols=())
    M = M.tolil()
    M[:, 1] = M[:, 0]
    M = M.tocsr()
    fm = lambda nonlin_paras, dataobj: (d, M, s)
    ref = fitfm([], None, fm, {}, scale_noise=False)
    out = fit_linear_sparse(d, M, s, scale_noise=False)
    for a, b in zip(out, ref):
        np.testing.assert_array_equal(a, b)
