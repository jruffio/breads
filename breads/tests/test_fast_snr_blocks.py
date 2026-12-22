"""Tests of the faster S/N map computation (2026-12-22) on a small synthetic data object:
- the cache of hc_atmgrid_splinefm_jwst_ifu_cal (use_cache=True) gives the same outputs, to the last bit, as without it;
- the block solver of fitfm (fit_arrow) gives the same results as the dense normal equations of fitfm.
These tests do not require the [jwst] optional dependencies."""
import sys

import numpy as np
import pytest
from scipy import sparse
from scipy.interpolate import interp1d, RegularGridInterpolator

import breads.fm.hc_atmgrid_splinefm_jwst_ifu_cal  # noqa: F401
from breads.jwst_tools.spline1d import Spline1D

fm_module = sys.modules["breads.fm.hc_atmgrid_splinefm_jwst_ifu_cal"]  # breads.fm exports the function of that name
hc_fm = fm_module.hc_atmgrid_splinefm_jwst_ifu_cal


class _FakeCube:
    """Minimal stand-in for a JWST IFU data object: what hc_atmgrid_splinefm_jwst_ifu_cal uses."""

    def __init__(self, seed=0, ny=40, nx=400):
        rng = np.random.default_rng(seed)
        self.ifu_name = "nirspec"
        self.bary_RV = 3.0
        self.breads_header = {"DATAUNIT": "MJy/sr", "WBPSFWV0": 4.0}
        cols = np.arange(nx)[None, :]
        rows = np.arange(ny)[:, None]
        self.wavelengths = (3.0 + 2.0 * cols / nx + 0.002 * rows + 0 * rows).astype(np.float32)
        self.x = -1.0 + 2.0 * ((cols * 7) % nx) / nx + 0.01 * np.sin(rows) + 0 * cols  # pixels of a row spread on the sky
        self.y = -0.4 + 0.8 * rows / ny + 0.002 * cols / nx
        self.wavelengths[:, :7] = np.nan  # gaps
        self.x[:, 7:10] = np.nan
        self.area2d = np.full((ny, nx), 2e-13, dtype=np.float32)
        self.star_func = interp1d(np.linspace(2.5, 5.5, 300), 1 + 0.1 * rng.standard_normal(300), bounds_error=False,
                                  fill_value=np.nan)
        star = self.star_func(self.wavelengths)
        speckles = 1e3 * (1 + 0.3 * np.cos(3 * self.wavelengths + rows / 5))
        self.noise = (10 + rng.uniform(0, 5, (ny, nx))).astype(np.float32)
        self.data = (speckles * star + self.noise * rng.standard_normal((ny, nx))).astype(np.float32)
        self.bad_pixels = np.ones((ny, nx), dtype=np.float32)
        self.bad_pixels[rng.uniform(size=(ny, nx)) < 0.05] = np.nan

    def webbpsf_interp(self, dx, dy):
        return np.exp(-0.5 * (dx ** 2 + dy ** 2) / 0.08 ** 2)


def _fm_paras(cube, n_KL=4, regularization=True, nodes=None):
    rng = np.random.default_rng(1)
    atm_wvs = np.linspace(2.8, 5.3, 4000)
    spectra = 1e-15 * (1 + 0.3 * rng.standard_normal((2, atm_wvs.size)))
    atm_grid = RegularGridInterpolator([np.array([1.0, 2.0])], spectra, method="linear", bounds_error=False,
                                       fill_value=np.nan)
    if nodes is None:
        nodes = Spline1D(np.linspace(3.0, 5.1, 12), basis="catmull_rom")
    KLs = None
    if n_KL:
        KL_wvs = np.linspace(2.9, 5.2, 200)
        KLs = [interp1d(KL_wvs, np.sin((k + 1) * 3 * KL_wvs), bounds_error=False, fill_value=0.0, kind="cubic")
               for k in range(n_KL)]
    n_par = Spline1D.coerce(nodes, wavelengths=cube.wavelengths).n_params
    reg_mean = 1e3 * np.ones((cube.data.shape[0], n_par))
    reg_std = 3e2 * np.ones((cube.data.shape[0], n_par))
    return {"atm_grid": atm_grid, "atm_grid_wvs": atm_wvs, "star_func": cube.star_func, "radius_as": 0.2,
            "badpixfraction": 0.5, "nodes": nodes, "fix_parameters": [1.5, 0.0, None, None, None],
            "wvs_KLs_f": KLs, "regularization": "user" if regularization else None,
            "reg_mean_map": reg_mean, "reg_std_map": reg_std, "stellar_features0": None, "use_stpsf": True,
            "fix_fitting_region_around_xy": None}


def _assert_same_fm_outputs(a, b):
    """Same forward model outputs, to the last bit."""
    assert len(a) == len(b)
    for x, y in zip(a[:3], b[:3]):
        assert sparse.issparse(x) == sparse.issparse(y)
        if sparse.issparse(x):
            assert x.shape == y.shape and x.dtype == y.dtype
            assert x.indices.dtype == y.indices.dtype and x.indptr.dtype == y.indptr.dtype
            assert np.array_equal(x.indptr, y.indptr) and np.array_equal(x.indices, y.indices)
            assert np.array_equal(x.data, y.data)
        else:
            assert x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True)
    assert set(a[3].keys()) == set(b[3].keys())
    for key in a[3]:
        va = a[3][key] if isinstance(a[3][key], tuple) else (a[3][key],)
        vb = b[3][key] if isinstance(b[3][key], tuple) else (b[3][key],)
        for x, y in zip(va, vb):
            x, y = np.asarray(x), np.asarray(y)
            assert x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True), key


_POINTS = [(rv, y, x) for rv in [0.0, 25.0] for y in [-0.5, -0.2, 0.0, 0.15, 0.6] for x in [-1.3, -0.6, 0.0, 0.4, 0.9]]


@pytest.mark.parametrize("n_KL,regularization", [(4, True), (0, True), (4, False)])
def test_fm_cache_identical(n_KL, regularization):
    cube = _FakeCube()
    paras = _fm_paras(cube, n_KL=n_KL, regularization=regularization)
    fm_module._FM_CACHE.__init__()
    n_fitted = 0
    for point in _POINTS + _POINTS[::-1]:  # second pass: values from the cache
        out_cache = hc_fm(point, cube, **paras, use_cache=True)
        out_nocache = hc_fm(point, cube, **paras, use_cache=False)
        out_full = hc_fm(point, cube, **paras, local_selection=False)
        _assert_same_fm_outputs(out_cache, out_nocache)
        _assert_same_fm_outputs(out_cache, out_full)
        n_fitted += np.size(out_cache[0]) > 0
    assert n_fitted > 10
    assert len(fm_module._FM_CACHE.rows) > 0


def test_fm_cache_invalidation(monkeypatch):
    cube = _FakeCube()
    paras = _fm_paras(cube)
    point = (0.0, 0.0, 0.0)
    fm_module._FM_CACHE.__init__()
    hc_fm(point, cube, **paras)
    # coordinates and wavelengths modified in place, another spline basis, another data object
    cube.x += 0.05
    _assert_same_fm_outputs(hc_fm(point, cube, **paras), hc_fm(point, cube, **paras, use_cache=False))
    rows = np.unique(hc_fm(point, cube, **paras)[3]["rows"])
    cube.wavelengths[rows[:3]] *= np.float32(1.001)
    _assert_same_fm_outputs(hc_fm(point, cube, **paras), hc_fm(point, cube, **paras, use_cache=False))
    paras_bspline = _fm_paras(cube, nodes=Spline1D(np.linspace(3.0, 5.1, 12), basis="bspline"))
    _assert_same_fm_outputs(hc_fm(point, cube, **paras_bspline), hc_fm(point, cube, **paras_bspline, use_cache=False))
    paras_int = _fm_paras(cube, nodes=10)  # plain number of nodes: cardinal basis, a new Spline1D at each call
    _assert_same_fm_outputs(hc_fm(point, cube, **paras_int), hc_fm(point, cube, **paras_int, use_cache=False))
    other = _FakeCube(seed=3)
    other.x = other.x + 0.1
    _assert_same_fm_outputs(hc_fm(point, other, **paras), hc_fm(point, other, **paras, use_cache=False))
    # a tiny memory limit: rows are dropped and recomputed
    monkeypatch.setattr(fm_module, "_ROW_CACHE_MAX_BYTES", 50_000)
    for point in _POINTS[:10]:
        _assert_same_fm_outputs(hc_fm(point, cube, **paras), hc_fm(point, cube, **paras, use_cache=False))
    assert fm_module._FM_CACHE.nbytes <= 50_000 or len(fm_module._FM_CACHE.rows) == 1


# ----------------------------------------------------------------------------------------------------------------------
# Block solver of fitfm (fit_arrow)

from breads.fit import fitfm, fit_arrow, ArrowFallback, get_fit_arrow_stats  # noqa: E402


def _arrow_problem(seed=0, n_shared=1, n_blocks=8, q=6, n_pix=60, prior_on_shared=False, with_priors=True):
    """Synthetic arrow-shaped linear model: n_shared columns non-zero everywhere, n_blocks blocks of q columns non-zero
    on their own pixels only; some columns all zero (not fitted), some priors (one block held by its priors only)."""
    rng = np.random.default_rng(seed)
    N = n_blocks * n_pix
    n_cols = n_shared + n_blocks * q
    M = np.zeros((N, n_cols))
    column_blocks = np.full(n_cols, -1)
    wv = np.linspace(0, 1, n_pix)
    for k in range(n_blocks):
        rows = slice(k * n_pix, (k + 1) * n_pix)
        for j in range(q):
            M[rows, n_shared + k * q + j] = np.exp(-0.5 * (wv - j / (q - 1)) ** 2 / 0.15 ** 2) * (1 + 0.1 * k)
        column_blocks[n_shared + k * q:n_shared + (k + 1) * q] = k
    for i in range(n_shared):
        M[:, i] = 0.05 * (1 + np.sin(13 * np.arange(N) / (i + 1.7)))
    M[:, n_shared + 2 * q + 1] = 0  # a column that cannot be fitted
    true = rng.normal(1, 0.3, n_cols)
    s = rng.uniform(0.5, 1.5, N)
    d = M @ true + 1.3 * s * rng.standard_normal(N)
    d_reg = np.full(n_cols, np.nan)
    s_reg = np.full(n_cols, np.nan)
    if with_priors:
        d_reg[n_shared:] = 1.0
        s_reg[n_shared:] = rng.uniform(0.2, 2.0, n_cols - n_shared)
        s_reg[n_shared + 5 * q:n_shared + 6 * q] = np.nan  # block 5 without priors
        if prior_on_shared:
            d_reg[0], s_reg[0] = 0.8, 0.5
    return d, M, s, column_blocks, d_reg, s_reg


def _fm_from(d, M, s, column_blocks=None, d_reg=None, s_reg=None):
    def fm(nonlin_paras, dataobj):
        extra = {}
        if column_blocks is not None:
            extra["column_blocks"] = column_blocks
        if d_reg is not None:
            extra["regularization"] = (d_reg, s_reg)
        return d, M, s, extra
    return fm


def _assert_close_fits(new, old, flux_tol=1e-8, err_tol=1e-9, logp_tol=1e-7):
    lp, rchi2, lin, err = new
    lp_old, rchi2_old, lin_old, err_old = old
    assert np.array_equal(np.isnan(lin), np.isnan(lin_old)) and np.array_equal(np.isnan(err), np.isnan(err_old))
    ok = np.isfinite(err_old)
    assert np.all(np.abs(lin - lin_old)[ok] <= flux_tol * err_old[ok])
    assert np.all(np.abs(err[ok] / err_old[ok] - 1) <= err_tol)
    assert abs(lp - lp_old) <= logp_tol
    assert abs(rchi2 / rchi2_old - 1) <= 1e-12


@pytest.mark.parametrize("n_shared", [1, 2])
@pytest.mark.parametrize("with_priors,prior_on_shared", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("scale_noise", [False, True])
@pytest.mark.parametrize("as_sparse", [True, False])
def test_fit_arrow_matches_fitfm(n_shared, with_priors, prior_on_shared, scale_noise, as_sparse):
    d, M, s, column_blocks, d_reg, s_reg = _arrow_problem(n_shared=n_shared, with_priors=with_priors,
                                                           prior_on_shared=prior_on_shared)
    M_in = sparse.csr_matrix(M) if as_sparse else M
    reg = (d_reg, s_reg) if with_priors else (None, None)
    old = fitfm([], None, _fm_from(d, M_in, s, None, *reg), {}, scale_noise=scale_noise)
    new = fit_arrow(d, M_in, s, column_blocks, *reg, scale_noise=scale_noise)
    _assert_close_fits(new, old)
    # fitfm uses the block solver by itself when the forward model gives column_blocks
    get_fit_arrow_stats(reset=True)
    auto = fitfm([], None, _fm_from(d, M_in, s, column_blocks, *reg), {}, scale_noise=scale_noise)
    assert get_fit_arrow_stats()["arrow"] == 1
    _assert_close_fits(auto, old)
    # not with options that the block solver does not reproduce
    get_fit_arrow_stats(reset=True)
    bounds = ([-np.inf] * M.shape[1], [np.inf] * M.shape[1])
    fitfm([], None, _fm_from(d, M_in, s, column_blocks, *reg), {}, scale_noise=scale_noise, bounds=bounds)
    assert get_fit_arrow_stats()["arrow"] == 1  # infinite bounds are no bounds
    fitfm([], None, _fm_from(d, M_in, s, column_blocks, *reg), {}, scale_noise=scale_noise, return_covariance=True)
    if not with_priors:
        fitfm([], None, _fm_from(d, M_in, s, column_blocks), {}, marginalize_noise_scaling=True)
    bounds = ([0.0] + [-np.inf] * (M.shape[1] - 1), [np.inf] * M.shape[1])
    fitfm([], None, _fm_from(d, M_in, s, column_blocks, *reg), {}, scale_noise=scale_noise, bounds=bounds)
    assert get_fit_arrow_stats()["arrow"] == 1


def test_fit_arrow_fallbacks():
    d, M, s, column_blocks, d_reg, s_reg = _arrow_problem()
    # a pixel shared by two blocks: not an arrow
    M_bad = M.copy()
    M_bad[0, 1 + 6 + 2] = 0.3  # pixel 0 (block 0) in a column of block 1
    with pytest.raises(ArrowFallback):
        fit_arrow(d, sparse.csr_matrix(M_bad), s, column_blocks, d_reg, s_reg)
    get_fit_arrow_stats(reset=True)
    old = fitfm([], None, _fm_from(d, M_bad, s, None, d_reg, s_reg), {})
    new = fitfm([], None, _fm_from(d, M_bad, s, column_blocks, d_reg, s_reg), {})
    stats = get_fit_arrow_stats()
    assert stats["arrow"] == 0 and stats["fallback"] == 1
    for a, b in zip(new, old):  # same path, same numbers
        assert np.array_equal(a, b, equal_nan=True)
    # two identical columns in a block without priors: the block is singular
    M_sing = M.copy()
    M_sing[:, 1 + 5 * 6 + 1] = M_sing[:, 1 + 5 * 6 + 2]
    with pytest.raises(ArrowFallback):
        fit_arrow(d, M_sing, s, column_blocks, d_reg, s_reg)
    # no shared column, zero prior width
    with pytest.raises(ArrowFallback):
        fit_arrow(d, M, s, np.maximum(column_blocks, 0), d_reg, s_reg)
    s_reg_zero = s_reg.copy()
    s_reg_zero[3] = 0.0
    with pytest.raises(ArrowFallback):
        fit_arrow(d, M, s, column_blocks, d_reg, s_reg_zero)


def test_fit_arrow_real_forward_model():
    """hc_atmgrid_splinefm_jwst_ifu_cal on the synthetic data object: fitfm with and without its block description."""
    cube = _FakeCube()
    for n_KL, regularization in [(4, True), (0, False)]:
        paras = _fm_paras(cube, n_KL=n_KL, regularization=regularization)

        def fm_without_blocks(nonlin_paras, cubeobj, **kwargs):
            out = hc_fm(nonlin_paras, cubeobj, **kwargs)
            out[3].pop("column_blocks", None)
            return out

        get_fit_arrow_stats(reset=True)
        n_fitted = 0
        for point in _POINTS:
            for scale_noise in [False, True]:
                new = fitfm(point, cube, hc_fm, paras, scale_noise=scale_noise)
                old = fitfm(point, cube, fm_without_blocks, paras, scale_noise=scale_noise)
                if not np.isfinite(old[0]):
                    assert not np.isfinite(new[0])
                    continue
                n_fitted += 1
                _assert_close_fits(new, old, flux_tol=1e-7, err_tol=1e-8, logp_tol=1e-6)
        stats = get_fit_arrow_stats()
        assert n_fitted > 10 and stats["arrow"] >= n_fitted // 2


def test_compress_rows_exact():
    """Compact storage of the cached spline rows: rebuilt to the last bit, or kept dense."""
    sp = Spline1D(np.linspace(3.0, 5.0, 20), basis="catmull_rom")
    x = np.linspace(2.9, 5.1, 700)
    values = sp.get_spline_model(x)
    compressed = fm_module._compress_rows(values)
    assert isinstance(compressed, fm_module._WindowRows) and compressed.window.shape[1] <= 4
    positions = np.array([5, 0, 699, 300, 300])
    assert np.array_equal(compressed.expand(positions).view(np.uint64), values[positions].view(np.uint64))
    values_negzero = values.copy()
    values_negzero[10, 15] = -0.0  # a negative zero outside the window: not rebuilt exactly, so kept dense
    assert fm_module._compress_rows(values_negzero) is values_negzero
    dense = Spline1D(np.linspace(3.0, 5.0, 20)).get_spline_model(x)  # cardinal basis: not local
    assert fm_module._compress_rows(dense) is dense
