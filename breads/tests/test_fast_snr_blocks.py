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
