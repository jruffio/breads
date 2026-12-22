"""
Tests of the PSF interpolation of fitpsf (breads.jwst_tools.fitpsf._psf_interpolator): it must give the same values as
scipy's LinearNDInterpolator((x, y), values, fill_value=0.0), which fitpsf used before (user, 2026-12-22), for
- a complete regular grid (grid-cell lookup of the triangle),
- irregular sample positions (reused triangulation),
- a regular grid with missing samples (not a complete grid: reused triangulation),
with query points inside, on the edges and outside the samples, and NaN queries.
"""
import numpy as np
from scipy.interpolate import LinearNDInterpolator, CloughTocher2DInterpolator

from breads.jwst_tools.fitpsf import _psf_interpolator, _GridTriangulationInterpolator, _get_psf_grid_interpolator


def query_points(rng, x_min, x_max, y_min, y_max, n=20000):
    """Random points over and beyond the sample area, plus edge points and NaNs."""
    margin = 0.2 * (x_max - x_min)
    x = rng.uniform(x_min - margin, x_max + margin, n)
    y = rng.uniform(y_min - margin, y_max + margin, n)
    edges_x = np.array([x_min, x_max, x_min, x_max, 0.5 * (x_min + x_max), x_min])
    edges_y = np.array([y_min, y_max, y_max, y_min, y_max, 0.5 * (y_min + y_max)])
    return np.concatenate([x, edges_x, [np.nan, 0.0]]), np.concatenate([y, edges_y, [0.0, np.nan]])


def check_same(wX, wY, wZ, rng):
    reference = LinearNDInterpolator((wX, wY), wZ, fill_value=0.0)
    fast = _psf_interpolator(wX, wY, wZ)
    qx, qy = query_points(rng, wX.min(), wX.max(), wY.min(), wY.max())
    expected, got = reference(qx, qy), fast(qx, qy)
    finite = np.isfinite(expected)
    assert np.array_equal(np.isfinite(got), finite)
    assert np.allclose(got[finite], expected[finite], rtol=1e-12, atol=1e-14 * np.max(np.abs(wZ)))
    # second call with other values on the same positions (cached triangulation / grid)
    expected2 = LinearNDInterpolator((wX, wY), 2 * wZ + 1, fill_value=0.0)(qx, qy)
    got2 = _psf_interpolator(wX, wY, 2 * wZ + 1)(qx, qy)
    assert np.allclose(got2[finite], expected2[finite], rtol=1e-12, atol=1e-12)
    return fast


def psf_values(x, y):
    return np.exp(-0.5 * (x ** 2 + y ** 2) / 0.1 ** 2) + 0.01 * np.sin(7 * x) * np.cos(5 * y)


def test_regular_grid_uses_grid_lookup():
    rng = np.random.default_rng(0)
    grid = np.arange(-1.5, 1.5, 0.02)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    wX, wY = xx.ravel(), yy.ravel()
    fast = check_same(wX, wY, psf_values(wX, wY), rng)
    assert isinstance(fast, _GridTriangulationInterpolator)


def test_irregular_points():
    rng = np.random.default_rng(1)
    wX, wY = rng.uniform(-1, 1, 3000), rng.uniform(-1, 1, 3000)
    assert _get_psf_grid_interpolator(wX, wY) is None
    fast = check_same(wX, wY, psf_values(wX, wY), rng)
    assert isinstance(fast, LinearNDInterpolator)


def test_grid_with_missing_samples():
    rng = np.random.default_rng(2)
    grid = np.arange(-1, 1, 0.05)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    keep = rng.uniform(size=xx.size) > 0.05  # 5% of the samples missing
    wX, wY = xx.ravel()[keep], yy.ravel()[keep]
    assert _get_psf_grid_interpolator(wX, wY) is None
    check_same(wX, wY, psf_values(wX, wY), rng)


def test_rotated_grid_falls_back():
    rng = np.random.default_rng(3)
    grid = np.arange(-1, 1, 0.05)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    angle = np.radians(17)
    wX = np.cos(angle) * xx.ravel() - np.sin(angle) * yy.ravel()
    wY = np.sin(angle) * xx.ravel() + np.cos(angle) * yy.ravel()
    assert _get_psf_grid_interpolator(wX, wY) is None
    check_same(wX, wY, psf_values(wX, wY), rng)


def test_clough_tocher_reuses_triangulation():
    rng = np.random.default_rng(4)
    wX, wY = rng.uniform(-1, 1, 2000), rng.uniform(-1, 1, 2000)
    wZ = psf_values(wX, wY)
    qx, qy = rng.uniform(-1, 1, 5000), rng.uniform(-1, 1, 5000)
    expected = CloughTocher2DInterpolator((wX, wY), wZ, fill_value=0.0)(qx, qy)
    got = _psf_interpolator(wX, wY, wZ, linear_interp=False)(qx, qy)
    assert np.allclose(got, expected, rtol=1e-12, atol=1e-14, equal_nan=True)
