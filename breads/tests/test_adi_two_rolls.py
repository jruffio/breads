"""Tests of the residual smoothing and the companion spectrum used by iterative_adi_two_rolls (no JWST data needed)."""
import numpy as np
import pytest

pytest.importorskip("jwst")
from breads.jwst_reduction.reduction_utils import smooth_residual_rows, companion_spectrum_function


def test_smooth_residual_rows():
    """A smooth residual (times stellar lines) is recovered under the noise, also on the bad pixels; empty rows give nan."""
    rng = np.random.default_rng(0)
    wavelengths = np.tile(np.linspace(4.1, 5.3, 1000), (4, 1))
    star_model = np.full(wavelengths.shape, 100.0)
    stellar_features = 1 - 0.3 * np.exp(-0.5 * ((wavelengths - 4.65) / 0.002) ** 2)
    truth = 5 * np.sin(2 * np.pi * (wavelengths - 4.1) / 0.6) * stellar_features
    noise = np.ones(wavelengths.shape)
    residual = truth + rng.normal(size=truth.shape)
    bad_pixels = np.ones(wavelengths.shape)
    bad_pixels[1, 300:310] = np.nan
    residual[1, 300:310] = 1e4
    bad_pixels[3] = np.nan
    smooth = smooth_residual_rows(residual, wavelengths, noise, bad_pixels, star_model, stellar_features, nodes=20)
    assert np.std((smooth - truth)[:3]) < 0.25  # noise 1 per pixel, 50 pixels per node
    assert np.max(np.abs((smooth - truth)[1, 300:310])) < 1
    assert np.all(np.isnan(smooth[3]))


def testcompanion_spectrum_function():
    """The spectrum is interpolated over the NaNs of each detector, and is 0 outside and between the detectors."""
    wv1, wv2 = np.linspace(2.9, 4.0, 50), np.linspace(4.1, 5.2, 50)
    flux1, flux2 = np.full(50, 2.0), np.full(50, 3.0)
    flux1[10] = np.nan
    func = companion_spectrum_function({"nrs1": (wv1, flux1), "nrs2": (wv2, flux2)})
    np.testing.assert_allclose(func(np.array([2.8, wv1[10], 3.5, 4.05, 4.5, 5.3])), [0, 2, 2, 0, 3, 0])


def test_companion_fit_is_linear():
    """The 3D spline of (star - companion) is the 3D spline of the star minus the one of the companion alone."""
    from breads.jwst_reduction.reduction_utils import _PixelList
    from breads.jwst_tools.spline3d import Spline3D
    from breads.jwst_tools.splines import fit_3dspline
    rng = np.random.default_rng(0)
    n, wv_ref = 40000, 4.5
    x, y, w = rng.uniform(-0.45, 0.45, n), rng.uniform(-0.45, 0.45, n), rng.uniform(4.1, 4.9, n)
    star = 100 * np.exp(-(x ** 2 + y ** 2) / (2 * 0.15 ** 2)) + 20 + 0.1 * rng.normal(size=n)
    companion = 5 * np.exp(-((x - 0.2) ** 2 + (y - 0.1) ** 2) / (2 * 0.05 ** 2))
    nodes = np.arange(-0.4, 0.4001, 0.05)
    spline3d = Spline3D(np.linspace(4.0, 5.0, 4), nodes, nodes, basis="catmull_rom")
    prior = np.full(spline3d.params_shape[-3:], 50.0)
    models = []
    for data in (star, star - companion, companion):
        pixels = _PixelList(data, np.ones(n), w, np.ones(n), x, y, wv_ref)
        models.append(fit_3dspline(pixels, spline3d, threshold=np.inf, reg_mean_map=np.zeros(prior.shape),
                                   reg_std_map=prior, max_cores=1)[0])
    good = np.isfinite(models[0])
    assert good.mean() > 0.5
    np.testing.assert_allclose((models[0] - models[1])[good], models[2][good], atol=1e-2)


def test_keep_rows_near_grid():
    """Only the rows that come near the grid are kept, in all the images of the data object."""
    from types import SimpleNamespace
    from breads.jwst_reduction.reduction_utils import _keep_rows_near_grid
    y, x = np.meshgrid(np.linspace(-1, 1, 21), np.linspace(-1, 1, 5), indexing="ij")
    obj = SimpleNamespace(data=y + 10, x=x, y=y, noise=np.ones(y.shape), other=np.arange(3))
    _keep_rows_near_grid(obj, np.array([0.0, 0.1]), np.array([0.5, 0.6]), 0.15)
    np.testing.assert_allclose(obj.y[:, 0], [0.4, 0.5, 0.6, 0.7])
    assert obj.data.shape == obj.noise.shape == (4, 5) and obj.other.size == 3
