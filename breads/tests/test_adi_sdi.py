"""Tests of the residual smoothing and of the companion fit used by iterative_adi_sdi (no JWST data needed)."""
import numpy as np
import pytest

pytest.importorskip("jwst")
from breads.jwst_reduction.reduction_utils import fit_companion_3dspline, smooth_residual_rows
from breads.jwst_tools.spline3d import Spline3D


def test_smooth_residual_rows():
    """A smooth residual (times stellar lines) is recovered under the noise, also on the bad pixels; empty rows: nan."""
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


def test_companion_fit_is_linear(tmp_path):
    """The 3D spline of (star - companion) is the 3D spline of the star minus the one of the companion alone, also when
    only the stamps with the companion are fitted."""
    rng = np.random.default_rng(0)
    n = 40000
    x, y = rng.uniform(-0.45, 0.45, n), rng.uniform(-0.45, 0.45, n)
    pixels = dict(ifux=x, ifuy=y, wavelengths=rng.uniform(4.1, 4.9, n), noise=np.ones(n), bad_pixels=np.ones(n),
                  star=np.ones(n))
    star = 100 * np.exp(-(x ** 2 + y ** 2) / (2 * 0.15 ** 2)) + 20 + 0.1 * rng.normal(size=n)
    companion = 5 * np.exp(-((x - 0.2) ** 2 + (y - 0.1) ** 2) / (2 * 0.05 ** 2)) * (np.hypot(x - 0.2, y - 0.1) < 0.15)
    nodes = np.linspace(-0.4, 0.4, 41)
    spline3d = Spline3D(np.linspace(4.0, 5.0, 4), nodes, nodes, basis="catmull_rom", stamp_size=(0.2, 0.2))
    prior = np.full((4, 41, 41), 50.0)
    near = [s for s in spline3d.stamps() if nodes[s[3]] > 0.03 and nodes[s[7]] > -0.07]
    fit = lambda data, stamps: fit_companion_3dspline(pixels, stamps, spline3d, prior, 4.5, data,
                                                      str(tmp_path / "fit.fits"))
    difference = fit(star, spline3d.stamps()) - fit(star - companion, spline3d.stamps())
    alone = fit(companion, near)
    good = np.isfinite(difference * alone)
    assert good.sum() > 1000
    np.testing.assert_allclose(difference[good], alone[good], atol=1e-2)
