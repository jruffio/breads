"""
Tests of the star subtraction preview |residual| vs model flux (breads.jwst_tools.splines.residuals_vs_flux_curves and
plot_3dspline_residuals_vs_flux): with residuals that are pure noise, the median and 95th percentile of |residual|
match those of the noise-only draw; with a systematic error of 1% of the flux added, the residual curves rise above the
noise at high flux; the figure is written; bad pixels (NaN) are ignored.
"""
import os

import numpy as np

from breads.jwst_tools.splines import residuals_vs_flux_curves, plot_3dspline_residuals_vs_flux


def make_pixels(systematic_fraction=0.0, n=200000, seed=1):
    """Model fluxes from 1 to 1e4, read + photon noise, residuals = noise (+ a systematic fraction of the flux)."""
    rng = np.random.default_rng(seed)
    model = 10 ** rng.uniform(0, 4, n)
    noise = np.sqrt(4.0 + 0.01 * model)
    residual = rng.normal(0, noise) + systematic_fraction * model * rng.normal(0, 1, n)
    return model, residual, noise


def test_noise_only_matches():
    model, residual, noise = make_pixels()
    curves = residuals_vs_flux_curves(model, residual, noise, n_bins=10)
    ok = np.isfinite(curves["res50"])
    assert np.all(np.abs(curves["res50"][ok] / curves["noise50"][ok] - 1) < 0.1)
    assert np.all(np.abs(curves["res95"][ok] / curves["noise95"][ok] - 1) < 0.1)


def test_systematic_shows_at_high_flux():
    model, residual, noise = make_pixels(systematic_fraction=0.01)
    curves = residuals_vs_flux_curves(model, residual, noise, n_bins=10)
    # at ~1e4 the noise is ~1% of the flux, like the systematic: residuals ~sqrt(2) above the noise; at ~1, noise only
    assert curves["res50"][-1] / curves["noise50"][-1] > 1.3
    assert abs(curves["res50"][0] / curves["noise50"][0] - 1) < 0.1


def test_bad_pixels_ignored_and_figure(tmp_path):
    model, residual, noise = make_pixels()
    residual[:1000] = np.nan
    model[1000:2000] = np.nan
    out = str(tmp_path / "preview.png")
    curves = plot_3dspline_residuals_vs_flux(model.reshape(400, 500), residual.reshape(400, 500),
                                             noise.reshape(400, 500), out, title="test")
    assert curves["flux"].size == model.size - 2000
    assert os.path.getsize(out) > 0
