"""Tests of the (wavelength / WV_REF)**p flux scaling of the 3D spline (Spline3D.flux_wv_power, fit_3dspline,
evaluate_3dspline)."""
import os

import numpy as np
import pytest
from astropy.io import fits

from breads.jwst_tools.spline3d import Spline3D
from breads.jwst_tools.splines import fit_3dspline, evaluate_3dspline

WV_REF = 4.5


def test_flux_wv_power_header_roundtrip(tmp_path):
    """The flux scaling is saved in the header only when it is used, is read back, and is part of the equality."""
    wv_nodes = np.linspace(4.0, 5.0, 4)
    nodes = np.arange(-0.4, 0.4001, 0.05)
    default = Spline3D(wv_nodes, nodes, nodes, basis="catmull_rom")
    scaled = Spline3D(wv_nodes, nodes, nodes, basis="catmull_rom", flux_wv_power=2)
    assert "3DSPLFWP" not in default.update_header(fits.Header())
    assert scaled.update_header(fits.Header())["3DSPLFWP"] == 2
    assert default != scaled
    for sp in [default, scaled]:
        fn = os.path.join(tmp_path, "sp3d.fits")
        hdr = sp.update_header(fits.Header({"WV_REF": WV_REF}))
        fits.HDUList([fits.PrimaryHDU()] + sp.to_hdus() + [fits.ImageHDU(header=hdr, name="BREADS")]).writeto(
            fn, overwrite=True)
        assert Spline3D.from_file(fn) == sp
    assert default.flux_scaling(np.array([4.0, 5.0]), WV_REF) == 1.0
    np.testing.assert_allclose(scaled.flux_scaling(np.array([4.5, 9.0]), WV_REF), [1.0, 4.0])


class _MagnifiedPSF:
    """Point cloud of a PSF magnified with wavelength at constant total flux: S = (WV_REF / wv)**2 * P(x * WV_REF / wv)."""

    def __init__(self, seed=0, ny=60, nx=300):
        rng = np.random.default_rng(seed)
        self.ifux = rng.uniform(-0.45, 0.45, (ny, nx))
        self.ifuy = rng.uniform(-0.45, 0.45, (ny, nx))
        self.wavelengths = rng.uniform(4.1, 4.9, (ny, nx))
        self.breads_header = {"WV_REF": WV_REF}
        sx, sy = self.ifux * WV_REF / self.wavelengths, self.ifuy * WV_REF / self.wavelengths
        self.model = 100 * np.exp(-(sx ** 2 + sy ** 2) / (2 * 0.15 ** 2)) * (WV_REF / self.wavelengths) ** 2
        self.noise = np.ones((ny, nx))
        self.data = self.model + 0.01 * rng.normal(size=(ny, nx))
        self.bad_pixels = np.ones((ny, nx))

    def get_ifu_coords(self):
        return self.ifux, self.ifuy


def _save(fn, sp, paras, paras_err):
    hdr = sp.update_header(fits.Header({"WV_REF": WV_REF}))
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(paras, name="SPLINE_PARAS0"),
                  fits.ImageHDU(paras_err, name="SPLINE_PARAS0_ERR")] + sp.to_hdus() +
                 [fits.ImageHDU(header=hdr, name="BREADS")]).writeto(fn, overwrite=True)


def test_fit_and_evaluate_with_flux_wv_power(tmp_path):
    """With flux_wv_power=2, the model and residuals are in the units of the data, the re-evaluation from the file gives
    the same model, and for a PSF magnified at constant total flux the parameters no longer depend on wavelength."""
    dataobj = _MagnifiedPSF()
    nodes = np.arange(-0.4, 0.4001, 0.05)
    paras_by_power = {}
    for power in [0, 2]:
        sp = Spline3D(np.linspace(4.0, 5.0, 4), nodes, nodes, basis="catmull_rom", stamp_size=(0.3, 0.3),
                      flux_wv_power=power)
        data_before = dataobj.data.copy()
        model, noise, bp, res, paras, paras_err, merr = fit_3dspline(dataobj, sp, threshold=100, max_cores=1)
        np.testing.assert_array_equal(dataobj.data, data_before)  # the data object is not modified
        good = np.isfinite(model)
        assert np.mean(good) > 0.5
        np.testing.assert_allclose(noise[good], dataobj.noise[good], rtol=1e-5)  # noise back in data units
        assert np.nanstd(res[good]) < 0.05  # model in data units
        fn = os.path.join(tmp_path, f"fit3d_p{power}.fits")
        _save(fn, sp, paras, paras_err)
        model_eval, _ = evaluate_3dspline(dataobj.ifux, dataobj.ifuy, dataobj.wavelengths, fn, max_cores=1)
        np.testing.assert_allclose(model_eval[good], model[good], rtol=1e-4, atol=1e-3)
        paras_by_power[power] = paras

    # catmull_rom parameters = model at the nodes. Peak of each wavelength node (parity copy 0, 0), relative spread:
    # with the flux scaling, the scaled PSF is achromatic; without it, the peak goes as wv**-2 (about 50% over 4-5 um).
    def peak_spread(paras):
        peaks = np.nanmax(paras[0, 0], axis=(1, 2))
        return (np.max(peaks) - np.min(peaks)) / np.mean(peaks)
    assert peak_spread(paras_by_power[2]) < 0.05
    assert peak_spread(paras_by_power[0]) > 0.3
