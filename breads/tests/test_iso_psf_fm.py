"""
Tests of the isolated point source forward model breads.fm.iso_psf_jwst_ifu_cal, on synthetic IFU-like data: a point
cloud of pixels (random positions and wavelengths) with a point source of known spectrum, and a Gaussian PSF standing
in for the STPSF model (dataobj.webbpsf_interp), so that STPSF is not needed.
"""
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize

from breads.fit import fitfm, nlog_prob
from breads.fm.iso_psf_jwst_ifu_cal import iso_psf_jwst_ifu_cal

PIXEL_AREA = (0.1 / 3600 / 180 * np.pi) ** 2  # steradian, a 0.1 x 0.1 arcsec pixel
WV0 = 4.0  # reference wavelength of the PSF (micron)
PSF_SIGMA = 0.07  # arcsec, at WV0
NOISE = 1e8  # MJy/sr per pixel; the source peaks at about 1.4e9 MJy/sr, a S/N of ~14 per pixel at the peak


class SyntheticIFU:
    """
    Minimal stand-in for a JWST IFU data object: the attributes read by iso_psf_jwst_ifu_cal only. The 2d arrays have
    one "row" per 200 pixels; the pixels have random positions within 1 arcsec of the origin and random wavelengths.
    """

    def __init__(self, x_source, y_source, flux_ratio, template_func, noise_level, seed=0):
        rng = np.random.default_rng(seed)
        shape = (200, 200)
        self.x = rng.uniform(-1, 1, shape)
        self.y = rng.uniform(-1, 1, shape)
        self.wavelengths = rng.uniform(3.0, 5.0, shape)
        self.area2d = np.full(shape, PIXEL_AREA)
        self.bad_pixels = np.ones(shape)
        self.breads_header = {"DATAUNIT": "MJy/sr", "WBPSFWV0": WV0}
        # Gaussian PSF with a unit integral over a 0.1 x 0.1 arcsec pixel, like the STPSF effective PSF
        self.webbpsf_interp = lambda X, Y: (0.1 ** 2 / (2 * np.pi * PSF_SIGMA ** 2)
                                            * np.exp(-(X ** 2 + Y ** 2) / (2 * PSF_SIGMA ** 2)))
        # Same model as the forward model: flux (MJy) times the magnified PSF, divided by the mean pixel area
        psf = self.webbpsf_interp((self.x - x_source) * WV0 / self.wavelengths,
                                  (self.y - y_source) * WV0 / self.wavelengths)
        model = flux_ratio * template_func(self.wavelengths) * psf / PIXEL_AREA
        self.noise = np.full(shape, noise_level)
        self.data = model + rng.normal(0, noise_level, shape)
        self.data[0, 0:10] = np.nan  # a few bad pixels


def make_template():
    """Point source spectrum in MJy: a slope with absorption lines."""
    wvs = np.linspace(2.9, 5.1, 2000)
    spectrum = 1e-3 * (wvs / 4.0) ** -2 * (1 - 0.3 * np.exp(-((wvs - 4.05) / 0.01) ** 2))
    return interp1d(wvs, spectrum, bounds_error=False, fill_value=np.nan)


def test_noiseless_flux_ratio():
    """Without noise, the fit at the true position gives back the flux ratio exactly."""
    template_func = make_template()
    dataobj = SyntheticIFU(0.13, -0.21, 0.8, template_func, noise_level=1e-12)
    fm_paras = {"template_func": template_func, "radius_as": 0.3}
    log_prob, rchi2, linparas, linparas_err = fitfm([0.13, -0.21], dataobj, iso_psf_jwst_ifu_cal, fm_paras)
    assert np.isclose(linparas[0], 0.8, rtol=1e-6)


def test_grid_peaks_at_source():
    """With noise, the log likelihood on a grid of positions peaks at the grid point closest to the source."""
    template_func = make_template()
    x_true, y_true = 0.13, -0.21
    dataobj = SyntheticIFU(x_true, y_true, 1.0, template_func, noise_level=NOISE, seed=1)
    fm_paras = {"template_func": template_func, "radius_as": 0.3, "fix_fitting_region_around_xy": (0.1, -0.2)}
    x_grid = np.arange(0.0, 0.25, 0.01)
    y_grid = np.arange(-0.3, -0.1, 0.01)
    log_probs = np.zeros((len(y_grid), len(x_grid)))
    for j, y in enumerate(y_grid):
        for i, x in enumerate(x_grid):
            log_probs[j, i] = fitfm([x, y], dataobj, iso_psf_jwst_ifu_cal, fm_paras)[0]
    j_max, i_max = np.unravel_index(np.argmax(log_probs), log_probs.shape)
    assert abs(x_grid[i_max] - x_true) <= 0.01
    assert abs(y_grid[j_max] - y_true) <= 0.01
    # Flux ratio at the best grid point, within 5 sigma of 1
    _, _, linparas, linparas_err = fitfm([x_grid[i_max], y_grid[j_max]], dataobj, iso_psf_jwst_ifu_cal, fm_paras)
    assert abs(linparas[0] - 1.0) < 5 * linparas_err[0] + 0.05


def test_optimizer_recovers_position():
    """Minimizing nlog_prob (Nelder-Mead) from a position 30 mas away recovers the source position to < 2 mas."""
    template_func = make_template()
    x_true, y_true = 0.13, -0.21
    dataobj = SyntheticIFU(x_true, y_true, 1.0, template_func, noise_level=NOISE, seed=2)
    x_init, y_init = x_true + 0.03, y_true - 0.02
    fm_paras = {"template_func": template_func, "radius_as": 0.3, "fix_fitting_region_around_xy": (x_init, y_init)}
    result = minimize(nlog_prob, x0=[x_init, y_init], args=(dataobj, iso_psf_jwst_ifu_cal, fm_paras),
                      method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-3})
    assert result.success
    assert abs(result.x[0] - x_true) < 0.002
    assert abs(result.x[1] - y_true) < 0.002


def test_fix_parameters():
    """With x fixed to its true value, only y is fitted: the log likelihood is the same as fitting [x, y]."""
    template_func = make_template()
    dataobj = SyntheticIFU(0.13, -0.21, 1.0, template_func, noise_level=NOISE, seed=3)
    fm_paras = {"template_func": template_func, "radius_as": 0.3}
    log_prob_full = fitfm([0.13, -0.2], dataobj, iso_psf_jwst_ifu_cal, fm_paras)[0]
    fm_paras_fixed = dict(fm_paras, fix_parameters=[0.13, None])
    log_prob_fixed = fitfm([-0.2], dataobj, iso_psf_jwst_ifu_cal, fm_paras_fixed)[0]
    assert np.isclose(log_prob_full, log_prob_fixed)


def test_too_many_bad_pixels():
    """If most pixels of the fitted region are bad, no fit is done: fitfm returns nans."""
    template_func = make_template()
    dataobj = SyntheticIFU(0.13, -0.21, 1.0, template_func, noise_level=NOISE, seed=4)
    dataobj.bad_pixels[:, :] = np.nan
    fm_paras = {"template_func": template_func, "radius_as": 0.3}
    linparas = fitfm([0.13, -0.21], dataobj, iso_psf_jwst_ifu_cal, fm_paras)[2]
    assert np.all(np.isnan(linparas))


# ----------------------------------------------------------------------------------------------------------------------
# BreadsPSF option: full PSF cube interpolated in 3D (wavelength, IFU y, IFU x)

def elliptical_psf(wvs, dy_ifu, dx_ifu):
    """
    Analytic PSF in [MJy/sr]/[1MJy], in IFU coordinates: an elliptical Gaussian (wider in IFU x than in IFU y, so that
    a missing sky to IFU rotation would show) whose width grows linearly with wavelength.
    """
    sigma_x = 0.08 * wvs / WV0
    sigma_y = 0.05 * wvs / WV0
    arcsec2_per_sr = (180 / np.pi * 3600) ** 2
    return (arcsec2_per_sr / (2 * np.pi * sigma_x * sigma_y)
            * np.exp(-dx_ifu ** 2 / (2 * sigma_x ** 2) - dy_ifu ** 2 / (2 * sigma_y ** 2)))


def write_breadspsf(filename, wv_min=3.0, wv_max=4.6):
    """Synthetic BreadsPSF file of elliptical_psf, on 0.02 arcsec and 0.01 micron grids (wavelengths 3.0-4.6 um)."""
    from astropy.io import fits
    wv_vec = np.arange(wv_min, wv_max + 1e-6, 0.01)
    xy_vec = np.arange(-1, 1 + 1e-6, 0.02)
    x_grid, y_grid = np.meshgrid(xy_vec, xy_vec)
    epsfs = elliptical_psf(wv_vec[:, None, None], y_grid[None, :, :], x_grid[None, :, :])
    hdulist = fits.HDUList([fits.PrimaryHDU(),
                            fits.ImageHDU(data=epsfs, name="EPSFS", header=fits.Header({"BUNIT": "[MJy/sr]/[1MJy]"})),
                            fits.ImageHDU(data=wv_vec, name="WAVE"),
                            fits.ImageHDU(data=x_grid, name="X"),
                            fits.ImageHDU(data=y_grid, name="Y")])
    hdulist.writeto(filename, overwrite=True)


class SyntheticIFUBreadsPSF(SyntheticIFU):
    """
    Same point cloud as SyntheticIFU (wavelengths 3-5 micron), with the data made from the analytic elliptical PSF.
    With coords="sky", x and y are RA and Dec offsets, and the IFU offsets of the PSF are rotated by east2V2_deg with
    the rotation of rotate_coordinates (written out here).
    """

    def __init__(self, x_source, y_source, flux_ratio, template_func, noise_level, coords="ifu", east2V2_deg=0.0,
                 seed=0):
        super().__init__(x_source, y_source, flux_ratio, template_func, noise_level, seed=seed)
        self.breads_header["COORDS"] = coords
        self.east2V2_deg = east2V2_deg
        dx = self.x - x_source
        dy = self.y - y_source
        if coords == "sky":
            angle = np.radians(east2V2_deg)
            dx, dy = np.cos(angle) * dx + np.sin(angle) * dy, -np.sin(angle) * dx + np.cos(angle) * dy
        model = flux_ratio * template_func(self.wavelengths) * elliptical_psf(self.wavelengths, dy, dx)
        rng = np.random.default_rng(seed + 1000)
        self.noise = np.full(self.x.shape, noise_level)
        self.data = model + rng.normal(0, noise_level, self.x.shape)
        self.data[0, 0:10] = np.nan


def test_breadspsf_noiseless_flux_ratio(tmp_path):
    """BreadsPSF option, IFU coordinates, no noise: the fit at the true position gives back the flux ratio, to the
    accuracy of the linear interpolation of the PSF cube: this narrow test PSF (sigma 0.04-0.06 arcsec in y) sampled
    every 0.02 arcsec is underestimated by ~1.2% at its core, so the flux ratio comes out ~1% high."""
    from breads.fm.iso_psf_jwst_ifu_cal import breadspsf_interpolator
    filename = str(tmp_path / "breadspsf.fits")
    write_breadspsf(filename)
    template_func = make_template()
    dataobj = SyntheticIFUBreadsPSF(0.13, -0.21, 0.8, template_func, noise_level=1e-12)
    fm_paras = {"template_func": template_func, "radius_as": 0.3, "breadspsf_interp": breadspsf_interpolator(filename)}
    _, _, linparas, _ = fitfm([0.13, -0.21], dataobj, iso_psf_jwst_ifu_cal, fm_paras)
    assert np.isclose(linparas[0], 0.8, rtol=0.02)


def test_breadspsf_wavelength_range(tmp_path):
    """BreadsPSF option: the pixels at wavelengths outside of the BreadsPSF (3.0-4.6 um, data 3-5 um) are not fitted."""
    from breads.fm.iso_psf_jwst_ifu_cal import breadspsf_interpolator
    filename = str(tmp_path / "breadspsf.fits")
    write_breadspsf(filename)
    template_func = make_template()
    dataobj = SyntheticIFUBreadsPSF(0.13, -0.21, 1.0, template_func, noise_level=NOISE)
    fm_paras = {"template_func": template_func, "radius_as": 0.3, "breadspsf_interp": breadspsf_interpolator(filename)}
    d, M, s, extra_outputs = iso_psf_jwst_ifu_cal([0.13, -0.21], dataobj, **fm_paras)
    assert np.all(extra_outputs["wvs"] <= 4.6) and np.all(extra_outputs["wvs"] >= 3.0)
    assert np.all(np.isfinite(M)) and np.all(np.isfinite(d))


def test_breadspsf_sky_coordinates_optimizer(tmp_path):
    """BreadsPSF option, data in sky coordinates rotated by 30 degrees from the IFU frame: Nelder-Mead on nlog_prob
    recovers the position (to < 2 mas) and the flux ratio; without the rotation (east2V2_deg wrong) the fit is worse."""
    from breads.fm.iso_psf_jwst_ifu_cal import breadspsf_interpolator
    filename = str(tmp_path / "breadspsf.fits")
    write_breadspsf(filename)
    template_func = make_template()
    x_true, y_true = 0.13, -0.21
    dataobj = SyntheticIFUBreadsPSF(x_true, y_true, 1.0, template_func, noise_level=NOISE, coords="sky",
                                    east2V2_deg=30.0, seed=5)
    x_init, y_init = x_true + 0.03, y_true - 0.02
    fm_paras = {"template_func": template_func, "radius_as": 0.3, "fix_fitting_region_around_xy": (x_init, y_init),
                "breadspsf_interp": breadspsf_interpolator(filename)}
    result = minimize(nlog_prob, x0=[x_init, y_init], args=(dataobj, iso_psf_jwst_ifu_cal, fm_paras),
                      method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-3})
    assert abs(result.x[0] - x_true) < 0.002
    assert abs(result.x[1] - y_true) < 0.002
    log_prob_right, _, linparas, linparas_err = fitfm(result.x, dataobj, iso_psf_jwst_ifu_cal, fm_paras)
    assert abs(linparas[0] - 1.0) < 5 * linparas_err[0] + 0.01
    dataobj.east2V2_deg = 0.0
    log_prob_wrong = fitfm(result.x, dataobj, iso_psf_jwst_ifu_cal, fm_paras)[0]
    assert log_prob_wrong < log_prob_right - 100
