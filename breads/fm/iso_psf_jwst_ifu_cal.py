import numpy as np
from astropy.io import fits
from scipy.interpolate import RegularGridInterpolator

from breads.utils import rotate_coordinates


def breadspsf_interpolator(breadspsf_filename, method="linear"):
    """
    3D interpolator of a BreadsPSF file, for iso_psf_jwst_ifu_cal(breadspsf_interp=...).

    The BreadsPSF is a cube of effective PSFs (extension EPSFS, shape (N_wavelengths, N_y, N_x), units
    [MJy/sr]/[1MJy]) on a regular grid of wavelengths (WAVE, micron) and IFU coordinates (X, Y, arcsec, offsets from
    the point source). The interpolator is built once here (reading the file at each forward model call would be
    slow) and is called with an array of points (wavelength, IFU y offset, IFU x offset) of shape (N, 3).
    It returns nan for wavelengths outside of the BreadsPSF and 0 for offsets outside of its field of view. Its
    attributes wv_min and wv_max are the wavelength range of the BreadsPSF.

    Parameters
    ----------
    breadspsf_filename : str
        BreadsPSF fits file (as written by breads.jwst_tools.breadspsf.create_BreadsPSF).
    method : str
        Interpolation method of scipy.interpolate.RegularGridInterpolator (default "linear").

    Returns
    -------
    interpolator : callable
        interpolator(points) with points of shape (N, 3): (wavelength, IFU y offset, IFU x offset).
    """
    with fits.open(breadspsf_filename) as hdulist:
        epsfs = hdulist["EPSFS"].data.astype(float)
        units = hdulist["EPSFS"].header.get("BUNIT", "").strip()
        wv_vec = hdulist["WAVE"].data
        x_vec = hdulist["X"].data[0, :]  # X and Y are 2d meshgrids, x along the columns
        y_vec = hdulist["Y"].data[:, 0]
    if units != "[MJy/sr]/[1MJy]":
        raise ValueError(f"Unexpected BreadsPSF units {units} in {breadspsf_filename}, expected [MJy/sr]/[1MJy]")
    # Wavelength slices without any finite value (e.g. the first one of some BreadsPSFs) are dropped: interpolating
    # towards them would bias the model. The remaining nans (corners of the field of view at some wavelengths, far from
    # the center) are set to 0.
    has_values = np.any(np.isfinite(epsfs), axis=(1, 2))
    wv_vec = wv_vec[has_values]
    epsfs = epsfs[has_values]
    epsfs[~np.isfinite(epsfs)] = 0.0
    psf_interp = RegularGridInterpolator((wv_vec, y_vec, x_vec), epsfs, method=method, bounds_error=False,
                                         fill_value=0.0)

    def interpolator(points):
        points = np.atleast_2d(points)
        values = psf_interp(points)
        outside_wavelengths = (points[:, 0] < wv_vec[0]) | (points[:, 0] > wv_vec[-1])
        values[outside_wavelengths] = np.nan
        return values

    # wavelength range of the BreadsPSF, used by the forward model to select the pixels
    interpolator.wv_min = float(wv_vec[0])
    interpolator.wv_max = float(wv_vec[-1])
    return interpolator


def iso_psf_jwst_ifu_cal(nonlin_paras, dataobj, template_func=None, radius_as=0.2, badpixfraction=0.75,
                         fix_parameters=None, fix_fitting_region_around_xy=None, breadspsf_interp=None):
    """
    Forward model of a single isolated point source in JWST IFU data (NIRSpec or MIRI cal files, or a combination of
    them), with a known spectrum. It is meant for the astrometry of the stars in a field: the position (x, y) of the
    source is the only nonlinear parameter, and the only linear parameter is the scaling of the template spectrum.
    There is no starlight (speckle) or background component.

    Two PSF models are possible:
    - STPSF (default, breadspsf_interp=None): the effective PSF computed at the reference wavelength WV0
      (dataobj.webbpsf_interp and dataobj.breads_header['WBPSFWV0'], from compute_webbpsf_model or
      reload_webbpsf_model), magnified with wavelength:
          model = scaling * template(wavelength) * PSF((x_pix - x) * WV0 / wavelength, (y_pix - y) * WV0 / wavelength) / area
      where "area" is the pixel area (dataobj.area2d) weighted by the PSF model, which converts the fitted flux from
      MJy/sr to MJy, as in hc_atmgrid_splinefm_jwst_ifu_cal and fitpsf.
    - BreadsPSF (breadspsf_interp from breadspsf_interpolator): the full BreadsPSF cube, interpolated in 3D (wavelength,
      IFU y, IFU x) at each pixel, without scaling a single PSF with wavelength:
          model = scaling * template(wavelength) * BreadsPSF(wavelength, ifu_y_pix - ifu_y, ifu_x_pix - ifu_x)
      The BreadsPSF is in [MJy/sr]/[1MJy], so no pixel area conversion is needed. It is defined in IFU coordinates: if
      the data object is in sky coordinates, the offsets of the pixels from the point source are rotated to IFU
      coordinates (dataobj.east2V2_deg, as in get_ifu_coords). Pixels at wavelengths outside of the BreadsPSF are not
      fitted.
    In both cases, with a template in MJy, the fitted linear parameter is the ratio of the flux of the source to the
    template (1 if the template is right).

    Parameters
    ----------
    nonlin_paras : list or array
        [x, y]: position of the point source in arcsec, in the coordinates of the data object (dataobj.x and
        dataobj.y: RA and Dec offsets if dataobj.breads_header['COORDS'] is sky, IFU x and y if it is ifu).
        Note the order (x first), unlike hc_atmgrid_splinefm_jwst_ifu_cal ([..., y, x]).
    dataobj : breads.instruments.jwst_IFUs.JWST_IFUs (e.g. JWSTNirspec_cal or JWSTNirspec_multiple_cals)
        Calibrated data object in MJy/sr. With the STPSF model, its STPSF must be loaded (dataobj.webbpsf_interp).
    template_func : callable
        Spectrum of the point source in MJy as a function of wavelength in micron, e.g. a scipy interp1d object. It
        should return nan outside of its wavelength range: those pixels are not fitted.
    radius_as : float (default 0.2 arcsec)
        Only the pixels closer than radius_as to the point source (or to fix_fitting_region_around_xy) are fitted.
    badpixfraction : float (default 0.75)
        If more than this fraction of the pixels in the fitted region are bad, no fit is done: empty arrays are
        returned (fitfm then returns nans).
    fix_parameters : list or None
        To fix some of the nonlinear parameters: same length as the full [x, y] list, with None for the parameters
        that are fitted and the fixed value for the others. nonlin_paras then only contains the fitted parameters.
    fix_fitting_region_around_xy : (float, float) or None
        If given, the fitted pixels are the ones closer than radius_as to this fixed position instead of the position
        of the point source. Use it with an optimizer or a sampler: the data vector d must not change from one call to
        the next for the log likelihoods to be comparable (see breads.fit.fitfm). With the BreadsPSF, the pixels outside
        of its wavelength range are excluded independently of the position, so d does not change either.
    breadspsf_interp : callable or None
        None (default): STPSF model. Otherwise the BreadsPSF interpolator of breadspsf_interpolator(filename): called
        with points (wavelength, IFU y offset, IFU x offset) of shape (N, 3), with attributes wv_min and wv_max.

    Returns
    -------
    d : 1d array
        Data (MJy/sr) of the fitted pixels, without bad pixels (no nans).
    M : 2d array of shape (N_data, 1)
        Linear model: the template times the PSF at the position of the point source (in MJy/sr per unit scaling).
    s : 1d array
        Noise (standard deviation) of the fitted pixels, matching d.
    extra_outputs : dict
        "N_planet_linparas": 1; "where_fitted": the indices of the fitted pixels in the 2d arrays of dataobj;
        "wvs", "xs", "ys": the wavelengths and coordinates of the fitted pixels.
    """
    # Full list of nonlinear parameters, with the fixed ones put back
    if fix_parameters is not None:
        _nonlin_paras = np.array(fix_parameters, dtype=object)
        _nonlin_paras[np.where(np.array(fix_parameters, dtype=object) == None)] = nonlin_paras
        _nonlin_paras = _nonlin_paras.astype(float)
    else:
        _nonlin_paras = np.array(nonlin_paras, dtype=float)
    x_source, y_source = _nonlin_paras[0], _nonlin_paras[1]

    use_breadspsf = breadspsf_interp is not None
    if dataobj.breads_header["DATAUNIT"] != 'MJy/sr':
        raise TypeError("dataobj.breads_header['DATAUNIT'] must be 'MJy/sr'")
    if not use_breadspsf and getattr(dataobj, "webbpsf_interp", None) is None:
        raise ValueError("The STPSF model of the data object is not loaded (dataobj.webbpsf_interp is None): run "
                         "compute_webbpsf_model or reload_webbpsf_model first, or give breadspsf_interp.")
    if template_func is None:
        raise ValueError("template_func (spectrum of the point source in MJy) is required.")

    data = dataobj.data
    noise = dataobj.noise
    bad_pixels = dataobj.bad_pixels
    x_array = dataobj.x
    y_array = dataobj.y
    wvs = dataobj.wavelengths

    extra_outputs = {"N_planet_linparas": 1}
    N_linpara = 1

    # Pixels in the fitted region
    if fix_fitting_region_around_xy is None:
        x_center, y_center = x_source, y_source
    else:
        x_center, y_center = fix_fitting_region_around_xy
    distance = np.sqrt((x_array - x_center) ** 2 + (y_array - y_center) ** 2)
    in_region = distance < radius_as  # False where the coordinates are nan

    template = template_func(wvs)
    valid = (in_region
             & np.isfinite(data)
             & np.isfinite(noise)
             & np.isfinite(bad_pixels)
             & np.isfinite(template)
             & (noise != 0))
    if use_breadspsf:
        # pixels at wavelengths outside of the BreadsPSF are not fitted
        valid &= (wvs >= breadspsf_interp.wv_min) & (wvs <= breadspsf_interp.wv_max)
    else:
        valid &= np.isfinite(dataobj.area2d)
    where_fitted = np.where(valid)
    N_data = np.size(where_fitted[0])

    # Don't fit if too many pixels of the region are bad
    if N_data == 0 or N_data <= (1 - badpixfraction) * np.sum(in_region):
        print(f"WARNING: too many bad pixels around x={x_center} arcsec, y={y_center} arcsec")
        return np.array([]), np.array([]).reshape(0, N_linpara), np.array([]), extra_outputs

    d = data[where_fitted]
    s = noise[where_fitted]
    w = wvs[where_fitted]
    x = x_array[where_fitted]
    y = y_array[where_fitted]
    extra_outputs["where_fitted"] = where_fitted
    extra_outputs["wvs"] = w
    extra_outputs["xs"] = x
    extra_outputs["ys"] = y

    if use_breadspsf:
        # BreadsPSF cube interpolated in 3D at the offsets of the pixels from the source, in IFU coordinates
        if "sky" in dataobj.breads_header["COORDS"]:
            dx_ifu, dy_ifu = rotate_coordinates(x - x_source, y - y_source, dataobj.east2V2_deg, flipx=False)
        else:
            dx_ifu, dy_ifu = x - x_source, y - y_source
        psf_model = breadspsf_interp(np.stack([w, dy_ifu, dx_ifu], axis=1))  # [MJy/sr]/[1MJy]
    else:
        # STPSF at the reference wavelength, magnified with wavelength
        wv0 = dataobj.breads_header['WBPSFWV0']
        psf_model = dataobj.webbpsf_interp((x - x_source) * wv0 / w, (y - y_source) * wv0 / w)
        # Convert from MJy/sr to MJy: divide by the pixel area weighted by the PSF model
        psf_sum = np.nansum(psf_model)
        if psf_sum <= 0:
            # The point source is too far from all the fitted pixels: the model is zero
            return d, np.zeros((N_data, N_linpara)), s, extra_outputs
        mean_area = np.nansum(dataobj.area2d[where_fitted] * psf_model) / psf_sum
        psf_model = psf_model / mean_area

    # Times the template spectrum (MJy): the linear parameter is the flux ratio of the source to the template
    M = (psf_model * template[where_fitted])[:, None]

    return d, M, s, extra_outputs
