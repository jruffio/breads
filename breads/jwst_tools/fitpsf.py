import itertools
import warnings
from glob import glob
import numpy as np
import os

import astropy.io.fits as pyfits
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
import matplotlib.gridspec as gridspec

from astropy import constants as const
from astropy import units as u
from astropy.table import Table
from scipy.ndimage import map_coordinates
from scipy.interpolate import CloughTocher2DInterpolator, LinearNDInterpolator
from scipy.spatial import Delaunay
import hashlib
from copy import copy as _shallow_copy
from scipy.interpolate import interp1d
from scipy.optimize import minimize
import progressbar
from scipy.stats import median_abs_deviation
from scipy.interpolate import RegularGridInterpolator


from breads.utils import rotate_coordinates

def fitpsf(dataobj, ref_dataobj = None,
           use_stpsf = False,use_breadspsf = None,
           stpsfs=None, stpsfX = None, stpsfY = None,
           out_filename=None, IWA=0, OWA=np.inf, mppool=None,
           init_centroid=None, fit_centroid=True, fit_angle = False,
           ann_width=None, padding=None, sector_area=None,
           linear_interp=True, rotate_psf=0.0, flipx=False,debug_wv_range=None,overwrite=False,
           stis_spectrum=None,poly_deg_coords=2,poly_deg_flux=1,
            wv_min = None,wv_max = None,
           ifu_x_min=None, ifu_x_max=None, ifu_y_min=None, ifu_y_max=None):
    """Fit a model PSF (psfs, psfX, psfY) to a combined dataset (dataobj_list).

    Parameters
    ----------
    dataobj : JWSTNirspec_multiple_cals object
        Combined dataset from multiple cal files
    ref_dataobj : JWSTNirspec_multiple_cals object
        Reference dataset to be fitted to dataobj.
    use_stpsf : bool
        Use STPSF for fitting. Use default BREADS features to define stpsfs, stpsfX, and stpsfY.
    use_breadspsf : str
        Basename of the BreadsPSF. eg "J1757132_G395H_nrs2.fits". BreadsPSF are assumed to be saved in os.path.join(BREADS_DATA_ENV, "BreadsPSF").
    stpsfs : np.array
        3D array of model PSFs. Needs to be defined on the same wv_sampling as dataobj.
    stpsfX : np.array
        X coordinates of the model PSF samples: 3D array (one 2D grid per wavelength), or a 2D array shared by all
        the wavelengths.
    stpsfY : np.array
        Same as stpsfX for the Y coordinates.
    out_filename : None
        If not None, save the best fit parameters and model to this filename as a fits file.
    IWA : float
        Inner Working Angle of the region to be fitted
    OWA : float
        Outer Working Angle of the region to be fitted
    ifu_x_min, ifu_x_max, ifu_y_min, ifu_y_max : float or None
        Optional rectangular mask in IFU coordinates (arcsec, the coordinates of dataobj.get_ifu_coords(), whatever the
        coordinate frame of dataobj): only the pixels with ifu_x_min < x < ifu_x_max and ifu_y_min < y < ifu_y_max are
        fitted, in addition to the IWA/OWA mask. None (default): no bound on that side.
    mppool : multiprocessing.Pool
            If not None, use this multiprocessing pool to parallelize the PSF fitting across wavelengths. If None, do not parallelize.
    init_centroid : (float, float)
        Initial guess for the centroid of the PSF (x_init,y_init)
    fit_centroid : bool
        Whether to fit the centroid of the PSF. If False, the centroid is fixed at init_centroid.
    fit_angle : bool
        Whether to fit the rotation angle of the PSF. If False, the angle is fixed at rotate_psf.
    ann_width : float
        Width of the annuli in arcsec.
    padding : float
        Padding in arcsec to make the fitting region slightly bigger than the sectors.
    sector_area : float
        Target sector area to define the azimuthal divisions of each annulus. The smaller the sector_area, the more sectors in an annulus.
        With this definition, there are more sectors for larger annuli.
    linear_interp : bool
        Whether to use linear interpolation or CloughTocher2DInterpolator for interpolating the PSF.
    rotate_psf : None
        Typically should not need to be modified. This function performs the fit in BREADS ifu coordinate leverage dataobj.get_ifu_coords() method.
        Rotate the model by some angle.
    flipx : None
        Typically should not need to be modified, default behavior checks whether the input is STPSF or BREADS data object.
        Flip the x axis of the model being fitted. This is needed for because the convention is different for stpsf and the BREADS ifu coordinates.
    debug_wv_range : (min_wv, max_wv)
        Range of wavelengths in which to perform the fit. This is for debugging purposes, to only fit a subset of wavelengths.
    overwrite : bool
        Whether to overwrite the output file if it already exists. Default is False, which means that if the output file already exists, the function will load the results from the file instead of recomputing.
    stis_spectrum : str
        Filename of a calspec file. e.g. 1808347_stiswfc_006.fits from https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools/astronomical-catalogs/calspec
        Used for flux calibration derivation.
    wv_min : float
        Don't include wavelength less than wv_min in the fit. If None, default is 10% of the bandpass mask on the edges.
    wv_max : float
        Don't include wavelength greater than wv_max in the fit. If None, default is 10% of the bandpass mask on the edges.

    Returns
    -------
    bestfit_paras :
        Array of size (N_sectors, N_wavelengths, 5) with the best fit parameters. The last dimension is as follow:
        1/ Estimated flux BEFORE fitting centroid (using init_centroid)
        2/ Esitmated flux AFTER fitting centroid
    _d :
    bestfit_model :
    residuals :



        bestfit_paras = np.full((out[0].shape[0],np.size(dataobj.wv_sampling), 5), np.nan)  # flux_init, flux,ra,dec,angle

    """
    if 'MJy/sr' not in dataobj.breads_header["DATAUNIT"]:
        raise Exception("Input data should be MJy/sr, not "+dataobj.breads_header["DATAUNIT"])

    if "regwvs" not in dataobj.breads_header['COORDS']:
        raise ValueError("Data needs to be interpolated on a regular wavelength grid. Please run compute_interpdata_regwvs().")

    if out_filename is not None and not overwrite:
        if len(glob(out_filename)) >= 1:
            print("File found. Not recomputing. Instead loading "+out_filename)
            with pyfits.open(out_filename) as hdul:
                bestfit_paras = hdul["BESTPARA"].data
                bestfit_model = hdul["BESTMODL"].data
                residuals = hdul["RESIDUAL"].data
            return bestfit_paras, dataobj.data, bestfit_model, residuals

    if padding is None:
        padding = 0.0


    if use_stpsf:
        webbpsf_reload = dataobj.reload_webbpsf_model()
        if webbpsf_reload is None:
            print("Did not find a STPSF, computing it now, but it will take a while.")
            webbpsf_reload = dataobj.compute_webbpsf_model(save_utils=True, mppool= mppool)
        _, _, stpsfs, _, webbpsf_x, webbpsf_y, _, _ = webbpsf_reload
        # same sample positions at every wavelength: one 2D grid, not a copy per wavelength (user, 2026-12-22)
        stpsfX, stpsfY = webbpsf_x, webbpsf_y
        flipx = True
    elif use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
        BREADS_DATA_ENV = os.getenv('BREADS_DATA')
        if isinstance(use_breadspsf, bool) and use_breadspsf:
            if dataobj.priheader['INSTRUME'].strip() != 'NIRSPEC':
                raise ValueError("use_breadspsf=True only selects a default BreadsPSF for NIRSpec: give the BreadsPSF file name instead.")
            grating = dataobj.priheader['GRATING'].strip()
            detector = dataobj.priheader['DETECTOR'].strip().lower()
            if os.path.exists(os.path.join(BREADS_DATA_ENV, "BreadsPSF", f"HD163466_J1757132_{grating}_{detector}.fits")):
                use_breadspsf_str = f"HD163466_J1757132_{grating}_{detector}.fits"
            else:
                use_breadspsf_str = f"J1757132_{grating}_{detector}.fits"
        elif isinstance(use_breadspsf, str):
            use_breadspsf_str = use_breadspsf
        breadsPSF_path = os.path.join(BREADS_DATA_ENV, "BreadsPSF",use_breadspsf_str)
        hdulist = pyfits.open(breadsPSF_path)
        stpsfs = hdulist['EPSFS'].data
        psf_X = hdulist['X'].data
        psf_Y = hdulist['Y'].data
        _wv_sampling = hdulist['WAVE'].data
        if getattr(dataobj, "wv_sampling", None) is not None:
            if np.size(dataobj.wv_sampling) != np.size(_wv_sampling) or not np.allclose(dataobj.wv_sampling, _wv_sampling):
                raise Exception("BreadsPSF wavelength sampling is different from the one in the data object.")
        # same sample positions at every wavelength: one 2D grid, not a copy per wavelength (user, 2026-12-22)
        stpsfX, stpsfY = psf_X, psf_Y
        hdulist.close()
        flipx = False

    if rotate_psf is None:
        rotate_psf = 0.0

    if init_centroid is None:
        init_centroid = np.array([0, 0])
        init_paras = init_centroid
    else:
        # convert init_centroid to ifu coordinates if coordinates are sky originally. Fitting is done in ifu coordinates.
        if "sky" in dataobj.breads_header['COORDS']:
            _out = dataobj.get_ifu_coords(ras=init_centroid[0], decs=init_centroid[1])
            init_paras = (float(_out[0]),float(_out[1]))
        elif "ifu" in dataobj.breads_header['COORDS']:
            init_paras = np.array(init_centroid)

    # only process frames with wavelength index between debug_init and debug_end
    if debug_wv_range is None:
        # debug_wv_range = (dataobj.wv_sampling[0],dataobj.wv_sampling[-1])
        debug_init = 0
        debug_end = np.size(dataobj.wv_sampling)
    else:
        debug_init = np.searchsorted(dataobj.wv_sampling, debug_wv_range[0], side='right')
        debug_end = np.searchsorted(dataobj.wv_sampling, debug_wv_range[1], side='left')
        print("Debugging mode. Only fitting wavelengths between:", debug_wv_range)


    if ref_dataobj is not None:
        if not np.allclose(dataobj.wv_sampling, ref_dataobj.wv_sampling):
            raise Exception("wv_sampling is not identical between dataobj and ref_dataobj. Please interpolate the data on a common wavelength grid before running fitpsf.")

    _x,_y = dataobj.get_ifu_coords()
    _d = dataobj.data
    _e = dataobj.noise
    _bp = dataobj.bad_pixels
    # Optional rectangular mask in IFU coordinates: the pixels outside are treated as bad pixels in the fit
    outside_ifu_box = None
    if ifu_x_min is not None or ifu_x_max is not None or ifu_y_min is not None or ifu_y_max is not None:
        outside_ifu_box = np.zeros(np.shape(_x), dtype=bool)
        with np.errstate(invalid="ignore"):
            if ifu_x_min is not None:
                outside_ifu_box |= ~(_x > ifu_x_min)
            if ifu_x_max is not None:
                outside_ifu_box |= ~(_x < ifu_x_max)
            if ifu_y_min is not None:
                outside_ifu_box |= ~(_y > ifu_y_min)
            if ifu_y_max is not None:
                outside_ifu_box |= ~(_y < ifu_y_max)
        _bp = np.array(_bp, dtype=float)
        _bp[outside_ifu_box] = np.nan
    if ref_dataobj is not None:
        _psfX, _psfY = ref_dataobj.get_ifu_coords()
        _psfs = ref_dataobj.data
    else:
        _psfs, _psfX, _psfY = stpsfs, stpsfX, stpsfY
    # PSF sample positions: one 2D grid shared by all the wavelengths (STPSF, BreadsPSF), or one grid per wavelength
    # (3D stpsfX / stpsfY given by the caller, or ref_dataobj)
    psf_grid_shared = ref_dataobj is None and np.ndim(_psfX) == 2 and np.ndim(_psfs) == 3

    # Define output model and residual arrays
    bestfit_model = np.full(dataobj.data.shape, np.nan)
    residuals = np.full(dataobj.data.shape, np.nan)

    bestfit_paras_defined = False
    if mppool is None:
        print(f"\tPerforming serial PSF fit at {debug_end - debug_init} wavelengths.")

        for wv_id, wv in progressbar.progressbar(enumerate(dataobj.wv_sampling), max_value=len(dataobj.wv_sampling),
                                                min_poll_interval=1):
            if not (debug_init <= wv_id < debug_end):
                continue
            psfX_wv = _psfX if psf_grid_shared else _psfX[wv_id]
            psfY_wv = _psfY if psf_grid_shared else _psfY[wv_id]
            paras = linear_interp, _psfs[wv_id], psfX_wv, psfY_wv, rotate_psf,flipx, \
                _x[:, wv_id], _y[:, wv_id], _d[:, wv_id], _e[:,wv_id], _bp[:, wv_id], \
                IWA, OWA, fit_centroid, fit_angle, init_paras, ann_width, padding, sector_area
            out = _fit_wpsf_task(paras)
            if not bestfit_paras_defined:
                bestfit_paras = np.full((out[0].shape[0],np.size(dataobj.wv_sampling), 5), np.nan)  # flux_init, flux,ra,dec,angle
                bestfit_paras_defined = True
            bestfit_paras[:,wv_id, :] = out[0]
            bestfit_model[:, wv_id] = out[1]
            residuals[:, wv_id] = _d[:, wv_id] - out[1]

    else:
        print(f"\tPerforming parallelized PSF fit at {debug_end - debug_init} wavelengths.")

        output_lists = [o for o in progressbar.progressbar(mppool.imap(_fit_wpsf_task,
                                  zip(itertools.repeat(linear_interp),
                                      _psfs[debug_init:debug_end],
                                      itertools.repeat(_psfX) if psf_grid_shared else _psfX[debug_init:debug_end],
                                      itertools.repeat(_psfY) if psf_grid_shared else _psfY[debug_init:debug_end],
                                      itertools.repeat(rotate_psf),
                                      itertools.repeat(flipx),
                                      _x.T[debug_init:debug_end],
                                      _y.T[debug_init:debug_end],
                                      _d.T[debug_init:debug_end],
                                      _e.T[debug_init:debug_end],
                                      _bp.T[debug_init:debug_end],
                                      itertools.repeat(IWA),
                                      itertools.repeat(OWA),
                                      itertools.repeat(fit_centroid),
                                      itertools.repeat(fit_angle),
                                      itertools.repeat(init_paras),
                                      itertools.repeat(ann_width),
                                      itertools.repeat(padding),
                                      itertools.repeat(sector_area))),
                                        max_value=int(debug_end - debug_init), min_poll_interval=1)]

        for out_id, out in progressbar.progressbar(enumerate(output_lists), max_value=len(output_lists), min_poll_interval=1):
            if not bestfit_paras_defined:
                bestfit_paras = np.full((out[0].shape[0],np.size(dataobj.wv_sampling), 5), np.nan)  # flux_init, flux,ra,dec,angle
                bestfit_paras_defined = True
            bestfit_paras[:,debug_init+out_id, :] = out[0]
            bestfit_model[:, debug_init+out_id] = out[1]
            residuals[:, debug_init+out_id] = _d[:, debug_init+out_id] - out[1]

    if use_stpsf:
        # Get the median pixel area for the point source
        rescale_flux = np.nansum(dataobj.area2d*bestfit_model)/np.nansum(bestfit_model)
        bestfit_paras[:,:,0:2] *= rescale_flux # convert from MJy/sr to MJy

    # Pixels outside the IFU rectangle were not fitted (bad pixels for the fit), but the model of each sector is
    # written for all its pixels, bad or not (so that bad pixels inside an IWA/OWA annulus get a model). Remove the
    # model and residuals outside the rectangle, so that the saved arrays and the plots only show the fitted region, as
    # with IWA/OWA. Done after the flux rescaling above, so the fitted values are unchanged.
    if outside_ifu_box is not None:
        bestfit_model[outside_ifu_box] = np.nan
        residuals[outside_ifu_box] = np.nan

    # convert best fit coords from ifu coordinates to the original ones
    for k in range(bestfit_paras.shape[0]):
        if "sky" in dataobj.breads_header['COORDS']:
            bestfit_paras[:,:,2], bestfit_paras[:,:,3] = dataobj.get_sky_coords(ifux=bestfit_paras[:,:,2], ifuy=bestfit_paras[:,:,3])
        elif "ifu" in dataobj.breads_header['COORDS']:
            pass # the fitting was done in ifu coordinates, so nothing to do.

    if out_filename is not None:
        bestfit_paras_header = {"FLUXUNIT": "MJy", "COORDS": dataobj.breads_header['COORDS'],
                                "COORUNIT": dataobj.breads_header['COORUNIT']}
        wpsfsfit_header = {"INIT_ANG": rotate_psf, "INIT_X": init_paras[0], "INIT_Y": init_paras[1]}
        # rectangular mask in IFU coordinates, if any
        for key, value in [("IFUXMIN", ifu_x_min), ("IFUXMAX", ifu_x_max), ("IFUYMIN", ifu_y_min), ("IFUYMAX", ifu_y_max)]:
            if value is not None:
                wpsfsfit_header[key] = float(value)
        _breads_header = dataobj.breads_header
        _breads_header.update(_handle_nan_header_dict(wpsfsfit_header))
        hdulist = pyfits.HDUList()
        hdulist.append(pyfits.PrimaryHDU(header=dataobj.priheader))
        hdulist.append(pyfits.ImageHDU(data=bestfit_paras, name = "BESTPARA",header=pyfits.Header(cards=bestfit_paras_header)))
        hdulist.append(pyfits.ImageHDU(data=bestfit_model, name = "BESTMODL"))
        hdulist.append(pyfits.ImageHDU(data=residuals, name = "RESIDUAL"))
        hdulist.append(pyfits.ImageHDU(header=_breads_header,name="BREADS"))
        hdulist.writeto(out_filename, overwrite=True)
        hdulist.close()

        poly_centroid_filename = out_filename.replace(".fits", "_poly_centroid_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        poly_fluxcal_filename = out_filename.replace(".fits", "_poly_fluxcal_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        plot_filename = out_filename.replace(".fits", "_results.png")
        analyze_fitpsf_results(dataobj,bestfit_paras,stis_spectrum=stis_spectrum,poly_deg_coords=poly_deg_coords,poly_deg_flux=poly_deg_flux,
                               poly_centroid_filename=poly_centroid_filename,poly_fluxcal_filename=poly_fluxcal_filename,plot_filename=plot_filename,
                           wv_min = wv_min,wv_max = wv_max)

        plot_filename = out_filename.replace(".fits", "2d_plot.png")
        if debug_wv_range is not None:
            wv0 = (debug_wv_range[0] + debug_wv_range[1]) / 2
        else:
            wv0 = (dataobj.wv_sampling[0] + dataobj.wv_sampling[-1]) / 2
        x_vec = np.arange(-OWA+init_centroid[0], OWA+init_centroid[0], 0.02)
        y_vec = np.arange(-OWA+init_centroid[1], OWA+init_centroid[1], 0.02)
        plot_fitpsf_2d_results(dataobj, bestfit_model, residuals, wv0=wv0,x_vec=x_vec,y_vec=y_vec,
                               overlay_pointcloud=False,plot_filename=plot_filename)


    return bestfit_paras, _d, bestfit_model, residuals

def _handle_nan_header_dict(d):
    """Replace non-finite floats with a FITS-safe placeholder before writing to header."""
    import math
    clean = {}
    for k, v in d.items():
        if isinstance(v, float) and not math.isfinite(v):
            clean[k] = 'NaN'
        else:
            clean[k] = v
    return clean


def _fit_wpsf_task(paras):
    """ Worker function for fitting a PSF model, for use in parallelized computations

    Parameters
    ----------
    paras : tuple containing many things
        paras = linear_interp, _psfs[wv_id], _psfX[wv_id], _psfY[wv_id], rotate_psf,flipx, \
            _x[:, wv_id], _y[:, wv_id], _d[:, wv_id], _e[:,wv_id], _bp[:, wv_id], \
            IWA, OWA, fit_centroid, fit_angle, init_paras, ann_width, padding, sector_area

    Returns
    -------

    """

    if len(paras) == 16:
        linear_interp, wepsf, wifuX, wifuY, east2V2_deg,flipx, _X, _Y, _Z, _Zerr, _Zbad, IWA, OWA, fit_cen, fit_angle, init_paras = paras
        ann_width, padding, sector_area = None, 0.0, None
    else:
        linear_interp, wepsf, wifuX, wifuY, east2V2_deg,flipx, _X, _Y, _Z, _Zerr, _Zbad, IWA, OWA, fit_cen, fit_angle, init_paras, ann_width, padding, sector_area = paras
    _R = np.sqrt((_X - init_paras[0]) ** 2 + (_Y - init_paras[1]) ** 2)
    _PA = np.arctan2(_X- init_paras[0], _Y- init_paras[1]) % (2 * np.pi)

    iterator_sectors = []
    if ann_width is None:
        rad_bounds = [(IWA, OWA)]
    else:
        rad_bounds = [(rmin, rmin + ann_width) for rmin in np.arange(IWA, OWA, ann_width)]
    for [r_min, r_max] in rad_bounds:
        # equivalent to using floor but casting as well
        if sector_area is None:
            curr_sep_N_subsections = 1
        else:
            curr_sep_N_subsections = np.max([int(np.pi * (r_max ** 2 - r_min ** 2) / sector_area), 1])
        # divide annuli into subsections : change method to defined the section. Now identical to parallelized
        dphi = 2 * np.pi / curr_sep_N_subsections
        phi_bounds_list = [[dphi * phi_i, dphi * (phi_i + 1)] for phi_i in
                           range(curr_sep_N_subsections)]
        phi_bounds_list[-1][1] = 2 * np.pi
        iterator_sectors.extend([((r_min, r_max), phi_bound) for phi_bound in phi_bounds_list])
    tot_sectors = len(iterator_sectors)

    out_paras = np.full((tot_sectors, 5), np.nan)
    out_model = np.full(_Z.shape, np.nan)
    for sector_id, sector in enumerate(iterator_sectors):
        rmin, rmax = sector[0]
        pamin, pamax = sector[1]
        if pamin < pamax:
            deltaphi = pamax - pamin + 2 * padding / np.mean([rmin, rmax])
        else:
            deltaphi = (2 * np.pi - (pamin - pamax)) + 2 * padding / np.mean([rmin, rmax])

        # If the length or the arc is higher than 2*pi, simply pick the entire circle.
        if deltaphi >= 2 * np.pi:
            pamin_pad = 0
            pamax_pad = 2 * np.pi
        else:
            pamin_pad = (pamin - padding / np.mean([rmin, rmax])) % (2.0 * np.pi)
            pamax_pad = (pamax + padding / np.mean([rmin, rmax])) % (2.0 * np.pi)

        rmin_pad = np.max([rmin - padding, 0.0])
        rmax_pad = rmax + padding
        if pamin_pad < pamax_pad:
            fit_sector = (rmin_pad <= _R) & (_R < rmax_pad) & (pamin_pad <= _PA) & (_PA < pamax_pad) & np.isfinite(_Zbad)
        else:
            fit_sector = (rmin_pad <= _R) & (_R < rmax_pad) & ((pamin_pad <= _PA) | (_PA < pamax_pad)) & np.isfinite(_Zbad)
        if pamin < pamax:
            sc_sector = (rmin <= _R) & (_R < rmax) & (pamin <= _PA) & (_PA < pamax) #& np.isfinite(_Zbad)
        else:
            sc_sector = (rmin <= _R) & (_R < rmax) & ((pamin <= _PA) | (_PA < pamax))# & np.isfinite(_Zbad)

        where_fit = np.where(fit_sector)
        if np.size(where_fit[0])<1:
            continue
        X, Y, Z, Zerr, Zbad = _X[where_fit], _Y[where_fit], _Z[where_fit], _Zerr[where_fit], _Zbad[where_fit]
        where_sc = np.where(sc_sector)
        if np.size(where_sc[0])<1:
            continue
        Xsc, Ysc = _X[where_sc], _Y[where_sc]

        where_wepsf_finite = np.where(np.isfinite(wepsf)*np.isfinite(wifuX)*np.isfinite(wifuY))
        if np.size(where_wepsf_finite[0])<3:
            continue
        wX, wY, wZ = wifuX[where_wepsf_finite], wifuY[where_wepsf_finite], wepsf[where_wepsf_finite]
        wX, wY = rotate_coordinates(wX, wY, -east2V2_deg, flipx=flipx)

        webbpsf_interp = _psf_interpolator(wX, wY, wZ, linear_interp=linear_interp)

        if fit_angle:
            p0 = np.array([0.0, 0.0, 0.0])
            simplex_init_steps = np.array([0.05, 0.05, 1 / 1000])
        else:
            p0 = np.array([0.0, 0.0])
            simplex_init_steps = np.array([0.05, 0.05])
        if init_paras is not None:
            p0 = np.array(init_paras)
        m0 = webbpsf_interp(X - p0[0], Y - p0[1])
        a0 = np.nansum(Z * m0 / Zerr ** 2) / np.nansum(m0 ** 2 / Zerr ** 2)
        initial_simplex = np.concatenate([p0[None, :], p0[None, :] + np.diag(simplex_init_steps)], axis=0)

        chi20 = _fitpsf_costfunc(p0, X, Y, Z, Zerr, webbpsf_interp)
        # Define the initial parameter values for the fit
        # Fit the data to the function
        try:
            if fit_cen:
                if not fit_angle and np.all(np.isfinite(Z)) and np.all(np.isfinite(Zerr)) and np.all(Zerr != 0):
                    ivar = 1.0 / Zerr ** 2
                    cost, cost_args = _fitpsf_costfunc_centroid, (X, Y, Z, Zerr, webbpsf_interp, ivar, Z * ivar)
                else:
                    cost, cost_args = _fitpsf_costfunc, (X, Y, Z, Zerr, webbpsf_interp)
                out = minimize(cost, p0, args=cost_args, method="Nelder-Mead", bounds=None,
                               options={"xatol": np.inf, "fatol": chi20 * 1e-12, "maxiter": 5e3,
                                        "initial_simplex": initial_simplex, "disp": False})
                if fit_angle:
                    xc, yc, th = out.x
                    wX, wY = rotate_coordinates(wX, wY, th, flipx=False)
                    webbpsf_interp = CloughTocher2DInterpolator((wX, wY), wZ, fill_value=0.0)
                else:
                    xc, yc = out.x
                    th = 0.0
            else:
                xc, yc, th = p0[0], p0[1], 0
            m = webbpsf_interp(X - xc, Y - yc)
            a = np.nansum(Z * m / Zerr ** 2) / np.nansum(m ** 2 / Zerr ** 2)
        except:
            a, xc, yc, th = np.nan, np.nan, np.nan, np.nan

        out_paras[sector_id, :] = np.array([a0, a, xc, yc, th])
        out_model[where_sc] = a * webbpsf_interp(Xsc - xc, Ysc - yc)
    return out_paras, out_model


# Define the function to fit
# ----------------------------------------------------------------------------------------------------------------------
# PSF interpolation helpers for _fit_wpsf_task (user, 2026-12-22).
# Why: the worker used to build LinearNDInterpolator((wX, wY), wZ) at every wavelength, which computes a Delaunay
# triangulation of all the PSF sample positions (~0.2 s for a 150 x 150 BreadsPSF grid) while the centroid fit itself
# takes ~0.01 s. The sample positions are the same at every wavelength (only the PSF values change), so:
# 1. the triangulation is computed once per process for each distinct set of sample positions and reused
#    (_get_psf_triangulation; bit-identical results, works for any irregular set of sample positions);
# 2. if the samples form a complete, axis-aligned regular grid (e.g. a BreadsPSF), the triangle of each point is found
#    from its grid cell instead of scipy's search through the triangulation (_GridTriangulationInterpolator; same
#    triangles and same barycentric weights, bit-identical). Irregular samples (e.g. a rotated STPSF, missing samples,
#    scattered points) use 1.
# Measured (claude_test/20261221_fitpsf_speedup): x20 per J1757132 exposure, x12-15 for an eps Eri sequence.

_psf_triangulation_cache = {}
_psf_grid_interpolator_cache = {}


def _psf_points_key(wX, wY):
    points = np.ascontiguousarray(np.column_stack([wX, wY]), dtype=np.float64)
    return points, hashlib.sha1(points.tobytes()).hexdigest()


def _get_psf_triangulation(wX, wY):
    """Delaunay triangulation of the PSF sample positions (wX, wY), computed once per process for each distinct set
    of positions (the key is a hash of the coordinates, so other positions get their own triangulation)."""
    points, key = _psf_points_key(wX, wY)
    tri = _psf_triangulation_cache.get(key)
    if tri is None:
        if len(_psf_triangulation_cache) > 4:  # bounded memory if the positions change often
            _psf_triangulation_cache.clear()
        tri = Delaunay(points)
        _psf_triangulation_cache[key] = tri
    return tri


class _GridTriangulationInterpolator:
    """
    Same piecewise-linear interpolation as scipy's LinearNDInterpolator on the Delaunay triangulation of a complete,
    axis-aligned regular grid of sample positions, with the triangle of each query point found from its grid cell
    (one division and one comparison) instead of a search through the triangulation. The triangles (which diagonal
    splits each cell) and their barycentric transforms are those of the scipy triangulation, so the results are the
    same. Values outside the grid (outside the convex hull of the samples) are fill_value, as for LinearNDInterpolator.
    Use with_values(values) to get an interpolator of given sample values (in the order of the triangulation points).
    """

    def __init__(self, tri, grid_x, grid_y, fill_value=0.0):
        self.x0, self.dx, self.nx = grid_x[0], grid_x[1] - grid_x[0], len(grid_x)
        self.y0, self.dy, self.ny = grid_y[0], grid_y[1] - grid_y[0], len(grid_y)
        self.fill_value = fill_value
        cell_i, cell_j = np.meshgrid(np.arange(self.nx - 1), np.arange(self.ny - 1), indexing="ij")
        cell_i, cell_j = cell_i.ravel(), cell_j.ravel()

        def triangle_at(u, v):
            """Triangle containing the point at (u, v) (fractions of a cell) of every cell."""
            return tri.find_simplex(np.column_stack([self.x0 + (cell_i + u) * self.dx,
                                                     self.y0 + (cell_j + v) * self.dy]))

        # (0.2, 0.4) is above the main diagonal and below the other one, (0.4, 0.2) below both, (0.8, 0.6) below the
        # main diagonal and above the other one: (0.2, 0.4) and (0.4, 0.2) are in different triangles only if the cell
        # is split along its main diagonal (0,0)-(1,1).
        t_a, t_b, t_c = triangle_at(0.2, 0.4), triangle_at(0.8, 0.6), triangle_at(0.4, 0.2)
        self.main_diagonal = t_a != t_c
        self.triangle_1 = np.where(self.main_diagonal, t_c, t_a)  # u > v (main diagonal) or u + v < 1 (other one)
        self.triangle_2 = np.where(self.main_diagonal, t_a, t_b)
        if np.any(self.triangle_1 < 0) or np.any(self.triangle_2 < 0):
            raise ValueError("grid cell outside the triangulation")
        self.transform = tri.transform  # (n_triangles, 3, 2)
        self.vertices = tri.simplices
        self.values = None

    def with_values(self, values):
        """Shallow copy of this interpolator with the given sample values (the grid tables are shared)."""
        out = _shallow_copy(self)
        out.values = np.asarray(values, dtype=np.float64)
        return out

    def __call__(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        fx = (x - self.x0) / self.dx
        fy = (y - self.y0) / self.dy
        inside = (fx >= 0) & (fx <= self.nx - 1) & (fy >= 0) & (fy <= self.ny - 1)
        out = np.full(x.shape, self.fill_value, dtype=np.float64)
        if not np.any(inside):
            return out
        i = np.minimum(np.floor(fx[inside]).astype(np.int64), self.nx - 2)  # last grid line: last cell
        j = np.minimum(np.floor(fy[inside]).astype(np.int64), self.ny - 2)
        u, v = fx[inside] - i, fy[inside] - j
        cell = i * (self.ny - 1) + j
        first = np.where(self.main_diagonal[cell], u > v, u + v < 1)
        triangle = np.where(first, self.triangle_1[cell], self.triangle_2[cell])
        T = self.transform[triangle]
        dx = x[inside] - T[:, 2, 0]
        dy = y[inside] - T[:, 2, 1]
        c0 = T[:, 0, 0] * dx + T[:, 0, 1] * dy
        c1 = T[:, 1, 0] * dx + T[:, 1, 1] * dy
        c2 = 1.0 - c0 - c1
        vertices = self.vertices[triangle]
        out[inside] = (c0 * self.values[vertices[:, 0]] + c1 * self.values[vertices[:, 1]]
                       + c2 * self.values[vertices[:, 2]])
        return out


def _get_psf_grid_interpolator(wX, wY):
    """_GridTriangulationInterpolator of the PSF sample positions if they form a complete, axis-aligned regular grid,
    else None (computed once per process for each distinct set of positions)."""
    points, key = _psf_points_key(wX, wY)
    if key in _psf_grid_interpolator_cache:
        return _psf_grid_interpolator_cache[key]
    grid = None
    unique_x, unique_y = np.unique(wX), np.unique(wY)
    if unique_x.size * unique_y.size == np.size(wX) and unique_x.size > 2 and unique_y.size > 2:
        step_x, step_y = np.diff(unique_x), np.diff(unique_y)
        if np.allclose(step_x, step_x[0], rtol=1e-6, atol=0) and np.allclose(step_y, step_y[0], rtol=1e-6, atol=0):
            try:
                grid = _GridTriangulationInterpolator(_get_psf_triangulation(wX, wY), unique_x, unique_y)
            except ValueError:
                grid = None
    if len(_psf_grid_interpolator_cache) > 4:
        _psf_grid_interpolator_cache.clear()
    _psf_grid_interpolator_cache[key] = grid
    return grid


def _psf_interpolator(wX, wY, wZ, linear_interp=True):
    """Interpolator of the PSF values wZ at the sample positions (wX, wY), as LinearNDInterpolator((wX, wY), wZ,
    fill_value=0.0) (or CloughTocher2DInterpolator if not linear_interp), reusing the triangulation and, for a regular
    grid, the grid-cell lookup (see above)."""
    if linear_interp:
        grid = _get_psf_grid_interpolator(wX, wY)
        if grid is not None:
            return grid.with_values(wZ)
        return LinearNDInterpolator(_get_psf_triangulation(wX, wY), wZ, fill_value=0.0)
    return CloughTocher2DInterpolator(_get_psf_triangulation(wX, wY), wZ, fill_value=0.0)


def _fitpsf_costfunc_centroid(paras, _x, _y, data, error, _webbpsf_interp, ivar, data_ivar):
    """
    Same chi2 as _fitpsf_costfunc for the centroid-only fit (paras = (Xc, Yc)), faster: no rotation call (the angle
    is 0), inverse variance ivar = 1/error**2 and data * ivar precomputed once per wavelength, plain sums instead of
    nansum (the caller only uses it when data and error are all finite). Falls back to _fitpsf_costfunc if the
    interpolated PSF has non-finite values or for 3 parameters. Results differ from _fitpsf_costfunc only by rounding
    (centroids within ~1e-8 arcsec; user, 2026-12-22).
    """
    if len(paras) != 2:
        return _fitpsf_costfunc(paras, _x, _y, data, error, _webbpsf_interp)
    znew = _webbpsf_interp(_x - paras[0], _y - paras[1])
    if not np.all(np.isfinite(znew)):
        return _fitpsf_costfunc(paras, _x, _y, data, error, _webbpsf_interp)
    A = np.sum(data_ivar * znew) / np.sum(znew ** 2 * ivar)
    res = data - A * znew
    return np.sum(res ** 2 * ivar)


def _fitpsf_costfunc(paras, _x, _y, data, error, _webbpsf_interp):
    """ Cost function used in PSF fitting

    Parameters
    ----------
    paras : tuple of floats
        Parameters for registering and aligning the PSF to the data.
        either (Xc, Yc) with 2 elements, or (Xc, Yc, Theta) with 3 elements.
        If only 2 elements, then Theta is set to 0
        Xc and Yc are the center location relative to the _x and _y parameters.
        Theta is a rotation angle for rotating the PSF to align.
    _x : ndarray
        X coordinates
    _y : ndarray
        Y coordinates
    data : ndarray
        Observed/measured PSF data to be fit
    error : ndarray
        Uncertainty in observed data to be fit
    _webbpsf_interp : interpolator object
        PSF interpolator object, used to obtain the shifted and aligned PSF

    Returns
    -------

    """
    if len(paras) == 2:
        xc, yc = paras
        th = 0
    else:
        xc, yc, th = paras
    _x_diff, _y_diff = rotate_coordinates(_x - xc, _y - yc, -th, flipx=False)
    znew = _webbpsf_interp(_x_diff, _y_diff)
    A = np.nansum(data * znew / error ** 2) / np.nansum(znew ** 2 / error ** 2)
    res = data - A * znew
    chi2 = np.nansum((res / error) ** 2)
    return chi2

def analyze_fitpsf_results(dataobj,bestfit_paras,poly_deg_coords = 4,poly_deg_flux=1, stis_spectrum=None,
                           poly_centroid_filename=None,poly_fluxcal_filename=None,plot_filename=None,
                           wv_min = None,wv_max = None):
    """
    Analyze the results of fitpsf, including fitting polynomials to the best fit centroids as a function of wavelength, and deriving a flux calibration if a stis_spectrum is provided.

    Parameters
    ----------
    dataobj : JWSTNirspec_multiple_cals object
        The data object that was fitted in fitpsf. Used for accessing the wavelength sampling and other metadata.
    bestfit_paras : ndarray
        The best fit parameters obtained from fitpsf, of shape (N_sectors, N_wavelengths, 5).
    stis_spectrum : str
        Filename of a calspec file. e.g. 1808347_stiswfc_006.fits from https://www.stsci.edu/hst/instrumentation/reference-data-for-calibration-and-tools/astronomical-catalogs/calspec
        Used for flux calibration derivation.
    poly_centroid_filename : str
        If not None, save the polynomial coefficients for the centroid fits to this filename as a text file.
    poly_fluxcal_filename : str
        If not None, save the polynomial coefficients for the flux calibration fits to this filename as a text file.
    plot_filename : str
        If not None, save a plot of the best fit fluxes and centroids as a function of wavelength.
    wv_min : float
        Don't include wavelength less than wv_min in the fit. If None, default is 10% of the bandpass mask on the edges.
    wv_max : float
        Don't include wavelength greater than wv_max in the fit. If None, default is 10% of the bandpass mask on the edges.

    Returns
    -------
    poly_p_x : ndarray
        Polynomial coefficients for the best fit X centroids as a function of wavelength.
    poly_p_y : ndarray
        Polynomial coefficients for the best fit Y centroids as a function of wavelength.
    poly_p_flux : ndarray or None
        Polynomial coefficients for the flux calibration as a function of wavelength, or None if stis_spectrum is not provided.

    """
    _med_bestfit_paras = np.nanmean(bestfit_paras, axis=0)

    if wv_min is None:
        _wv_min = dataobj.wv_sampling[0] + 0.1 * (dataobj.wv_sampling[-1] - dataobj.wv_sampling[0])
    else:
        _wv_min = wv_min
    if wv_max is None:
        _wv_max = dataobj.wv_sampling[-1] - 0.1 * (dataobj.wv_sampling[-1] - dataobj.wv_sampling[0])
    else:
        _wv_max = wv_max
    wherefinite = np.where(np.isfinite(_med_bestfit_paras[:, 2]) * (dataobj.wv_sampling > _wv_min) * (dataobj.wv_sampling < _wv_max))
    _w, _c = dataobj.wv_sampling[wherefinite], _med_bestfit_paras[:, 2][wherefinite]
    poly_p_x = np.polyfit(_w, _c, deg=poly_deg_coords)
    polyval_vec = np.polyval(poly_p_x, _w)
    res = _c-polyval_vec
    _mad = median_abs_deviation(res)
    within_thresh = np.where(np.abs(res)<10*_mad)
    poly_p_x = np.polyfit(_w[within_thresh], _c[within_thresh], deg=poly_deg_coords)

    wherefinite = np.where(np.isfinite(_med_bestfit_paras[:, 3]) * (dataobj.wv_sampling > _wv_min) * (dataobj.wv_sampling < _wv_max))
    _w, _c = dataobj.wv_sampling[wherefinite], _med_bestfit_paras[:, 3][wherefinite]
    poly_p_y = np.polyfit(_w, _c, deg=poly_deg_coords)
    polyval_vec = np.polyval(poly_p_y, _w)
    res = _c-polyval_vec
    _mad = median_abs_deviation(res)
    within_thresh = np.where(np.abs(res)<10*_mad)
    poly_p_y = np.polyfit(_w[within_thresh], _c[within_thresh], deg=poly_deg_coords)

    # Save centroids to a text file
    if poly_centroid_filename is not None:
        np.savetxt(poly_centroid_filename, [poly_p_x, poly_p_y], delimiter=' ')

    if stis_spectrum is not None:
        stis_table = Table(pyfits.getdata(stis_spectrum, 1))
        stis_wvs = (np.array(stis_table["WAVELENGTH"]) * u.Angstrom).to(u.um).value  # angstroms -> mum
        stis_spec = np.array(stis_table["FLUX"]) * u.erg / u.s / u.cm ** 2 / u.Angstrom  # erg s-1 cm-2 A-1
        stis_spec = stis_spec.to(u.W * u.m ** -2 / u.um)
        stis_spec_Fnu = stis_spec * (stis_wvs * u.um) ** 2 / const.c  # from Flambda back to Fnu
        stis_spec_Fnu = stis_spec_Fnu.to(u.MJy).value
        calspec_func = interp1d(stis_wvs, stis_spec_Fnu )

        flux_calib = calspec_func(dataobj.wv_sampling) / _med_bestfit_paras[:, 1]
        wherefinite = np.where(np.isfinite(flux_calib) * (dataobj.wv_sampling > _wv_min) * (dataobj.wv_sampling < _wv_max))
        flux_calib_wvs, flux_calib = dataobj.wv_sampling[wherefinite],flux_calib[wherefinite]
        # Deriving the parameters of the flux calibration
        poly_p_flux =  np.polyfit(flux_calib_wvs,flux_calib ,deg=poly_deg_flux)

        if poly_fluxcal_filename is not None:
            # Save centroids to a text file
            np.savetxt(poly_fluxcal_filename, [poly_p_flux], delimiter=' ')
    else:
        poly_p_flux = None

    if plot_filename is not None:

        color_list = ["#ff9900", "#006699", "#6600ff", "#006699", "#ff9900", "#6600ff"]
        fontsize = 12

        fig = plt.figure(figsize=(12, 10))
        gs = gridspec.GridSpec(8, 1, height_ratios=[1, 0.5, 0.3, 1,0.5, 0.3, 1, 0.5], width_ratios=[1])
        gs.update(left=0.1, right=0.95, bottom=0.07, top=0.95, wspace=0.0, hspace=0.0)

        ax1 = plt.subplot(gs[0, 0])
        plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 1], linestyle="--", color=color_list[2], label="Best fit",linewidth=1)
        if stis_spectrum is not None:
            plt.plot(stis_wvs, stis_spec_Fnu , linestyle=":", color="black", label="CALSPEC", linewidth=2)
            plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 1] * np.polyval(poly_p_flux, dataobj.wv_sampling), linestyle="-.",
                     color=color_list[1], label="Corrected based on CALSPEC", linewidth=2)
        plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
        plt.ylim([np.nanmin(_med_bestfit_paras[:, 1])*0.8,np.nanmax(_med_bestfit_paras[:, 1])*1.2])
        plt.ylabel("Flux density (MJy)", fontsize=fontsize)
        plt.gca().tick_params(axis='y', labelsize=fontsize)
        plt.legend(loc="upper right")
        plt.text(0.01, 0.95, dataobj.priheader["TARGNAME"], fontsize=fontsize, ha='left', va='top', color="black",transform=plt.gca().transAxes)
        plt.xticks([])

        ax1 = plt.subplot(gs[1, 0])
        if stis_spectrum is not None:
            res2plot = _med_bestfit_paras[:, 1]  * np.polyval(poly_p_flux, dataobj.wv_sampling) - calspec_func(dataobj.wv_sampling)
            plt.plot(dataobj.wv_sampling,res2plot,
                     linestyle="-.", color=color_list[1], label="Corrected based on CALSPEC", linewidth=1)
            meddev = median_abs_deviation(res2plot[np.where(np.isfinite(res2plot))])
            plt.ylim([-10*meddev,10*meddev])
        plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
        plt.xlabel("Wavelength ($\\mu$m)", fontsize=fontsize)
        plt.ylabel("Diff. (MJy)", fontsize=fontsize)
        plt.gca().tick_params(axis='x', labelsize=fontsize)
        plt.gca().tick_params(axis='y', labelsize=fontsize)
        plt.legend(loc="upper right")

        if "ifu" in dataobj.breads_header['COORDS']:
            xcoord_label = 'IFU x (arcsec)'
            ycoord_label = 'IFU y (arcsec)'
        elif "sky" in dataobj.breads_header['COORDS']:
            xcoord_label = '$\\Delta$RA (arcsec)'
            ycoord_label = '$\\Delta$Dec (arcsec)'

        ax1 = plt.subplot(gs[3, 0])
        plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 2],label="Best fit")
        polyval_vec = np.polyval(poly_p_x, dataobj.wv_sampling)
        plt.plot(dataobj.wv_sampling, polyval_vec,label="Polyfit")
        plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
        med,mad = np.nanmedian( _med_bestfit_paras[:, 2]),median_abs_deviation( _med_bestfit_paras[np.where(np.isfinite( _med_bestfit_paras[:, 2]))[0], 2])
        plt.ylim([med-10*mad,med+10*mad])
        plt.ylabel(xcoord_label, fontsize=fontsize)
        plt.gca().tick_params(axis='y', labelsize=fontsize)
        plt.legend(loc="upper right")
        plt.text(0.01, 0.95, dataobj.priheader["TARGNAME"]+f"; poly p: {poly_p_x}",
                 fontsize=fontsize, ha='left', va='top', color="black",transform=plt.gca().transAxes)

        ax1 = plt.subplot(gs[4, 0])
        res2plot = _med_bestfit_paras[:, 2]-polyval_vec
        plt.plot(dataobj.wv_sampling, res2plot)
        meddev = median_abs_deviation(res2plot[np.where(np.isfinite(res2plot))])
        plt.ylim([-10*meddev,10*meddev])
        plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
        plt.xlabel("Wavelength ($\\mu$m)", fontsize=fontsize)
        plt.ylabel("Diff.", fontsize=fontsize)
        plt.gca().tick_params(axis='x', labelsize=fontsize)
        plt.gca().tick_params(axis='y', labelsize=fontsize)

        ax1 = plt.subplot(gs[6, 0])
        plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 3],label="Best fit")
        polyval_vec = np.polyval(poly_p_y, dataobj.wv_sampling)
        plt.plot(dataobj.wv_sampling, polyval_vec,label="Polyfit")
        plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
        med,mad = np.nanmedian( _med_bestfit_paras[:, 3]),median_abs_deviation( _med_bestfit_paras[np.where(np.isfinite( _med_bestfit_paras[:, 3]))[0], 3])
        plt.ylim([med-10*mad,med+10*mad])
        plt.xlabel("Wavelength ($\\mu$m)", fontsize=fontsize)
        plt.ylabel(ycoord_label, fontsize=fontsize)
        plt.gca().tick_params(axis='x', labelsize=fontsize)
        plt.gca().tick_params(axis='y', labelsize=fontsize)
        plt.text(0.01, 0.95, dataobj.priheader["TARGNAME"]+f"; poly p: {poly_p_y}",
                 fontsize=fontsize, ha='left', va='top', color="black",transform=plt.gca().transAxes)

        ax1 = plt.subplot(gs[7, 0])
        res2plot = _med_bestfit_paras[:, 3]-polyval_vec
        plt.plot(dataobj.wv_sampling, res2plot)
        meddev = median_abs_deviation(res2plot[np.where(np.isfinite(res2plot))])
        plt.ylim([-10*meddev,10*meddev])
        plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
        plt.xlabel("Wavelength ($\\mu$m)", fontsize=fontsize)
        plt.ylabel("Diff.", fontsize=fontsize)
        plt.gca().tick_params(axis='x', labelsize=fontsize)
        plt.gca().tick_params(axis='y', labelsize=fontsize)

        plt.savefig(plot_filename, dpi=200)

    return poly_p_x, poly_p_y,poly_p_flux

def plot_fitpsf_2d_results(dataobj, bestfit_model, residuals, wv0=None,
                         x_vec=None, y_vec=None,
                         plot_filename=None, overlay_pointcloud=False,
                         label_model="Model"):
    """
    Plot the 2D results (interpolated point cloud) of fitpsf for a given wavelength slice, including the data, best fit model, and residuals.

    Parameters
    -------------
    dataobj : breads.instruments.jwstnirspec_cal
        The data object that was fitted in fitpsf. Used for accessing the wavelength sampling and other metadata.
    bestfit_model : ndarray
        The best fit model obtained from fitpsf, of shape (N_rows, N_wavelengths).
    residuals : ndarray
        The residuals obtained from fitpsf, of shape (N_rows, N_wavelengths).
    wv0 : float, optional
        The wavelength at which to plot the 2D results. If None, will use the median wavelength of the data.
    x_vec : ndarray, optional
        The x coordinates for the 2D grid to plot. If None, will use a default grid centered around the median x value of the data, spanning +/- 3 arcseconds with 60 points.
    y_vec : ndarray, optional
        The y coordinates for the 2D grid to plot. If None, will use a default grid centered around the median y value of the data, spanning +/- 3 arcseconds with 60 points.
    plot_filename : str, optional
        If not None, save the plot to this filename.
    overlay_pointcloud : bool, optional
        If True, overlay the original point cloud data points on top of the interpolated images.
    label_model : str, optional
        The label to use for the best fit model in the plot.

    Returns
    --------
    Fig : matplotlib.figure.Figure
        The figure object.

    """

    data_interp = dataobj.get_2D_point_cloud_interpolator(wv0=wv0)
    model_interp = dataobj.get_2D_point_cloud_interpolator(wv0=wv0,replace_data=bestfit_model)
    res_interp = dataobj.get_2D_point_cloud_interpolator(wv0=wv0, replace_data=residuals)

    if "regwvs" not in dataobj.breads_header['COORDS']:
        raise ValueError("Data needs to be interpolated on a regular wavelength grid. "
                         "Please run compute_interpdata_regwvs().")

    if wv0 is None:
        wv0 = np.nanmedian(dataobj.wv_sampling)

    if x_vec is None:
        x_vec = np.linspace(-3, 3, 60) + np.nanmedian(dataobj.x)
    if y_vec is None:
        y_vec = np.linspace(-3, 3, 60) + np.nanmedian(dataobj.y)

    dramin, dramax = np.min(x_vec), np.max(x_vec)
    ddecmin, ddecmax = np.min(y_vec), np.max(y_vec)
    dx_halfpix = (x_vec[1] - x_vec[0]) / 2.
    dy_halfpix = (y_vec[1] - y_vec[0]) / 2.
    extent = [dramin - dx_halfpix, dramax + dx_halfpix,
              ddecmin - dy_halfpix, ddecmax + dy_halfpix]
    inp = np.meshgrid(x_vec, y_vec)

    wv0_index = np.argmin(np.abs(dataobj.wv_sampling - wv0))
    where_good = np.where(np.isfinite(
        (dataobj.bad_pixels * bestfit_model)[:, wv0_index]))
    x = dataobj.x[where_good[0], wv0_index]
    y = dataobj.y[where_good[0], wv0_index]

    unit = dataobj.breads_header['DATAUNIT']

    # -- Layout: 3 touching image panels + 1 scatter panel with a gap ----------
    fig = plt.figure(figsize=(15, 4))

    # GridSpec: 4 columns; cols 0-2 are image panels (no space between them),
    # col 3 is the scatter plot with a wider gap on the left.
    gs = fig.add_gridspec(1, 7, width_ratios=[1, 1, 1, 0.3, 1,0.3, 1],
                          wspace=0, hspace=0,  # no space between image panels
                          left=0.06, right=0.97, top=0.78, bottom=0.13)

    interp_list = [data_interp, model_interp, res_interp]
    label_list = ["Data", label_model, "Residuals"]

    # Not enough points at wv0 to interpolate one of the point clouds (e.g. a fit restricted to a few pixels): no plot
    if data_interp is None or model_interp is None or res_interp is None:
        warnings.warn(f"plot_fitpsf_2d_results: not enough points at wv0 = {wv0} to make the 2D plot; skipped.")
        plt.close(fig)
        return

    # Compute colour limits per panel
    data_out = data_interp(inp[0], inp[1])
    model_out = model_interp(inp[0], inp[1])
    res_out = res_interp(inp[0], inp[1])
    # If it's masked, convert back to regular array
    # if isinstance(res_out, np.ma.MaskedArray):
    #     res_out = res_out.filled(np.nan)
    all_outs = [data_out, model_out, res_out]

    # Shared vmin/vmax for Data & Model; separate symmetric scale for Residuals
    vmin_dm = 0
    vmax_dm = 10*median_abs_deviation(data_out[np.where(np.isfinite(data_out))])
    vmax_r = 10*median_abs_deviation(res_out[np.where(np.isfinite(res_out))])

    vmins = [vmin_dm, vmin_dm, -vmax_r]
    vmaxs = [vmax_dm, vmax_dm, vmax_r]
    cmaps = ["viridis", "viridis", "RdBu_r"]  # diverging cmap for residuals  "RdBu_r"

    axes = []
    for k, (plot_label, interp_obj, out, vmin, vmax, cmap) in enumerate(
            zip(label_list, interp_list, all_outs, vmins, vmaxs, cmaps)):

        ax = fig.add_subplot(gs[0, k])
        axes.append(ax)

        im = ax.imshow(out, origin='lower', extent=extent,aspect='equal', vmin=vmin, vmax=vmax, cmap=cmap)

        if overlay_pointcloud:
            ax.scatter(x, y, s=0.5, c="gray", alpha=0.6)

        plt.xlim([extent[0], extent[1]])
        ax.invert_xaxis()
        plt.ylim([extent[2], extent[3]])

        # Colorbar on top
        cbar = fig.colorbar(im, ax=ax, location='top', fraction=0.046, pad=0.02)
        cbar.set_label(f"Flux ({unit})", labelpad=4, fontsize=9)
        cbar.ax.tick_params(labelsize=8)

        # Axis labels  only leftmost y-label, all x-labels
        if "ifu" in dataobj.breads_header['COORDS']:
            ax.set_xlabel('IFU x (as)', fontsize=9)
            if k == 0:
                ax.set_ylabel('IFU y (as)', fontsize=9)
        elif "sky" in dataobj.breads_header['COORDS']:
            ax.set_xlabel(r'$\Delta$RA (as)', fontsize=9)
            if k == 0:
                ax.set_ylabel(r'$\Delta$Dec (as)', fontsize=9)

        # Hide shared y-tick labels on middle and right panels
        if k > 0:
            ax.tick_params(labelleft=False)

        # Panel label
        txt = ax.text(0.03, 0.97, plot_label,transform=ax.transAxes, fontsize=11, va='top', ha='left',color='white')
        txt.set_path_effects([PathEffects.withStroke(linewidth=2, foreground='black')])

    # -- Scatter panel ---------------------------------------------------------
    ax4 = fig.add_subplot(gs[0, 4])

    d_vals = dataobj.data[where_good[0], wv0_index]
    e_vals = dataobj.noise[where_good[0], wv0_index]
    m_vals = bestfit_model[where_good[0], wv0_index]
    r_vals = residuals[where_good[0], wv0_index]

    # ax4.errorbar(x, d_vals,yerr=e_vals, color="tab:blue",label="Data", zorder=3,alpha=0.5,fmt="none")
    ax4.scatter(x, d_vals, color="tab:blue", s=4, label="Data", zorder=3)
    ax4.scatter(x, m_vals, color="tab:orange", s=4, label=label_model, zorder=2)
    ax4.scatter(x, r_vals, color="gray", s=4, label="Residuals", zorder=4)
    ax4.invert_xaxis()

    if "ifu" in dataobj.breads_header['COORDS']:
        ax4.set_xlabel('IFU x (as)', fontsize=9)
    else:
        ax4.set_xlabel(r'$\Delta$RA (as)', fontsize=9)
    ax4.set_ylabel(f"Flux ({unit})", fontsize=9)
    ax4.legend(fontsize=8, markerscale=2)
    ax4.tick_params(labelsize=8)


    # -- Scatter panel ---------------------------------------------------------
    ax5 = fig.add_subplot(gs[0, 6])

    ax5.scatter(x, r_vals/e_vals, color="tab:blue", s=4)
    ax5.invert_xaxis()
    if "ifu" in dataobj.breads_header['COORDS']:
        ax5.set_xlabel('IFU x (as)', fontsize=9)
    else:
        ax5.set_xlabel(r'$\Delta$RA (as)', fontsize=9)
    ax5.set_ylabel(f"Rel. Err.", fontsize=9)
    ax5.tick_params(labelsize=8)

    if plot_filename is not None:
        plt.savefig(plot_filename, dpi=200, bbox_inches='tight')

    return fig


def project_psf_model(dataobj, save_utils=False,centroid = None,OWA=None,spectrum_func=None,out_folder = "insert_psf",
                     mode=None,mppool=None,use_breadspsf=None,interpgrid=None,linear_interp=True):
    """Inserts a PSF model
    TODO: add documentation

    linear_interp (mode "breadspsf" only): True (default), linear interpolation of the BreadsPSF between its samples. False:
    cubic splines, as accurate as the interpolation of build_cube with linear_interp=False. With the linear one, the
    spectrum extracted from a PSF x spectrum model is 0.6-0.7% too low (0.02 arcsec samples, G395H).
    Parameters
    ----------
    """


    if mode is None:
        mode = "quick_webbpsf"

    if centroid is None:
        centroid = [0,0]

    if OWA is None:
        where_finite = np.where(np.isfinite(dataobj.x))
    else:
        separation_arr = np.sqrt((dataobj.x-centroid[0])**2+(dataobj.y-centroid[1])**2)
        where_finite = np.where(np.isfinite(dataobj.x)*(separation_arr<OWA))


    if mode == "quick_webbpsf":
        if not hasattr(dataobj,"webbpsf_interp"):
            raise Exception("WebbPSF not found. Please run compute_quick_webbpsf_model or compute_webbpsf_model first.")
        _dra_as_array, _ddec_as_array = dataobj.get_sky_coords()
        x = _dra_as_array[where_finite]
        y = _ddec_as_array[where_finite]
        w = dataobj.wavelengths[where_finite]
        model_vec = dataobj.webbpsf_interp((x-centroid[0]) * dataobj.breads_header['WBPSFWV0'] / w,
                                    (y-centroid[1]) * dataobj.breads_header['WBPSFWV0'] / w)
    elif mode == "webbpsf" or mode == "breadspsf":
        _ifuX, _ifuY = dataobj.get_ifu_coords()
        x = _ifuX[where_finite]
        y = _ifuY[where_finite]
        w = dataobj.wavelengths[where_finite]
        centroid_ifu = dataobj.get_ifu_coords(ras=centroid[0],decs=centroid[1])
    else:
        raise Exception("Unknown mode {0} to inject PSF".format(mode))

    if mode == "webbpsf" and interpgrid is None:
        webbpsf_reload = dataobj.reload_webbpsf_model()
        if webbpsf_reload is None:
            print("Did not find a STPSF, computing it now, but it will take a while.")
            webbpsf_reload = dataobj.compute_webbpsf_model(save_utils=True, mppool= mppool)
        _, _, epsfs, _wv_sampling, webbpsf_x, webbpsf_y, _, _ = webbpsf_reload
        epsfs = epsfs[:,::-1]
        psf_X_vec = -webbpsf_x[0,:]
        psf_Y_vec = webbpsf_y[:,0]

    elif mode == "breadspsf" and interpgrid is None:
        BREADS_DATA_ENV = os.getenv('BREADS_DATA')
        if use_breadspsf is None or (isinstance(use_breadspsf, bool) and use_breadspsf):
            if dataobj.priheader['INSTRUME'].strip() != 'NIRSPEC':
                raise ValueError("use_breadspsf=True only selects a default BreadsPSF for NIRSpec: give the BreadsPSF file name instead.")
            grating = dataobj.priheader['GRATING'].strip()
            detector = dataobj.priheader['DETECTOR'].strip().lower()
            if os.path.exists(
                    os.path.join(BREADS_DATA_ENV, "BreadsPSF", f"HD163466_J1757132_{grating}_{detector}.fits")):
                use_breadspsf_str = f"HD163466_J1757132_{grating}_{detector}.fits"
            else:
                use_breadspsf_str = f"J1757132_{grating}_{detector}.fits"
        elif isinstance(use_breadspsf, str):
            use_breadspsf_str = use_breadspsf
        breadsPSF_path = os.path.join(BREADS_DATA_ENV, "BreadsPSF", use_breadspsf_str)
        hdulist = pyfits.open(breadsPSF_path)
        epsfs = hdulist['EPSFS'].data
        psf_X = hdulist['X'].data
        psf_Y = hdulist['Y'].data
        psf_X_vec = psf_X[0, :]
        psf_Y_vec = psf_Y[:, 0]
        _wv_sampling = hdulist['WAVE'].data
        hdulist.close()

    if mode == "webbpsf" or mode == "breadspsf":
        if interpgrid is None:
            if getattr(dataobj, "wv_sampling", None) is not None:
                if np.size(dataobj.wv_sampling) != np.size(_wv_sampling) or not np.allclose(dataobj.wv_sampling, _wv_sampling):
                    raise Exception("BreadsPSF wavelength sampling is different from the one in the data object.")
            # print(_wv_sampling)
            # print(psf_Y_vec)
            # print(psf_X_vec)
            myinterpgrid = RegularGridInterpolator((_wv_sampling, psf_Y_vec, psf_X_vec), epsfs, method="linear",
                                                   bounds_error=False, fill_value=np.nan)
        else:
            myinterpgrid = interpgrid
        # w, y, x are 1D arrays of query points (e.g. from where_finite), same length
        query_pts = np.stack([w, (y-centroid_ifu[1]), (x-centroid_ifu[0])], axis=-1)  # shape (N_points, 3), order = (wave, y, x)
        if linear_interp or interpgrid is not None:
            model_vec = myinterpgrid(query_pts)
        else:
            # cubic splines on the regular grid of the PSF, cut around the samples to limit the size
            axes = [np.asarray(v, dtype=float) for v in (_wv_sampling, psf_Y_vec, psf_X_vec)]
            cuts = []
            for axis, points in zip(axes, query_pts.T):
                inside = points[(points >= axis[0]) & (points <= axis[-1])]
                if inside.size == 0:
                    inside = axis[:1]
                cuts.append(slice(max(np.searchsorted(axis, inside.min()) - 12, 0), np.searchsorted(axis, inside.max()) + 12))
            samples = np.array(epsfs[tuple(cuts)], dtype=float)
            missing = ~np.isfinite(samples)
            samples[missing] = 0
            index = [np.interp(points, axis[cut], np.arange(axis[cut].size), left=np.nan, right=np.nan)
                     for points, axis, cut in zip(query_pts.T, axes, cuts)]
            outside = ~np.isfinite(np.sum(index, axis=0))
            index = np.nan_to_num(np.array(index))
            model_vec = map_coordinates(samples, index, order=3, mode="nearest")
            if missing.any():
                outside |= map_coordinates(missing.astype(float), index, order=1, mode="nearest") > 0
            model_vec[outside] = np.nan

        # wv0_slice = np.nanmedian(w)
        # x_grid, y_grid = np.meshgrid(psf_X_vec - centroid[0], psf_Y_vec - centroid[1])
        # psf_slice = myinterpgrid((np.full(x_grid.shape, wv0_slice), y_grid, x_grid))
        # plt.figure()
        # plt.imshow(psf_slice, origin="lower",
        #            extent=[x_grid[0, 0], x_grid[0, -1], y_grid[0, 0], y_grid[-1, 0]])
        # plt.show()

    if mode == "webbpsf":
        rescale_flux = np.nansum(dataobj.area2d[where_finite]*model_vec)/np.nansum(model_vec)
        model_vec /= rescale_flux # to convert fitted fluxes from MJy/sr to MJy

    if spectrum_func is not None:
        model_vec *= spectrum_func(w)

    model_im = np.full(dataobj.data.shape,0.0)
    model_im[where_finite] = model_vec
    # plt.scatter(x,y,c=model_vec)
    # plt.show()

    if save_utils:
        if isinstance(save_utils,str):
            out_filename = save_utils
        else:
            if not os.path.exists(os.path.join(dataobj.utils_dir, out_folder)):
                os.makedirs(os.path.join(dataobj.utils_dir, out_folder))
            out_filename = os.path.join(dataobj.utils_dir, out_folder,os.path.basename(dataobj.filename))

        hdulist_sc = pyfits.open(dataobj.filename)
        du = dataobj.breads_header["DATAUNIT"]
        bu = dataobj.extheader["BUNIT"].strip()
        if du == 'MJy' and bu == 'MJy':
            hdulist_sc["SCI"].data = model_im
        if du == 'MJy/sr' and bu == 'MJy/sr':
            hdulist_sc["SCI"].data = model_im
        if du == 'MJy/sr' and bu == 'MJy':
            hdulist_sc["SCI"].data = model_im * dataobj.area2d
        if du == 'MJy' and bu == 'MJy/sr':
            hdulist_sc["SCI"].data = model_im / dataobj.area2d
        hdulist_sc.writeto(out_filename, overwrite=True)
        hdulist_sc.close()

    return model_im
