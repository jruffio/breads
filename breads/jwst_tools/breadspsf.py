import os
import numpy as np
from glob import glob
import matplotlib.pyplot as plt

from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from scipy.stats import median_abs_deviation

import astropy.io.fits as pyfits
from astropy import constants as const
from astropy import units as u
from astropy.table import Table
from astropy.io import fits

from breads.jwst_tools.splines import evaluate_3dspline_grid
from breads.jwst_tools.spline3d import Spline3D
from breads.jwst_tools.plotting import save_cube_as_gif

def create_BreadsPSF(spline3d_filename, x_vec, y_vec, wv_sampling,basename=None,numthreads=1,stis_spectrum=None,
                     overwrite=False,units_str = None):
    BREADS_DATA_ENV = os.getenv('BREADS_DATA')
    breadsPSF_DIR = os.path.join(BREADS_DATA_ENV, "BreadsPSF")
    if not os.path.exists(breadsPSF_DIR):
        os.makedirs(breadsPSF_DIR)

    if not overwrite and len(glob(os.path.join(breadsPSF_DIR,basename))) >= 1:
        with pyfits.open(os.path.join(breadsPSF_DIR,basename)) as hdul:
            breadspsf = hdul["EPSFS"].data
            breadspsf_err = hdul["EPSFS_ERR"].data
        return breadspsf, breadspsf_err

    if basename is None:
        basename = "breadsPSF.fits"


    hdulist = pyfits.open(spline3d_filename)
    spline3d = Spline3D.from_hdulist(hdulist) # nodes, basis and stamp layout
    spline3d_paras = hdulist["SPLINE_PARAS0"].data
    spline3d_paras_err = hdulist["SPLINE_PARAS0_ERR"].data
    # Spline parameters of the model error (older files: None, evaluate_3dspline then uses SPLINE_PARAS0_ERR)
    spline3d_merr_paras = hdulist["SPLINE_PARAS0_MERR"].data if "SPLINE_PARAS0_MERR" in hdulist else None
    breads_header = hdulist['BREADS'].header
    hdulist.close()

    _out = evaluate_3dspline_grid(x_vec, y_vec, wv_sampling, spline3d_filename, max_cores=numthreads)
    breadspsf, breadspsf_err = _out

    if stis_spectrum is not None:
        stis_table = Table(pyfits.getdata(stis_spectrum, 1))
        stis_wvs = (np.array(stis_table["WAVELENGTH"]) * u.Angstrom).to(u.um).value  # angstroms -> mum
        stis_spec = np.array(
            stis_table["FLUX"]) * u.erg / u.s / u.cm ** 2 / u.Angstrom  # erg s-1 cm-2 A-1
        stis_spec = stis_spec.to(u.W * u.m ** -2 / u.um)
        stis_spec_Fnu = stis_spec * (stis_wvs * u.um) ** 2 / const.c  # from Flambda back to Fnu
        stis_spec_Fnu = stis_spec_Fnu.to(u.MJy).value

        smoothed = median_filter(stis_spec_Fnu, size=200)  # adjust kernel size as needed
        stis_func = interp1d(stis_wvs,smoothed)

        # plt.plot(stis_wvs, stis_spec_Fnu, label="original", alpha=0.5)
        # plt.plot(stis_wvs, smoothed, label="median filtered")
        # plt.legend()
        # plt.show()

        sampled_stis = stis_func(wv_sampling)
        breadspsf /= sampled_stis[:,None,None]
        breadspsf_err /= sampled_stis[:,None,None]
        # The spline parameters are scaled by the STIS spectrum at their wavelength (the nodes for the cardinal
        # basis; for B-splines, the Greville abscissae of the control points, which is an approximation).
        nodes_stis = stis_func(spline3d.wv.param_positions)
        spline3d_paras /= nodes_stis[None,None,:,None,None]
        spline3d_paras_err /= nodes_stis[None,None,:,None,None]
        if spline3d_merr_paras is not None:
            spline3d_merr_paras /= nodes_stis[None,None,:,None,None]
        if units_str is None:
            units_str = "[MJy/sr]/[1MJy]"
    else:
        if units_str is None:
            units_str = "MJy"

    units = pyfits.Header({'BUNIT': units_str})

    spline3d.update_header(breads_header) # 3DSPL* keywords (basis, stamp size, nodes)
    out_filename = os.path.join(breadsPSF_DIR, basename)
    x_grid, y_grid = np.meshgrid(x_vec, y_vec)
    hdulist = pyfits.HDUList()
    hdulist.append(pyfits.PrimaryHDU(header=breads_header))
    hdulist.append(pyfits.ImageHDU(data=breadspsf, name='EPSFS', header=units))
    hdulist.append(pyfits.ImageHDU(data=breadspsf_err, name='EPSFS_ERR', header=units))
    hdulist.append(pyfits.ImageHDU(data=wv_sampling, name='WAVE'))
    hdulist.append(pyfits.ImageHDU(data=x_grid, name='X'))
    hdulist.append(pyfits.ImageHDU(data=y_grid, name='Y'))
    for hdu in spline3d.to_hdus(): # wv_nodes, x_nodes, y_nodes
        hdulist.append(hdu)
    hdulist.append(pyfits.ImageHDU(data=spline3d_paras, name='SPLINE_PARAS', header=units))
    hdulist.append(pyfits.ImageHDU(data=spline3d_paras_err, name='SPLINE_PARAS_ERR', header=units))
    if spline3d_merr_paras is not None:
        hdulist.append(pyfits.ImageHDU(data=spline3d_merr_paras, name='SPLINE_PARAS_MERR', header=units))
    hdulist.writeto(out_filename, overwrite=True)
    hdulist.close()

    dx = x_vec[1] - x_vec[0]
    dy = y_vec[1] - y_vec[0]
    extent = [x_vec[0] - dx / 2.0, x_vec[-1] + dx / 2.0, y_vec[0] - dy / 2.0, y_vec[-1] + dy / 2.0]
    # The gif shows log10(|PSF|), so the color limits must be in log10 units too.
    _valid_abs_bpsf = np.abs(breadspsf[np.where(np.isfinite(breadspsf) * (breadspsf != 0))])
    vmax = np.log10(np.percentile(_valid_abs_bpsf, 99.9))
    vmin = vmax - 5  # show 5 decades of dynamic range below the peak
    save_cube_as_gif(np.log10(np.abs(breadspsf[::50])), filename=out_filename.replace(".fits", ".gif"),
                     fps=24, vmin=vmin, vmax=vmax, extent=extent, wv_nodes=wv_sampling[::50], dpi=100)

    return breadspsf, breadspsf_err


def merge_breadspsfs(breadsPSF_basename_init, J1757132_breadsPSF_basename,breadsPSF_combined_init_basename, spline3d_filename_combined,
                     x_vec, y_vec, wv_sampling,
                     mask_charge_transfer_radius=0,dist_mask=None,numthreads=1,overwrite = False):
    """
    Merge the BreadsPSF of a bright star with the BreadsPSF of a faint star into a single BreadsPSF.

    The faint star (e.g., J1757132) sets the flux reference: its core is not saturated and its BreadsPSF is calibrated in
    absolute flux with a CALSPEC spectrum. The bright star (e.g. HD163466) has a much higher S/N in the wings of the PSF,
    but its core is affected by saturation and charge transfer. The merged PSF keeps the core of the faint star and
    extends it with the wings of the bright star.

    The merge is done on the 3D spline parameters (both BreadsPSFs must have the same spline basis and nodes), at the
    node positions, in coordinates scaled to the reference wavelength (u = x * WV_REF / wavelength):

    1. The bright star parameters are scaled to the faint star ones by a weighted least-squares fit (weights
       1 / (err_faint^2 + err_bright^2)) on the nodes where both are finite, within |u_x|, |u_y| < dist_mask and outside
       the charge transfer region. One scaling factor is fitted per wavelength node, because the ratio of the two
       PSFs changes with wavelength (e.g. the bright star BreadsPSF is not normalized by the stellar spectrum). The
       factors are saved in the BREADS header (MRGSCL0, MRGSCL1, ...).
    2. The bright star is dropped in the charge transfer region: |u_x| <= mask_charge_transfer_radius (a strip over
       all u_y) or r <= 2 * mask_charge_transfer_radius.
    3. The faint star is dropped outside the box |u_x| <= dist_mask, |u_y| <= dist_mask, except in the strip
       |u_x| < mask_charge_transfer_radius, where it is the only star left.
    4. The two are combined node by node with an inverse-variance weighted mean (parameters, errors and model errors).
    5. The merged spline is evaluated on the (x_vec, y_vec, wv_sampling) grid.

    Nothing is done if the merged BreadsPSF already exists and overwrite is False.

    Parameters
    ----------
    breadsPSF_basename_init : str
        BreadsPSF of the bright star. A bare file name is looked for in $BREADS_DATA/BreadsPSF; a full path is used
        as is. Its X and Y grid are used for the merged BreadsPSF.
    J1757132_breadsPSF_basename : str
        BreadsPSF of the faint star (flux reference), same convention for the path.
    breadsPSF_combined_init_basename : str
        Output merged BreadsPSF, same convention for the path. A .gif preview is saved next to it.
    spline3d_filename_combined : str
        Output file for the merged 3D spline (SPLINE_PARAS0, SPLINE_PARAS0_ERR, SPLINE_PARAS0_MERR, WV_NODES, X_NODES,
        Y_NODES, BREADS), in the format of a 3D spline file of the utility folder so it can be evaluated like one.
        Two preview plots of the merge (_combination_cut_preview.png and _combination_im_preview.png) are saved in
        its folder.
    x_vec, y_vec : np.ndarray
        Grid on which the merged spline is evaluated (arcsec). Should match the X and Y grid of the bright star
        BreadsPSF.
    wv_sampling : np.ndarray
        Wavelengths at which the merged spline is evaluated (micron).
    mask_charge_transfer_radius : float
        Size of the charge transfer region in scaled coordinates (arcsec), see steps 2 and 3. Default 0 (no mask).
    dist_mask : float or None
        Half-width of the box where the faint star is used, in scaled coordinates (arcsec). Default: the largest |X|
        of the faint star BreadsPSF grid.
    numthreads : int
        Number of processes used to evaluate the merged spline.
    overwrite : bool
        Recompute the merged BreadsPSF even if it exists.

    Returns
    -------
    None. The merged BreadsPSF and the merged 3D spline are written to disk.
    """
    BREADS_DATA_ENV = os.getenv('BREADS_DATA')
    breadsPSF_combined_init_path = os.path.join(BREADS_DATA_ENV, "BreadsPSF", breadsPSF_combined_init_basename)
    utils_dir = os.path.dirname(spline3d_filename_combined)
    if overwrite or not os.path.exists(breadsPSF_combined_init_path):  # combine faint and bright star breadsPSFs

        breadsPSF_path = os.path.join(BREADS_DATA_ENV, "BreadsPSF", J1757132_breadsPSF_basename)
        print(breadsPSF_path)
        hdulist = fits.open(breadsPSF_path)
        psf0_X = hdulist['X'].data
        spline3d_paras0 = hdulist['SPLINE_PARAS'].data
        spline3d_paras_err0 = hdulist['SPLINE_PARAS_ERR'].data
        spline3d_merr_paras0 = hdulist['SPLINE_PARAS_MERR'].data if 'SPLINE_PARAS_MERR' in hdulist else None
        spline3d0 = Spline3D.from_hdulist(hdulist)
        # J1757132_breadspsf_unit = hdulist['EPSFS'].header['BUNIT']
        hdulist.close()

        if dist_mask is None:
            dist_mask = np.nanmax(np.abs(psf0_X))

        breadsPSF_path = os.path.join(BREADS_DATA_ENV, "BreadsPSF", breadsPSF_basename_init)
        print(breadsPSF_path)
        hdulist = fits.open(breadsPSF_path)
        breadspsf_header = hdulist[0].header
        spline3d_paras1 = hdulist['SPLINE_PARAS'].data
        spline3d_paras_err1 = hdulist['SPLINE_PARAS_ERR'].data
        spline3d_merr_paras1 = hdulist['SPLINE_PARAS_MERR'].data if 'SPLINE_PARAS_MERR' in hdulist else None
        psf1_X = hdulist['X'].data
        psf1_Y = hdulist['Y'].data
        wv1_sampling = hdulist['WAVE'].data
        spline3d1 = Spline3D.from_hdulist(hdulist)
        # breadspsf_unit = hdulist['EPSFS'].header['BUNIT']
        hdulist.close()

        if spline3d0.basis != spline3d1.basis or spline3d0.degree != spline3d1.degree:
            raise Exception(f"BreadsPSF spline bases are different: {spline3d0} and {spline3d1}.")
        if not np.allclose(spline3d0.wv_nodes, spline3d1.wv_nodes):
            raise Exception("BreadsPSF wv_nodes are different.")
        if not np.allclose(spline3d0.x_nodes, spline3d1.x_nodes):
            raise Exception("BreadsPSF x_nodes are different.")
        if not np.allclose(spline3d0.y_nodes, spline3d1.y_nodes):
            raise Exception("BreadsPSF y_nodes are different.")

        # Spatial position associated with each spline parameter (the nodes for the cardinal basis)
        wv_pos1, y_pos1, x_pos1 = spline3d1.param_positions
        xx, yy = np.meshgrid(x_pos1, y_pos1)
        rr = np.sqrt(xx ** 2 + yy ** 2)
        xx = np.tile(xx[None, :, :], (2,2,np.size(wv_pos1), 1, 1))
        yy = np.tile(yy[None, :, :], (2,2,np.size(wv_pos1), 1, 1))
        rr = np.tile(rr[None, :, :], (2,2,np.size(wv_pos1), 1, 1))
        # Parameters used to fit the scaling of the bright star to the faint star: finite in both, inside the box
        # where the faint star is used, outside the charge transfer region
        good = (np.isfinite(spline3d_paras0) & np.isfinite(spline3d_paras1)
                & np.isfinite(spline3d_paras_err0) & np.isfinite(spline3d_paras_err1)
                & (np.abs(xx) < dist_mask) & (np.abs(yy) < dist_mask)
                & (np.abs(xx) >= mask_charge_transfer_radius) & (rr >= 2 * mask_charge_transfer_radius))

        # One scaling factor per wavelength node: the ratio of the two PSFs changes with wavelength (the faint star is
        # the flux reference)
        n_wv_params = spline3d_paras0.shape[2]
        scaling = np.full(n_wv_params, np.nan)
        for k in range(n_wv_params):
            good_k = np.zeros_like(good)
            good_k[:, :, k] = good[:, :, k]
            if not np.any(good_k):
                raise ValueError(f"merge_breadspsfs: no parameter to fit the scaling at wavelength node {k}.")
            # Floor on the errors to avoid a few parameters with tiny errors dominating the fit
            err0 = np.clip(spline3d_paras_err0[good_k], np.percentile(spline3d_paras_err0[good_k], 0.01), None)
            err1 = np.clip(spline3d_paras_err1[good_k], np.percentile(spline3d_paras_err1[good_k], 0.01), None)
            num = np.nansum(spline3d_paras0[good_k] * spline3d_paras1[good_k] / (err0 ** 2 + err1 ** 2))
            denum = np.nansum(spline3d_paras1[good_k] ** 2 / (err0 ** 2 + err1 ** 2))
            scaling[k] = num / denum
        print("merge_breadspsfs: scaling factors per wavelength node:", scaling)

        scaling_5d = scaling[None, None, :, None, None]
        spline3d_paras1_scaled = scaling_5d * spline3d_paras1
        spline3d_paras1_scaled_err = scaling_5d * spline3d_paras_err1

        where_mask = np.where((np.abs(xx) <= mask_charge_transfer_radius) | (rr <= (2 * mask_charge_transfer_radius)) |
                              ~np.isfinite(spline3d_paras1_scaled) | ~np.isfinite(spline3d_paras1_scaled_err))
        spline3d_paras1_scaled[where_mask] = np.nan
        spline3d_paras1_scaled_err[where_mask] = np.nan
        where_mask = np.where((np.abs(xx) > dist_mask) | ((np.abs(yy) > dist_mask) & (np.abs(xx) >= mask_charge_transfer_radius)) |
                              ~np.isfinite(spline3d_paras0) | ~np.isfinite(spline3d_paras_err0))
        spline3d_paras0[where_mask] = np.nan
        spline3d_paras_err0[where_mask] = np.nan

        arr_tmp = np.concatenate([spline3d_paras0[None,:, :, :, :, :], spline3d_paras1_scaled[None,:, :, :, :, :]], axis=0)
        arr_err_tmp = np.concatenate([spline3d_paras_err0[None,:, :, :, :, :], spline3d_paras1_scaled_err[None,:, :, :, :, :]],axis=0)

        denum = np.nansum(1 / arr_err_tmp ** 2, axis=0)
        spline3d_paras_combined = np.nansum(arr_tmp / arr_err_tmp ** 2, axis=0) / denum
        spline3d_paras_combined_err = 1 / np.sqrt(denum)

        # Model error of the combination: inverse variance combination of the model errors of the two PSFs (with the
        # same masks). For the cardinal basis, SPLINE_PARAS_MERR = SPLINE_PARAS_ERR and this is the error above.
        if spline3d_merr_paras0 is not None and spline3d_merr_paras1 is not None:
            merr0 = np.where(np.isfinite(spline3d_paras0), spline3d_merr_paras0, np.nan)
            merr1 = np.where(np.isfinite(spline3d_paras1_scaled), np.abs(scaling_5d) * spline3d_merr_paras1, np.nan)
            spline3d_merr_paras_combined = 1 / np.sqrt(np.nansum(1 / np.concatenate([merr0[None], merr1[None]]) ** 2, axis=0))
        else:
            spline3d_merr_paras_combined = None

        plt.figure()
        mid_id = spline3d_paras0.shape[3]//2
        plt.errorbar(spline3d0.param_positions[2], np.nanmedian(spline3d_paras0,axis=(0,1))[2, mid_id, :],
                     yerr=np.nanmedian(spline3d_paras_err0,axis=(0,1))[2, mid_id, :],
                     label='J1757132 (faint)', fmt="")
        plt.errorbar(x_pos1, np.nanmedian(spline3d_paras1_scaled,axis=(0,1))[2, mid_id, :],
                     yerr=np.nanmedian(spline3d_paras1_scaled_err,axis=(0,1))[2, mid_id, :],
                     label='scaled HD163466', fmt="")
        plt.errorbar(x_pos1, np.nanmedian(spline3d_paras_combined,axis=(0,1))[2, mid_id, :],
                     yerr=np.nanmedian(spline3d_paras_combined_err,axis=(0,1))[2, mid_id, :],
                     label='Combined', fmt="--")
        plt.yscale("log")
        plt.xlim([-1.4, 1.4])
        plt.xlabel("ifu x")
        plt.ylabel("Flux ([MJy/sr]/[1MJy])")
        plt.gca().invert_xaxis()
        plt.legend()

        plt.savefig(os.path.join(utils_dir, breadsPSF_combined_init_basename.replace(".fits", "_combination_cut_preview.png")),dpi=200)

        vmax = 4+np.log10(np.abs(median_abs_deviation(spline3d_paras0[np.where(np.isfinite(spline3d_paras0))])))
        dx = x_pos1[1] - x_pos1[0]
        dy = y_pos1[1] - y_pos1[0]
        extent = [x_pos1[0] - dx / 2.0, x_pos1[-1] + dx / 2.0, y_pos1[0] - dy / 2.0, y_pos1[-1] + dy / 2.0]
        plt.figure()
        plt.subplot(1, 3, 1)
        plt.title("First PSF")
        plt.imshow(np.log10(np.abs(np.nanmedian(spline3d_paras0,axis=(0,1))[2, :, :])), origin='lower', extent=extent)
        plt.clim([vmax-6, vmax])
        plt.gca().invert_xaxis()

        plt.subplot(1, 3, 2)
        plt.title("Second PSF")
        plt.imshow(np.log10(np.abs(np.nanmedian(spline3d_paras1_scaled,axis=(0,1))[2, :, :])), origin='lower', extent=extent)
        plt.clim([vmax-6, vmax])
        plt.gca().invert_xaxis()

        plt.subplot(1, 3, 3)
        plt.title("Combined")
        plt.imshow(np.log10(np.abs(np.nanmedian(spline3d_paras_combined,axis=(0,1))[2, :, :])), origin='lower', extent=extent)
        plt.clim([vmax-6, vmax])
        plt.gca().invert_xaxis()
        # plt.show()

        plt.savefig(os.path.join(utils_dir, breadsPSF_combined_init_basename.replace(".fits", "_combination_im_preview.png")),dpi=200)

        # Scaling factors of the bright star, one per wavelength node
        for k, scaling_k in enumerate(scaling):
            breadspsf_header[f"MRGSCL{k}"] = (float(scaling_k), f"merge: bright star scaling, wv node {k}")

        # save combined:
        hdulist = fits.HDUList()
        hdulist.append(fits.PrimaryHDU())
        hdulist.append(fits.ImageHDU(data=spline3d_paras_combined, name='SPLINE_PARAS0'))
        hdulist.append(fits.ImageHDU(data=spline3d_paras_combined_err, name='SPLINE_PARAS0_ERR'))
        if spline3d_merr_paras_combined is not None:
            hdulist.append(fits.ImageHDU(data=spline3d_merr_paras_combined, name='SPLINE_PARAS0_MERR'))
        for hdu in spline3d1.to_hdus(): # wv_nodes, x_nodes, y_nodes
            hdulist.append(hdu)
        hdulist.append(fits.ImageHDU(header=spline3d1.update_header(breadspsf_header), name='BREADS'))
        hdulist.writeto(spline3d_filename_combined, overwrite=True)
        hdulist.close()

        _out = evaluate_3dspline_grid(x_vec, y_vec, wv_sampling, spline3d_filename_combined,
                                      max_cores=numthreads)
        breadspsf, breadspsf_err = _out

        units = fits.Header({'BUNIT': "[MJy/sr]/[1MJy]"})
        hdulist = fits.HDUList()
        hdulist.append(fits.PrimaryHDU(header=breadspsf_header))
        hdulist.append(fits.ImageHDU(data=breadspsf, name='EPSFS', header=units))
        hdulist.append(fits.ImageHDU(data=breadspsf_err, name='EPSFS_ERR', header=units))
        hdulist.append(fits.ImageHDU(data=wv_sampling, name='WAVE'))
        hdulist.append(fits.ImageHDU(data=psf1_X, name='X'))
        hdulist.append(fits.ImageHDU(data=psf1_Y, name='Y'))
        for hdu in spline3d1.to_hdus(): # wv_nodes, x_nodes, y_nodes
            hdulist.append(hdu)
        hdulist.append(fits.ImageHDU(data=spline3d_paras_combined, name='SPLINE_PARAS', header=units))
        hdulist.append(fits.ImageHDU(data=spline3d_paras_combined_err, name='SPLINE_PARAS_ERR', header=units))
        if spline3d_merr_paras_combined is not None:
            hdulist.append(fits.ImageHDU(data=spline3d_merr_paras_combined, name='SPLINE_PARAS_MERR', header=units))
        hdulist.writeto(breadsPSF_combined_init_path, overwrite=True)
        hdulist.close()

        dx = x_vec[1] - x_vec[0]
        dy = y_vec[1] - y_vec[0]
        extent = [x_vec[0] - dx / 2.0, x_vec[-1] + dx / 2.0, y_vec[0] - dy / 2.0, y_vec[-1] + dy / 2.0]
        vmax = 4 + np.log10(np.abs(median_abs_deviation(breadspsf[np.where(np.isfinite(breadspsf))])))
        save_cube_as_gif(np.log10(np.abs(breadspsf[::50])),
                         filename=breadsPSF_combined_init_path.replace(".fits", ".gif"),
                         fps=24, vmin=vmax - 6, vmax=vmax, extent=extent, wv_nodes=wv_sampling[::50], dpi=100)
