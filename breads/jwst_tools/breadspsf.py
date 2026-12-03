import os
import numpy as np
from glob import glob
import matplotlib.pyplot as plt

from scipy.interpolate import interp1d
from scipy.ndimage import median_filter, convolve
from scipy.stats import median_abs_deviation

import astropy.io.fits as pyfits
from astropy import constants as const
from astropy import units as u
from astropy.table import Table
from astropy.io import fits

from breads.jwst_tools.splines import evaluate_3dspline_grid, save_3dspline_model_gif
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


def _inverse_variance_mean(paras_list, err_list, merr_list):
    """
    Inverse-variance weighted mean, node by node, of several sets of spline parameters. Used twice: to combine the
    outer PSF files, and to merge the scaled outer PSF with the inner PSF.

    A parameter only counts where its value and error are finite and the error is > 0 (NaN parameters are nodes a PSF
    does not cover, or that were masked). Returns the mean, its error 1/sqrt(sum 1/err^2), the combined model error
    (same formula on the model errors, None if one of them is missing), and the number of PSFs used at each node.
    Nodes used by no PSF are NaN.
    """
    paras = np.array(paras_list)
    err = np.array(err_list)
    valid = np.isfinite(paras) & np.isfinite(err) & (err > 0)
    paras = np.where(valid, paras, np.nan)
    err = np.where(valid, err, np.nan)
    n_used = np.sum(valid, axis=0)

    with np.errstate(invalid="ignore", divide="ignore"):
        denum = np.nansum(1 / err ** 2, axis=0)
        mean = np.nansum(paras / err ** 2, axis=0) / denum
        mean_err = 1 / np.sqrt(denum)
    mean[n_used == 0] = np.nan
    mean_err[n_used == 0] = np.nan

    if any(merr is None for merr in merr_list):
        mean_merr = None
    else:
        merr = np.where(valid, np.array(merr_list), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_merr = 1 / np.sqrt(np.nansum(1 / merr ** 2, axis=0))
        mean_merr[n_used == 0] = np.nan
    return mean, mean_err, mean_merr, n_used


def _write_spline_file(filename, paras, paras_err, merr, spline3d, header, extra_hdus=()):
    """
    Write spline parameters in the format of a 3D spline file of the utility folder, so that it can be evaluated with
    evaluate_3dspline and turned into a gif. Used twice: the combined outer PSF and the merged PSF.
    """
    hdulist = fits.HDUList()
    hdulist.append(fits.PrimaryHDU())
    hdulist.append(fits.ImageHDU(data=paras, name='SPLINE_PARAS0'))
    hdulist.append(fits.ImageHDU(data=paras_err, name='SPLINE_PARAS0_ERR'))
    if merr is not None:
        hdulist.append(fits.ImageHDU(data=merr, name='SPLINE_PARAS0_MERR'))
    for hdu in spline3d.to_hdus():  # wv_nodes, x_nodes, y_nodes
        hdulist.append(hdu)
    hdulist.append(fits.ImageHDU(header=spline3d.update_header(header.copy()), name='BREADS'))
    for hdu in extra_hdus:
        hdulist.append(hdu)
    hdulist.writeto(filename, overwrite=True)
    hdulist.close()


def _edge_nodes(paras, spline3d, kernel_size):
    """
    Find the edge parameters of a set of 3D spline parameters: the valid (finite) parameters within kernel_size // 2
    nodes of a NaN parameter (e.g. the edge of the field of view of a mosaic tile, or of the grid of the inner PSF). The
    parameters at the edge of the data of a fit are often outliers with underestimated errors.

    The parity copies are first flattened: each node takes the value of the copy used by the evaluation there (the
    stamp whose inner nodes contain it). Then, for each wavelength node, the map of the NaN nodes is convolved with a
    kernel_size x kernel_size kernel of ones (outside the grid counts as NaN): a valid node that has a NaN node within
    the kernel is an edge node.

    Returns a boolean array with the shape of paras (2, 2, n_wv, n_y, n_x): the same edge mask for the 4 parity copies.
    """
    values = np.full(paras.shape[2:], np.nan)
    for (k0, k1, k2, k3, l0, l1, l2, l3, m0, m1) in spline3d.stamps():
        values[:, l1:l2 + 1, k1:k2 + 1] = paras[m0, m1, :, l1:l2 + 1, k1:k2 + 1]
    valid = np.isfinite(values)
    kernel = np.ones((kernel_size, kernel_size))
    edge = np.zeros(valid.shape, dtype=bool)
    for k in range(valid.shape[0]):
        near_nan = convolve((~valid[k]).astype(float), kernel, mode="constant", cval=1.0) > 0.5
        edge[k] = valid[k] & near_nan
    return np.broadcast_to(edge[None, None], paras.shape)


def _use_edges_only_if_needed(paras_list, err_list, merr_list, edge_list, label):
    """
    Before an inverse-variance mean of several sets of spline parameters, remove the edge values of an input (see
    _edge_nodes) wherever another input has a valid value that is not an edge value. Where all the valid values are edge
    values, they are all kept. Used twice in merge_3dsplines: to combine the outer PSF files, and to merge the scaled
    outer PSF with the inner PSF.

    The comparison is done parameter by parameter (each parity copy, wavelength node and node). The arrays of
    paras_list, err_list and merr_list are modified in place. Returns a boolean array: True where no input has a valid
    non-edge value (so the mean there only uses edge values, or nothing).
    """
    core = [np.isfinite(paras) & ~edge for paras, edge in zip(paras_list, edge_list)]
    any_core = np.any(core, axis=0)
    n_removed = []
    for i in range(len(paras_list)):
        remove = np.isfinite(paras_list[i]) & edge_list[i] & any_core
        paras_list[i][remove] = np.nan
        err_list[i][remove] = np.nan
        if merr_list[i] is not None:
            merr_list[i][remove] = np.nan
        n_removed.append(int(np.sum(remove)))
    n_edge = [int(np.sum(np.isfinite(paras) & edge)) for paras, edge in zip(paras_list, edge_list)]
    print(f"merge_3dsplines: {label}: edge parameters removed (another input has a non-edge value there): "
          f"{n_removed}; edge parameters kept (no other input): {n_edge}", flush=True)
    return ~any_core


def merge_3dsplines(outer_psf, inner_psf, merged_spline3d_filename, OWA_inner, IWA_outer, IWA_scaling, OWA_scaling,
                    mask_charge_transfer_radius_outer=0, outer_psf_combined_filename=None, overwrite=False,
                    gif_numthreads=1, edge_kernel_size=11, allow_flatten_stamps=False):
    """
    Merge the 3D spline parameters of an outer PSF (one or several files) with those of an inner PSF into a single 3D
    spline file, without evaluating it (merge_breadspsfs evaluates it into a BreadsPSF).

    The inner PSF (e.g. J1757132, or the merged HD163466 + J1757132 BreadsPSF) is the flux reference: its core is not
    saturated and it is calibrated in absolute flux ([MJy/sr]/[1MJy]). The merged PSF has its flux calibration. The
    outer PSF (e.g. HD163466, or the mosaic tiles of eps Eri) has a much higher S/N in the wings, but its core can be
    affected by saturation and charge transfer, and it can be in other units (e.g. MJy/sr of eps Eri). The merged PSF
    keeps the core of the inner PSF and extends it with the wings of the outer PSF, scaled to the inner PSF.

    All the regions below are squares centered on the star: a "square radius" R means |u_x| <= R and |u_y| <= R. The
    coordinates u are the node positions in arcsec, scaled to the reference wavelength (u = x * WV_REF / wavelength).
    All the PSFs must have the same spline basis and wavelength nodes.

    Steps:
    0. If several outer PSF files are given (same x/y nodes), they are combined node by node with an inverse-variance
       weighted mean (parameters, errors and model errors); a node only uses the files where it is finite. No scaling
       between them: they must be the same star in the same units. The combination is saved as
       outer_psf_combined_filename (number of files used at each node in the extension N_USED), with a gif.
       The edge parameters of each file (within edge_kernel_size // 2 nodes of a NaN parameter, e.g. at the edge of
       its field of view, see _edge_nodes) are only used where no other file has a non-edge value.
    1. The inner PSF is placed on the outer PSF grid. The first two axes of the parameter arrays are the parity copies
       of the overlapping stamps the field was fitted in (see Spline3D.stamps). The stamps of the two splines must line
       up: same number of nodes per stamp and of overlap nodes, and the inner grid must start at the first node of an
       outer stamp. Then inner stamp k is outer stamp k + offset (offset = number of outer stamps before the inner
       grid), and the parity copies are flipped along an axis if the offset along that axis is odd. Nodes outside the
       inner grid are NaN (this pads the inner stamps cut at the edges of its grid). If the stamps do not line up
       (e.g. stamps made with the original Spline3D.stamps, which could start a stamp one node late), a ValueError is
       raised, unless allow_flatten_stamps is True: the inner PSF stamps are then flattened (one value per node, the
       value of the stamp used by the evaluation at that node) and those values are spread into the outer PSF stamps
       (cardinal or catmull_rom basis only, where the parameters are the model values at the nodes). Copying the parity
       copies of stamps that do not line up would make each outer stamp read the parameters of other inner stamps, and
       the evaluated model would show the stamps.
    2. Scaling of the outer PSF to the inner PSF, one factor per wavelength node: weighted least-squares fit (weights
       1 / (err_inner^2 + scaling^2 * err_outer^2), the variance of p_inner - scaling * p_outer, iterated 10 times
       starting from the median ratio p_inner / p_outer) on the nodes where both are finite, between the square radii
       IWA_scaling (included) and OWA_scaling (excluded), and outside the charge transfer region. A floor at the
       0.01 percentile is applied to both errors. Saved in the BREADS header (MRGSCL0, MRGSCL1, ...).
    3. The outer PSF is dropped inside the square radius IWA_outer (excluded), and in the charge transfer region:
       |u_x| <= mask_charge_transfer_radius_outer (a strip over all u_y) or r <= 2 * mask_charge_transfer_radius_outer
       (circular). No charge transfer region if mask_charge_transfer_radius_outer is 0.
    4. The inner PSF is dropped outside the square radius OWA_inner, except in the charge transfer strip
       |u_x| < mask_charge_transfer_radius_outer, where it is the only PSF left.
    5. The inner PSF and the scaled outer PSF are combined node by node with an inverse-variance weighted mean
       (parameters, errors and model errors): only the inner PSF inside IWA_outer, both between IWA_outer and
       OWA_inner, only the outer PSF beyond OWA_inner. Nodes covered by neither stay NaN (evaluate_3dspline treats them
       as 0). The edge parameters of the inner PSF and of the combined outer PSF are only used where the other one has
       no non-edge value after the masks. The edges are found before the masks of steps 3 and 4, so that the masks do
       not make edges; a combined outer parameter is an edge parameter if it only comes from edge parameters of the
       outer PSF files.

    Parameters
    ----------
    outer_psf : str or list of str
        Full path(s) of the outer PSF: BreadsPSF files or 3D spline files of the utility folder (e.g. the _extrapolated
        copies of the initial star subtraction 3D splines).
    inner_psf : str
        Full path of the inner PSF, the flux reference (same kinds of files).
    merged_spline3d_filename : str
        Output merged 3D spline file (SPLINE_PARAS0, SPLINE_PARAS0_ERR, SPLINE_PARAS0_MERR, WV_NODES, X_NODES,
        Y_NODES, BREADS), with a gif of the model next to it (save_3dspline_model_gif, as in the utility folder) and
        two preview plots (_merge_cut_preview.png, _merge_im_preview.png).
    OWA_inner : float
        Square radius (arcsec, scaled) beyond which the inner PSF is not used (step 4).
    IWA_outer : float
        Square radius (arcsec, scaled) inside which the outer PSF is not used (step 3). Must be <= OWA_inner, so that
        the two PSFs overlap or touch.
    IWA_scaling, OWA_scaling : float
        Square radii (arcsec, scaled) of the region where the scaling factor of the outer PSF is fitted (step 2).
    mask_charge_transfer_radius_outer : float
        Size of the charge transfer region of the outer PSF (arcsec, scaled), see steps 3 and 4. Default 0 (none).
    outer_psf_combined_filename : str or None
        Output file of step 0, only written when several outer PSF files are given. Default:
        merged_spline3d_filename with the suffix _outer_psf.
    overwrite : bool
        Recompute the merged 3D spline even if it exists (otherwise the file name is returned right away).
    gif_numthreads : int
        Number of processes for the gifs.
    edge_kernel_size : int or None
        Size (nodes, odd) of the kernel that finds the edge parameters of each input: the valid parameters within
        edge_kernel_size // 2 nodes of a NaN parameter (see _edge_nodes). They are only used where no other input has a
        non-edge value (steps 0 and 5). Default 11 (5 nodes). None or 1: the edges are not treated differently.
    allow_flatten_stamps : bool
        If the stamps of the inner and outer PSFs do not line up, flatten the inner PSF stamps and spread them into the
        outer PSF stamps instead of raising a ValueError (step 1). Default False.

    Returns
    -------
    merged_spline3d_filename : str
    """
    if not overwrite and os.path.exists(merged_spline3d_filename):
        return merged_spline3d_filename
    if isinstance(outer_psf, str):
        outer_psf = [outer_psf]
    if IWA_outer > OWA_inner:
        raise ValueError(f"IWA_outer ({IWA_outer}) > OWA_inner ({OWA_inner}): no PSF between the two.")
    if IWA_scaling >= OWA_scaling:
        raise ValueError(f"IWA_scaling ({IWA_scaling}) >= OWA_scaling ({OWA_scaling}).")
    mctr = mask_charge_transfer_radius_outer
    out_dir = os.path.dirname(merged_spline3d_filename)
    out_stem = os.path.basename(merged_spline3d_filename).replace(".fits", "")

    ## Read the inner PSF and the outer PSF file(s)
    psfs = []
    for filename in [inner_psf] + list(outer_psf):
        print("merge_3dsplines: reading", filename, flush=True)
        with fits.open(filename) as hdulist:
            key = "SPLINE_PARAS" if "SPLINE_PARAS" in hdulist else "SPLINE_PARAS0"
            psfs.append(dict(filename=filename,
                             header=hdulist["BREADS"].header.copy(),
                             paras=hdulist[key].data.astype(float),
                             paras_err=hdulist[key + "_ERR"].data.astype(float),
                             merr=hdulist[key + "_MERR"].data.astype(float) if key + "_MERR" in hdulist else None,
                             spline3d=Spline3D.from_hdulist(hdulist)))
    inner = psfs[0]
    outers = psfs[1:]
    spline3d_in = inner["spline3d"]
    spline3d = outers[0]["spline3d"]  # the merged PSF is on the outer PSF grid

    # Same basis and wavelength nodes for all; same x/y nodes for the outer PSF files
    for psf in psfs[1:] + [inner]:
        sp = psf["spline3d"]
        if sp.basis != spline3d.basis or sp.degree != spline3d.degree or not np.allclose(sp.wv_nodes, spline3d.wv_nodes):
            raise ValueError(f"Different spline basis or wavelength nodes: {psf['filename']} and {outers[0]['filename']}")
        if sp.flux_wv_power != spline3d.flux_wv_power:
            # the parameters would be in different units (flux * (wv / WV_REF)**flux_wv_power)
            raise ValueError(f"Different flux scaling (3DSPLFWP): {psf['filename']} and {outers[0]['filename']}")
    for psf in outers[1:]:
        sp = psf["spline3d"]
        if not (np.allclose(sp.x_nodes, spline3d.x_nodes) and np.allclose(sp.y_nodes, spline3d.y_nodes)):
            raise ValueError(f"Different x/y nodes: {psf['filename']} and {outers[0]['filename']}")

    # Header of the merged PSF: BREADS header of the first outer PSF file, without the structural cards (the BREADS
    # header of a BreadsPSF is its primary header)
    header = outers[0]["header"]
    for card in ["SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT", "EXTNAME"]:
        header.remove(card, ignore_missing=True, remove_all=True)

    ## 0. Outer PSF files combined with an inverse-variance weighted mean
    use_edges = edge_kernel_size is not None and edge_kernel_size > 1
    if len(outers) == 1:
        paras_out = outers[0]["paras"]
        err_out = outers[0]["paras_err"]
        merr_out = outers[0]["merr"]
        if use_edges:
            edge_out = _edge_nodes(paras_out, spline3d, edge_kernel_size)
    else:
        if use_edges:
            edges = [_edge_nodes(psf["paras"], spline3d, edge_kernel_size) for psf in outers]
            only_edges = _use_edges_only_if_needed([psf["paras"] for psf in outers], [psf["paras_err"] for psf in outers],
                                                   [psf["merr"] for psf in outers], edges, "outer PSF files")
        paras_out, err_out, merr_out, n_used = _inverse_variance_mean(
            [psf["paras"] for psf in outers], [psf["paras_err"] for psf in outers], [psf["merr"] for psf in outers])
        counts = {k: int(np.sum(n_used[0, 0, 0] == k)) for k in range(len(outers) + 1)}
        print(f"merge_3dsplines: {len(outers)} outer PSF files combined; number of spatial nodes covered by 0, 1, 2... "
              f"of them (first parity copy and wavelength node): {counts}", flush=True)
        for k, psf in enumerate(outers):
            header[f"MRGOUT{k}"] = os.path.basename(psf["filename"])  # merge: outer PSF file k
        if outer_psf_combined_filename is None:
            outer_psf_combined_filename = merged_spline3d_filename.replace(".fits", "_outer_psf.fits")
        _write_spline_file(outer_psf_combined_filename, paras_out, err_out, merr_out, spline3d, header,
                           extra_hdus=[fits.ImageHDU(data=n_used.astype(np.int16), name="N_USED")])
        print("merge_3dsplines: combined outer PSF", outer_psf_combined_filename, flush=True)
        save_3dspline_model_gif(outer_psf_combined_filename, max_cores=gif_numthreads)

    ## 1. Inner PSF on the outer PSF nodes and stamps
    x_in, y_in = np.asarray(spline3d_in.x_nodes), np.asarray(spline3d_in.y_nodes)
    x_out, y_out = np.asarray(spline3d.x_nodes), np.asarray(spline3d.y_nodes)
    ix0 = int(np.argmin(np.abs(x_out - x_in[0])))  # index of the first inner node in the outer grid
    iy0 = int(np.argmin(np.abs(y_out - y_in[0])))
    if (ix0 + x_in.size > x_out.size or iy0 + y_in.size > y_out.size
            or not np.allclose(x_out[ix0:ix0 + x_in.size], x_in, rtol=0, atol=1e-6)
            or not np.allclose(y_out[iy0:iy0 + y_in.size], y_in, rtol=0, atol=1e-6)):
        raise ValueError("The inner PSF nodes are not consecutive nodes of the outer PSF grid.")
    # Do the stamps line up? Number of nodes per stamp (stamp k starts at node k * N_stamp_nodes, see Spline3D.stamps),
    # same number of overlap nodes, and the inner grid starts at the first node of an outer stamp.
    stamps_in = spline3d_in.stamps()
    stamps_out = spline3d.stamps()
    x_starts_in = sorted({s[1] for s in stamps_in})
    y_starts_in = sorted({s[5] for s in stamps_in})
    x_starts_out = sorted({s[1] for s in stamps_out})
    y_starts_out = sorted({s[5] for s in stamps_out})
    n_x_in = x_starts_in[1] - x_starts_in[0] if len(x_starts_in) > 1 else x_in.size
    n_y_in = y_starts_in[1] - y_starts_in[0] if len(y_starts_in) > 1 else y_in.size
    n_x_out = x_starts_out[1] - x_starts_out[0] if len(x_starts_out) > 1 else x_out.size
    n_y_out = y_starts_out[1] - y_starts_out[0] if len(y_starts_out) > 1 else y_out.size
    stamps_line_up = (n_x_in == n_x_out and n_y_in == n_y_out
                      and spline3d_in.N_overlap_nodes == spline3d.N_overlap_nodes
                      and ix0 in x_starts_out and iy0 in y_starts_out
                      and all(start + ix0 in x_starts_out for start in x_starts_in)
                      and all(start + iy0 in y_starts_out for start in y_starts_in))
    if stamps_line_up:
        # Inner stamp k is outer stamp k + offset: flip the parity copies along an axis if its offset is odd (axis 0 of
        # the parameter array is the parity along y, axis 1 the parity along x). NaN outside the inner grid.
        flip_y = y_starts_out.index(iy0) % 2 == 1
        flip_x = x_starts_out.index(ix0) % 2 == 1
        print(f"merge_3dsplines: inner PSF stamps line up with the outer PSF stamps (x nodes {ix0}-{ix0 + x_in.size - 1}, "
              f"y nodes {iy0}-{iy0 + y_in.size - 1} of {x_out.size}x{y_out.size}); parity copies flipped along x: "
              f"{flip_x}, along y: {flip_y}", flush=True)
        placed = []
        for arr in [inner["paras"], inner["paras_err"], inner["merr"]]:
            if arr is None:
                placed.append(None)
                continue
            if flip_y:
                arr = arr[::-1]
            if flip_x:
                arr = arr[:, ::-1]
            arr_placed = np.full(paras_out.shape, np.nan)
            arr_placed[:, :, :, iy0:iy0 + y_in.size, ix0:ix0 + x_in.size] = arr
            placed.append(arr_placed)
        paras_in, err_in, merr_in = placed
        header["MRGFLAT"] = (False, "merge: inner PSF stamps flattened")
    else:
        if not allow_flatten_stamps:
            raise ValueError(
                f"merge_3dsplines: the stamps of the inner PSF ({inner['filename']}: {n_x_in}x{n_y_in} nodes per stamp, "
                f"grid starting at outer node ({ix0}, {iy0})) do not line up with those of the outer PSF "
                f"({outers[0]['filename']}: {n_x_out}x{n_y_out} nodes per stamp, stamps starting at x nodes "
                f"{x_starts_out[:4]}...). This happens e.g. with stamps from the original Spline3D.stamps. Set "
                f"allow_flatten_stamps=True to flatten the inner PSF stamps (one value per node) and spread them into the "
                f"outer PSF stamps.")
        if spline3d.basis not in ("cardinal", "catmull_rom"):
            raise ValueError("Flattening the inner PSF stamps needs the cardinal or catmull_rom basis.")
        print(f"merge_3dsplines: inner PSF stamps do not line up with the outer PSF stamps: flattened and spread into "
              f"the outer PSF stamps (x nodes {ix0}-{ix0 + x_in.size - 1}, y nodes {iy0}-{iy0 + y_in.size - 1} of "
              f"{x_out.size}x{y_out.size})", flush=True)
        flattened = []
        for arr in [inner["paras"], inner["paras_err"], inner["merr"]]:
            if arr is None:
                flattened.append(None)
                continue
            # One value per node, from the inner PSF stamp whose inner region holds the node
            node_values = np.full(paras_out.shape[2:], np.nan)
            for (k0, k1, k2, k3, l0, l1, l2, l3, m0, m1) in stamps_in:
                node_values[:, iy0 + l1:iy0 + l2 + 1, ix0 + k1:ix0 + k2 + 1] = arr[m0, m1, :, l1:l2 + 1, k1:k2 + 1]
            # Copied over the extended node range of each outer PSF stamp, in its parity copy
            arr_flattened = np.full(paras_out.shape, np.nan)
            for (k0, k1, k2, k3, l0, l1, l2, l3, m0, m1) in stamps_out:
                arr_flattened[m0, m1, :, l0:l3 + 1, k0:k3 + 1] = node_values[:, l0:l3 + 1, k0:k3 + 1]
            flattened.append(arr_flattened)
        paras_in, err_in, merr_in = flattened
        header["MRGFLAT"] = (True, "merge: inner PSF stamps flattened")
    header["MRGINNER"] = os.path.basename(inner["filename"])  # merge: inner PSF (flux reference)

    # Scaled position of each parameter (the nodes for the cardinal basis), as arrays of the parameter shape
    wv_pos, y_pos, x_pos = spline3d.param_positions
    xx, yy = np.meshgrid(x_pos, y_pos)
    ux = np.broadcast_to(xx, paras_out.shape)
    uy = np.broadcast_to(yy, paras_out.shape)
    square_radius = np.maximum(np.abs(ux), np.abs(uy))
    if mctr > 0:
        charge_transfer_region = (np.abs(ux) <= mctr) | (np.sqrt(ux ** 2 + uy ** 2) <= 2 * mctr)
    else:
        charge_transfer_region = np.zeros(paras_out.shape, dtype=bool)

    ## 2. Scaling of the outer PSF to the inner PSF, one factor per wavelength node
    fit_region = (np.isfinite(paras_in) & np.isfinite(paras_out) & np.isfinite(err_in) & np.isfinite(err_out)
                  & (square_radius >= IWA_scaling) & (square_radius < OWA_scaling) & ~charge_transfer_region)
    scaling = np.full(paras_out.shape[2], np.nan)
    for k in range(paras_out.shape[2]):
        p_in = paras_in[:, :, k][fit_region[:, :, k]]
        p_out = paras_out[:, :, k][fit_region[:, :, k]]
        e_in = err_in[:, :, k][fit_region[:, :, k]]
        e_out = err_out[:, :, k][fit_region[:, :, k]]
        if p_in.size == 0:
            raise ValueError(f"merge_3dsplines: no parameter to fit the scaling at wavelength node {k}.")
        # Floor on the errors to avoid a few parameters with tiny errors dominating the fit
        e_in = np.clip(e_in, np.percentile(e_in, 0.01), None)
        e_out = np.clip(e_out, np.percentile(e_out, 0.01), None)
        # The variance of p_in - scaling * p_out is e_in^2 + scaling^2 * e_out^2: the outer PSF errors must be scaled
        # too, since the two PSFs can be in very different units (e.g. 1e4 for eps Eri). The weights depend on the
        # scaling, so the fit is iterated, starting from the median ratio.
        scaling[k] = np.median(p_in / p_out)
        for iteration in range(10):
            weights = 1 / (e_in ** 2 + scaling[k] ** 2 * e_out ** 2)
            scaling[k] = np.sum(weights * p_in * p_out) / np.sum(weights * p_out ** 2)
        print(f"merge_3dsplines: wavelength node {k} ({wv_pos[k]:.3f} um): scaling {scaling[k]:.4e} from "
              f"{p_in.size} parameters", flush=True)
    scaling_5d = scaling[None, None, :, None, None]
    paras_out_scaled = scaling_5d * paras_out
    err_out_scaled = np.abs(scaling_5d) * err_out
    merr_out_scaled = None if merr_out is None else np.abs(scaling_5d) * merr_out

    # Edge parameters, found before the masks of steps 3 and 4 (so that the masks do not make edges)
    if use_edges:
        if len(outers) > 1:
            edge_out = np.isfinite(paras_out) & only_edges  # combined outer parameters made of edge parameters only
        edge_in = _edge_nodes(paras_in, spline3d, edge_kernel_size)

    ## 3. Outer PSF dropped inside IWA_outer and in the charge transfer region
    drop_outer = (square_radius < IWA_outer) | charge_transfer_region
    paras_out_scaled[drop_outer] = np.nan
    err_out_scaled[drop_outer] = np.nan

    ## 4. Inner PSF dropped outside OWA_inner, except in the charge transfer strip
    drop_inner = (np.abs(ux) > OWA_inner) | ((np.abs(uy) > OWA_inner) & (np.abs(ux) >= mctr))
    paras_in = np.where(drop_inner, np.nan, paras_in)
    err_in = np.where(drop_inner, np.nan, err_in)

    ## 5. Inverse-variance weighted mean of the inner PSF and the scaled outer PSF
    if use_edges:
        merr_in = None if merr_in is None else merr_in.copy()
        _use_edges_only_if_needed([paras_in, paras_out_scaled], [err_in, err_out_scaled], [merr_in, merr_out_scaled],
                                  [edge_in, edge_out], "inner PSF and scaled outer PSF")
    paras_merged, err_merged, merr_merged, n_used = _inverse_variance_mean(
        [paras_in, paras_out_scaled], [err_in, err_out_scaled], [merr_in, merr_out_scaled])

    ## Preview plots (middle wavelength node, median of the parity copies)
    k_mid = paras_out.shape[2] // 2
    iy_mid = np.argmin(np.abs(y_pos))
    plt.figure(figsize=(8, 5))
    for arr, label, fmt in [(paras_in, "inner PSF (flux reference), inside OWA_inner", "-"),
                            (paras_out_scaled, "outer PSF x scaling, outside IWA_outer", "-"),
                            (paras_merged, "merged", "--")]:
        plt.plot(x_pos, np.abs(np.nanmedian(arr[:, :, k_mid, iy_mid, :], axis=(0, 1))), fmt, label=label)
    plt.axvspan(IWA_scaling, OWA_scaling, color="grey", alpha=0.2, label="scaling fit region (x > 0 side)")
    plt.yscale("log")
    plt.xlabel("scaled x (arcsec), at y = 0")
    plt.ylabel("|spline parameter| ([MJy/sr]/[1MJy])")
    plt.title(f"Cut along x at y = 0, wavelength node {wv_pos[k_mid]:.3f} um")
    plt.legend(fontsize=8)
    plt.savefig(os.path.join(out_dir, out_stem + "_merge_cut_preview.png"), dpi=150)
    plt.close()

    vmax = 4 + np.log10(np.abs(median_abs_deviation(paras_in[np.isfinite(paras_in)])))
    dx = x_pos[1] - x_pos[0]
    dy = y_pos[1] - y_pos[0]
    extent = [x_pos[0] - dx / 2.0, x_pos[-1] + dx / 2.0, y_pos[0] - dy / 2.0, y_pos[-1] + dy / 2.0]
    plt.figure(figsize=(13, 4.5))
    for k, (title, arr) in enumerate([("inner PSF, inside OWA_inner", paras_in),
                                      ("outer PSF x scaling, outside IWA_outer", paras_out_scaled),
                                      ("merged", paras_merged)]):
        plt.subplot(1, 3, k + 1)
        plt.title(title, fontsize=9)
        with np.errstate(invalid="ignore", divide="ignore"):
            plt.imshow(np.log10(np.abs(np.nanmedian(arr[:, :, k_mid], axis=(0, 1)))), origin='lower', extent=extent,
                       vmin=vmax - 6, vmax=vmax)
        plt.xlabel("scaled x (arcsec)")
        plt.ylabel("scaled y (arcsec)")
    plt.suptitle(f"log10 |spline parameters|, wavelength node {wv_pos[k_mid]:.3f} um")
    plt.savefig(os.path.join(out_dir, out_stem + "_merge_im_preview.png"), dpi=150)
    plt.close()

    ## Merged 3D spline file and its gif
    for k, scaling_k in enumerate(scaling):
        header[f"MRGSCL{k}"] = (float(scaling_k), f"merge: outer PSF scaling, wv node {k}")
    header["MRGOWAI"] = (float(OWA_inner), "merge: OWA_inner (arcsec)")
    header["MRGIWAO"] = (float(IWA_outer), "merge: IWA_outer (arcsec)")
    header["MRGIWAS"] = (float(IWA_scaling), "merge: IWA_scaling (arcsec)")
    header["MRGOWAS"] = (float(OWA_scaling), "merge: OWA_scaling (arcsec)")
    header["MRGCTR"] = (float(mctr), "merge: mask_charge_transfer_radius_outer")
    header["MRGEDGK"] = (int(edge_kernel_size) if use_edges else 0, "merge: edge kernel size (nodes), 0 = none")
    _write_spline_file(merged_spline3d_filename, paras_merged, err_merged, merr_merged, spline3d, header)
    save_3dspline_model_gif(merged_spline3d_filename, max_cores=gif_numthreads)
    print("merge_3dsplines: merged 3D spline", merged_spline3d_filename, flush=True)
    return merged_spline3d_filename


def merge_breadspsfs(outer_psf, inner_psf, merged_breadspsf_filename, merged_spline3d_filename, x_vec, y_vec,
                     wv_sampling, OWA_inner, IWA_outer, IWA_scaling, OWA_scaling, mask_charge_transfer_radius_outer=0,
                     outer_psf_combined_filename=None, numthreads=1, overwrite=False, edge_kernel_size=11,
                     allow_flatten_stamps=False):
    """
    Merge an outer PSF (one or several files) with an inner PSF, the flux reference (merge_3dsplines, see there for the
    steps and the parameters), then evaluate the merged 3D spline on the (x_vec, y_vec, wv_sampling) grid and save it
    as a BreadsPSF (merged_breadspsf_filename, full path), with a .gif preview next to it.

    The inner PSF is the flux reference: its core is not saturated and it is calibrated in [MJy/sr]/[1MJy]. The merged
    BreadsPSF inherits that calibration. The outer PSF gives the wings; it is scaled to the inner PSF, one factor per
    wavelength node, so it can be in other units. All paths are full paths (no lookup in $BREADS_DATA/BreadsPSF).

    Nothing is done if the merged BreadsPSF already exists and overwrite is False. The merged 3D spline file is reused
    if it exists and overwrite is False.

    Parameters
    ----------
    outer_psf : str or list of str
        Outer PSF file(s), giving the wings: BreadsPSF files or 3D spline files of the utility folder. Several files
        are combined with an inverse-variance weighted mean first (see merge_3dsplines, step 0).
    inner_psf : str
        Inner PSF file, the flux reference. Its x/y node grid can be smaller than the outer PSF one.
    merged_breadspsf_filename : str
        Output merged BreadsPSF (EPSFS, EPSFS_ERR, WAVE, X, Y, nodes, SPLINE_PARAS, SPLINE_PARAS_ERR,
        SPLINE_PARAS_MERR), with the BREADS header of the merged 3D spline (MRG* cards) as primary header.
    merged_spline3d_filename : str
        Output merged 3D spline file (see merge_3dsplines). On the outer PSF node grid.
    x_vec, y_vec : np.ndarray
        Grid on which the merged spline is evaluated (arcsec).
    wv_sampling : np.ndarray
        Wavelengths at which the merged spline is evaluated (micron).
    OWA_inner, IWA_outer, IWA_scaling, OWA_scaling, mask_charge_transfer_radius_outer, outer_psf_combined_filename,
    edge_kernel_size, allow_flatten_stamps :
        See merge_3dsplines.
    numthreads : int
        Number of processes used to evaluate the merged spline and make the gifs.
    overwrite : bool
        Recompute the merged 3D spline and BreadsPSF even if they exist.

    Returns
    -------
    None. The merged BreadsPSF and the merged 3D spline are written to disk.
    """
    if not overwrite and os.path.exists(merged_breadspsf_filename):
        return
    merge_3dsplines(outer_psf, inner_psf, merged_spline3d_filename, OWA_inner, IWA_outer, IWA_scaling, OWA_scaling,
                    mask_charge_transfer_radius_outer=mask_charge_transfer_radius_outer,
                    outer_psf_combined_filename=outer_psf_combined_filename, overwrite=overwrite,
                    gif_numthreads=numthreads, edge_kernel_size=edge_kernel_size,
                    allow_flatten_stamps=allow_flatten_stamps)

    with fits.open(merged_spline3d_filename) as hdulist:
        spline3d = Spline3D.from_hdulist(hdulist)
        header = hdulist["BREADS"].header.copy()
        paras = hdulist["SPLINE_PARAS0"].data
        paras_err = hdulist["SPLINE_PARAS0_ERR"].data
        merr = hdulist["SPLINE_PARAS0_MERR"].data if "SPLINE_PARAS0_MERR" in hdulist else None

    breadspsf, breadspsf_err = evaluate_3dspline_grid(x_vec, y_vec, wv_sampling, merged_spline3d_filename,
                                                      max_cores=numthreads)

    units = fits.Header({'BUNIT': "[MJy/sr]/[1MJy]"})
    hdulist = fits.HDUList()
    hdulist.append(fits.PrimaryHDU(header=header))
    hdulist.append(fits.ImageHDU(data=breadspsf, name='EPSFS', header=units))
    hdulist.append(fits.ImageHDU(data=breadspsf_err, name='EPSFS_ERR', header=units))
    hdulist.append(fits.ImageHDU(data=wv_sampling, name='WAVE'))
    x_grid, y_grid = np.meshgrid(x_vec, y_vec)
    hdulist.append(fits.ImageHDU(data=x_grid, name='X'))
    hdulist.append(fits.ImageHDU(data=y_grid, name='Y'))
    for hdu in spline3d.to_hdus():  # wv_nodes, x_nodes, y_nodes
        hdulist.append(hdu)
    hdulist.append(fits.ImageHDU(data=paras, name='SPLINE_PARAS', header=units))
    hdulist.append(fits.ImageHDU(data=paras_err, name='SPLINE_PARAS_ERR', header=units))
    if merr is not None:
        hdulist.append(fits.ImageHDU(data=merr, name='SPLINE_PARAS_MERR', header=units))
    hdulist.writeto(merged_breadspsf_filename, overwrite=True)
    hdulist.close()

    dx = x_vec[1] - x_vec[0]
    dy = y_vec[1] - y_vec[0]
    extent = [x_vec[0] - dx / 2.0, x_vec[-1] + dx / 2.0, y_vec[0] - dy / 2.0, y_vec[-1] + dy / 2.0]
    vmax = 4 + np.log10(np.abs(median_abs_deviation(breadspsf[np.isfinite(breadspsf)])))
    with np.errstate(invalid="ignore", divide="ignore"):
        save_cube_as_gif(np.log10(np.abs(breadspsf[::50])), filename=merged_breadspsf_filename.replace(".fits", ".gif"),
                         fps=24, vmin=vmax - 6, vmax=vmax, extent=extent, wv_nodes=wv_sampling[::50], dpi=100)
