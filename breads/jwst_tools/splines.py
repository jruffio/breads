from copy import copy
import numpy as np
from scipy import sparse
import itertools
import os
import warnings

import astropy.io.fits as fits
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from scipy.stats import median_abs_deviation
from scipy.optimize import lsq_linear

import multiprocessing as mp
import ctypes
from multiprocessing.sharedctypes import RawArray
import progressbar

from breads.utils import get_spline_model
from breads.fit import fitfm, fit_linear_sparse
from breads.jwst_tools.spline1d import Spline1D

def _task_normrows(paras):
    """ Worker function for normalize_rows(), for use in parallelized computations. Perform the task on a single row.

    Parameters
    ----------
    paras : tuple
        im_rows, im_wvs_rows, noise_rows, badpix_rows, wv_nodes, stellar_features, threshold,regularization,reg_mean_map,reg_std_map

    Returns
    -------
    new_im_rows, new_noise_rows, new_badpix_rows, res,paras_out

    """
    im_rows, im_wvs_rows, noise_rows, badpix_rows, wv_nodes, stellar_features, threshold,regularization,reg_mean_map,reg_std_map = paras
    spline = Spline1D.coerce(wv_nodes)

    new_im_rows = np.array(copy(im_rows), '<f4')  # .byteswap().newbyteorder()
    new_noise_rows = copy(noise_rows)
    new_badpix_rows = copy(badpix_rows)
    res = np.full(im_rows.shape, np.nan)
    paras_out = np.full((im_rows.shape[0],spline.n_params), np.nan)
    for k in range(im_rows.shape[0]):

        finite_mask = (
            np.isfinite(im_rows[k, :])
            & np.isfinite(badpix_rows[k, :])
            & np.isfinite(noise_rows[k, :])
            & np.isfinite(stellar_features[k, :])
        )

        valid_mask = (
            finite_mask
            & (noise_rows[k, :] != 0)
        )

        where_data_finite = np.where(valid_mask)

        if np.size(where_data_finite[0]) == 0:
            res[k, :] = np.nan
            continue

        M_spline = spline.get_spline_model(im_wvs_rows[k, :])
        # Remove the spline modes that should not be fitted (depends on the basis, see Spline1D.prune_modes):
        # cardinal, catmull_rom: redundant edge modes, evaluated on the full row (historical behavior).
        # bspline, bspline_nak: modes truncated by the sampling, evaluated on the pixels actually being fitted.
        if spline.is_bspline:
            spline.prune_modes(M_spline, M_eval=M_spline[where_data_finite[0], :])
        else:
            spline.prune_modes(M_spline)

        d = im_rows[k, where_data_finite[0]]
        d_err = noise_rows[k, where_data_finite[0]]

        M = M_spline[where_data_finite[0], :] * stellar_features[k, where_data_finite[0], None]

        # if regularization:
        #     validpara = np.where(np.nansum(M > np.nanmax(M) * 0.00001, axis=0) != 0)
        # else:
        #     validpara = np.where(np.nansum(M > np.nanmax(M) * 0.01, axis=0) != 0)
        validpara = np.where(np.nansum(M > 0, axis=0) != 0)
        M = M[:, validpara[0]]

        if len(validpara[0]) == 0:
            res[k, :] = np.nan
            continue

        if regularization:
            d_reg, s_reg = reg_mean_map[k,:],reg_std_map[k,:]
            s_reg = s_reg[validpara]
            d_reg = d_reg[validpara]
            where_reg = np.where(np.isfinite(s_reg))
            s_reg = s_reg[where_reg]
            d_reg = d_reg[where_reg]
            M_reg = np.zeros((np.size(where_reg[0]), M.shape[1]))
            M_reg[np.arange(np.size(where_reg[0])), where_reg[0]] = 1
            M4fit = np.concatenate([M, M_reg], axis=0)
            d4fit = np.concatenate([d, d_reg])
            s4fit = np.concatenate([d_err, s_reg])
        else:
            d4fit, M4fit, s4fit = d, M, d_err

        bounds_min = [-np.inf, ] * M.shape[1]
        bounds_max = [np.inf, ] * M.shape[1]

        p = lsq_linear(M4fit / s4fit[:, None], d4fit / s4fit, bounds=(bounds_min, bounds_max)).x
        paras_out[k,validpara[0]] = p
        m = np.dot(M, p)
        res[k, where_data_finite[0]] = d - m
        new_im_rows[k, where_data_finite[0]] = m
        new_noise_rows[k, where_data_finite[0]] = d_err
        norm_res_row = np.full(im_rows.shape[1], np.nan)
        norm_res_row[where_data_finite] = (d - m) / d_err

        meddev = median_abs_deviation(norm_res_row[where_data_finite])
        where_bad = np.where((np.abs(norm_res_row) / meddev > threshold) | np.isnan(norm_res_row))
        new_badpix_rows[k, where_bad[0]] = np.nan

    return new_im_rows, new_noise_rows, new_badpix_rows, res, paras_out

def normalize_rows(image, im_wvs, noise=None, badpixs=None, stellar_features=None, N_nodes=40, mppool=None, threshold=10,
                   wv_nodes=None, regularization=True, reg_mean_map=None, reg_std_map=None):
    """
    Fit a spline model to each row of the detector image.
    Stellar spectral features can be included through the "stellar_features" parameter.

    Parameters
    ----------
    image : 2d array
        2D array of the image to be normalized (e.g. the star spectrum in each row)
    im_wvs : 2d array
        2D array of the wavelengths corresponding to each pixel in the image (same shape as image)
    noise : 2d array or None (optional)
        2D array of the noise corresponding to each pixel in the image (same shape as image). If None, all pixels are assumed to have noise of 1.
    badpixs : 2d array or None (optional)
        2D array of the bad pixel mask corresponding to each pixel in the image (same shape as image). If None, all pixels are assumed to be good (badpixs=1).
    stellar_features : 2d array or None
        This is to optionally include the stellar lines in the spline models, if not None, the stellar_features is multiplied to the spline model.
    N_nodes : int or None (optional, default is 40)
        If wv_nodes is None, Number of nodes to use for fitting splines for the continuum star spectrum estimation.
    mppool : multiprocessing.Pool or None (optional)
        If None, the computation is done without parallelization.
    threshold : float (optional)
        Threshold for flagging bad pixels based on the normalized residuals of the fit.
    wv_nodes : 1d array, Spline1D, or None (optional)
        If wv_nodes is specified, this wavelength spacing (in micron) will be used to do the splines fitting.
        A plain array means a cardinal spline basis. Use a breads.jwst_tools.spline1d.Spline1D to choose the basis
        (e.g. Spline1D(nodes, basis="bspline")).
        If None, N_nodes will set an evenly nodes spacing (cardinal basis).
    regularization : bool (optional)
        If True, the spline fitting is regularized by providing Gaussian priors on each linear spline parameter
        (cardinal and catmull_rom: value of the continuum at each node; B-spline bases: control points).
    reg_mean_map : 2d array or None (optional)
        If regularization is True, this 2d array (Nrows, n_params) provides the mean of the prior,
        with n_params = Spline1D.n_params (= number of nodes for the cardinal and catmull_rom bases).
    reg_std_map : 2d array or None (optional)
        If regularization is True, this 2d array (Nrows, n_params) provides the standard deviation of the prior.

    Returns
    -------
    new_image : 2d array
        Best fit model (e.g. spline fit of the continuum)
    new_noise :
        Same as input noise
    new_badpixs :
        Bad pixel map with additional bad pixels identified.
    new_res :
        Residuals; original data minus best fit model.
    new_spline_paras :
        Best fit parameters for the spline fits for each row.
    """
    if noise is None:
        noise = np.ones(image.shape)
    if badpixs is None:
        badpixs = np.ones(image.shape)
    if stellar_features is None:
        stellar_features = np.ones(image.shape)

    if wv_nodes is None:
        wv_nodes = np.linspace(np.nanmin(im_wvs), np.nanmax(im_wvs), N_nodes, endpoint=True)
    wv_nodes = Spline1D.coerce(wv_nodes)

    new_image = copy(image)
    new_noise = copy(noise)
    new_badpixs = copy(badpixs)
    new_res = np.full(image.shape, np.nan)
    new_spline_paras = np.zeros((image.shape[0], wv_nodes.n_params))

    #if chunk is too small, don't parallelize
    parallel_flag = True
    if mppool is not None:
        numthreads = mppool._processes
        chunk_size = image.shape[0] // (3 * numthreads)
        if chunk_size == 0:
            parallel_flag = False


    if (mppool is None) or (parallel_flag==False):
        paras = new_image, im_wvs, new_noise, new_badpixs, wv_nodes, stellar_features, threshold, regularization, reg_mean_map, reg_std_map
        outputs = _task_normrows(paras)
        new_image, new_noise, new_badpixs, new_res,new_spline_paras = outputs
    else:
        numthreads = mppool._processes
        chunk_size = image.shape[0] // (3 * numthreads)
        N_chunks = image.shape[0] // chunk_size
        row_ids = np.arange(image.shape[0])

        row_indices_list = []
        image_list = []
        wvs_list = []
        noise_list = []
        badpixs_list = []
        starmodel_list = []
        if regularization:
            reg_mean_map_list, reg_std_map_list = [],[]
        for k in range(N_chunks - 1):
            _row_valid_pix = row_ids[(k * chunk_size):((k + 1) * chunk_size)]
            row_indices_list.append(_row_valid_pix)

            _new_image = new_image[(k * chunk_size):((k + 1) * chunk_size), :]
            _im_wvs = im_wvs[(k * chunk_size):((k + 1) * chunk_size), :]
            _new_noise = new_noise[(k * chunk_size):((k + 1) * chunk_size), :]
            _new_badpixs = new_badpixs[(k * chunk_size):((k + 1) * chunk_size), :]
            _stellar_features = stellar_features[(k * chunk_size):((k + 1) * chunk_size), :]
            # regularization=None,reg_mean_map=None,reg_std_map=None
            if regularization:
                reg_mn_chunk= reg_mean_map[(k * chunk_size):((k + 1) * chunk_size), :]
                reg_std_chunk = reg_std_map[(k * chunk_size):((k + 1) * chunk_size), :]

            image_list.append(_new_image)
            wvs_list.append(_im_wvs)
            noise_list.append(_new_noise)
            badpixs_list.append(_new_badpixs)
            starmodel_list.append(_stellar_features)
            if regularization:
                reg_mean_map_list.append(reg_mn_chunk)
                reg_std_map_list.append(reg_std_chunk)

        _row_valid_pix = row_ids[((N_chunks - 1) * chunk_size):image.shape[0]]
        row_indices_list.append(_row_valid_pix)

        _new_image = new_image[((N_chunks - 1) * chunk_size):image.shape[0], :]
        _im_wvs = im_wvs[((N_chunks - 1) * chunk_size):image.shape[0], :]
        _new_noise = new_noise[((N_chunks - 1) * chunk_size):image.shape[0], :]
        _new_badpixs = new_badpixs[((N_chunks - 1) * chunk_size):image.shape[0], :]
        _stellar_features = stellar_features[((N_chunks - 1) * chunk_size):image.shape[0], :]
        if regularization:
            reg_mn_chunk = reg_mean_map[((N_chunks - 1) * chunk_size):image.shape[0], :]
            reg_std_chunk = reg_std_map[((N_chunks - 1) * chunk_size):image.shape[0], :]

        image_list.append(_new_image)
        wvs_list.append(_im_wvs)
        noise_list.append(_new_noise)
        badpixs_list.append(_new_badpixs)
        starmodel_list.append(_stellar_features)
        if regularization:
            reg_mean_map_list.append(reg_mn_chunk)
            reg_std_map_list.append(reg_std_chunk)

        if not regularization:
            outputs_list = mppool.map(_task_normrows, zip(image_list, wvs_list, noise_list, badpixs_list,
                                                          itertools.repeat(wv_nodes),
                                                          starmodel_list,
                                                          itertools.repeat(threshold),
                                                          itertools.repeat(False),
                                                          itertools.repeat(None),
                                                          itertools.repeat(None)))
        else:
            arguments = list(zip(image_list, wvs_list, noise_list, badpixs_list,
                                                          itertools.repeat(wv_nodes),
                                                          starmodel_list,
                                                          itertools.repeat(threshold),
                                                          itertools.repeat(regularization),
                                                          reg_mean_map_list,reg_std_map_list))

            outputs_list = mppool.map(_task_normrows, arguments)

        for row_indices, outputs in zip(row_indices_list, outputs_list):
            out_im_rows, out_noise_rows, out_badpixs_rows, out_res,spline_paras = outputs
            new_image[row_indices, :] = out_im_rows
            new_noise[row_indices, :] = out_noise_rows
            new_badpixs[row_indices, :] = out_badpixs_rows
            new_res[row_indices, :] = out_res
            new_spline_paras[row_indices, :] = spline_paras

    return new_image, new_noise, new_badpixs, new_res,new_spline_paras

def _tmp_fm(nonlin_paras, data_obj: "Instrument"):
    _d,M,_e,d_reg,s_reg = nonlin_paras
    if d_reg is not None and s_reg is not None:
        extra_outputs = {}
        extra_outputs["regularization"] = (d_reg, s_reg)
        return _d, M, _e, extra_outputs
    else :
        return _d, M, _e

def _model_error_paras(spline3d, stamp, linparas_cov):
    """
    Compute spline parameters that describe the 1 sigma error of the fitted model of one stamp, so that the model
    error can be evaluated at any sample like the model itself (design matrix times parameters, see
    _task_evaluate_3dspline). Used for the B-spline bases.

    For the cardinal and catmull_rom bases, the parameter errors are already the model errors at the nodes. For the B-spline bases,
    the parameters are anti-correlated control points, and interpolating their errors overestimates the model error
    by >10x. Instead:
    1. compute the exact model error at the nodes and midpoints between nodes of the extended stamp (spline only,
       without the stellar features): sqrt(diag(M C M^T)), with M the design matrix at these points and C the
       covariance of the parameters;
    2. fit it with the spline basis of the stamp, minimizing the relative difference so that the large errors at the
       edges do not drive the fit. The result smooths any variation of the error between nodes.

    Parameters
    ----------
    spline3d : Spline3D
    stamp : tuple
        Stamp (see Spline3D.stamps).
    linparas_cov : 2d array (N_stamp_params x N_stamp_params)
        Covariance of the parameters of the stamp (fitfm with return_covariance=True). NaN for the parameters that
        were not fitted.

    Returns
    -------
    merr_paras : 1d array (N_stamp_params)
        Spline parameters of the model error. NaN if it could not be computed.
    """
    n_params = linparas_cov.shape[0]

    # Keep the parameters that were fitted
    valid = np.isfinite(np.diag(linparas_cov))
    if np.sum(valid) == 0:
        return np.full(n_params, np.nan)
    C = linparas_cov[np.ix_(valid, valid)]

    # 1. Grid of points: nodes and midpoints between nodes, along each axis of the extended stamp.
    # The points are moved slightly inside the stamp, because the design matrix excludes its boundaries.
    k0, k1, k2, k3, l0, l1, l2, l3, m0, m1 = stamp
    wv_nodes = spline3d.wv_nodes
    y_nodes = spline3d.y_nodes[l0:l3 + 1]
    x_nodes = spline3d.x_nodes[k0:k3 + 1]
    grids = []
    for nodes in [wv_nodes, y_nodes, x_nodes]:
        midpoints = 0.5 * (nodes[1:] + nodes[:-1])
        points = np.sort(np.concatenate([nodes, midpoints]))
        eps = 1e-6 * (nodes[-1] - nodes[0])
        points = np.clip(points, nodes[0] + eps, nodes[-1] - eps)
        grids.append(points)
    w_grid, y_grid, x_grid = np.meshgrid(grids[0], grids[1], grids[2], indexing="ij")
    w_pts = w_grid.ravel()
    y_pts = y_grid.ravel()
    x_pts = x_grid.ravel()

    # Exact model error at these points: err^2 = diag(M C M^T), computed row by row as sum_j (M C)_ij M_ij
    M_pts = spline3d.design_matrix(stamp, x_pts, y_pts, w_pts)
    M_valid = M_pts[:, valid]
    variance_pts = np.sum(np.dot(M_valid, C) * M_valid, axis=1)
    variance_pts = np.clip(variance_pts, 0, None)   # tiny negative values from rounding errors
    err_pts = np.sqrt(variance_pts)

    good = np.isfinite(err_pts) & (err_pts > 0)
    if np.sum(good) == 0:
        return np.full(n_params, np.nan)

    # 2. Fit the errors with the spline basis: find p such that M_pts @ p ~ err_pts, in relative terms,
    # i.e. (M_pts / err_pts) @ p ~ 1
    A = M_pts[good] / err_pts[good, None]
    b = np.ones(np.sum(good))
    merr_paras = np.linalg.lstsq(A, b, rcond=None)[0]
    return merr_paras


def _task_fit_3dspline(paras):
    """
    Fit the 3D spline in one stamp (see Spline3D.stamps). Reads the data from the shared arrays and writes the best
    fit model, the parameters and the bad pixels back into them.
    """

    from breads.instruments import Instrument   # runtime import here to avoid circular import problem

    stamp_ids, spline3d, threshold, reg_mean_map, reg_std_map, types_tuple = paras[:6]
    # Optional (fit_3dspline with fast=True): candidate pixels of the stamp computed once in the parent process, sparse
    # design matrix for the Catmull-Rom basis, and priors already cut to the parameters of the stamp
    stamp_pixels, sparse_local_basis, presliced_priors = paras[6:9] if len(paras) > 6 else (None, False, False)
    solver = paras[9] if len(paras) > 9 else "fitfm"
    mp_float_type, mp_bp_type = types_tuple


    data_np = _arraytonumpy(shared_data, shared_data_shape, dtype=mp_float_type)
    noise_np = _arraytonumpy(shared_noise, shared_data_shape, dtype=mp_float_type)
    wvs_np = _arraytonumpy(shared_wvs, shared_data_shape, dtype=mp_float_type)
    scaled_x_np = _arraytonumpy(shared_scaled_x, shared_data_shape, dtype=mp_float_type)
    scaled_y_np = _arraytonumpy(shared_scaled_y, shared_data_shape, dtype=mp_float_type)
    bp_np = _arraytonumpy(shared_bp, shared_data_shape, dtype=mp_float_type)
    stellar_features_np = _arraytonumpy(shared_stellar_features, shared_data_shape, dtype=mp_float_type)
    bestfit_model_np = _arraytonumpy(shared_bestfit_model, shared_data_shape, dtype=mp_float_type)

    spline3d_paras_np = _arraytonumpy(shared_spline3d_paras, shared_spline3d_paras_shape, dtype=mp_float_type)
    spline3d_paras_err_np = _arraytonumpy(shared_spline3d_paras_err, shared_spline3d_paras_shape, dtype=mp_float_type)
    spline3d_merr_paras_np = _arraytonumpy(shared_spline3d_merr_paras, shared_spline3d_paras_shape, dtype=mp_float_type)

    k0,k1,k2,k3,l0,l1,l2,l3,m0,m1 = stamp_ids
    sw, sy, sx = spline3d.stamp_param_slices(stamp_ids)

    if stamp_pixels is None:
        extended_bool_map = spline3d.stamp_extended_mask(stamp_ids, scaled_x_np, scaled_y_np, wvs_np)
        bool_map_from_bp = (np.isfinite(bp_np) * np.isfinite(data_np) * np.isfinite(noise_np) * (noise_np != 0)* \
                            np.isfinite(wvs_np)* np.isfinite(stellar_features_np) * (data_np/noise_np > -10))
        where_data_finite = np.where(extended_bool_map*bool_map_from_bp)
    else:
        # Same pixels as above, without scanning the whole arrays: the parent process already selected the pixels of
        # the extended stamp that pass the tests that cannot change during the fit (see _stamp_pixel_indices); only
        # the bad pixels can change (flagged by other stamps), so they are checked again here.
        still_good = np.isfinite(bp_np.reshape(-1)[stamp_pixels])
        where_data_finite = np.unravel_index(stamp_pixels[still_good], bp_np.shape)

    N_pix_threshold = 3
    if np.size(where_data_finite[0]) < N_pix_threshold:
        return None

    _d = data_np[where_data_finite]
    _x = scaled_x_np[where_data_finite]
    _y = scaled_y_np[where_data_finite]
    _w = wvs_np[where_data_finite]
    _e = noise_np[where_data_finite]

    inner_pixels = np.where(spline3d.stamp_inner_mask(stamp_ids, _x, _y, _w))

    if spline3d.is_bspline:
        # Sparse design matrix for the B-spline bases (local basis functions), solved by fitfm through the normal
        # equations without ever building the dense matrix (much less memory and time for large stamps).
        M_3dspline = spline3d.design_matrix_sparse(stamp_ids, _x, _y, _w)
        M = sparse.diags(stellar_features_np[where_data_finite].astype(M_3dspline.dtype)) @ M_3dspline
        # Deactivate the modes that are barely sampled (see Spline3D.prune_modes)
        M = M @ sparse.diags((~spline3d.prune_modes(stamp_ids, M_3dspline, M)).astype(M.dtype))
        M.eliminate_zeros()
        M = sparse.csr_matrix(M)
    elif sparse_local_basis and spline3d.basis == "catmull_rom":
        # Catmull-Rom: each sample only depends on 4 nodes per axis, i.e. 64 of the parameters of the stamp. Sparse
        # design matrix with the same non-zero values as design_matrix, solved by fitfm through the normal equations
        # (same maths as the dense matrix below, different rounding).
        M_3dspline = spline3d.design_matrix_sparse(stamp_ids, _x, _y, _w)
        # Each row times the stellar features of its sample (same values as the dense M below)
        row_factors = np.repeat(stellar_features_np[where_data_finite].astype(M_3dspline.dtype),
                                np.diff(M_3dspline.indptr))
        M = sparse.csr_matrix((M_3dspline.data * row_factors, M_3dspline.indices, M_3dspline.indptr),
                              shape=M_3dspline.shape)
        del row_factors
        # Deactivate the modes that are barely sampled (see Spline3D.prune_modes)
        pruned = spline3d.prune_modes(stamp_ids, M_3dspline, M, blocked=True)
        del M_3dspline
        M.data[pruned[M.indices]] = 0
        M.eliminate_zeros()
    else:
        M_3dspline = spline3d.design_matrix(stamp_ids, _x, _y, _w)
        M = M_3dspline * stellar_features_np[where_data_finite][:, None]

        # Deactivate the modes that are barely sampled (see Spline3D.prune_modes)
        M[:, spline3d.prune_modes(stamp_ids, M_3dspline, M)] = 0

    if presliced_priors:
        d_reg, s_reg = reg_mean_map, reg_std_map  # already the parameters of this stamp, flattened (or None)
    elif reg_mean_map is not None and reg_std_map is not None:
        d_reg, s_reg = np.ravel(reg_mean_map[sw, sy, sx]), np.ravel(reg_std_map[sw, sy, sx])
    else:
        d_reg, s_reg = None, None

    # The full covariance of the parameters is only needed for the model error of the B-spline bases (see below)
    if solver == "sparse":
        # Same maths as fitfm, less work on the matrices of the parameters (see breads.fit.fit_linear_sparse)
        _results = fit_linear_sparse(_d, M, _e, d_reg=d_reg, s_reg=s_reg, scale_noise=False,
                                     marginalize_noise_scaling=False, return_covariance=spline3d.is_bspline)
    else:
        _results = fitfm(nonlin_paras=[_d,M,_e,d_reg,s_reg],dataobj=Instrument(),fm_func=_tmp_fm,fm_paras={},
                        marginalize_noise_scaling=False, scale_noise=False, return_covariance=spline3d.is_bspline)
    bestfit_log_prob, rchi2, linparas, linparas_err = _results[0:4]
    if np.all(np.isnan(linparas)):
        return None
    stamp_params_shape = spline3d.stamp_params_shape(stamp_ids)
    paras_canvas = np.reshape(linparas, stamp_params_shape)
    paras_err_canvas = np.reshape(linparas_err, stamp_params_shape)
    _linparas = copy(linparas)
    _linparas[np.where(~np.isfinite(_linparas))] = 0
    m = M @ _linparas if sparse.issparse(M) else np.dot(M, _linparas)

    spline3d_paras_np[m0,m1,sw,sy,sx] = paras_canvas
    spline3d_paras_err_np[m0,m1,sw,sy,sx] = paras_err_canvas
    if spline3d.is_bspline:
        spline3d_merr_paras_np[m0,m1,sw,sy,sx] = np.reshape(_model_error_paras(spline3d, stamp_ids, _results[4]),
                                                            stamp_params_shape)
    else:
        # Cardinal and Catmull-Rom bases: the parameters are the values of the model at the nodes, so their errors are
        # the errors of the model at the nodes, and the model error is interpolated between the nodes with the same
        # spline.
        spline3d_merr_paras_np[m0,m1,sw,sy,sx] = paras_err_canvas
    combined_idx = tuple(w[inner_pixels] for w in where_data_finite)
    bestfit_model_np[combined_idx] = m[inner_pixels]

    # Bad pixel identification from the normalized residuals
    norm_res = (_d[inner_pixels] - m[inner_pixels]) / _e[inner_pixels]
    meddev = median_abs_deviation(norm_res)
    where_bad = np.where((np.abs(norm_res) / meddev > threshold) | np.isnan(norm_res))

    combined_inner_pixels = tuple(w[where_bad] for w in inner_pixels)
    combined_idx = tuple(w[combined_inner_pixels] for w in where_data_finite)
    bp_np[combined_idx] = np.nan

    return


def _stamp_pixel_indices(spline3d, stamp_list, data, noise, wvs, scaled_x, scaled_y, bad_pixels, stellar_features,
                         min_snr=-10):
    """
    Select, once for all the stamps, the pixels that each stamp fits (used by fit_3dspline with fast=True).

    Without it, every stamp tests all the pixels of the data (several full-size masks per stamp), which dominates the
    time and the memory of the fit of a large stack of exposures. The tests are the same as in _task_fit_3dspline:
    inside the extended stamp, and good pixel (finite bad pixel map, data, noise, wavelength and stellar features,
    non-zero noise, data / noise > -10). Only the bad pixel map can change during the fit (pixels flagged by other
    stamps), so _task_fit_3dspline tests it again on these pixels.

    Returns
    -------
    list of 1d integer arrays, one per stamp: flat indices of its pixels, in increasing order (the order of np.where in
    _task_fit_3dspline, so the samples of each stamp are in the same order as without this selection).
    """
    wv_nodes = spline3d.wv_nodes
    w = wvs.reshape(-1)
    good = (np.isfinite(bad_pixels.reshape(-1)) & np.isfinite(data.reshape(-1)) & np.isfinite(noise.reshape(-1)) &
            (noise.reshape(-1) != 0) & np.isfinite(w) & np.isfinite(stellar_features.reshape(-1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        good &= data.reshape(-1) / noise.reshape(-1) > min_snr
    good &= (w > np.min(wv_nodes)) & (w < np.max(wv_nodes))  # wavelength test of Spline3D.stamp_extended_mask
    candidates = np.flatnonzero(good)
    del good
    if candidates.size == 0 or candidates[-1] < np.iinfo(np.int32).max:
        candidates = candidates.astype(np.int32)  # half the memory
    x = scaled_x.reshape(-1)[candidates]
    y = scaled_y.reshape(-1)[candidates]
    x_nodes, y_nodes = spline3d.x_nodes, spline3d.y_nodes

    # Same spatial tests as Spline3D.stamp_extended_mask, first along x for each column of stamps, then along y
    pixels = [None] * len(stamp_list)
    columns = {}
    for i, stamp in enumerate(stamp_list):
        columns.setdefault((stamp[0], stamp[3]), []).append(i)
    for (k0, k3), stamp_ids in columns.items():
        in_column = np.flatnonzero((x > x_nodes[k0]) & (x < x_nodes[k3]))
        y_column = y[in_column]
        for i in stamp_ids:
            l0, l3 = stamp_list[i][4], stamp_list[i][7]
            pixels[i] = candidates[in_column[(y_column > y_nodes[l0]) & (y_column < y_nodes[l3])]]
    return pixels


def contnorm_prior_3dspline(contnorm_paras, noise_floor, prior_nsigma=10):
    """
    Prior on the parameters of the star subtraction 3D spline, from the 3D spline of the continuum normalization:
    centered on its parameters, with their absolute value as the standard deviation (so that the prior never drives the
    fit), and at least prior_nsigma x noise_floor. Returns the mean and the standard deviation.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN parameters (not fitted in any stamp)
        mean = np.nanmedian(contnorm_paras, axis=(0, 1))
    mean[~np.isfinite(mean)] = 0
    return mean, np.maximum(np.abs(mean), prior_nsigma * noise_floor)


def radial_prior_3dspline(spline3d, x, y, wavelengths, data, noise, bad_pixels, annulus_width=0.1, radial_nsigma=5,
                          prior_nsigma=10, faint_fraction=0.1, end_plane_frac=0.1, min_points_annulus=10,
                          wv_window_frac=2e-3):
    """
    Compute a Gaussian prior on the parameters of a 3D spline from the radial profile of the data around the star
    (at each wavelength), to pass to fit_3dspline (reg_mean_map, reg_std_map).

    The prior keeps the parameters that the data do not constrain (edge of the field of view, gaps, masked regions)
    close to the azimuthal average of the data, without affecting the well sampled ones: it is wide (radial_nsigma
    times the azimuthal scatter).

    For each wavelength parameter (spline3d.param_positions):
    - the good pixels within +/- wv_window_frac x wavelength of it are binned in concentric annuli of width
      annulus_width around the star (the origin of the coordinates); for the first/last wavelength parameters, which
      are usually just outside the wavelength range of the data, each annulus uses its pixels within 2 x wv_window_frac
      x wavelength of its own shortest/longest wavelength with data (the nearest wavelength with data at that
      separation: the wavelength coverage depends on the position in the field);
    - in each annulus with at least min_points_annulus pixels: mean of the data, and radial_nsigma times their standard
      deviation;
    - the profile tapers to a read noise dominated prior, mean 0 and width prior_nsigma x noise floor, one annulus
      beyond the last annulus with data (and this prior is used beyond). The width is never smaller than this fallback
      width. The noise floor is the median noise of the faint_fraction faintest good pixels;
    - the prior of each parameter is the profile linearly interpolated at the separation of its (x, y) position;
    - first/last wavelength parameters: the width is increased (in quadrature) by end_plane_frac x |mean| to account
      for the change of the flux between the data and the parameter wavelength.

    The prior is in data units, i.e. for a 3D spline fitted without stellar spectrum (continuum normalization). For the
    B-spline bases, the parameters are control points, not values; the profile is smooth and wide, so a prior on the
    control points at their positions is a good approximation of the prior on the model.

    Parameters
    ----------
    spline3d : breads.jwst_tools.spline3d.Spline3D
        3D spline basis.
    x, y : arrays
        Coordinates of the pixels, in the coordinates of the nodes (IFU coordinates scaled to the reference wavelength,
        star at the origin), same shape as data.
    wavelengths, data, noise : arrays
        Wavelength (micron), data and noise of the pixels.
    bad_pixels : array
        NaN for bad pixels, 1 for good ones.
    annulus_width : float
        Width of the annuli (arcsec), e.g. the spaxel size (0.1 for NIRSpec).
    radial_nsigma : float
        Width of the prior in units of the standard deviation of the data in the annulus.
    prior_nsigma : float
        Width of the fallback prior in units of the noise floor.
    faint_fraction : float
        Fraction of the faintest good pixels used to compute the noise floor.
    end_plane_frac : float
        First/last wavelength parameters: fraction of |mean| added in quadrature to the width.
    min_points_annulus : int
        Annuli with fewer pixels are ignored.
    wv_window_frac : float
        Half width of the wavelength window around each wavelength parameter, relative to its wavelength.

    Returns
    -------
    reg_mean_map, reg_std_map : arrays (n_wv_params, n_y_params, n_x_params)
        Mean and width of the prior on the parameters (spline3d.param_positions).
    info : dict
        "noise_floor", "fallback_std", "wv_centers" (nominal center of the wavelength window of each wavelength
        parameter; for the first/last ones, the window actually depends on the annulus, see above) and
        "profiles" (for each wavelength parameter, (radius, mean, width) of the profile, including the taper point).
    """
    x, y, wavelengths = np.asarray(x), np.asarray(y), np.asarray(wavelengths)
    data, noise, bad_pixels = np.asarray(data), np.asarray(noise), np.asarray(bad_pixels)
    good = (np.isfinite(bad_pixels) & np.isfinite(data) & np.isfinite(noise) & (noise > 0) & np.isfinite(x) &
            np.isfinite(y) & np.isfinite(wavelengths))
    if not np.any(good):
        raise ValueError("No good pixels to compute the radial prior.")
    data_good = data[good]
    faint = data_good < np.nanpercentile(data_good, 100 * faint_fraction)
    noise_floor = float(np.nanmedian(noise[good][faint]))
    fallback_std = prior_nsigma * noise_floor

    wv_pos, y_pos, x_pos = spline3d.param_positions
    rr = np.sqrt(x_pos[None, :] ** 2 + y_pos[:, None] ** 2)  # (n_y_params, n_x_params)
    wv_min, wv_max = np.nanmin(wavelengths[good]), np.nanmax(wavelengths[good])

    reg_mean_map = np.zeros((np.size(wv_pos), np.size(y_pos), np.size(x_pos)))
    reg_std_map = np.full((np.size(wv_pos), np.size(y_pos), np.size(x_pos)), fallback_std)
    profiles, wv_centers = [], []
    # annulus of each good pixel, and shortest / longest wavelength of the good pixels of each annulus (the wavelength
    # coverage depends on the position in the field, e.g. the data of the core can start later than elsewhere)
    r_good = np.sqrt(x[good] ** 2 + y[good] ** 2)
    annulus_good = np.floor(r_good / annulus_width).astype(int)
    wvs_good = wavelengths[good]
    n_annuli = np.max(annulus_good) + 1
    wv_min_annulus = np.full(n_annuli, np.inf)
    wv_max_annulus = np.full(n_annuli, -np.inf)
    np.minimum.at(wv_min_annulus, annulus_good, wvs_good)
    np.maximum.at(wv_max_annulus, annulus_good, wvs_good)
    for iw, wv in enumerate(wv_pos):
        half_window = wv_window_frac * wv
        wv_center = np.clip(wv, wv_min + half_window, wv_max - half_window)
        wv_centers.append(wv_center)
        if wv < wv_min + half_window:
            # before the data: in each annulus, the window starts at the shortest wavelength with data of that annulus
            in_window = wvs_good < wv_min_annulus[annulus_good] + 2 * half_window
        elif wv > wv_max - half_window:
            # after the data: in each annulus, the window ends at the longest wavelength with data of that annulus
            in_window = wvs_good > wv_max_annulus[annulus_good] - 2 * half_window
        else:
            in_window = np.abs(wvs_good - wv) < half_window
        r = r_good[in_window]
        d = data_good[in_window]
        annulus_id = annulus_good[in_window]
        counts = np.bincount(annulus_id)
        sums = np.bincount(annulus_id, weights=d)
        sums2 = np.bincount(annulus_id, weights=d ** 2)
        populated = np.where(counts >= min_points_annulus)[0]
        if np.size(populated) == 0:
            profiles.append((np.array([0.0]), np.array([0.0]), np.array([fallback_std])))
            continue
        mean_c = sums[populated] / counts[populated]
        std_c = np.sqrt(np.clip(sums2[populated] / counts[populated] - mean_c ** 2, 0, None))
        r_c = (populated + 0.5) * annulus_width
        # taper to the fallback one annulus beyond the last annulus with data
        r_c = np.append(r_c, r_c[-1] + annulus_width)
        mean_c = np.append(mean_c, 0.0)
        std_c = np.maximum(np.append(radial_nsigma * std_c, fallback_std), fallback_std)
        profiles.append((r_c, mean_c, std_c))

        reg_mean_map[iw] = np.interp(rr, r_c, mean_c, right=0.0)
        reg_std_map[iw] = np.interp(rr, r_c, std_c, right=fallback_std)
        if iw == 0 or iw == np.size(wv_pos) - 1:
            reg_std_map[iw] = np.sqrt(reg_std_map[iw] ** 2 + (end_plane_frac * reg_mean_map[iw]) ** 2)

    info = {"noise_floor": noise_floor, "fallback_std": fallback_std, "wv_centers": np.array(wv_centers),
            "profiles": profiles}
    return reg_mean_map, reg_std_map, info


def fit_3dspline(dataobj, spline3d,
                 stellar_features=None,
                 threshold=10, reg_mean_map=None, reg_std_map=None,
                 max_cores = 1, fast=True, solver="sparse", stamps=None, min_snr=-10):
    """
    Fit a 3D spline (x, y, wavelength) to the point cloud of an IFU data object, stamp by stamp.

    Parameters
    ----------
    dataobj : JWST_IFUs
        Data object (data, noise, wavelengths, bad_pixels, IFU coordinates and breads_header["WV_REF"]).
    spline3d : breads.jwst_tools.spline3d.Spline3D
        3D spline basis: nodes, basis type, stamp size and number of overlapping nodes.
    stellar_features : 2d array or None
        Multiplicative factor applied to the spline model (e.g. the stellar spectrum). Default is ones.
    threshold : float
        Bad pixel threshold on the normalized residuals (in units of their median absolute deviation).
    reg_mean_map, reg_std_map : arrays (n_wv_params, n_y_params, n_x_params) or None
        Optional Gaussian priors on the spline parameters.
    max_cores : int
        Number of processes.
    fast : bool
        True (default, user 2026-12-22): faster implementation, with the same results up to the rounding errors
        (False: original implementation):
        - the pixels of each stamp are selected once in the parent process (_stamp_pixel_indices) instead of testing
          all the pixels of the data for every stamp;
        - Catmull-Rom basis: sparse design matrices (each sample depends on 64 of the parameters of its stamp), as for
          the B-spline bases, and the selection of the modes that are fitted (Spline3D.prune_modes) computed by blocks
          of modes (blocked=True);
        - only the part of the priors used by each stamp is sent to it;
        - no transparent huge pages for the numpy arrays of the stamps (see _set_numpy_madvise_hugepage).
        The cardinal basis has no local support, so its design matrices stay dense.
    solver : str
        Least squares solver of each stamp. "sparse" (default, user 2026-12-22): breads.fit.fit_linear_sparse, same maths (same parameters and errors up to the rounding errors), with less
        work on the matrices of the parameters (only the diagonal of their covariance, except for the B-spline bases,
        and no condition number warning). "fitfm": breads.fit.fitfm (original). Usually combined with fast=True.

    stamps : list or None
        Stamps to fit (some of spline3d.stamps()). None: all of them.
    min_snr : float
        Pixels with data / noise below this value are not fitted (default -10: strongly negative pixels are bad). Use
        -np.inf for a model, which can be negative. Needs fast=True if it is not -10.

    If spline3d.flux_wv_power is not 0, the spline is fitted to data * (wavelengths / WV_REF)**flux_wv_power (noise
    scaled the same way; see breads.jwst_tools.spline3d): the parameters (and the priors reg_mean_map, reg_std_map)
    are in these scaled units, while the returned model, noise and residuals are in the units of the data.

    Returns
    -------
    bestfit_model, noise, bad_pixels, residuals, spline3d_paras, spline3d_paras_err, spline3d_merr_paras
        spline3d_paras, spline3d_paras_err and spline3d_merr_paras have the shape spline3d.params_shape.
        spline3d_paras_err: marginal 1 sigma errors of the parameters (sqrt of the diagonal of their covariance).
        spline3d_merr_paras: spline parameters of the 1 sigma error of the model (see _model_error_paras); evaluated
        with the same basis as the model, it gives the model error at any sample (evaluate_3dspline). For the
        cardinal and catmull_rom bases, it is equal to spline3d_paras_err.
    """

    wv_ref = dataobj.breads_header["WV_REF"]

    ny, nx = dataobj.data.shape

    _ifux, _ifuy = dataobj.get_ifu_coords()

    mp_float_type = ctypes.c_float
    mp_bp_type = ctypes.c_uint8
    types_tuple = (mp_float_type, mp_bp_type)

    data_mp = RawArray(mp_float_type, nx * ny)
    data_shape = (ny, nx)
    data_np = _arraytonumpy(data_mp, data_shape, dtype=mp_float_type)
    data_np[:] = dataobj.data

    noise_mp = RawArray(mp_float_type, nx * ny)
    noise_np = _arraytonumpy(noise_mp, data_shape, dtype=mp_float_type)
    noise_np[:] = dataobj.noise

    # Optional flux scaling (wavelength / WV_REF)**flux_wv_power of the data and noise (1 by default)
    flux_scaling = spline3d.flux_scaling(dataobj.wavelengths, wv_ref)
    if spline3d.flux_wv_power != 0:
        data_np *= flux_scaling
        noise_np *= flux_scaling

    wvs_mp = RawArray(mp_float_type, nx * ny)
    wvs_np = _arraytonumpy(wvs_mp, data_shape, dtype=mp_float_type)
    wvs_np[:] = dataobj.wavelengths

    scaled_x_mp = RawArray(mp_float_type, nx * ny)
    scaled_x_np = _arraytonumpy(scaled_x_mp, data_shape, dtype=mp_float_type)
    scaled_x_np[:] = _ifux * wv_ref / dataobj.wavelengths

    scaled_y_mp = RawArray(mp_float_type, nx * ny)
    scaled_y_np = _arraytonumpy(scaled_y_mp, data_shape, dtype=mp_float_type)
    scaled_y_np[:] = _ifuy * wv_ref / dataobj.wavelengths

    bp_mp = RawArray(mp_float_type, nx * ny)
    bp_np = _arraytonumpy(bp_mp, data_shape, dtype=mp_float_type)
    bp_np[:] = copy(dataobj.bad_pixels)

    stellar_features_mp = RawArray(mp_float_type, nx * ny)
    stellar_features_np = _arraytonumpy(stellar_features_mp, data_shape, dtype=mp_float_type)
    if stellar_features is None:
        # scalar fill: np.ones(...) would allocate a full-size float64 temporary (1.0 is exact in float32)
        stellar_features_np[:] = 1
    else:
        stellar_features_np[:] = stellar_features

    bestfit_model_mp = RawArray(mp_float_type, nx * ny)
    bestfit_model_np = _arraytonumpy(bestfit_model_mp, data_shape, dtype=mp_float_type)
    bestfit_model_np[:] = np.full(data_shape,np.nan, dtype=np.float32)

    spline3d_paras_shape = spline3d.params_shape
    spline3d_paras_mp = RawArray(mp_float_type, int(np.prod(spline3d_paras_shape)))
    spline3d_paras_np = _arraytonumpy(spline3d_paras_mp, spline3d_paras_shape, dtype=mp_float_type)
    spline3d_paras_np[:] = np.full(spline3d_paras_shape,np.nan, dtype=np.float32)

    spline3d_paras_err_mp = RawArray(mp_float_type, int(np.prod(spline3d_paras_shape)))
    spline3d_paras_err_np = _arraytonumpy(spline3d_paras_err_mp, spline3d_paras_shape, dtype=mp_float_type)
    spline3d_paras_err_np[:] = np.full(spline3d_paras_shape,np.nan, dtype=np.float32)

    spline3d_merr_paras_mp = RawArray(mp_float_type, int(np.prod(spline3d_paras_shape)))
    spline3d_merr_paras_np = _arraytonumpy(spline3d_merr_paras_mp, spline3d_paras_shape, dtype=mp_float_type)
    spline3d_merr_paras_np[:] = np.full(spline3d_paras_shape,np.nan, dtype=np.float32)

    # Small stamps fitted independently, because fitting the whole field at once would not be tractable.
    stamp_list = spline3d.stamps() if stamps is None else stamps

    _init_args = (
        data_mp, data_shape,
        noise_mp, wvs_mp, scaled_x_mp, scaled_y_mp, bp_mp,stellar_features_mp,bestfit_model_mp,
        spline3d_paras_mp, spline3d_paras_shape,spline3d_paras_err_mp, spline3d_merr_paras_mp
    )

    # The data, noise, stellar features etc. are in shared memory; only small objects are passed to each task.
    if solver not in ("fitfm", "sparse"):
        raise ValueError(f"Unknown solver '{solver}'. Use 'fitfm' or 'sparse'.")
    if not fast and min_snr != -10:
        raise ValueError("min_snr needs fast=True.")
    if not fast:
        args_list = [(stamp_ids, spline3d, threshold, reg_mean_map, reg_std_map, types_tuple, None, False, False,
                      solver) if solver != "fitfm" else
                     (stamp_ids, spline3d, threshold, reg_mean_map, reg_std_map, types_tuple)
                     for stamp_ids in stamp_list]
    else:
        stamp_pixels = _stamp_pixel_indices(spline3d, stamp_list, data_np, noise_np, wvs_np, scaled_x_np, scaled_y_np,
                                            bp_np, stellar_features_np, min_snr)
        args_list = []
        for stamp_ids, pixels in zip(stamp_list, stamp_pixels):
            if reg_mean_map is not None and reg_std_map is not None:
                sw, sy, sx = spline3d.stamp_param_slices(stamp_ids)
                d_reg, s_reg = np.ravel(reg_mean_map[sw, sy, sx]), np.ravel(reg_std_map[sw, sy, sx])
            else:
                d_reg, s_reg = None, None
            args_list.append((stamp_ids, spline3d, threshold, d_reg, s_reg, types_tuple, pixels, True, True, solver))
        del stamp_pixels

    if max_cores <= 1:
        _tpool_init_3dspline(*_init_args)

        print("\tPerforming serial fit_3dspline...")
        # fast: no transparent huge pages for the numpy arrays of the stamps (see _set_numpy_madvise_hugepage)
        previous_hugepage = _set_numpy_madvise_hugepage(False) if fast else None
        try:
            for args_tuple in args_list:
                _task_fit_3dspline(args_tuple)
        finally:
            if previous_hugepage is not None:
                _set_numpy_madvise_hugepage(previous_hugepage)
    else:

        ctx = mp.get_context("spawn")  # avoids unsafe fork after OpenMP init
        tpool = ctx.Pool(
            processes=max_cores,
            initializer=_tpool_init_3dspline_no_hugepage if fast else _tpool_init_3dspline,
            initargs=_init_args,
            maxtasksperchild=50
        )

        try:
            tasks = [
                tpool.apply_async(_task_fit_3dspline, args=(args_tuple,))
                for args_tuple in args_list
            ]

            for t in progressbar.progressbar(tasks, prefix="Processing blocks ", min_poll_interval=1):
                t.wait()
        finally:
            tpool.close()
            tpool.join()

    if spline3d.flux_wv_power != 0:
        # back to the units of the data
        bestfit_model_np /= flux_scaling
        noise_np /= flux_scaling
    residuals = dataobj.data - bestfit_model_np
    return bestfit_model_np, noise_np, bp_np, residuals, spline3d_paras_np,spline3d_paras_err_np,spline3d_merr_paras_np


def _task_evaluate_3dspline(paras):
    """
    Evaluate the 3D spline in one stamp (see Spline3D.stamps). Reads the coordinates and parameters from the shared
    arrays and writes the model and its error back into them.
    """
    stamp_ids, spline3d, types_tuple = paras
    mp_float_type, mp_bp_type = types_tuple

    noise_np = _arraytonumpy(shared_noise, shared_data_shape, dtype=mp_float_type)
    wvs_np = _arraytonumpy(shared_wvs, shared_data_shape, dtype=mp_float_type)
    scaled_x_np = _arraytonumpy(shared_scaled_x, shared_data_shape, dtype=mp_float_type)
    scaled_y_np = _arraytonumpy(shared_scaled_y, shared_data_shape, dtype=mp_float_type)
    bp_np = _arraytonumpy(shared_bp, shared_data_shape, dtype=mp_float_type)
    stellar_features_np = _arraytonumpy(shared_stellar_features, shared_data_shape, dtype=mp_float_type)
    bestfit_model_np = _arraytonumpy(shared_bestfit_model, shared_data_shape, dtype=mp_float_type)

    spline3d_paras_np = _arraytonumpy(shared_spline3d_paras, shared_spline3d_paras_shape, dtype=mp_float_type)
    spline3d_merr_paras_np = _arraytonumpy(shared_spline3d_merr_paras, shared_spline3d_paras_shape, dtype=mp_float_type)

    k0,k1,k2,k3,l0,l1,l2,l3,m0,m1 = stamp_ids
    sw, sy, sx = spline3d.stamp_param_slices(stamp_ids)

    extended_bool_map = spline3d.stamp_extended_mask(stamp_ids, scaled_x_np, scaled_y_np, wvs_np)
    bool_map_from_bp = (np.isfinite(bp_np) * np.isfinite(stellar_features_np))
    where_data_finite = np.where(extended_bool_map*bool_map_from_bp)

    N_pix_threshold = 3
    if np.size(where_data_finite[0]) < N_pix_threshold:
        return

    _x = scaled_x_np[where_data_finite]
    _y = scaled_y_np[where_data_finite]
    _w = wvs_np[where_data_finite]

    inner_pixels = np.where(spline3d.stamp_inner_mask(stamp_ids, _x, _y, _w))

    M_3dspline = spline3d.design_matrix(stamp_ids, _x, _y, _w)
    M = M_3dspline * stellar_features_np[where_data_finite][:, None]
    m = np.dot(M, np.ravel(spline3d_paras_np[m0,m1,sw,sy,sx]))
    # Model error: same spline evaluated on the parameters of the model error (see _model_error_paras; for the cardinal
    # and catmull_rom bases, the errors of the parameters, i.e. the model errors at the nodes, interpolated between
    # the nodes)
    merr = np.dot(M, np.ravel(spline3d_merr_paras_np[m0,m1,sw,sy,sx]))
    if spline3d.is_bspline:
        merr = np.clip(merr, 0, None)

    combined_idx = tuple(w[inner_pixels] for w in where_data_finite)
    bestfit_model_np[combined_idx] = m[inner_pixels]
    noise_np[combined_idx] = merr[inner_pixels]
    return


def _task_evaluate_3dspline_fast(paras):
    """
    Same as _task_evaluate_3dspline (evaluate the 3D spline in one stamp and write the model and its error into the
    shared arrays), but faster, for evaluate_3dspline with fast=True:
    - the samples of the extended stamp were selected once in the parent process (_stamp_pixel_indices), so the stamp
      does not scan all the samples of the data;
    - the design matrix is only computed at the samples of the inner region of the stamp, the only ones that are
      written (the other samples of the extended stamp only count for the minimum number of samples, as before);
    - Catmull-Rom and B-spline bases: sparse design matrix (each sample depends on (degree + 1)^3 = 64 parameters of
      the stamp, out of about a thousand), with the same non-zero values as the dense one. The cardinal basis has no
      local support, so its design matrix stays dense.
    The model and its error are the same as with _task_evaluate_3dspline, up to the rounding errors of the sums.
    """
    stamp_ids, spline3d, types_tuple, stamp_pixels = paras
    mp_float_type, mp_bp_type = types_tuple

    noise_np = _arraytonumpy(shared_noise, shared_data_shape, dtype=mp_float_type)
    wvs_np = _arraytonumpy(shared_wvs, shared_data_shape, dtype=mp_float_type)
    scaled_x_np = _arraytonumpy(shared_scaled_x, shared_data_shape, dtype=mp_float_type)
    scaled_y_np = _arraytonumpy(shared_scaled_y, shared_data_shape, dtype=mp_float_type)
    stellar_features_np = _arraytonumpy(shared_stellar_features, shared_data_shape, dtype=mp_float_type)
    bestfit_model_np = _arraytonumpy(shared_bestfit_model, shared_data_shape, dtype=mp_float_type)

    spline3d_paras_np = _arraytonumpy(shared_spline3d_paras, shared_spline3d_paras_shape, dtype=mp_float_type)
    spline3d_merr_paras_np = _arraytonumpy(shared_spline3d_merr_paras, shared_spline3d_paras_shape, dtype=mp_float_type)

    k0,k1,k2,k3,l0,l1,l2,l3,m0,m1 = stamp_ids
    sw, sy, sx = spline3d.stamp_param_slices(stamp_ids)

    # Same minimum number of samples in the extended stamp as _task_evaluate_3dspline
    N_pix_threshold = 3
    if np.size(stamp_pixels) < N_pix_threshold:
        return

    # Flat views of the shared arrays (no copy): the samples are addressed by their flat indices
    x_flat = scaled_x_np.reshape(-1)
    y_flat = scaled_y_np.reshape(-1)
    w_flat = wvs_np.reshape(-1)

    # Keep the samples of the inner region of the stamp: the model of this stamp is only used there
    inner = spline3d.stamp_inner_mask(stamp_ids, x_flat[stamp_pixels], y_flat[stamp_pixels], w_flat[stamp_pixels])
    inner_pixels = stamp_pixels[inner]
    if inner_pixels.size == 0:
        return
    _x = x_flat[inner_pixels]
    _y = y_flat[inner_pixels]
    _w = w_flat[inner_pixels]
    _sf = stellar_features_np.reshape(-1)[inner_pixels]

    paras_stamp = np.ravel(spline3d_paras_np[m0,m1,sw,sy,sx])
    merr_paras_stamp = np.ravel(spline3d_merr_paras_np[m0,m1,sw,sy,sx])

    if spline3d.basis == "cardinal":
        # Dense design matrix, as in _task_evaluate_3dspline
        M = spline3d.design_matrix(stamp_ids, _x, _y, _w) * _sf[:, None]
        m = np.dot(M, paras_stamp)
        merr = np.dot(M, merr_paras_stamp)
    else:
        # Sparse design matrix (Catmull-Rom and B-splines). Each row is multiplied by the stellar features of its
        # sample, which gives the same matrix elements as the dense M * stellar_features above.
        M_3dspline = spline3d.design_matrix_sparse(stamp_ids, _x, _y, _w)
        row_factors = np.repeat(_sf.astype(M_3dspline.dtype), np.diff(M_3dspline.indptr))
        M = sparse.csr_matrix((M_3dspline.data * row_factors, M_3dspline.indices, M_3dspline.indptr),
                              shape=M_3dspline.shape)
        # The parameters are float32: compute the sums in float64, as np.dot does with the dense float64 matrix
        m = M @ paras_stamp.astype(np.float64)
        merr = M @ merr_paras_stamp.astype(np.float64)
    if spline3d.is_bspline:
        merr = np.clip(merr, 0, None)

    bestfit_model_np.reshape(-1)[inner_pixels] = m
    noise_np.reshape(-1)[inner_pixels] = merr
    return


def polynomial_fit_weights(wv_fit, wv_eval, degree):
    """
    Weights w such that the least-squares polynomial of the given degree through the points (wv_fit[k], v[k]),
    evaluated at wv_eval, is sum_k w[k] * v[k].

    The fit is linear in the values, so whatever the values, the result at wv_eval is a fixed weighted sum of them. This
    lets extrapolate_3dspline_edge_paras fit all the spline parameters at once (and keep the NaN of a parameter local
    to that parameter). Example: a line (degree 1) through 3 evenly spaced points, evaluated one spacing beyond the
    last one, gives w = (-2, 1, 4) / 3.

    Parameters
    ----------
    wv_fit : 1d array
        Wavelengths of the fitted points (at least degree + 1).
    wv_eval : float
        Wavelength where the polynomial is evaluated.
    degree : int
        Degree of the polynomial.

    Returns
    -------
    weights : 1d array, same size as wv_fit.
    """
    wv_fit = np.asarray(wv_fit, dtype=float)
    if wv_fit.size < degree + 1:
        raise ValueError(f"A polynomial of degree {degree} needs at least {degree + 1} points, not {wv_fit.size}.")
    # Centered and scaled wavelengths, for a well conditioned matrix
    wv_center = np.mean(wv_fit)
    wv_scale = np.ptp(wv_fit)
    x_fit = (wv_fit - wv_center) / wv_scale
    x_eval = (wv_eval - wv_center) / wv_scale
    design_matrix = np.vander(x_fit, degree + 1)  # (n_points, degree + 1)
    polynomial_at_eval = np.vander(np.array([x_eval]), degree + 1)[0]  # (degree + 1,)
    # coefficients = pinv(design_matrix) @ values, so value at eval = polynomial_at_eval @ pinv(design_matrix) @ values
    weights = polynomial_at_eval @ np.linalg.pinv(design_matrix)
    return weights


def weighted_polynomial_fit_weights(wv_fit, errors, wv_eval, degree):
    """
    Weights w[k, ...] such that the least-squares polynomial of the given degree through the points
    (wv_fit[k], v[k, ...]), weighted by 1/errors[k, ...]^2, evaluated at wv_eval, is sum_k w[k, ...] * v[k, ...].

    Same as polynomial_fit_weights, but each column (all the axes after the first) has its own errors, so its own
    weights. The weights also give the propagated error of the fitted value: sqrt(sum_k w[k, ...]^2 errors[k, ...]^2)
    for independent points (for the weighted fit, this is the error of the polynomial at wv_eval).

    Parameters
    ----------
    wv_fit : 1d array (n_points,)
        Wavelengths of the fitted points (at least degree + 1).
    errors : array (n_points, ...)
        1 sigma errors of the points. Columns with an error that is not finite or not positive get NaN weights.
    wv_eval : float
        Wavelength where the polynomial is evaluated.
    degree : int
        Degree of the polynomial.

    Returns
    -------
    weights : array with the shape of errors.
    """
    wv_fit = np.asarray(wv_fit, dtype=float)
    errors = np.asarray(errors, dtype=float)
    if wv_fit.size < degree + 1:
        raise ValueError(f"A polynomial of degree {degree} needs at least {degree + 1} points, not {wv_fit.size}.")
    if errors.shape[0] != wv_fit.size:
        raise ValueError(f"errors must have {wv_fit.size} rows (one per point), not {errors.shape[0]}.")
    column_shape = errors.shape[1:]
    flat_errors = errors.reshape(wv_fit.size, -1)  # (n_points, n_columns)
    valid = np.all(np.isfinite(flat_errors) & (flat_errors > 0), axis=0)

    # Centered and scaled wavelengths, as in polynomial_fit_weights
    wv_center = np.mean(wv_fit)
    wv_scale = np.ptp(wv_fit)
    design_matrix = np.vander((wv_fit - wv_center) / wv_scale, degree + 1)  # (n_points, n_coefs)
    polynomial_at_eval = np.vander(np.array([(wv_eval - wv_center) / wv_scale]), degree + 1)[0]  # (n_coefs,)

    # For each column p: coefficients = (V^T W V)^-1 V^T W v with W = diag(1/errors^2), so the value at wv_eval is
    # polynomial_at_eval @ (V^T W V)^-1 @ V^T W @ v, i.e. weights[k] = (polynomial_at_eval @ (V^T W V)^-1 @ V^T)[k] W[k]
    inverse_variance = 1.0 / flat_errors[:, valid] ** 2  # (n_points, n_valid)
    normal_matrices = np.einsum("kp,ki,kj->pij", inverse_variance, design_matrix, design_matrix)
    # (V^T W V)^-1 @ polynomial_at_eval for each column (the matrices are symmetric)
    solved = np.linalg.solve(normal_matrices, np.broadcast_to(polynomial_at_eval, (normal_matrices.shape[0],
                                                                                     degree + 1))[:, :, None])[:, :, 0]
    weights_valid = (design_matrix @ solved.T) * inverse_variance  # (n_points, n_valid)

    flat_weights = np.full(flat_errors.shape, np.nan)
    flat_weights[:, valid] = weights_valid
    return flat_weights.reshape((wv_fit.size,) + column_shape)


def _slice_totals(paras, fitted_everywhere):
    """Total of each wavelength slice of 3D spline parameters (2, 2, n_wv, n_y, n_x): sum over the 4 parity copies, at
    the positions where fitted_everywhere (2, 2, n_y, n_x) is True."""
    n_wv = paras.shape[2]
    totals = np.zeros(n_wv)
    for k in range(n_wv):
        totals[k] = np.sum(paras[:, :, k][fitted_everywhere])
    return totals


def _fit_weights(wv_fit, shape_errors, wv_eval, degree, weighted):
    """Weights (n_points, 2, 2, n_y, n_x) of the fit of the shapes vs wavelength at wv_eval (see
    extrapolate_3dspline_edge_paras): weighted by the errors of the shapes, or the same for every parameter."""
    if weighted:
        return weighted_polynomial_fit_weights(wv_fit, np.moveaxis(shape_errors, 2, 0), wv_eval, degree)
    weights = polynomial_fit_weights(wv_fit, wv_eval, degree)
    column_shape = shape_errors.shape[:2] + shape_errors.shape[3:]
    return np.broadcast_to(weights.reshape((weights.size,) + (1,) * len(column_shape)),
                           (weights.size,) + column_shape)


def _apply_fit_weights(weights, shapes, shape_errors, shape_merrs):
    """Fitted shape, its propagated error and model error (2, 2, n_y, n_x), from the weights (n_points, 2, 2, n_y, n_x)
    and the shapes, errors and model errors of the points (2, 2, n_points, n_y, n_x). The points are assumed
    independent."""
    shapes = np.moveaxis(shapes, 2, 0)
    shape_errors = np.moveaxis(shape_errors, 2, 0)
    fitted = np.sum(weights * shapes, axis=0)
    fitted_err = np.sqrt(np.sum(weights ** 2 * shape_errors ** 2, axis=0))
    fitted_merr = None
    if shape_merrs is not None:
        fitted_merr = np.sqrt(np.sum(weights ** 2 * np.moveaxis(shape_merrs, 2, 0) ** 2, axis=0))
    return fitted, fitted_err, fitted_merr


def extrapolate_3dspline_edge_paras(wv_positions, paras, paras_err, paras_merr, edge_indices, edge_flux="powerlaw",
                                    other_wv_positions=None, other_paras=None, other_paras_err=None,
                                    other_paras_merr=None, joint_degree=2, weighted=True):
    """
    Replace the first and/or last wavelength slice of 3D spline parameters by a fit of the middle slices: a linear
    extrapolation of the middle slices, or, if the 3D spline of a second detector covering the other side of the gap
    is given, a polynomial interpolation through the middle slices of both detectors.

    Use it when an edge wavelength node is outside the data (e.g. the last node of NIRSpec nrs1 or the first node of
    nrs2), so its parameters are poorly constrained and make the model (e.g. a BreadsPSF) noisy near the edge of the
    band. The middle slices are all the slices except the first and the last one, whatever the number of nodes, so
    replacing one edge or both gives the same result for each edge.

    Method:
    1. The spline parameters include the spectrum of the star, which is far from linear over the band. So each slice
       is divided by its total (sum of the parameters over the field), which leaves the shape of the PSF. The totals
       are sums over the 4 parity copies of the parameters (first two axes), so that all the copies are scaled the
       same way, and over the positions fitted in every slice (of both detectors if two are given), so that all the
       shapes are normalized over the same field. The errors are divided by the same totals.
    2. Each parameter of the shape is fitted independently, by least squares, as a function of wavelength, weighted by
       1/error^2 (default) or unweighted:
       - edge facing the other detector (only if other_paras is given): polynomial of degree joint_degree through the
         middle slices of both detectors (interpolation across the gap, e.g. 3 + 3 nodes for NIRSpec G395H), at the
         positions fitted in both detectors;
       - otherwise (and at the positions not fitted in the other detector): line through the middle slices of this
         detector (extrapolation).
       The fit is evaluated at the wavelength of the edge node: a weighted sum of the middle shapes (see
       weighted_polynomial_fit_weights and polynomial_fit_weights).
    3. The shape is multiplied by the total of the edge slice given by edge_flux.

    Why weighted: the spatial coordinates are scaled to a reference wavelength, but the field of view is fixed in
    arcsec, so in the outer part of the scaled grid the long wavelength nodes are near the edge of (or outside) the
    field and poorly constrained; their errors are larger and the weighted fit relies on the nodes that are well
    constrained there. In the core, the errors of the parameters are smaller than the scatter of the nodes around a
    smooth curve, but their ratios between nodes are fine (the weighted fit is as good as the unweighted one there).

    Errors: the error (and model error) of a new edge parameter is propagated from the errors (and model errors) of
    the fitted middle parameters through the weights of the fit, sqrt(sum_k w_k^2 sigma_k^2), multiplied by the edge
    total. The middle parameters are assumed independent and the totals exact.

    Parameters
    ----------
    wv_positions : 1d array
        Wavelength of each parameter slice (Spline3D.wv.param_positions, the nodes for the cardinal and catmull_rom
        bases).
    paras, paras_err, paras_merr : arrays of shape (2, 2, n_wv, n_y, n_x)
        Parameters, their errors and the parameters of the model error (SPLINE_PARAS0, SPLINE_PARAS0_ERR,
        SPLINE_PARAS0_MERR). paras_merr can be None. Not modified.
    edge_indices : list of int
        Slices to replace: 0 (first) and/or -1 (last).
    edge_flux : str
        Total of the new edge slice.
        "fitted": the total of the original edge slice. The detailed shape of a poorly constrained node is
            noisy, but its total is constrained by the data over the neighbouring wavelengths; no assumption on the
            spectrum.
        "powerlaw" (default): a power law (line in log(total) vs log(wavelength)) fitted to the totals of the middle
            slices. For the edge facing the other detector (if other_paras is given), the middle slices of both
            detectors are fitted together (interpolation across the gap); otherwise, those of this detector only
            (extrapolation). Assumes a smooth stellar continuum; no stellar spectrum needed. The totals of the
            spline parameters go as flux / wavelength^2 (surface brightness on spatial nodes scaled with wavelength),
            which a power law follows well: on J1757132 (program 3399), the power law through both detectors
            predicts the inner edge totals within 1.4% of the CALSPEC-based value in G140H, G235H and G395H (2% with
            one detector), while the original totals ("fitted") of these poorly constrained nodes were up to 25% off.
    other_wv_positions, other_paras, other_paras_err : 1d array and arrays (2, 2, n_wv_other, n_y, n_x), or None
        Wavelengths, parameters and errors of the 3D spline of another detector seeing the same PSF (same spatial nodes,
        stamps and reference wavelength), whose wavelengths are all on one side of this one (e.g. nrs2 for nrs1). Only
        its middle slices are used, so its own edge slices can be bad. Not modified. Default None: single detector.
    other_paras_merr : array (2, 2, n_wv_other, n_y, n_x) or None
        Model error parameters of the other detector, for the propagation of paras_merr. None: other_paras_err is used.
    joint_degree : int
        Degree of the polynomial through the middle slices of both detectors (default 2). Ignored without other_paras.
    weighted : bool
        Weight the fits by 1/error^2 of the parameters (default True), or not.

    Returns
    -------
    new_paras, new_paras_err, new_paras_merr : copies of the inputs with the edge slices replaced (new_paras_merr is
        None if paras_merr is None).
    """
    wv_positions = np.asarray(wv_positions, dtype=float)
    n_wv = wv_positions.size
    if n_wv < 4:
        raise ValueError(f"At least 4 wavelength parameter slices are needed (2 middle slices), not {n_wv}.")
    if edge_flux not in ("fitted", "powerlaw"):
        raise ValueError(f"Unknown edge_flux '{edge_flux}'. Use 'fitted' or 'powerlaw'.")
    edges = []
    for edge in edge_indices:
        if edge % n_wv not in (0, n_wv - 1):
            raise ValueError(f"edge_indices must be 0 and/or -1, not {edge}.")
        edges.append(edge % n_wv)
    paras = np.asarray(paras, dtype=float)
    paras_err = np.asarray(paras_err, dtype=float)
    if paras_merr is not None:
        paras_merr = np.asarray(paras_merr, dtype=float)
    middle = np.arange(1, n_wv - 1)

    # Positions fitted in every slice (of both detectors if two are given)
    fitted_everywhere = np.all(np.isfinite(paras), axis=2)  # (2, 2, n_y, n_x)
    joint_edge = None
    if other_paras is not None:
        if other_paras_err is None:
            raise ValueError("other_paras_err is needed with other_paras.")
        other_wv_positions = np.asarray(other_wv_positions, dtype=float)
        other_paras = np.asarray(other_paras, dtype=float)
        other_paras_err = np.asarray(other_paras_err, dtype=float)
        if other_paras_merr is None:
            other_paras_merr = other_paras_err
        other_paras_merr = np.asarray(other_paras_merr, dtype=float)
        if other_wv_positions.size < 3:
            raise ValueError(f"The other detector needs at least 3 wavelength parameter slices (1 middle slice), not "
                             f"{other_wv_positions.size}.")
        if other_paras.shape[:2] != paras.shape[:2] or other_paras.shape[3:] != paras.shape[3:]:
            raise ValueError(f"The parameters of the two detectors must have the same spatial shape, not "
                             f"{paras.shape} and {other_paras.shape}.")
        other_middle_wvs = other_wv_positions[1:-1]
        # The edge facing the other detector is interpolated across the gap
        if np.min(other_middle_wvs) > np.max(wv_positions[middle]):
            joint_edge = n_wv - 1
        elif np.max(other_middle_wvs) < np.min(wv_positions[middle]):
            joint_edge = 0
        else:
            raise ValueError("The middle wavelengths of the other detector must all be on one side of the middle "
                             "wavelengths of this one.")
        fitted_everywhere = fitted_everywhere & np.all(np.isfinite(other_paras), axis=2)

    # Total of each slice. One total per slice for all the copies, so that they are all scaled the same way.
    totals = _slice_totals(paras, fitted_everywhere)
    if np.any(totals[middle] <= 0):
        raise ValueError(f"The totals of the middle wavelength slices must be positive (got {totals[middle]}).")

    # Shapes of the PSF in the middle slices and their errors: (2, 2, n_middle, n_y, n_x)
    middle_totals = totals[middle][None, None, :, None, None]
    shapes = paras[:, :, middle] / middle_totals
    shape_errors = paras_err[:, :, middle] / middle_totals
    shape_merrs = None if paras_merr is None else paras_merr[:, :, middle] / middle_totals
    shapes_wvs = wv_positions[middle]
    if joint_edge is not None:
        other_totals = _slice_totals(other_paras, fitted_everywhere)
        other_middle = np.arange(1, other_wv_positions.size - 1)
        if np.any(other_totals[other_middle] <= 0):
            raise ValueError(f"The totals of the middle wavelength slices of the other detector must be positive (got "
                             f"{other_totals[other_middle]}).")
        other_middle_totals = other_totals[other_middle][None, None, :, None, None]
        joint_shapes = np.concatenate([shapes, other_paras[:, :, other_middle] / other_middle_totals], axis=2)
        joint_errors = np.concatenate([shape_errors, other_paras_err[:, :, other_middle] / other_middle_totals], axis=2)
        joint_merrs = None
        if shape_merrs is not None:
            joint_merrs = np.concatenate([shape_merrs, other_paras_merr[:, :, other_middle] / other_middle_totals],
                                         axis=2)
        joint_wvs = np.concatenate([shapes_wvs, other_wv_positions[other_middle]])

    new_paras = paras.copy()
    new_paras_err = paras_err.copy()
    new_paras_merr = None if paras_merr is None else paras_merr.copy()
    for edge in edges:
        if edge_flux == "fitted":
            edge_total = totals[edge]
        else:
            # Power law through the totals of the middle slices: of both detectors for the edge facing the other
            # detector (interpolation across the gap), of this detector only otherwise
            fit_wvs = wv_positions[middle]
            fit_totals = totals[middle]
            if edge == joint_edge:
                fit_wvs = np.concatenate([fit_wvs, other_wv_positions[other_middle]])
                fit_totals = np.concatenate([fit_totals, other_totals[other_middle]])
            log_line = np.polyfit(np.log(fit_wvs), np.log(fit_totals), 1)
            edge_total = np.exp(np.polyval(log_line, np.log(wv_positions[edge])))

        # Line through the middle slices of this detector
        weights = _fit_weights(shapes_wvs, shape_errors, wv_positions[edge], 1, weighted)
        edge_shape, edge_err, edge_merr = _apply_fit_weights(weights, shapes, shape_errors, shape_merrs)
        if edge == joint_edge:
            # Polynomial through the middle slices of both detectors, where both are fitted (elsewhere, e.g. outside
            # the field of the other detector, the line above is kept)
            joint_weights = _fit_weights(joint_wvs, joint_errors, wv_positions[edge], joint_degree, weighted)
            joint_shape, joint_err, joint_merr = _apply_fit_weights(joint_weights, joint_shapes, joint_errors,
                                                                    joint_merrs)
            both_fitted = np.isfinite(joint_shape) & np.isfinite(joint_err)
            edge_shape[both_fitted] = joint_shape[both_fitted]
            edge_err[both_fitted] = joint_err[both_fitted]
            if edge_merr is not None:
                edge_merr[both_fitted] = joint_merr[both_fitted]

        # Positions that could not be fitted (NaN parameters or errors in a middle slice) keep their original values
        replaced = np.isfinite(edge_shape) & np.isfinite(edge_err)
        new_paras[:, :, edge][replaced] = edge_shape[replaced] * edge_total
        new_paras_err[:, :, edge][replaced] = edge_err[replaced] * edge_total
        if new_paras_merr is not None:
            new_paras_merr[:, :, edge][replaced] = edge_merr[replaced] * edge_total

    return new_paras, new_paras_err, new_paras_merr


def evaluate_3dspline_grid(x_vec,y_vec,wv_sampling,spline3d_filename,max_cores = 1, fast=True):
    """Evaluate a 3D spline file (see evaluate_3dspline) on a regular (wv, y, x) grid. Returns (model, error) cubes."""
    wv_grid,y_grid,x_grid = np.meshgrid(wv_sampling,y_vec,x_vec,indexing='ij' )
    return evaluate_3dspline(x_grid,y_grid,wv_grid,spline3d_filename,stellar_features=None,max_cores=max_cores,
                             fast=fast)


def evaluate_3dspline_pointcloud(dataobj, spline3d_filename,stellar_features=None, max_cores=1, fast=True):
    """Evaluate a 3D spline file (see evaluate_3dspline) at the IFU coordinates and wavelengths of a data object."""
    ifux,ifuy = dataobj.get_ifu_coords()
    return evaluate_3dspline(ifux,ifuy, dataobj.wavelengths, spline3d_filename,
                             stellar_features=stellar_features, max_cores=max_cores, fast=fast)


def evaluate_3dspline(ifux,ifuy,wvs,spline3d_filename,stellar_features=None,max_cores = 1, fast=True):
    """
    Evaluate a 3D spline saved in a FITS file (3D spline products of JWST_IFUs, or BreadsPSF files) at the samples
    (ifux, ifuy, wvs). The basis, nodes, stamp layout and reference wavelength are read from the file.

    Parameters
    ----------
    ifux, ifuy, wvs : arrays (same shape)
        Coordinates (arcsec, not scaled) and wavelengths (micron) of the samples.
    spline3d_filename : str
        File with the SPLINE_PARAS0/SPLINE_PARAS0_ERR, wv_nodes/x_nodes/y_nodes HDUs and the BREADS header. The model
        error is computed from SPLINE_PARAS0_MERR if present (see fit_3dspline), otherwise from SPLINE_PARAS0_ERR
        (files made before SPLINE_PARAS0_MERR existed; only correct for the cardinal and catmull_rom bases).
    stellar_features : array or None
        Multiplicative factor applied to the model. Default is ones.
    max_cores : int
        Number of processes.
    fast : bool
        True (default, 2026-12-22): faster implementation (_task_evaluate_3dspline_fast), with the same results up to
        the rounding errors of the sums (False: original implementation, _task_evaluate_3dspline):
        - the samples of each stamp are selected once in the parent process (_stamp_pixel_indices, as in
          fit_3dspline) instead of testing all the samples for every stamp, and stamps without samples are skipped;
        - the design matrix of a stamp is only computed at the samples where its model is used (inner region);
        - Catmull-Rom and B-spline bases: sparse design matrices (64 non-zero values per sample).

    Returns
    -------
    model, model_err : arrays with the shape of ifux. NaN outside of the spline nodes.
        Parameters that were not fitted (NaN) are set to 0.
        If the spline was fitted to flux * (wv / WV_REF)**p (3DSPLFWP = p in the header, see fit_3dspline), the model
        and its error are divided by that factor, i.e. returned in the units of the data.
    """
    from breads.jwst_tools.spline3d import Spline3D

    with fits.open(spline3d_filename) as hdulist:
        spline3d = Spline3D.from_hdulist(hdulist)
        spline3d_paras = hdulist["SPLINE_PARAS0"].data
        if "SPLINE_PARAS0_MERR" in hdulist:
            spline3d_merr_paras = hdulist["SPLINE_PARAS0_MERR"].data
        else:
            spline3d_merr_paras = hdulist["SPLINE_PARAS0_ERR"].data
            if spline3d.is_bspline:
                warnings.warn(f"No SPLINE_PARAS0_MERR in {spline3d_filename}: the model error is computed from "
                              f"SPLINE_PARAS0_ERR, which overestimates it for the {spline3d.basis} basis.")
        wv_ref = hdulist['BREADS'].header['WV_REF']

    mp_float_type = ctypes.c_float
    mp_bp_type = ctypes.c_uint8
    types_tuple = (mp_float_type, mp_bp_type)

    data_size = np.size(ifux)
    data_mp = None
    data_shape = ifux.shape

    noise_mp = RawArray(mp_float_type, data_size)
    noise_np = _arraytonumpy(noise_mp, data_shape, dtype=mp_float_type)
    noise_np[:] = np.full(data_shape,np.nan, dtype=np.float32)

    wvs_mp = RawArray(mp_float_type, data_size)
    wvs_np = _arraytonumpy(wvs_mp, data_shape, dtype=mp_float_type)
    wvs_np[:] = wvs

    scaled_x_mp = RawArray(mp_float_type, data_size)
    scaled_x_np = _arraytonumpy(scaled_x_mp, data_shape, dtype=mp_float_type)
    scaled_x_np[:] = ifux * wv_ref / wvs

    scaled_y_mp = RawArray(mp_float_type, data_size)
    scaled_y_np = _arraytonumpy(scaled_y_mp, data_shape, dtype=mp_float_type)
    scaled_y_np[:] = ifuy * wv_ref / wvs

    bp_mp = RawArray(mp_float_type, data_size)
    bp_np = _arraytonumpy(bp_mp, data_shape, dtype=mp_float_type)
    bp_np[:] = np.full(data_shape,1, dtype=np.float32)

    stellar_features_mp = RawArray(mp_float_type, data_size)
    stellar_features_np = _arraytonumpy(stellar_features_mp, data_shape, dtype=mp_float_type)
    if stellar_features is None:
        stellar_features_np[:] = 1  # scalar fill, see fit_3dspline
    else:
        stellar_features_np[:] = stellar_features

    bestfit_model_mp = RawArray(mp_float_type, data_size)
    bestfit_model_np = _arraytonumpy(bestfit_model_mp, data_shape, dtype=mp_float_type)
    bestfit_model_np[:] = np.full(data_shape,np.nan, dtype=np.float32)

    spline3d_paras_shape = spline3d.params_shape
    if tuple(np.shape(spline3d_paras)) != tuple(spline3d_paras_shape):
        raise ValueError(f"SPLINE_PARAS0 in {spline3d_filename} has shape {np.shape(spline3d_paras)}, "
                         f"but {spline3d} expects {spline3d_paras_shape}.")
    spline3d_paras_mp = RawArray(mp_float_type, int(np.prod(spline3d_paras_shape)))
    spline3d_paras_np = _arraytonumpy(spline3d_paras_mp, spline3d_paras_shape, dtype=mp_float_type)
    spline3d_paras_np[:] = copy(spline3d_paras)
    spline3d_paras_np[np.where(~np.isfinite(spline3d_paras_np))] = 0

    spline3d_merr_paras_mp = RawArray(mp_float_type, int(np.prod(spline3d_paras_shape)))
    spline3d_merr_paras_np = _arraytonumpy(spline3d_merr_paras_mp, spline3d_paras_shape, dtype=mp_float_type)
    spline3d_merr_paras_np[:] = copy(spline3d_merr_paras)
    spline3d_merr_paras_np[np.where(~np.isfinite(spline3d_merr_paras_np))] = 0

    # Same stamps as in the fit
    stamp_list = spline3d.stamps()

    _init_args = (
        data_mp, data_shape,
        noise_mp, wvs_mp, scaled_x_mp, scaled_y_mp, bp_mp,stellar_features_mp,bestfit_model_mp,
        spline3d_paras_mp, spline3d_paras_shape, None, spline3d_merr_paras_mp
    )
    if fast:
        # Samples of each extended stamp, selected once for all the stamps. The tests are those of
        # _task_evaluate_3dspline: inside the extended stamp, finite stellar features (the bad pixel map is all ones
        # here; ones are passed as data and noise, so that the data and noise tests of the fit always pass).
        stamp_pixels = _stamp_pixel_indices(spline3d, stamp_list, bp_np, bp_np, wvs_np, scaled_x_np, scaled_y_np,
                                            bp_np, stellar_features_np)
        # Stamps with too few samples do nothing (see _task_evaluate_3dspline_fast): not sent to the processes
        args_list = [(stamp_ids, spline3d, types_tuple, pixels)
                     for stamp_ids, pixels in zip(stamp_list, stamp_pixels) if np.size(pixels) >= 3]
        task_func = _task_evaluate_3dspline_fast
        init_func = _tpool_init_3dspline_no_hugepage  # see _set_numpy_madvise_hugepage
    else:
        args_list = [(stamp_ids, spline3d, types_tuple) for stamp_ids in stamp_list]
        task_func = _task_evaluate_3dspline
        init_func = _tpool_init_3dspline

    if max_cores <= 1:
        _tpool_init_3dspline(*_init_args)

        print("\tPerforming serial evaluate_3dspline...")
        for args_tuple in args_list:
            task_func(args_tuple)
    else:

        ctx = mp.get_context("spawn")  # avoids unsafe fork after OpenMP init
        tpool = ctx.Pool(
            processes=max_cores,
            initializer=init_func,
            initargs=_init_args,
            maxtasksperchild=50
        )

        try:
            tasks = [
                tpool.apply_async(task_func, args=(args_tuple,))
                for args_tuple in args_list
            ]

            for t in progressbar.progressbar(tasks, prefix="Processing blocks ", min_poll_interval=1):
                t.wait()
        finally:
            tpool.close()
            tpool.join()

    if spline3d.flux_wv_power != 0:
        # the spline was fitted to flux * (wv / WV_REF)**flux_wv_power: back to flux
        flux_scaling = spline3d.flux_scaling(wvs, wv_ref)
        bestfit_model_np /= flux_scaling
        noise_np /= flux_scaling

    return bestfit_model_np, noise_np


def save_3dspline_model_gif(spline3d_filename, gif_filename=None, N_frames=10, max_cores=1):
    """
    Save a gif of the 3D spline model saved in spline3d_filename (see evaluate_3dspline), evaluated on a regular grid
    of the scaled coordinates (x * WV_REF / wavelength, the coordinates of the spline nodes) with one frame per
    wavelength, and shown as log10(|model|).

    The model is plotted rather than the spline parameters because the parameters of the B-spline basis are not
    values of the model (control points), and neighbouring stamps store their parameters in separate copies.

    Parameters
    ----------
    spline3d_filename : str
        File with the 3D spline (as read by evaluate_3dspline).
    gif_filename : str or None
        Output gif. Default: spline3d_filename with a .gif extension.
    N_frames : int
        Number of wavelengths, evenly spaced strictly inside the range of the wavelength nodes.
    max_cores : int
        Number of processes for evaluate_3dspline.
    """
    from breads.jwst_tools.spline3d import Spline3D
    from breads.jwst_tools.plotting import save_cube_as_gif

    if gif_filename is None:
        gif_filename = spline3d_filename.replace(".fits", ".gif")
    with fits.open(spline3d_filename) as hdulist:
        spline3d = Spline3D.from_hdulist(hdulist)
        wv_ref = hdulist['BREADS'].header['WV_REF']

    # Regular grid (pixel centers) covering the spline nodes, in scaled coordinates
    x_nodes, y_nodes, wv_nodes = spline3d.x_nodes, spline3d.y_nodes, spline3d.wv_nodes
    dx = np.median(np.diff(x_nodes))
    dy = np.median(np.diff(y_nodes))
    x_vec = np.arange(x_nodes[0] + dx / 2, x_nodes[-1], dx)
    y_vec = np.arange(y_nodes[0] + dy / 2, y_nodes[-1], dy)
    # The model is only defined strictly between the first and last wavelength nodes
    wv_frames = np.linspace(np.min(wv_nodes), np.max(wv_nodes), N_frames + 2)[1:-1]

    wv_grid, y_grid, x_grid = np.meshgrid(wv_frames, y_vec, x_vec, indexing='ij')
    # evaluate_3dspline takes unscaled coordinates and scales them by WV_REF / wavelength
    model, _ = evaluate_3dspline(x_grid * wv_grid / wv_ref, y_grid * wv_grid / wv_ref, wv_grid, spline3d_filename,
                                 max_cores=max_cores)

    log_model = np.log10(np.abs(model))
    valid = np.isfinite(log_model)
    if not np.any(valid):
        print("save_3dspline_model_gif: the model is not finite anywhere, no gif saved.")
        return
    # Color scale set by the peak within 0.5 arcsec of the star (the coordinates are relative to the star): poorly
    # constrained stamps at the edge of the field can be orders of magnitude brighter than the PSF core.
    near_star = valid & (np.sqrt(x_grid ** 2 + y_grid ** 2) < 0.5)
    vmax = np.max(log_model[near_star]) if np.any(near_star) else np.percentile(log_model[valid], 99.9)
    extent = [x_vec[0] - dx / 2, x_vec[-1] + dx / 2, y_vec[0] - dy / 2, y_vec[-1] + dy / 2]
    save_cube_as_gif(log_model, filename=gif_filename, fps=3, vmin=vmax - 5, vmax=vmax, extent=extent,
                     wv_nodes=wv_frames)


def _tpool_init_3dspline(
    data : np.ndarray, data_shape : tuple,
    noise : np.ndarray,
    wvs : np.ndarray,
    scaled_x : np.ndarray,
    scaled_y : np.ndarray,
    bp : np.ndarray,
    stellar_features : np.ndarray,
    bestfit_model : np.ndarray,
    spline3d_paras : np.ndarray, spline3d_paras_shape : tuple,
    spline3d_paras_err : np.ndarray or None,
    spline3d_merr_paras : np.ndarray or None = None,
):
    """
    Initialize shared global variables for the multiprocessing pool.
    """
    global shared_data, shared_data_shape, shared_noise, \
        shared_wvs, shared_scaled_x, shared_scaled_y, shared_bp, shared_stellar_features,shared_bestfit_model, \
        shared_spline3d_paras, shared_spline3d_paras_shape,shared_spline3d_paras_err, shared_spline3d_merr_paras

    shared_data = data
    shared_data_shape = data_shape

    shared_noise = noise
    shared_wvs = wvs
    shared_scaled_x = scaled_x
    shared_scaled_y = scaled_y
    shared_bp = bp
    shared_stellar_features = stellar_features
    shared_bestfit_model = bestfit_model

    shared_spline3d_paras = spline3d_paras
    shared_spline3d_paras_shape = spline3d_paras_shape
    shared_spline3d_paras_err = spline3d_paras_err
    shared_spline3d_merr_paras = spline3d_merr_paras


def _set_numpy_madvise_hugepage(enabled):
    """
    Turn on or off the transparent huge pages that numpy requests (madvise) for its large arrays, in this process (the
    same as setting the environment variable NUMPY_MADVISE_HUGEPAGE before importing numpy). Returns the previous
    setting, or None if this numpy version does not have the switch.

    Why: the stamps of the 3D spline fit allocate and free large temporary arrays. On a server whose kernel
    compacts memory on demand for huge pages (transparent_hugepage/defrag = madvise), getting these pages can take
    more time than the computation itself (system CPU time), and much more with several processes. Only the speed is
    affected, not the results.
    """
    try:
        from numpy._core.multiarray import _set_madvise_hugepage
    except ImportError:
        try:
            from numpy.core.multiarray import _set_madvise_hugepage
        except ImportError:
            return None
    return _set_madvise_hugepage(bool(enabled))


def _tpool_init_3dspline_no_hugepage(*args):
    """_tpool_init_3dspline, and no transparent huge pages for numpy arrays in the worker (fit_3dspline with fast=True,
    see _set_numpy_madvise_hugepage)."""
    _set_numpy_madvise_hugepage(False)
    _tpool_init_3dspline(*args)


_CTYPES_TO_NP = {
    ctypes.c_float:   np.float32,
    ctypes.c_double:  np.float64,
    ctypes.c_int32:   np.int32,
    ctypes.c_uint32:  np.uint32,
    ctypes.c_int16:   np.int16,
    ctypes.c_uint16:  np.uint16,
    ctypes.c_int8:    np.int8,
    ctypes.c_uint8:   np.uint8,
}

def _arraytonumpy(shared_array, shape=None, dtype=None):
    """
    Covert a shared array to a numpy array

    Originally from pyklip Wang, J. J., Ruffio, J.-B., De Rosa, R. J., et al. 2015, ASCL, ascl:1506.001
    https://bitbucket.org/pyKLIP/pyklip/src/main/pyklip/parallelized.py

    Args:
        shared_array: a multiprocessing.Array array
        shape: a shape for the numpy array. otherwise, will assume a 1d array
        dtype: data type of the arrays. Should be either ctypes.c_float(default) or ctypes.c_double

    Returns:
        numpy_array: numpy array for vectorized operation. still points to the same memory!
                     returns None is shared_array is None
    """
    if dtype is None:
        dtype = ctypes.c_float
    np_dtype = _CTYPES_TO_NP.get(dtype)

    # if you passed in nothing you get nothing
    if shared_array is None:
        return None

    buf = shared_array.get_obj() if hasattr(shared_array, "get_obj") else shared_array
    numpy_array = np.frombuffer(buf, dtype=np_dtype)
    if shape is not None:
        numpy_array.shape = shape

    return numpy_array




def residuals_vs_flux_curves(model, residual, noise, n_bins=30, min_pixels_per_bin=100, seed=0):
    """
    Statistics of a star subtraction against the model flux, for plot_3dspline_residuals_vs_flux: in log-spaced bins
    of model flux (from 1 to the maximum, in the units of the data), the 1 sigma and 2 sigma levels of |residual|
    (its 68.27th and 95.45th percentiles, user 2026-12-19) and of a noise-only realization (one Gaussian draw per pixel with its noise: same statistics as |residual| if the
    residuals were noise only). Only finite pixels with a positive model and noise are used.

    Returns a dict: "bin_centers", "res1", "res2", "noise1", "noise2" (1 and 2 sigma; arrays of n_bins, NaN for bins with fewer
    than min_pixels_per_bin pixels), and "flux", "abs_residual", "noise_draw" (the pixels used, 1D).
    """
    model = np.asarray(model, dtype=float).ravel()
    residual = np.asarray(residual, dtype=float).ravel()
    noise = np.asarray(noise, dtype=float).ravel()
    good = np.isfinite(model) & np.isfinite(residual) & np.isfinite(noise) & (model > 0) & (noise > 0)
    flux, abs_residual = model[good], np.abs(residual[good])
    noise_draw = np.abs(np.random.default_rng(seed).normal(0.0, noise[good]))
    top = np.log10(np.max(flux)) if flux.size else 1.0
    bin_edges = np.logspace(0, max(top, 0.1), n_bins + 1)
    curves = {"bin_centers": np.sqrt(bin_edges[:-1] * bin_edges[1:]), "flux": flux, "abs_residual": abs_residual,
              "noise_draw": noise_draw}
    for key in ["res1", "res2", "noise1", "noise2"]:
        curves[key] = np.full(n_bins, np.nan)
    bin_index = np.digitize(flux, bin_edges) - 1
    for k in range(n_bins):
        in_bin = bin_index == k
        if np.sum(in_bin) >= min_pixels_per_bin:
            # 68.27th and 95.45th percentiles of |x|: 1 sigma and 2 sigma for a Gaussian x
            curves["res1"][k], curves["res2"][k] = np.percentile(abs_residual[in_bin], [68.27, 95.45])
            curves["noise1"][k], curves["noise2"][k] = np.percentile(noise_draw[in_bin], [68.27, 95.45])
    return curves


def plot_3dspline_residuals_vs_flux(model, residual, noise, out_filename, title="", n_bins=30, min_pixels_per_bin=100,
                                    n_scatter=100000, seed=0, units="MJy/sr"):
    """
    Preview of a 3D spline star subtraction (user 2026-12-18): |residual| of every good pixel against the model flux,
    log-log, compared with the noise. Blue: |residual|; orange: noise only (one Gaussian draw per pixel with its noise,
    so that both have the same statistics); per log-spaced flux bin, the 1 sigma (solid) and 2 sigma (dashed) levels
    of each, i.e. the 68.27th and 95.45th percentiles (residuals_vs_flux_curves). Grey lines: |residual| = 100%, 10%, 1%, 0.1% of the flux. Where the blue curves
    sit above the orange ones, the residuals are larger than the noise; the grey lines read off the systematic error as
    a fraction of the flux. x from 1 (data units); n_scatter random pixels are drawn as points.

    model, residual, noise: arrays of the same shape (e.g. STARMODEL, IM_SUB and the noise of a combined data object),
    with bad pixels as NaN (or masked beforehand). Saves out_filename and returns the curves.
    """
    curves = residuals_vs_flux_curves(model, residual, noise, n_bins=n_bins, min_pixels_per_bin=min_pixels_per_bin,
                                      seed=seed)
    flux = curves["flux"]
    if flux.size == 0:
        return curves
    rng = np.random.default_rng(seed + 1)
    fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)
    shown = rng.choice(flux.size, size=min(n_scatter, flux.size), replace=False)
    ax.scatter(flux[shown], curves["abs_residual"][shown], s=1, alpha=0.1, color="tab:blue", rasterized=True)
    ax.scatter(flux[shown], curves["noise_draw"][shown], s=1, alpha=0.1, color="tab:orange", rasterized=True)
    centers = curves["bin_centers"]
    ax.plot(centers, curves["res1"], "o-", color="darkblue", ms=4, label="|residual|: 1 sigma (68.3th percentile)")
    ax.plot(centers, curves["res2"], "s--", color="darkblue", ms=4, label="|residual|: 2 sigma (95.4th percentile)")
    ax.plot(centers, curves["noise1"], "o-", color="darkorange", ms=4, label="noise only: 1 sigma (68.3th percentile)")
    ax.plot(centers, curves["noise2"], "s--", color="darkorange", ms=4, label="noise only: 2 sigma (95.4th percentile)")
    top = np.log10(np.max(flux))
    x_line = np.logspace(0, top + 0.3, 50)
    for fraction, style in [(1.0, "-"), (0.1, "--"), (0.01, "-."), (0.001, ":")]:
        ax.plot(x_line, fraction * x_line, style, color="grey", lw=1)
        ax.text(x_line[-1], fraction * x_line[-1], f" {100 * fraction:g}%", color="dimgrey", fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 10 ** (top + 0.6))
    ax.set_ylim(1e-2, 2 * np.max(flux))
    ax.set_xlabel(f"3D spline model flux ({units})")
    ax.set_ylabel(f"|residual| (blue) and noise only (orange) ({units})")
    ax.set_title((title + "\n" if title else "") + "noise only: one Gaussian draw per pixel with its noise\n"
                 "grey lines: |residual| = 100%, 10%, 1%, 0.1% of the flux", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(out_filename, dpi=130)
    plt.close(fig)
    return curves


def plot_3dspline_residuals(combdataobj, overwrite = False, file_indices=None):
    """
    Save one figure per IFU slice and per file with the data, the 3D spline star model and the residuals (as a
    function of the IFU coordinates), to check the 3D spline fit. Figures are saved in
    <utils_dir>/<3D spline star subtraction file name>/file_<l>/slice_<slice_id>.png.

    file_indices : list of int or None
        Indices of the files of combdataobj to plot (e.g. [0, 17, 35]). If None, all the files (can be slow for long
        sequences).
    """
    contnorm_spline3d_filename = combdataobj.default_filenames["compute_starspectrum_contnorm_3dspline"]
    # print(contnorm_spline3d_filename)
    starsub_spline3d_filename = combdataobj.default_filenames["compute_starsubtraction_3dspline"]
    # print(starsub_spline3d_filename)

    if not overwrite and os.path.exists(os.path.join(combdataobj.utils_dir, os.path.basename(starsub_spline3d_filename).replace(".fits", ""))):
        return

    combdataobj.set_coords2ifu()

    ny, nx = combdataobj.trace_id_map.shape
    n_files = ny // nx
    N_traces = int((np.nanmax(combdataobj.trace_id_map) + 1) // n_files)
    mod_trace_id_map = np.mod(combdataobj.trace_id_map, N_traces)

    _unique_ids = np.unique(mod_trace_id_map)
    _unique_ids = _unique_ids[np.where(np.isfinite(_unique_ids))].astype(int)


    hdulist = fits.open(contnorm_spline3d_filename)
    new_wavelengths = hdulist["WAVE"].data
    combined_fluxes = hdulist["COM_FLUXES"].data
    hdulist.close()
    star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)

    hdulist = fits.open(starsub_spline3d_filename)
    subtracted_im = hdulist["IM_SUB"].data
    star_model = hdulist["STARMODEL"].data
    fmderived_bad_pixels = hdulist['BADPIX'].data
    spline_paras0 = hdulist["SPLINE_PARAS0"].data
    wv_nodes = hdulist['wv_nodes'].data
    hdulist.close()

    if file_indices is None:
        file_indices = range(n_files)
    for l in file_indices:
        for slice_id in _unique_ids:
            # if slice_id < 7 or slice_id >= 11:
            #     continue
            # combdataobj_r = np.sqrt(combdataobj.x ** 2 + combdataobj.y ** 2)
            where_finite = np.where(
                # (np.abs(combdataobj.x[(l*2048):((l+1)*2048),:])<1.00) &
                # (np.abs(combdataobj.y[(l*2048):((l+1)*2048),:])<1.00) &
                # (np.abs(combdataobj.x[(l*2048):((l+1)*2048),:])>0.26)&
                #                             (np.abs(combdataobj.wavelengths[(l * 2048):((l + 1) * 2048), :] - 4.5) < 1)
                np.isfinite((combdataobj.bad_pixels * fmderived_bad_pixels * np.isnan(subtracted_im))[
                                (l * 2048):((l + 1) * 2048), :]) &
                (mod_trace_id_map[(l * 2048):((l + 1) * 2048), :] == slice_id) )

            _x = combdataobj.x[(l * 2048):((l + 1) * 2048), :][where_finite]
            _y = combdataobj.y[(l * 2048):((l + 1) * 2048), :][where_finite]
            _w = combdataobj.wavelengths[(l * 2048):((l + 1) * 2048), :][where_finite]
            _d = combdataobj.data[(l * 2048):((l + 1) * 2048), :][where_finite]
            _e = combdataobj.noise[(l * 2048):((l + 1) * 2048), :][where_finite]
            _sm = star_model[(l * 2048):((l + 1) * 2048), :][where_finite]
            _si = subtracted_im[(l * 2048):((l + 1) * 2048), :][where_finite]
            if np.size(_d) == 0:
                # No valid pixel in this slice of this file (e.g. all masked by the charge transfer mask): nothing to
                # plot, and the percentiles below would fail on an empty array.
                print(f"plot_3dspline_residuals: file {l}, slice {slice_id}: no valid pixels, skipped")
                continue

            mad_sm = median_abs_deviation(_si)

            fig = plt.figure(figsize=(20,12))
            plt.subplot(2,2, 1)
            plt.title(f"{slice_id}")
            plt.scatter(_x, _y, s=1, label="data")
            plt.gca().invert_xaxis()
            # plt.axis('equal')
            plt.xlabel("x ifu (arcsec)")
            plt.ylabel("y ifu (arcsec)")
            plt.xlim(-4, 4)
            plt.ylim(-4, 4)

            plt.subplot(2,2, 2)
            plt.scatter(_y,  np.abs(_si)/_sm, s=1,label="Residuals/Model")
            plt.scatter(_y,  np.abs(_e)/_sm, s=1,label="Noise floor (sigma/model)",alpha=0.2)
            plt.xlabel("y ifu (arcsec)")
            plt.ylabel("Rel. err.")
            plt.ylim([0.01,10])
            plt.yscale("log")
            plt.legend()

            plt.subplot(2,2, 3)
            plt.scatter(_y, _d, s=1, label="Data")
            # plt.errorbar(_x,_d,yerr=_e,label="data",fmt="none")
            plt.scatter(_y, _sm, s=1, label="Model")
            plt.scatter(_y,  np.abs(_si), s=1, label="Residuals",alpha=0.2)
            plt.xlabel("y ifu (arcsec)")
            plt.ylabel("MJy/sr")
            plt.ylim([np.abs(np.percentile(_d, 1))*0.01,np.abs(np.percentile(_d, 99))*10])
            plt.yscale("log")
            plt.legend()

            plt.subplot(2,2, 4)
            plt.scatter(_x, _d, s=1, label="Data")
            plt.scatter(_x, _sm, s=1, label="Model")
            plt.scatter(_x, np.abs(_si), s=1, label="Residuals",alpha=0.2)
            plt.xlabel("x ifu (arcsec)")
            plt.ylabel("MJy/sr")
            plt.ylim([np.abs(np.percentile(_d, 1))*0.01,np.abs(np.percentile(_d, 99))*10])
            plt.yscale("log")
            plt.legend()

            _plot_dir = os.path.join(combdataobj.utils_dir, os.path.basename(starsub_spline3d_filename).replace(".fits", ""),
                                     f"file_{l}")
            os.makedirs(_plot_dir, exist_ok=True)
            plt.savefig(os.path.join(_plot_dir, f"slice_{slice_id}.png"), dpi=200)
            plt.close(fig)