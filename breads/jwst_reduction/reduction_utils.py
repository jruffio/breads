import os
import time
from glob import glob
from copy import copy
import fnmatch

import numpy as np
from scipy.stats import median_abs_deviation
from astropy.io import fits
import progressbar
from multiprocess import Pool
import itertools
import h5py

import multiprocessing as mp
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.gridspec as gridspec
import datetime
from scipy.ndimage import generic_filter, gaussian_filter
from scipy.ndimage import convolve1d
from scipy.ndimage import convolve
from scipy.ndimage import correlate
from scipy.signal import fftconvolve
from scipy.interpolate import interp1d
from scipy.interpolate import RegularGridInterpolator
import matplotlib.tri as tri
import warnings
import matplotlib.gridspec as gridspec
from astropy import constants as const
from astropy import units as u
from astropy.table import Table
from scipy.optimize import minimize
from astropy.convolution import convolve, Box2DKernel

try:
    import jwst
    _HAS_OPTIONAL_DEPENDENCY_JWST = True

    from jwst.pipeline import Detector1Pipeline, Spec2Pipeline, Spec3Pipeline
    from jwst.associations import asn_from_list as afl  # Tools for creating association files
    from jwst.associations.lib.rules_level3_base import DMS_Level3_Base
except ImportError:
    _HAS_OPTIONAL_DEPENDENCY_JWST = False

from breads.instruments.instrument import Instrument
from breads.instruments.jwstnirspec_cal import JWSTNirspec_cal
from breads.instruments.jwstmiri_cal import JWSTMiri_cal
from breads.instruments.jwst_IFUs import untangle_dq
from breads.instruments.jwstnirspec_multiple_cals import JWSTNirspec_multiple_cals
from breads.instruments.jwstmiri_multiple_cals import JWSTMiri_multiple_cals
from breads.fit import fitfm
from copy import deepcopy
from types import SimpleNamespace
from breads.utils import get_spline_model, get_breads_commit, rotate_coordinates
import breads.jwst_tools.plotting
from breads.jwst_tools.plotting import filter_big_triangles
from breads.jwst_tools.fitpsf import fitpsf,project_psf_model
from breads.jwst_tools.spectra import combine_spectrum,combine_spectrum_1dspline
import breads.jwst_tools.default_nirspec as default
import breads.jwst_tools.default_miri as default_miri
from breads.jwst_tools.default_miri import sub_band_from_name

from breads.jwst_tools.build_cube import build_cube
from breads.jwst_tools.splines import (contnorm_prior_3dspline, evaluate_3dspline, evaluate_3dspline_pointcloud, fit_3dspline,
                                       normalize_rows)
from breads.jwst_tools.spline1d import Spline1D
from breads.jwst_tools.spline3d import Spline3D
from breads.fm.hc_atmgrid_splinefm_jwst_ifu_cal import hc_atmgrid_splinefm_jwst_ifu_cal
from breads.instruments.jwstnirspec_cal import PCA_wvs_axis
from breads.grid_search import grid_search

from collections import defaultdict


###########################################################################
#                       JWST reduction tools
#
# This module contains utility functions for JWST reductions, particularly
# for invoking the JWST pipeline with some customizations and additions for
# tuned for the kind of processing we want to do with breads.

def find_files_to_process(input_dir, filetype='uncal.fits', exp_numbers=None, verbose=True):
    """ Utility function to find files of a given type

    Parameters
    ----------
    input_dir : str
        Input directory to search for files
    filetype : str
        Filename match pattern. Either a simple ending string like 'uncal.fits' or a more
        complex regular expression search pattern. This will be used to search the
        input directory for all FITS files matching this pattern.
    exp_numbers :  list or ndarray of ints
        Optional list of exposure numbers. The list of files will be filtered to contain
        only this subset of exposure numbers.
    verbose : bool
        Be more verbose in outputs

    Returns
    -------
    files : list of str
        List of filenames found in input_dir matching the filetype (and exp_numbers, if provided)
    """

    search_pattern = filetype if filetype.startswith('jw') else  "jw*_" + filetype
    files = glob(os.path.join(input_dir, search_pattern))
    files.sort()
    if verbose:
        print(f"Searching in {input_dir} for files matching {search_pattern}")
        print('\tFound ' + str(len(files)) + ' input files to process')
        for file in files:
            print("\t" + os.path.basename(file))

    if exp_numbers is not None:
        # Use fnmatch to filter only the wanted exposure numbers
        files = [f for f in files if any(fnmatch.fnmatch(os.path.basename(f), "jw*_*_{0:05d}_*".format(num)) for num in exp_numbers)]

    return files

def check_instrument_grating(uncal_files):
    """ Read the GRATING keyword for a list of uncal files, and verify that all have the same GRATING
    value. This is useful because forward modeling should be done for only one grating at a time, but
    some JWST observations may use multiple gratings in different activities within the observation

    Parameters
    ----------
    uncal_files : list of str
        filenames

    Returns
    -------
    grating : str
        GRATING keyword value
    """

    gratings = [fits.getheader(f)['GRATING'] for f in uncal_files]
    gratings = set(gratings)
    if len(gratings) > 1:
        raise RuntimeError(f"The specified list of files contains multiple different GRATING values: {gratings}. "
                            "Adjust your input file selection criteria to select files all with the same spectral"
                            "grating value.")
    else:
        return list(gratings)[0]

###########################################################################
# Functions for invoking the pipeline

def run_stage1(uncal_files, output_dir, overwrite=False, maximum_cores="all", save_plots=True):
    warnings.warn("run_stage1 is deprecated. Please use run_stage1_nirspec instead.")
    return run_stage1_nirspec(uncal_files, output_dir, overwrite=overwrite, maximum_cores=maximum_cores,
                              save_plots=save_plots)

def run_stage1_nirspec(uncal_files, output_dir, overwrite=False, maximum_cores="all", save_plots=True):
    """ Run pipeline stage 1 for JWST/NIRSpec, with some customizations for reductions
    intended to be used with breads for IFU high contrast

    For each input file, before doing any reduction, the expected output filename
    is inferred, and it checks whether that output file already exists.
    If so, then it is NOT reduced again by default.
    Set the overwrite flag to True to re-reduce files

    Parameters
    ----------
    uncal_files : list of strings
        Filenames of uncal files to reduce
    output_dir : string
        Directory path for where to put the output files
    overwrite : bool
        Re-reduce and overwrite outputs whether they existed already. If the processed files already exists, it returns the file list of those.
        Default is to SKIP re-reducing anything already reduced.
    maximum_cores : string
        Passed to JWST pipeline functions that use multiprocessing, such as ramp fit
    save_plots : bool
        Whether to save the output plots. Default is True.
    """
    from jwst.pipeline import Detector1Pipeline

    os.makedirs(output_dir, exist_ok=True)

    time0 = time.perf_counter()

    rate_files = []
    N_files_processed = 0
    for i, file in enumerate(uncal_files):
        print(f"Stage 1 Processing file {i + 1} of {len(uncal_files)}.")

        outname = os.path.join(output_dir, os.path.basename(file).replace('uncal.fits', 'rate.fits'))
        rate_files.append(outname)

        if os.path.exists(outname) and not overwrite:
            print(f"\tStage 1 Output file {os.path.basename(outname)} already exists in output dir;\n\tskipping {os.path.basename(file)}.")
            continue
        N_files_processed += 1

        det1 = Detector1Pipeline()  # Instantiate the pipeline

        # defining used pipeline steps
        # This version only shows the step parameters which are changes from defaults.
        step_parameters = {
            # group_scale - run with defaults
            # dq_init - run with defaults
            'saturation': {'n_pix_grow_sat': 0},  # check for saturated pixels, but do not expand to adjacent pixels
            # ipc - run with defaults
            # superbias - run with defaults
            # linearity - run with defaults
            'persistence': {'skip': True},
            # This step does nothing; there are no nonzero parameters in the reference files yet
            # dark_current : run with defaults
            'jump': {'maximum_cores': maximum_cores},  # parallelize
            'ramp_fit': {'maximum_cores': maximum_cores},  # parallelize
            # gain_scale : run with defaults
        }

        det1.call(file, save_results=True, output_dir=output_dir,
                  steps=step_parameters)

        # Print out the time benchmark
        time1 = time.perf_counter()
        print(f"\tStage 1 Runtime so far: {time1 - time0:0.4f} seconds")

    time1 = time.perf_counter()
    print(f"Stage 1 Total Runtime: {time1 - time0:0.4f} seconds")

    if save_plots and N_files_processed > 0:
        breads.jwst_tools.plotting.plot_2d_image_set(rate_files,
                                                     output_dir = output_dir,
                                                     suptitle="Stage 1 pipeline reduction results",
                                                     plot_label = 'stage1')

    return rate_files

def run_stage2(uncal_files, output_dir, skip_cubes=True, overwrite=False, TA=False, nsclean_skip=False, save_plots=True):
    warnings.warn("run_stage2 is deprecated. Please use run_stage2_nirspec instead.")
    return run_stage2_nirspec(uncal_files, output_dir, skip_cubes=skip_cubes, overwrite=overwrite, TA=TA,
                              cleanflicker_skip=nsclean_skip, save_plots=save_plots)

def run_stage2_nirspec(rate_files, output_dir, skip_cubes=True, overwrite=False, TA=False, cleanflicker_skip=True, save_plots=True,
                       sflat_nrs1=None, sflat_nrs2=None, leakcal_files=None):
    """
    Run pipeline stage 2 for JWST/NIRSpec, with some customizations for reductions
    intended to be used with breads for IFU high contrast


    Parameters
    ----------
    rate_files : list of strings
        Filenames of stage 1 rate files to reduce
    output_dir : string
        Directory path for where to put the output files
    skip_cubes : bool
        Skip the cube building step, since we do not need the interpolated cubes for our purposes. Default is True.
    overwrite : bool
        Re-reduce and overwrite outputs whether they existed already. If the processed files already exists, it returns the file list of those.
        Default is to SKIP re-reducing anything already reduced.
    TA : bool
        If these are target acquisition images, then skip the pathloss step, since pathloss correction is not appropriate for TA images. Default is False.
    cleanflicker_skip : bool
        Skip the clean flicker noise step, which is designed to clean 1/f noise from the data; This step can be very slow.
        Note that BREADS has its own customized noise cleaning procedure.
        Default is True.
    save_plots : bool
            Whether to save plots of the stage 2 results. Default is True.
    sflat_nrs1 : str or None
        Path to a custom NIRSpec S-flat reference file (same format as the CRDS one) to use instead of the CRDS
        S-flat in the flat_field step, for NRS1 files. The F-flat and D-flat still come from CRDS.
        Default is None (use the CRDS S-flat).
        Note that existing cal files are not re-reduced unless overwrite=True or a new output_dir is used.
    sflat_nrs2 : str or None
        Same as sflat_nrs1, for NRS2 files.
    leakcal_files : dict or None
        Optional leakcal exposure of each rate file, {rate file: leakcal rate file} (see pair_leakcal_rate_files).
        For a rate file in the dictionary, Spec2Pipeline is called with a spec2 association (written in output_dir as
        <rate file name>_spec2_asn.json) listing the rate file as "science" member and its leakcal as the only member
        of type "imprint" (the jwst pipeline name for leakcal exposures), so that the imprint_subtract step subtracts
        it (with a single such member, the jwst pipeline uses it without matching the dither position). Default None:
        no leakcal subtraction.

    Returns
    -------
    cal_files : list of str
        List of cal filenames produced by stage 2
    """
    import json
    from jwst.pipeline import Spec2Pipeline

    # We need to check that the desired output directories exist, and if not create them
    os.makedirs(output_dir, exist_ok=True)

        # Start a timer to keep track of runtime
    time0 = time.perf_counter()

    cal_files = []
    N_files_processed = 0
    for fid, rate_file in enumerate(rate_files):
        print(f"Stage 2 Processing file {fid + 1} of {len(rate_files)}.")

        # Setting up steps and running the Spec2 portion of the pipeline.

        outname = os.path.join(output_dir, os.path.basename(rate_file).replace('rate.fits', 'cal.fits'))
        cal_files.append(outname)
        if os.path.exists(outname) and not overwrite:
            print(f"\tStage 2 Output file {os.path.basename(outname)} already exists in output dir;\n\tskipping {os.path.basename(rate_file)}.")
            continue
        N_files_processed += 1

        spec2 = Spec2Pipeline()

        pathloss_skip = TA  # For target acq images, skip the pathloss step, otherwise don't skip it.

        step_parameters = {
            # spec2.assign_wcs.skip = False
            # spec2.bkg_subtract.skip = False
            # spec2.imprint_subtract.skip = False
            # spec2.msa_flagging.skip = False
            # # spec2.srctype.source_type = 'POINT'
            # spec2.flat_field.skip = False
            # spec2.pathloss.skip = False
            'clean_flicker_noise':{'skip':cleanflicker_skip},
            'pathloss':{'skip':pathloss_skip},
            # spec2.photom.skip = False
            'cube_build': {'skip': skip_cubes},  # We do not want or need interpolated cubes
            'extract_1d': {'skip': True},
            # spec3.cube_build.coord_system = 'skyalign'
            # spec2.cube_build.coord_system='ifualign'
        }
        detector = fits.getheader(rate_file)['DETECTOR'].strip().upper()
        sflat = {"NRS1": sflat_nrs1, "NRS2": sflat_nrs2}.get(detector)
        if sflat is not None:
            if not os.path.exists(sflat):
                raise FileNotFoundError(f"Custom S-flat not found: {sflat}")
            print(f"\tUsing custom S-flat for {detector}: {sflat}")
            step_parameters['flat_field'] = {'override_sflat': sflat}
        spec2.save_bsub = True

        # Input: the rate file, or a spec2 association with its leakcal exposure (member type "imprint" in jwst)
        spec2_input = rate_file
        if leakcal_files is not None and rate_file in leakcal_files:
            product_name = os.path.basename(rate_file).replace("_rate.fits", "")
            asn = {"asn_type": "spec2", "asn_rule": "breads_leakcal", "asn_id": "breads", "asn_pool": "breads",
                   "program": str(fits.getheader(rate_file)["PROGRAM"]),
                   "products": [{"name": product_name,
                                 "members": [{"expname": os.path.abspath(rate_file), "exptype": "science"},
                                             {"expname": os.path.abspath(leakcal_files[rate_file]),
                                              "exptype": "imprint"}]}]}
            spec2_input = os.path.join(output_dir, product_name + "_spec2_asn.json")
            with open(spec2_input, "w") as f:
                json.dump(asn, f, indent=2)
            print(f"\tLeakcal subtraction: {os.path.basename(leakcal_files[rate_file])}")

        # choose what results to save and from what steps
        spec2.call(spec2_input, save_results=True, output_dir=output_dir,
                   steps=step_parameters)

        # Print out the time benchmark
        time1 = time.perf_counter()
        print(f"\tStage 2 Runtime so far: {time1 - time0:0.4f} seconds")

    time1 = time.perf_counter()
    print(f"Stage 2 Total Runtime: {time1 - time0:0.4f} seconds")
    if save_plots and N_files_processed > 0:
        breads.jwst_tools.plotting.plot_2d_image_set(cal_files,
                                                     output_dir = output_dir,
                                                     suptitle="Stage 2 pipeline reduction results",
                                                     plot_label = 'stage2')

    return cal_files


###########################################################################
#  Functions for noise cleaning


def fm_column_background(nonlin_paras, cubeobj, nodes=20,
                         fix_parameters=None,
                         return_where_finite=False,
                         regularization=None,
                         badpixfraction=0.75,
                         M_spline=None,
                         spline_reg_std=1.0):
    """
    BREADS forward model column background, for use in forward_model_noise_clean
    """
    if fix_parameters is not None:
        _nonlin_paras = np.array(fix_parameters)
        _nonlin_paras[np.where(np.array(fix_parameters) is None)] = nonlin_paras
    else:
        _nonlin_paras = nonlin_paras

    if M_spline is None:
        if type(nodes) is int:
            n_nodes = nodes
            x_knots = np.linspace(0, np.size(cubeobj.data), n_nodes, endpoint=True).tolist()
        elif type(nodes) is list or type(nodes) is np.ndarray:
            x_knots = nodes
            if type(nodes[0]) is list or type(nodes[0]) is np.ndarray:
                n_nodes = np.sum([np.size(n) for n in nodes])
            else:
                n_nodes = np.size(nodes)
        else:
            raise ValueError("Unknown format for nodes.")
    else:
        n_nodes = M_spline.shape[1]

    # Number of linear parameters
    n_linpara = n_nodes

    data = cubeobj.data
    noise = cubeobj.noise
    bad_pixels = cubeobj.bad_pixels

    where_trace_finite = np.where(np.isfinite(data) * np.isfinite(bad_pixels) * (noise != 0))
    d = data[where_trace_finite]
    s = noise[where_trace_finite]

    if np.size(where_trace_finite[0]) <= (1 - badpixfraction) * np.size(data):
        # don't bother to do a fit if there are too many bad pixels
        return np.array([]), np.array([]).reshape(0, n_linpara), np.array([])
    else:
        x = np.arange(np.size(cubeobj.data))
        if M_spline is None:
            m_spline = get_spline_model(x_knots, x, spline_degree=3)
        else:
            m_spline = copy(M_spline)

        m_spline = m_spline[where_trace_finite[0], :]

        extra_outputs = {}
        if regularization == "default":
            s_reg = np.zeros(n_nodes) + spline_reg_std
            d_reg = np.zeros(n_nodes)
            extra_outputs["regularization"] = (d_reg, s_reg)
        elif regularization == "user":
            raise Exception("user defined regularisation not yet implemented")
            extra_outputs["regularization"] = (d_reg, s_reg)

        if return_where_finite:
            extra_outputs["where_trace_finite"] = where_trace_finite

        if len(extra_outputs) >= 1:
            return d, m_spline, s, extra_outputs
        else:
            return d, m_spline, s

def _task_1f_noise_nirspec_col(args):
    data_col, noise_col, bad_pixels_col,N_nodes,m_spline_column = args

    data = Instrument()
    data.data =copy(data_col)
    data.data[np.where(~np.isfinite(data.data))] = 0
    data.noise = copy(noise_col)
    data.noise[np.where(data.noise == 0)] = np.nanmedian(data.noise)
    data.bad_pixels = copy(bad_pixels_col)

    nonlin_paras = []
    fm_paras = {"badpixfraction": 0.99, "nodes": N_nodes, "fix_parameters": None,
                "regularization": "default", "M_spline": m_spline_column}

    # The 1/f noise spline fit is done twice.
    # The first time is only to identify bad pixel better from sigma clipping of the residuals.

    ####
    # First fit:
    out_log_prob, rchi2, linparas, linparas_err = fitfm(nonlin_paras, data, fm_column_background, fm_paras,
                                                        scale_noise=False)
    if not np.isfinite(out_log_prob):
        return np.zeros(data_col.shape)
    d_masked, m, s, extra_outputs = fm_column_background(nonlin_paras, data, return_where_finite=True,
                                                         **fm_paras)
    where_finite = extra_outputs["where_trace_finite"]
    data.bad_pixels = np.ones(data.data.shape)
    d, m, s, _ = fm_column_background(nonlin_paras, data, return_where_finite=True, **fm_paras)
    d_masked_canvas = np.zeros(data_col.shape) + np.nan
    d_masked_canvas[where_finite] = d_masked

    m = np.dot(m, linparas)
    res = d_masked_canvas - m

    # identify outliers
    mad = median_abs_deviation(res[where_finite])
    data.bad_pixels = bad_pixels_col
    data.bad_pixels[np.where(np.abs(res) > 5 * mad)] = np.nan

    ####
    # After identifying residual outliers, redo the fit a final time:
    out_log_prob, rchi2, linparas, linparas_err = fitfm(nonlin_paras, data, fm_column_background, fm_paras,
                                                        scale_noise=False)
    if not np.isfinite(out_log_prob):
        return np.zeros(data_col.shape)
    d_masked, m, s, extra_outputs = fm_column_background(nonlin_paras, data, return_where_finite=True,
                                                         **fm_paras)
    where_finite = extra_outputs["where_trace_finite"]
    data.bad_pixels = np.ones(data.data.shape)
    d, m, s, _ = fm_column_background(nonlin_paras, data, return_where_finite=True, **fm_paras)
    d_masked_canvas = np.zeros(data_col.shape) + np.nan
    d_masked_canvas[where_finite] = d_masked

    return np.dot(m, linparas)

def fit_1f_noise_nirspec(im,noise,bkg_bad_pixels,N_nodes=40,mppool=None):
    # Define the column-wise spline model, which will be used to model the smooth vertical 1/f noise variation
    # We are using the BREADS's linear least square forward modeling framework
    x = np.arange(2048)
    x_knots_column = np.linspace(0, 2048, N_nodes, endpoint=True).tolist()
    m_spline_column = get_spline_model(x_knots_column, x, spline_degree=3)

    model_1f_noise = np.full_like(im,np.nan)
    if mppool is None:
        for colid in range(im.shape[1]):
            args = (im[:, colid],noise[:, colid],bkg_bad_pixels[:, colid],N_nodes,m_spline_column)
            noise_1f_col = _task_1f_noise_nirspec_col(args)
            model_1f_noise[:,colid] = noise_1f_col
    else:
        results = list(progressbar.progressbar(
            mppool.imap(_task_1f_noise_nirspec_col,zip(im.T,noise.T,bkg_bad_pixels.T,
                                                       itertools.repeat(N_nodes),
                                                       itertools.repeat(m_spline_column))),
            max_value=im.shape[1], min_poll_interval=1
        ))

        for colid, col_result in enumerate(results):
            model_1f_noise[:, colid] = col_result

    return model_1f_noise



def _charge_transfer_model_col_fun(psf_image_col, tau=None, cutoff=0, power=1, kernel_radius=256):

    extra_charges = psf_image_col - cutoff
    extra_charges[np.where((extra_charges < 0) | ~np.isfinite(extra_charges))] = 0.0


    vecy = np.arange(3 * (kernel_radius * 2 + 1))
    vecy -= vecy[np.size(vecy) // 2]
    vecy = np.abs(vecy)
    if tau is None:
        kernel = 1 / (vecy ** power)
    else:
        kernel = np.exp(-vecy / (tau / np.log(2))) / (vecy ** power)
    kernel[np.size(vecy) // 2] = 0.0

    ny = np.size(extra_charges)
    _charge_transfer_model = np.zeros(ny)

    _charge_transfer_model = convolve1d(extra_charges, weights=kernel / np.nansum(kernel), mode='constant')

    return _charge_transfer_model[::3]


def _chi2_charge_transfer_col(paras, data_col, bad_pixels_col, new_model_col, tau, kernel_radius=1024):
    cutoff, power = paras
    if tau is not None and tau <= 0:
        return np.inf
    if cutoff < 0:
        return np.inf
    if power <= 1.6 or power > 2.0:
        return np.inf
    _charge_transfer_model = _charge_transfer_model_col_fun(new_model_col, tau=tau, cutoff=cutoff, power=power,
                                                            kernel_radius=kernel_radius)
    scale = np.nansum(data_col * _charge_transfer_model) / np.nansum((_charge_transfer_model * bad_pixels_col) ** 2)
    res = data_col - scale * _charge_transfer_model
    chi2 = np.nansum(res ** 2)
    return chi2


def _task_charge_transfer_nirspec_col(_args):
    data_col, bkg_bad_pixels_col, new_model_col,noise_ratio = _args
    if noise_ratio <0.8:
        return np.zeros(np.shape(data_col))
    if np.nansum(new_model_col) == 0 or np.nansum(bkg_bad_pixels_col) == 0:
        return np.zeros(np.shape(data_col))
    tau = None  # No exponential decay term
    cutoff0 = np.min([2000,np.nanmax(new_model_col)/2.,10*np.nanmax(np.abs(data_col*bkg_bad_pixels_col))])
    # print(cutoff0,[2000,np.nanmax(new_model_col)/2.,10*np.nanmax(np.abs(data_col*bkg_bad_pixels_col))])
    # cutoff0=3
    power0 = 1.8
    kernel_radius=1024

    paras0 = [cutoff0, power0]  # your initial guesses
    cutoff, power = paras0
    paras0 = np.array(paras0)
    simplex_init_steps = [cutoff0 / 2., power0 / 5.]
    initial_simplex = np.concatenate([paras0[None, :], paras0[None, :] + np.diag(simplex_init_steps)], axis=0)

    result = minimize(_chi2_charge_transfer_col, paras0, args=(data_col, bkg_bad_pixels_col, new_model_col,
                                                               tau, kernel_radius), method='Nelder-Mead',
                      options={"maxiter": 1e2, "initial_simplex": initial_simplex, "disp": False})
    cutoff, power = result.x
    # print(result.nit, [cutoff, power],paras0)
    # if power < 1.0 or power > 3.0:
    #     return np.zeros(np.shape(data_col))
    charge_transfer_model_col = _charge_transfer_model_col_fun(new_model_col, tau=tau, cutoff=cutoff, power=power,kernel_radius=kernel_radius)
    denum = np.nansum((charge_transfer_model_col * bkg_bad_pixels_col) ** 2)
    if denum > 0:
        scale = np.nansum(data_col * charge_transfer_model_col) / denum
    else:
        scale = 0.0

    return scale * charge_transfer_model_col,[cutoff, power]


def fit_charge_transfer_nirspec(rate_dataobj,bkg_bad_pixels,rn_noise,poisson_noise,targetname=None,mppool=None,use_stpsf=False,use_breadspsf=True,init_centroid=None):
    im = copy(rate_dataobj.data)
    wvs = rate_dataobj.wavelengths
    ny_ori, nx_ori = im.shape

    grating = rate_dataobj.priheader['GRATING'].strip()
    detector = rate_dataobj.priheader['DETECTOR'].strip().lower()
    wv_sampling = default.wv_sampling_dict[grating][detector]
    wv_nodes = default.nodes_dict[grating][detector]

    rate_dataobj.default_filenames["compute_med_filt_badpix"] = rate_dataobj.default_filenames["compute_med_filt_badpix"].replace(".fits","_rate_cleaning_tmp.fits")
    rate_dataobj.default_filenames["compute_starspectrum_contnorm"] = rate_dataobj.default_filenames["compute_starspectrum_contnorm"].replace(".fits","_rate_cleaning_tmp.fits")
    rate_dataobj.default_filenames["compute_starsubtraction"] = rate_dataobj.default_filenames["compute_starsubtraction"].replace(".fits","_rate_cleaning_tmp.fits")
    rate_dataobj.default_filenames["compute_advanced_badpix"] = rate_dataobj.default_filenames["compute_advanced_badpix"].replace(".fits","_rate_cleaning_tmp.fits")
    rate_dataobj.default_filenames["compute_interpdata_regwvs"] = rate_dataobj.default_filenames["compute_interpdata_regwvs"].replace(".fits","_rate_cleaning_tmp.fits")

    preproc_task_list = [
        ["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}, False, True],
        ["compute_coordinates_arrays", {'targname': targetname}, False, True],
        ["compute_starspectrum_contnorm", {"wv_nodes": wv_nodes, "threshold_badpix": 100, "iterative": True,
                                           "mppool": mppool}, True, True],
        ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool, "iterative": False}, False, True],
        ["compute_interpdata_regwvs", {"wv_sampling": wv_sampling}, False, True]]
    rate_dataobj.run_preproc_list(preproc_task_list=preproc_task_list)

    if 1: # Add intermediate rows to limit undersampling issue. Similar idea to Law+2026.
        ny0,nx0 = rate_dataobj.data.shape
        ny_hd, nx_hd = ny0*3, nx0
        ind_vec_hd = np.arange(ny_hd)
        ind_vec = ind_vec_hd[::3]
        x_new = np.full((ny_hd, nx_hd), np.nan)
        y_new = np.full((ny_hd, nx_hd), np.nan)
        w_new = np.full((ny_hd, nx_hd), np.nan)
        d_new = np.full((ny_hd, nx_hd), np.nan)
        e_new = np.full((ny_hd, nx_hd), np.nan)
        bp_new = np.full((ny_hd, nx_hd), np.nan)
        for colid in range(nx0):
            x_new[:, colid] = np.interp(ind_vec_hd,ind_vec,rate_dataobj.x[:, colid],left=np.nan, right=np.nan)
            y_new[:, colid] = np.interp(ind_vec_hd,ind_vec,rate_dataobj.y[:, colid],left=np.nan, right=np.nan)
            w_new[:, colid] = np.interp(ind_vec_hd,ind_vec,rate_dataobj.wavelengths[:, colid],left=np.nan, right=np.nan)
        d_new[::3,:] = rate_dataobj.data
        e_new[::3,:] = rate_dataobj.noise
        bp_new[::3,:] = rate_dataobj.bad_pixels
        rate_dataobj.x = x_new
        rate_dataobj.y = y_new
        rate_dataobj.wavelengths = w_new
        rate_dataobj.data = d_new
        rate_dataobj.noise = e_new
        rate_dataobj.bad_pixels = bp_new

    # Derive the first guess centroids from a narrow wavelength region
    if init_centroid is None:
        frac_init_bandpass = 0.005
        IWA_init,OWA_init = 0.0, 1.0
        bandpass = rate_dataobj.wv_sampling[-1] - rate_dataobj.wv_sampling[0]
        midwv = (rate_dataobj.wv_sampling[-1] + rate_dataobj.wv_sampling[0]) / 2.0
        debug_wv_range = [midwv - frac_init_bandpass * bandpass, midwv + frac_init_bandpass * bandpass]

        # _fitpsf_filename = os.path.join(rate_dataobj.utils_dir, os.path.basename(rate_dataobj.filename).replace(".fits","_fitspsf_init_charge_transfer.fits"))
        bestfit_paras, _, _, _ = fitpsf(rate_dataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                        IWA=IWA_init, OWA=OWA_init, out_filename=None,
                                        overwrite=False, mppool=mppool, debug_wv_range=debug_wv_range,
                                                               poly_deg_coords=0)
        init_centroid = (np.nanmedian(bestfit_paras[0, :, 2]), np.nanmedian(bestfit_paras[0, :, 3]))
    ######
    # Fit the whole wavelength range
    IWA,OWA = 0.0, 1.0
    _fitpsf_filename = os.path.join(rate_dataobj.utils_dir, os.path.basename(rate_dataobj.filename).replace(".fits","_fitspsf_charge_transfer.fits"))
    bestfit_paras, data, bestfit_model, residuals = fitpsf(rate_dataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                                           init_centroid=init_centroid,
                                                           IWA=IWA, OWA=OWA, out_filename=_fitpsf_filename,
                                                           overwrite=False, mppool=mppool, debug_wv_range=None,
                                                               poly_deg_coords=1)

    # reinterpolate back onto the data point cloud sampling (instead of "regwvs")
    w_ori_new = np.full((ny_hd, nx_ori), np.nan)
    for colid in range(nx_ori):
        w_ori_new[:, colid] = np.interp(ind_vec_hd, ind_vec, wvs[:, colid], left=np.nan, right=np.nan)
    new_model = np.full((ny_hd, nx_ori), np.nan)
    for rowid in range(ny_hd):
        new_model[rowid, :] = np.interp(w_ori_new[rowid, :],rate_dataobj.wv_sampling,bestfit_model[rowid, :],
                                        left=np.nan, right=np.nan)

    noise_ratio = poisson_noise/rn_noise*bkg_bad_pixels
    # kernel = np.ones((50,50))
    # noise_ratio_smooth = correlate(noise_ratio, kernel, mode='constant', cval=np.nan)
    # noise_ratio_smooth = generic_filter(noise_ratio,
    #                                     function = np.nanmedian,
    #                                     size = 50,  # equivalent to your 50x50 kernel
    #                                     mode = 'constant',
    #                                     cval = np.nan)  # pad edges with NaN (same as your original)

    # convolve handles NaNs natively - NaN pixels are interpolated over
    noise_ratio_smooth = convolve(noise_ratio, Box2DKernel(10), boundary='fill', fill_value=np.nan)
    noise_ratio_vec = np.nanmax(noise_ratio_smooth, axis=0)
    window_size = 100
    noise_ratio_vec_smooth = generic_filter(noise_ratio_vec, np.nanmedian, size=window_size)
    # plt.figure()
    # plt.imshow(w_ori_new,origin="lower")
    # plt.figure()
    # plt.imshow(new_model,origin="lower")
    # plt.figure()
    # plt.imshow(bestfit_model,origin="lower")
    # plt.show()

    data = im * bkg_bad_pixels
    charge_transfer_model = np.zeros(data.shape)

    bestfit_paras_arr = np.full([2,data.shape[1]], np.nan)
    if mppool is None:
        for colid in range(data.shape[1]):
        # for colid in [484]:
            _args = (data[:,colid],bkg_bad_pixels[:,colid],new_model[:,colid],noise_ratio_vec_smooth[colid])
            charge_transfer_model_col,paras = _task_charge_transfer_nirspec_col(_args)
            charge_transfer_model[:,colid] = charge_transfer_model_col
            print(colid,paras)
            bestfit_paras_arr[:,colid] = paras
            # bestfit_paras_arr[0,:] => cutoff for each column
            # bestfit_paras_arr[1,:] => power
    else:
        results = list(progressbar.progressbar(
            mppool.imap(_task_charge_transfer_nirspec_col,zip(data.T,bkg_bad_pixels.T,new_model.T,noise_ratio_vec_smooth)),
            max_value=data.shape[1], min_poll_interval=1
        ))

        for colid, col_result in enumerate(results):
            charge_transfer_model[:, colid] = col_result[0]
            bestfit_paras_arr[:, colid] = col_result[1]



    # for colid in [484]:
    #     plt.figure(figsize=(12,8))
    #     plt.title(f"colid: {colid}")
    #     plt.plot(im[:,colid], label="im",linestyle="-")
    #     plt.plot(data[:,colid], label="data",linestyle="--")
    #     plt.plot(new_model[::3,colid], label="new_model",linestyle="-")
    #     plt.plot(charge_transfer_model[:,colid], label="charge_transfer_model",linestyle="--")
    #     plt.plot(data[:,colid]-charge_transfer_model[:,colid], label="res",linestyle="--")
    #     plt.legend()
    # plt.figure()
    # plt.plot(noise_ratio_vec_smooth)
    # print("coucou3")
    # plt.show()
    if 0:
        cutoff_vec = copy(bestfit_paras_arr[0, :])
        power_vec = copy(bestfit_paras_arr[1, :])
        if "nrs1" in detector:
            cutoff_vec[0:300] = np.nan
            cutoff_vec[1900::] = np.nan
            power_vec[0:300] = np.nan
            power_vec[1900::] = np.nan
        else:
            cutoff_vec[0:150] = np.nan
            cutoff_vec[(2048-300)::] = np.nan
            power_vec[0:150] = np.nan
            power_vec[(2048-300)::] = np.nan
        window_size = 30
        cutoff_smooth = generic_filter(cutoff_vec, np.nanmedian, size=window_size)
        power_smooth = generic_filter(power_vec, np.nanmedian, size=window_size)
        if "nrs1" in detector:
            cutoff_smooth[0:300] = np.full_like(cutoff_smooth[0:300],cutoff_smooth[300])
            cutoff_smooth[1900::] = np.full_like(cutoff_smooth[1900::],cutoff_smooth[1900-1])
            power_smooth[0:300] = np.full_like(power_smooth[0:300],power_smooth[300])
            power_smooth[1900::] = np.full_like(power_smooth[1900::],power_smooth[1900-1])
        else:
            cutoff_smooth[0:150] = np.full_like(cutoff_smooth[0:150],cutoff_smooth[150])
            cutoff_smooth[(2048-300)::] = np.full_like(cutoff_smooth[(2048-300)::],cutoff_smooth[2048-300-1])
            power_smooth[0:150] = np.full_like(power_smooth[0:150],power_smooth[150])
            power_smooth[(2048-300)::] = np.full_like(power_smooth[(2048-300)::],power_smooth[2048-300-1])
        plt.figure()
        plt.subplot(2,1,1)
        plt.title("cutoff")
        plt.plot(bestfit_paras_arr[0,:])
        plt.plot(cutoff_smooth)
        plt.subplot(2,1,2)
        plt.title("power")
        plt.plot(bestfit_paras_arr[1,:])
        plt.plot(power_smooth)
        # plt.show()
        for colid in range(data.shape[1]):
            if np.nansum(new_model[:,colid]) == 0 or np.nansum(bkg_bad_pixels[:,colid]) == 0:
                charge_transfer_model[:,colid] = np.zeros(np.shape(data[:,colid]))
            print(colid)
            cutoff,power = cutoff_smooth[colid],power_smooth[colid]
            charge_transfer_model_col = _charge_transfer_model_col_fun(new_model[:,colid], tau=None, cutoff=cutoff, power=power,kernel_radius=1024)
            denum = np.nansum((charge_transfer_model_col * bkg_bad_pixels[:,colid]) ** 2)
            if denum > 0:
                scale = np.nansum(data[:,colid]* bkg_bad_pixels[:,colid] * charge_transfer_model_col) / denum
            else:
                scale = 0.0
            charge_transfer_model[:,colid] = scale * charge_transfer_model_col

    # for colid in [500]:
    #     plt.figure(figsize=(12,8))
    #     plt.title(f"colid: {colid}")
    #     plt.plot(im[:,colid], label="im",linestyle="-")
    #     plt.plot(data[:,colid], label="data",linestyle="--")
    #     plt.plot(new_model[::3,colid], label="new_model",linestyle="-")
    #     plt.plot(charge_transfer_model[:,colid], label="charge_transfer_model",linestyle="--")
    #     plt.plot(data[:,colid]-charge_transfer_model[:,colid], label="res",linestyle="--")
    #     plt.legend()

    # model_too_low_to_matter = np.where(np.nanmax(charge_transfer_model/rn_noise,axis=0)<100)[0]
    # charge_transfer_model[:,model_too_low_to_matter] = 0

    # print("ratio",,np.nanmax(new_model[:,750],axis=0),np.nanmax(rn_noise[:,750],axis=0))
    # print("ratio",np.nanmax(charge_transfer_model[:,270]/rn_noise[:,270],axis=0),np.nanmax(new_model[:,270],axis=0),np.nanmax(rn_noise[:,270],axis=0))

    # for colid in [100,1240,1242]:
    #     plt.figure(figsize=(12,8))
    #     plt.title(f"colid: {colid}")
    #     plt.plot(im[:,colid], label="im",linestyle="-")
    #     plt.plot(data[:,colid], label="data",linestyle="--")
    #     plt.plot(new_model[::3,colid], label="new_model",linestyle="-")
    #     plt.plot(charge_transfer_model[:,colid], label="charge_transfer_model",linestyle="--")
    #     plt.plot(data[:,colid]-charge_transfer_model[:,colid], label="res",linestyle="--")
    #     plt.legend()

    # print("coucou2")
    # plt.figure()
    # plt.subplot(2,1,1)
    # plt.title("cutoff")
    # plt.plot(bestfit_paras_arr[0,:])
    # plt.subplot(2,1,2)
    # plt.title("power")
    # plt.plot(bestfit_paras_arr[1,:])
    #

    # plt.figure(figsize=(12,8))
    # plt.plot(im[:,459], label="ori im")
    # plt.plot(new_model[::3,459], label="psf model")
    # plt.plot(data[:,459], label="data",linestyle="--")
    # plt.plot(charge_transfer_model[:,459], label="charge_transfer_model",linestyle="--")
    # plt.legend()
    # plt.show()
    # exit()

    return charge_transfer_model

def _get_bkg_bad_pixels(rate_dataobj,cal_trace_id_map,dq_rate,rn_noise,poisson_noise,extend_sat=1):
    # kernel = np.ones((3, 3))
    # mask = copy(cal_trace_id_map)
    # mask[np.where(~np.isfinite(cal_trace_id_map))] = 0
    # mask = correlate(mask, kernel, mode='constant', cval=0.0)
    # mask[np.where(mask==0)] = np.nan

    # plt.subplot(1,2,1)
    # plt.imshow(cal_trace_id_map,origin="lower")
    # plt.subplot(1,2,2)
    # plt.imshow(mask,origin="lower")
    # plt.show()

    detector = rate_dataobj.priheader['DETECTOR'].strip().lower()
    im = rate_dataobj.data
    noise = rate_dataobj.noise

    # Simplifying bad pixel map following convention in this package as: nan = bad, 1 = good
    bkg_bad_pixels = np.full(rate_dataobj.data.shape, np.nan)  # array full of nans
    # We select only the background pixels:
    bkg_bad_pixels[np.where(np.isnan(cal_trace_id_map))] = 1  # every pixel that is not in a cal slice is actually good here
    # Pixels marked as "do not use" are marked as bad (nan = bad, 1 = good):
    untangle_dq_rate = untangle_dq(dq_rate, verbose=True)
    do_not_use_dq_rate = untangle_dq_rate[0, :, :]
    saturated_dq_rate = untangle_dq_rate[1, :, :]
    bkg_bad_pixels[np.where(do_not_use_dq_rate)] = np.nan
    bkg_bad_pixels[np.where(np.isnan(im))] = np.nan
    # Removing any data with zero noise
    where_zero_noise = np.where(noise == 0)
    noise[where_zero_noise] = np.nan
    bkg_bad_pixels[where_zero_noise] = np.nan
    #remove pixels dominated by photons
    bkg_bad_pixels[np.where(poisson_noise/rn_noise>1)] = np.nan


    if "nrs1" in detector:
        finite_mask = np.isfinite(cal_trace_id_map[:, 0:450])
        has_finite = finite_mask.any(axis=1)
        # argmax on bool finds the first True (leftmost finite)
        id_to_mask = np.argmax(finite_mask, axis=1)  # shape (nrows,)
        col_idx = np.arange(450)
        mask2d = col_idx[None, :] < id_to_mask[:, None]  # shape (nrows, 450)
        mask2d &= has_finite[:, None]
        bkg_bad_pixels[:, 0:450][mask2d] = np.nan

    elif "nrs2" in detector:
        finite_mask = np.isfinite(cal_trace_id_map[:, 1550:])
        has_finite = finite_mask.any(axis=1)
        # flip to find last True via argmax on reversed array
        id_to_mask = (finite_mask.shape[1] - 1) - np.argmax(finite_mask[:, ::-1], axis=1)
        col_idx = np.arange(finite_mask.shape[1])
        mask2d = col_idx[None, :] > id_to_mask[:, None]
        mask2d &= has_finite[:, None]
        bkg_bad_pixels[:, 1550:][mask2d] = np.nan

    # Extend the slices masks to the edge of the detector, because there is still real flux there at the edge of the spectral filter.
    # There is some hard coded stuff here, but hopefully nothing too dangerous.
    # if "nrs1" in detector:
    #     for rowid in range(im.shape[0]):
    #         finite_ids = np.where(np.isfinite(_cal_trace_id_map[rowid, 0:450]))[0]
    #         if len(finite_ids) != 0:
    #             id_to_mask = np.min(finite_ids)
    #             bkg_bad_pixels[rowid, 0:id_to_mask] = np.nan
    # elif "nrs2" in detector:
    #     for rowid in range(im.shape[0]):
    #         finite_ids = np.where(np.isfinite(_cal_trace_id_map[rowid, 1550::]))[0]
    #         if len(finite_ids) != 0:
    #             id_to_mask = np.max(finite_ids)
    #             bkg_bad_pixels[rowid, 1550 + id_to_mask::] = np.nan


    # identify additional bad pixels from sliding median window and sigma clipping
    mad_threshold = 5
    window_size = 50
    new_badpix = np.ones(bkg_bad_pixels.shape)
    for rowid in range(bkg_bad_pixels.shape[0]):
        row_data = im[rowid, :] - generic_filter(im[rowid, :] * bkg_bad_pixels[rowid, :], np.nanmedian, size=window_size)
        row_data_masking = row_data / median_abs_deviation(row_data[np.where(np.isfinite(bkg_bad_pixels[rowid, :]))])
        new_badpix[rowid, np.where((row_data_masking > mad_threshold))[0]] = np.nan
    bkg_bad_pixels *= new_badpix

    # plt.figure()
    # plt.imshow(bkg_bad_pixels,origin="lower")
    # plt.figure()
    # plt.imshow(saturated_dq_rate,origin="lower")

    kernel = np.ones((2*extend_sat+1, 2*extend_sat+2))
    mask = saturated_dq_rate.astype(float)
    mask = correlate(mask, kernel, mode='constant', cval=0.0)
    bkg_bad_pixels[np.where(mask!=0)] = np.nan

    # plt.figure()
    # plt.imshow(mask,origin="lower")
    # plt.figure()
    # plt.imshow(bkg_bad_pixels,origin="lower")
    # plt.show()

    return bkg_bad_pixels

def clean_rate_nirspec_per_file(rate_file, cal_file_dir, clean_dir, N_nodes=40,
                                clean_1f_noise=True,model_charge_transfer=False,
                              utils_dir=None, init_centroid=None,mppool=None,targetname=None,extend_sat=2,
                                verbose=True, use_breadspsf=True, cal_filename=None):
    """
    Remove the 1/f noise  and/or the charge transferfrom rate files of the NIRSpec IFU.
    Inspired by NSClean but different implementation using column-wise splines.
    The cleaned rate.fits files are saved in output_dir.
    An initial reduction of the rate.fits and cal.fits (stage 1 and 2) need to be available before running this function.

    The way it works:

    - subtraction done on rate.fits
    - Use the cal.fits to retrieve the mask of the IFU slices
    - Fit detector columns one at time. I just fit a smooth continuum (using my splines) to the masked detector
    - column, and also masking the region around the star more aggressively I believe
    - subtract the fitted continuum
    - Save new rate.fits

    Parameters
    ----------
    rate_file : string
        Filename of rate file to reduce
    stage2_dir : string
        Directory where the cal.fits files (from the stage 2 pipeline) corresponding to the same input rate files can be found.
        The function will
    output_dir : string
        Directory path for where to put the output files
    N_nodes : integer
        Number of spline nodes to use for calculating the charge transfer. Default is 40.
    model_charge_transfer : boolean
        Model the charge transfer originating from the saturated pixels. Default is False.
    utils_dir : string
        Directory where the BREADS utils files will be loaded/saved.
    init_centroid : tuple
        (ra, dec) in arcseconds as a best rough guess of the coordinate of the central star.

    Returns
    -------
    new_rate_file : string
        Filename of the new rate file with the 1/f noise and optionally charge transfer cleaned.

    """
    basename = os.path.basename(rate_file)

    # Look for the cal file corresponding to the rate file being processed.
    # We will use the information stored in the cal file later: eg the mask of science slices or the wcs header.
    # cal_filename can be given instead (e.g. for a leakcal exposure, the cal file of its science exposure: same
    # pointing, same slice geometry on the detector).
    if cal_filename is None:
        cal_filename = os.path.join(cal_file_dir, basename.replace("_rate.fits", "_cal.fits"))
    if len(glob(cal_filename)) == 0:
        raise Exception("Could not find the corresponding cal file. Please run stage 2 without cleaning first.")

    # Get data. Read rate.fits file
    hdul = fits.open(rate_file)
    priheader = hdul[0].header
    im = hdul["SCI"].data
    new_rate_im = copy(im)
    noise = hdul["ERR"].data
    rn_noise = np.sqrt(hdul["VAR_RNOISE"].data)
    poisson_noise = np.sqrt(hdul["VAR_POISSON"].data)
    dq_rate = hdul["DQ"].data
    ny, nx = im.shape

    rate_dataobj = JWSTNirspec_cal(cal_filename, utils_dir=utils_dir)
    preproc_task_list = [["compute_coordinates_arrays", {'targname': targetname}, True, True]]
    rate_dataobj.run_preproc_list(preproc_task_list=preproc_task_list)
    cal_trace_id_map = rate_dataobj.trace_id_map
    # cal_im = copy(rate_dataobj.data)
    rate_dataobj.data = copy(im)
    rate_dataobj.noise = noise

    bkg_bad_pixels = _get_bkg_bad_pixels(rate_dataobj, cal_trace_id_map, dq_rate,rn_noise,poisson_noise, extend_sat=extend_sat)
    # _tmp = os.path.join(rate_dataobj.utils_dir,os.path.basename(rate_dataobj.filename)+"_bad_pixels_tmp.npy")
    # if not os.path.exists(_tmp):
    #     bkg_bad_pixels = _get_bkg_bad_pixels(rate_dataobj,cal_trace_id_map, dq_rate,extend_sat=extend_sat)
    #     np.save(_tmp,bkg_bad_pixels)
    # else:
    #     bkg_bad_pixels = np.load(_tmp)

    priheader.add_history('Processed with BREADS (https://github.com/jruffio/breads)')

    if model_charge_transfer:
        if verbose:
            print("Modeling and subtracting charge transfer from saturated pixels...")
        # use_breadspsf: True for the default BreadsPSF of $BREADS_DATA/BreadsPSF, or a BreadsPSF file name (see fitpsf)
        charge_transfer_model = fit_charge_transfer_nirspec(rate_dataobj,bkg_bad_pixels,rn_noise,poisson_noise,targetname=targetname,mppool=mppool,
                                                            use_stpsf=False,use_breadspsf=use_breadspsf,init_centroid=init_centroid)
        priheader.add_history('Subtracted charge transfer')

        new_rate_im -= charge_transfer_model

    # plt.figure()
    # plt.imshow(charge_transfer_model)
    # plt.figure()
    # plt.imshow(new_rate_im)
    # plt.show()
    if clean_1f_noise:
        if verbose:
            print("Modeling and subtracting 1/f noise...")
        model_1f_noise = fit_1f_noise_nirspec(new_rate_im,noise,bkg_bad_pixels,N_nodes,mppool=mppool)
        priheader.add_history('Applied 1/f noise subtraction using column-wise spline')

        new_rate_im -= model_1f_noise

    # add breads processing stamps in the fits header
    priheader['BREDDATE'] = (datetime.date.today().isoformat(), 'Date of BREADS processing')
    breads_commit = get_breads_commit()
    priheader['BREDCOMI'] = (breads_commit[:40], 'BREADS git commit hash')

    # Save cleaned file
    hdul[0].header = priheader
    hdul["SCI"].data = new_rate_im
    new_rate_file = os.path.join(clean_dir, os.path.basename(rate_file))
    hdul.writeto(new_rate_file, overwrite=True)
    hdul.close()

    return new_rate_file

def clean_rate_nirspec(rate_files, stage2_dir, output_dir, N_nodes=40, clean_1f_noise=True,model_charge_transfer=False,
                    utils_dir=None, init_centroid=None, overwrite=False, save_plots=True,targetname=None, mppool=None,
                       extend_sat=2, use_breadspsf=True, cal_files=None):
    """
    Remove the 1/f noise and optionally the charge transfer from rate files. The cleaned rate.fits files are saved in output_dir.
    An initial reduction of the rate.fits and cal.fits (stage 1 and 2) need to be available before running this function.


    Parameters
    ----------
    rate_files : list of strings
        Filenames of rate files to reduce
    stage2_dir : string
        Directory where the cal.fits files (from the stage 2 pipeline) corresponding to the same input rate files can be found.
        The function will
    output_dir : string
        Directory path for where to put the output files
    N_nodes : integer
        Number of spline nodes to use for calculating the charge transfer. Default is 40.
    model_charge_transfer : boolean
        Model the charge transfer originating from the saturated pixels. Default is False.
    utils_dir : string
        Directory where the BREADS utils files will be loaded/saved.
    init_centroid : tuple
        (ra, dec) in arcseconds as a best rough guess of the coordinate of the central star.
    overwrite : bool
        Re-reduce and overwrite outputs whether they existed already. If the processed files already exists, it returns the file list of those.
        Default is to SKIP re-reducing anything already reduced.
    save_plots : bool
        Whether to save the plots of the cleaned up rate files. Default is True.
    use_breadspsf : bool or str
        PSF of the charge transfer model: True (default) for the default BreadsPSF of $BREADS_DATA/BreadsPSF, or a
        BreadsPSF file name (a full path is used as is; see fitpsf). Only used with model_charge_transfer=True.
    cal_files : dict or None
        Optional {rate file: cal file} giving the cal file to use (slice footprint, coordinates) for some rate files,
        instead of the cal file of the same name in stage2_dir (e.g. leakcal exposures, which have no cal file, use
        the cal file of their science exposure). Default None.


    Returns
    -------
    cleaned_rate_files : list of strings
        Filenames of cleaned rate files.

    """
    # We need to check that the desired output directories exist, and if not create them
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(utils_dir, exist_ok=True)

    # Start a timer to keep track of runtime
    time0 = time.perf_counter()

    # will store the filename of the cleaned up rate fits files.
    cleaned_rate_files = []
    N_files_processed = 0
    for fid, rate_file in enumerate(rate_files):
        print(f"Noise Clean: Processing file {fid + 1} of {len(rate_files)}: {os.path.basename(rate_file)}")

        # output filepath of the cleaner rate fits
        outname = os.path.join(output_dir, os.path.basename(rate_file))
        cleaned_rate_files.append(outname)
        # skip if already processed
        if os.path.exists(outname) and not overwrite:
            print(f"\tOutput file {os.path.basename(outname)} already exists in the cleaned output directory; skipping {os.path.basename(rate_file)}.")
            continue

        N_files_processed += 1
        clean_rate_nirspec_per_file(rate_file, stage2_dir, output_dir,N_nodes=N_nodes,
                                  clean_1f_noise=clean_1f_noise,model_charge_transfer=model_charge_transfer, utils_dir=utils_dir,
                                  init_centroid=init_centroid,targetname=targetname, mppool=mppool,extend_sat=extend_sat,
                                  use_breadspsf=use_breadspsf,
                                  cal_filename=None if cal_files is None else cal_files.get(rate_file))
        # Print out the time benchmark
        time1 = time.perf_counter()
        print(f"\tNoise Clean Runtime so far: {time1 - time0:0.4f} seconds\n")
    time1 = time.perf_counter()
    print(f"Noise Clean Total Runtime: {time1 - time0:0.4f} seconds")

    if save_plots and N_files_processed > 0:
        breads.jwst_tools.plotting.plot_2d_image_sets_side_by_side(rate_files, cleaned_rate_files,
                                                                   output_dir=output_dir,
                                                                   suptitle="Noise Cleaning results. Left = Before, Right = After.",
                                                                   plot_label='noiseclean')

    return cleaned_rate_files


###########################################################################
#  Function for centroid calibration

def recenter_coordinates_of_sequence_nirspec(cal_files, utils_dir,combined_contnorm_spec_filename,fitpsf_filename,
                                             init_centroid=None,
                                             wv_sampling=None,
                                             mask_charge_transfer_radius=None,ra_dec_point_sources=None,
                                             IWA_init=None, OWA_init=None, frac_init_bandpass=0.005,
                                             IWA=0.0, OWA=0.5,
                                             mppool=None,
                                             overwrite=False,
                                             targetname=None,
                                             save_pickle=False,
                                             load_pickle=False,
                                             stis_spectrum=None,
                                             use_stpsf = True,
                                             use_breadspsf = None,
                                             poly_deg_coords = 2,
                                           wv_min = None, wv_max = None,
                                             coords_filename=None, coords_filename_filter=None,
                                             centroid_per_frame=True,
                                             ifu_coords=False,
                                             ifu_x_min=None, ifu_x_max=None, ifu_y_min=None, ifu_y_max=None,
                                             slice_id=None, slice_distortion=None):
    """
    Fit the centroid and flux of the star with a PSF model (STPSF or BreadsPSF) on all the cal files of a sequence
    together (e.g. the dithers), as a polynomial in wavelength. Saves the fit and the polynomial coefficients of the
    centroid (_poly_centroid_ text file) and of the flux calibration (_poly_fluxcal_ text file).

    The coordinates can first be recentered with existing centroid calibrations, with the same options as
    compute_3dsplines (by default, no recentering):

    coords_filename : str or None
        Centroid calibration (a _poly_centroid_ text file) applied to the combined sequence.
    coords_filename_filter : str or None
        End of the centroid calibration file names, which replaces ".fits" in the cal file names (e.g.
        "_fitspsf_breadspsf_poly_centroid_IWA0.00_OWA0.50.txt", from recenter_coordinates_per_frame_nirspec).
        With centroid_per_frame=True, each cal file gets its own calibration (<cal file><filter> in utils_dir);
        with centroid_per_frame=False, the combined sequence gets the calibration named after the sequence
        (e.g. jw01128009001_03108_nrs1<filter>). Ignored if coords_filename is given.
    centroid_per_frame : bool
        See coords_filename_filter.
    With a recentering, the fitted centroid is the residual offset from the recentered coordinates.

    ifu_coords : bool
        If True, the coordinates of each cal file are converted to IFU coordinates (x across the slices, y along them,
        set_coords2ifu) right after its preprocessing, before any centroid correction: the centroid corrections
        (coords_filename, coords_filename_filter) must then be in IFU coordinates too, and the fitted centroids and
        polynomials are in IFU coordinates. Default False (sky coordinates, as before).
    ifu_x_min, ifu_x_max, ifu_y_min, ifu_y_max : float or None
        Rectangular mask in IFU coordinates passed to fitpsf (only the pixels inside are fitted). Default: none.
    slice_id : int or None
        If given, only the pixels of this IFU slice (trace id of the cal files, 0 to 29) are fitted: the other pixels
        are flagged as bad pixels after the combination of the files (trace_id_map interpolated with the data, see
        jwst_IFUs.regwvs_trace_id_map). Give a fitpsf_filename
        specific to the slice; the 2D preview (html) is also saved with the slice in its name.
    slice_distortion : None, True, str or dict
        Correction of the NIRSpec slice distortion (JWSTNirspec_cal.apply_slice_distortion). None (default): no
        correction. True: the default file of the grating and detector in $BREADS_DATA/NIRSpec_slice_distortion.
        A file name, or a dict {"nrs1": file, "nrs2": file}: that file. It is applied to each cal file right after
        run_preproc_list, before any centroid correction, mask or fit, as the recentering is: the cached
        preprocessing products always hold uncorrected coordinates.

    Returns
    -------
    poly_centroid_filename, poly_fluxcal_filename
    """
    poly_centroid_filename = fitpsf_filename.replace(".fits", "_poly_centroid_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
    poly_fluxcal_filename = fitpsf_filename.replace(".fits", "_poly_fluxcal_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
    if overwrite or len(glob(poly_centroid_filename)) == 0:

        if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
            use_stpsf = False

        if IWA_init is None:
            IWA_init = IWA
        if OWA_init is None:
            OWA_init = OWA

        if not os.path.exists(utils_dir):
            os.makedirs(utils_dir)

        if init_centroid is None:
            _tmp_centroid = np.array([0,0])
        else:
            _tmp_centroid = np.array(init_centroid)


        grating = fits.getheader(cal_files[0])['GRATING'].strip()
        detector = fits.getheader(cal_files[0])['DETECTOR'].strip().lower()

        if wv_sampling is None:
            wv_sampling = default.wv_sampling_dict[grating][detector]

        splitbasename = os.path.basename(cal_files[0]).split("_")
        pickle_filename = os.path.join(utils_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[3] + "_regwvs" + ".pkl")
        recenter_per_frame = coords_filename is None and coords_filename_filter is not None and centroid_per_frame
        if recenter_per_frame:
            pickle_filename = pickle_filename.replace(".pkl", "_recentered_per_frame.pkl")
        if ifu_coords:
            pickle_filename = pickle_filename.replace(".pkl", "_ifu.pkl")
        if slice_distortion:
            pickle_filename = pickle_filename.replace(".pkl", "_slicedist.pkl")

        if load_pickle and len(glob(pickle_filename)) >= 1:
            regwvs_combdataobj = JWSTNirspec_multiple_cals.load(pickle_filename)
        else:
            preproc_task_list = [
                ["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}, True, True],
                ["compute_coordinates_arrays", {'targname': targetname}, True, True],
                ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool,
                                             "combined_contnorm_filename": combined_contnorm_spec_filename}, True, True],
                ["compute_interpdata_regwvs", {"wv_sampling": wv_sampling}, True, True]]
            dataobj_list = []
            for filename in cal_files:
                dataobj = JWSTNirspec_cal(filename, utils_dir=utils_dir)
                dataobj.run_preproc_list(preproc_task_list=preproc_task_list)
                # slice distortion (optional), on the preprocessed (cached, uncorrected) coordinates
                if slice_distortion:
                    dataobj.apply_slice_distortion(distortion_filename=slice_distortion)
                # IFU coordinates (optional), before the centroid corrections, which are then in IFU coordinates too
                if ifu_coords:
                    dataobj.set_coords2ifu()

                # Recentering of each cal file with its own centroid calibration (optional)
                if recenter_per_frame:
                    _coords_filename = glob(os.path.join(utils_dir, os.path.basename(filename).replace(".fits", coords_filename_filter)))[0]
                    dataobj.apply_coords_offset(coords_filename=_coords_filename)

                # Applying some rough coordinate correction before applying the masks
                if mask_charge_transfer_radius is not None or ra_dec_point_sources is not None:
                    dataobj.apply_coords_offset(_tmp_centroid)

                # Do some masking
                if mask_charge_transfer_radius is not None:
                    dataobj.compute_charge_bleeding_mask(threshold2mask=mask_charge_transfer_radius)
                # mask planets before computing the star spectrum
                if ra_dec_point_sources is not None:
                    for ra_pl, dec_pl in ra_dec_point_sources:
                        where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], 0.16)
                        dataobj.bad_pixels[where_pl] = np.nan

                # undoing the rough coordinate correction because we don't want this to bias the centroid later
                if mask_charge_transfer_radius is not None or ra_dec_point_sources is not None:
                    dataobj.apply_coords_offset(-_tmp_centroid)

                dataobj_list.append(dataobj)

            # combined data object
            regwvs_combdataobj = JWSTNirspec_multiple_cals(dataobj_list)
            if slice_id is None:  # with a slice, the preview is made after the selection of the slice (below)
                regwvs_combdataobj.plot_2D_point_cloud_html(save_plot=True, overlay_pointcloud=False)
            if save_pickle:
                regwvs_combdataobj.save(filename=pickle_filename)  # the name that load_pickle reads

        # Recentering of the combined sequence with one centroid calibration (optional)
        if coords_filename is not None:
            regwvs_combdataobj.apply_coords_offset(coords_filename=coords_filename)
        elif coords_filename_filter is not None and not centroid_per_frame:
            _coords_filename = glob(os.path.join(utils_dir, os.path.basename(regwvs_combdataobj.filename).replace(".fits", coords_filename_filter)))[0]
            regwvs_combdataobj.apply_coords_offset(coords_filename=_coords_filename)

        # Only one slice (optional): the pixels of the other slices are flagged as bad pixels. The trace ids of the
        # combined object continue from one file to the next (+ N_traces per file), hence the modulo.
        if slice_id is not None:
            if np.shape(regwvs_combdataobj.trace_id_map) != np.shape(regwvs_combdataobj.data):
                raise ValueError(f"The trace id map {np.shape(regwvs_combdataobj.trace_id_map)} does not match the "
                                 f"interpolated data {np.shape(regwvs_combdataobj.data)}: recompute the interpolation "
                                 f"(_regwvs.fits files and pickle {pickle_filename} made before it was interpolated).")
            with np.errstate(invalid="ignore"):
                slice_id_map = np.mod(regwvs_combdataobj.trace_id_map, regwvs_combdataobj.N_traces)
            regwvs_combdataobj.bad_pixels = np.array(regwvs_combdataobj.bad_pixels, dtype=float)
            regwvs_combdataobj.bad_pixels[slice_id_map != slice_id] = np.nan
            regwvs_combdataobj.filename = regwvs_combdataobj.filename.replace(".fits", "_slice{0:02d}.fits".format(slice_id))
            regwvs_combdataobj.plot_2D_point_cloud_html(save_plot=True, overlay_pointcloud=False)

        # Derive the first guess centrois from a narrow wavelength region
        if init_centroid is None:
            bandpass = regwvs_combdataobj.wv_sampling[-1] - regwvs_combdataobj.wv_sampling[0]
            midwv = (regwvs_combdataobj.wv_sampling[-1] + regwvs_combdataobj.wv_sampling[0]) / 2.0
            debug_wv_range = [midwv - frac_init_bandpass * bandpass, midwv + frac_init_bandpass * bandpass]
            bestfit_paras, _, _, _ = fitpsf(regwvs_combdataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                            IWA=IWA_init, OWA=OWA_init, out_filename=None,
                                            overwrite=False, mppool=mppool, debug_wv_range=debug_wv_range,
                                            poly_deg_coords=0,
                                            ifu_x_min=ifu_x_min, ifu_x_max=ifu_x_max,
                                            ifu_y_min=ifu_y_min, ifu_y_max=ifu_y_max)
            init_centroid = (np.nanmedian(bestfit_paras[0, :, 2]), np.nanmedian(bestfit_paras[0, :, 3]))

        ######
        # Fit the whole wavelength range
        bestfit_paras, data, bestfit_model, residuals = fitpsf(regwvs_combdataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                                               init_centroid=init_centroid,
                                                               IWA=IWA, OWA=OWA, out_filename=fitpsf_filename,
                                                               overwrite=overwrite, mppool=mppool, debug_wv_range=None,
                                                               stis_spectrum=stis_spectrum, poly_deg_coords=poly_deg_coords,
                                                                   wv_min = wv_min, wv_max = wv_max,
                                                               ifu_x_min=ifu_x_min, ifu_x_max=ifu_x_max,
                                                               ifu_y_min=ifu_y_min, ifu_y_max=ifu_y_max)
    return poly_centroid_filename,poly_fluxcal_filename


def _fit_centroid_poly_clipped(wavelengths, centroids, poly_deg):
    """
    Polynomial in wavelength fitted to centroids, then refitted without the points more than 10 times the median
    absolute deviation away from the first fit (same as analyze_fitpsf_results in breads.jwst_tools.fitpsf).
    """
    finite = np.isfinite(centroids)
    _w = wavelengths[finite]
    _c = centroids[finite]
    poly_p = np.polyfit(_w, _c, deg=poly_deg)
    res = _c - np.polyval(poly_p, _w)
    within_thresh = np.where(np.abs(res) < 10 * median_abs_deviation(res))
    return np.polyfit(_w[within_thresh], _c[within_thresh], deg=poly_deg)


def fit_joint_centroid_poly(fitpsf_filename_nrs1, fitpsf_filename_nrs2, out_filenames, poly_deg=6,
                            outer_edge_fraction=0.05, inner_edge_fraction=0.1, plot_filename=None):
    """
    Fit one centroid correction (a polynomial in wavelength for x and for y) to the PSF fits of nrs1 and nrs2 together,
    and save it in the format of the _poly_centroid_ files of fitpsf, for every file in out_filenames.

    Why: the centroid correction is a polynomial in absolute wavelength (micron) that apply_coords_offset subtracts from
    the coordinates, so the same polynomial applies to both detectors. Fitting it to both detectors at once makes the
    correction of an exposure continuous between the detectors (e.g. a constant, poly_deg=0, for both).

    The centroids versus wavelength are read from the fitpsf outputs (BESTPARA, mean over the sectors, x = index 2,
    y = index 3), on the wavelength sampling default.wv_sampling_dict[grating][detector]. Each detector's band is
    masked over outer_edge_fraction at its outer edge (blue end of nrs1, red end of nrs2) and inner_edge_fraction at its
    inner edge (red end of nrs1, blue end of nrs2), where the centroids are less reliable. The fit is that of
    analyze_fitpsf_results (np.polyfit, refit without the 10 x MAD outliers).

    Parameters
    ----------
    fitpsf_filename_nrs1, fitpsf_filename_nrs2 : str
        fitpsf output files (e.g. <cal>_fitspsf_breadspsf<suffix>.fits) of the same exposure, or of the same sequence.
    out_filenames : list of str
        Text files written with the coefficients ([poly_p_x, poly_p_y], as np.savetxt in analyze_fitpsf_results),
        e.g. one per cal file of both detectors, named for coords_filename_filter (compute_3dsplines,
        recenter_coordinates_of_sequence_nirspec, ...).
    poly_deg : int
        Degree of the polynomials.
    outer_edge_fraction, inner_edge_fraction : float
        Fractions of each detector's band masked at its outer and inner edges.
    plot_filename : str or None
        If given, save a plot of the centroids and of the fit.

    Returns
    -------
    poly_p_x, poly_p_y : arrays
        Polynomial coefficients (np.polyval convention).
    """
    wavelengths = []
    centroids_x = []
    centroids_y = []
    plot_data = []
    for detector, fitpsf_filename in [("nrs1", fitpsf_filename_nrs1), ("nrs2", fitpsf_filename_nrs2)]:
        with fits.open(fitpsf_filename) as hdulist:
            grating = hdulist[0].header["GRATING"].strip()
            file_detector = hdulist[0].header["DETECTOR"].strip().lower()
            bestfit_paras = hdulist["BESTPARA"].data
        if file_detector != detector:
            raise ValueError(f"{fitpsf_filename} is a {file_detector} file, expected {detector}.")
        mean_paras = np.nanmean(bestfit_paras, axis=0)
        wv = default.wv_sampling_dict[grating][detector]
        if len(wv) != mean_paras.shape[0]:
            raise ValueError(f"{fitpsf_filename}: {mean_paras.shape[0]} wavelengths, but the default wavelength "
                             f"sampling of {grating} {detector} has {len(wv)}.")
        if detector == "nrs1":
            blue_fraction, red_fraction = outer_edge_fraction, inner_edge_fraction
        else:
            blue_fraction, red_fraction = inner_edge_fraction, outer_edge_fraction
        bandpass = wv[-1] - wv[0]
        inside = (wv > wv[0] + blue_fraction * bandpass) & (wv < wv[-1] - red_fraction * bandpass)
        wavelengths.append(wv[inside])
        centroids_x.append(mean_paras[inside, 2])
        centroids_y.append(mean_paras[inside, 3])
        plot_data.append((wv, mean_paras[:, 2], mean_paras[:, 3], inside))
    wavelengths = np.concatenate(wavelengths)
    poly_p_x = _fit_centroid_poly_clipped(wavelengths, np.concatenate(centroids_x), poly_deg)
    poly_p_y = _fit_centroid_poly_clipped(wavelengths, np.concatenate(centroids_y), poly_deg)

    for out_filename in out_filenames:
        np.savetxt(out_filename, [poly_p_x, poly_p_y], delimiter=' ')

    if plot_filename is not None:
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        for k, poly_p in [(1, poly_p_x), (2, poly_p_y)]:
            ax = axes[k - 1]
            for wv, cx, cy, inside in plot_data:
                c = [cx, cy][k - 1]
                ax.plot(wv[inside], c[inside], ".", markersize=1, color="tab:blue")
                ax.plot(wv[~inside], c[~inside], ".", markersize=1, color="lightgray")
                ax.plot(wv, np.polyval(poly_p, wv), color="tab:orange")
            ax.set_ylabel(["x", "y"][k - 1] + " centroid (arcsec)")
            good = np.concatenate([[cx, cy][k - 1][inside] for wv, cx, cy, inside in plot_data])
            lo, hi = np.nanpercentile(good, 1), np.nanpercentile(good, 99)
            ax.set_ylim(lo - 0.5 * (hi - lo), hi + 0.5 * (hi - lo))
        axes[0].set_title(f"Joint centroid polynomial (degree {poly_deg}): {os.path.basename(fitpsf_filename_nrs1)} + nrs2")
        axes[1].set_xlabel("wavelength (micron)")
        plt.tight_layout()
        plt.savefig(plot_filename, dpi=150)
        plt.close(fig)

    return poly_p_x, poly_p_y


def recenter_coordinates_per_frame_nirspec(cal_files, utils_dir,combined_contnorm_spec_filename,fitpsf_filename_perframe_suffix,
                                           init_centroid=None,
                                             wv_sampling=None,
                                             mask_charge_transfer_radius=None,ra_dec_point_sources=None,
                                             IWA_init=None, OWA_init=None, frac_init_bandpass=0.005,
                                             IWA=0.0, OWA=0.5,
                                             mppool=None,
                                             overwrite=False,
                                             targetname=None,
                                             stis_spectrum=None,
                                             use_stpsf = True,
                                             use_breadspsf = None,
                                             poly_deg_coords = 2,
                                           plot_combined = True,
                                           wv_min = None, wv_max = None,
                                           coords_filename=None, coords_filename_filter=None,
                                           centroid_per_frame=True,
                                           ifu_coords=False,
                                           ifu_x_min=None, ifu_x_max=None, ifu_y_min=None, ifu_y_max=None,
                                           slice_distortion=None):
    """
    Fit the centroid and flux of the star with a PSF model (STPSF or BreadsPSF) on each cal file on its own, as a
    polynomial in wavelength (one _poly_centroid_ and one _poly_fluxcal_ text file per cal file).

    The coordinates of each cal file can first be recentered with existing centroid calibrations, with the same
    options as compute_3dsplines (by default, no recentering):
        coords_filename : str or None
            Centroid calibration (a _poly_centroid_ text file) applied to every cal file.
        coords_filename_filter : str or None
            End of the centroid calibration file names, which replaces ".fits" in the file names. With
            centroid_per_frame=True, each cal file gets its own calibration (<cal file><filter> in utils_dir); with
            centroid_per_frame=False, every cal file gets the calibration of the sequence (e.g.
            jw01128009001_03108_nrs1<filter>, from recenter_coordinates_of_sequence_nirspec). Ignored if
            coords_filename is given.
        centroid_per_frame : bool
            See coords_filename_filter.
    With a recentering, the fitted centroid is the residual offset from the recentered coordinates.

    ifu_coords : bool
        If True, the coordinates of each cal file are converted to IFU coordinates (set_coords2ifu) right after its
        preprocessing, before any centroid correction (which must then be in IFU coordinates too); the fitted centroids
        and polynomials are then in IFU coordinates. Default False (sky coordinates).
    ifu_x_min, ifu_x_max, ifu_y_min, ifu_y_max : float or None
        Rectangular mask in IFU coordinates passed to fitpsf (only the pixels inside are fitted). Default: none.

        cal_files:
        utils_dir:
        combined_contnorm_spec_filename:
        fitpsf_filename_perframe_suffix:
        init_centroid:
        wv_sampling:
        mask_charge_transfer_radius:
        ra_dec_point_sources:
        IWA_init:
        OWA_init:
        frac_init_bandpass:
        IWA:
        OWA:
        mppool:
        overwrite:
        targetname:
        stis_spectrum:
        use_stpsf:
        use_breadspsf:
        poly_deg_coords:
        plot_combined:
        wv_min : float
            Don't include wavelength less than wv_min in the fit. If None, default is 10% of the bandpass mask on the edges.
        wv_max : float
            Don't include wavelength greater than wv_max in the fit. If None, default is 10% of the bandpass mask on the edges.
        slice_distortion : None, True, str or dict
            Correction of the NIRSpec slice distortion (JWSTNirspec_cal.apply_slice_distortion). None (default): no
            correction. True: the default file of the grating and detector in $BREADS_DATA/NIRSpec_slice_distortion.
            A file name, or a dict {"nrs1": file, "nrs2": file}: that file. It is applied to each cal file right after
            run_preproc_list, before any centroid correction, mask or fit, as the recentering is: the cached
            preprocessing products always hold uncorrected coordinates.
    """

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)

    # use_breadspsf can be True (default BreadsPSF file) or a BreadsPSF file name; only False/None keep STPSF
    if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
        use_stpsf = False

    if IWA_init is None:
        IWA_init = IWA
    if OWA_init is None:
        OWA_init = OWA

    grating = fits.getheader(cal_files[0])['GRATING'].strip()
    detector = fits.getheader(cal_files[0])['DETECTOR'].strip().lower()

    if wv_sampling is None:
        wv_sampling = default.wv_sampling_dict[grating][detector]

    # Define a series of processing tasks to be performed on each input file.
    # coords_filename = glob(fitpsf_filename.replace(".fits","_poly_centroid*.txt"))[0]
    preproc_task_list = [["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}],
                         ["compute_coordinates_arrays", {'targname': targetname}],
                         ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": None,
                                                      "combined_contnorm_filename": combined_contnorm_spec_filename}],
                         ["compute_interpdata_regwvs", {"wv_sampling": wv_sampling}]]

    N_files_to_be_processed = 0
    for filename in cal_files:
        fitpsf_filename_perframe = os.path.join(utils_dir, os.path.basename(filename).replace(".fits",fitpsf_filename_perframe_suffix + ".fits"))
        poly_centroid_filename = fitpsf_filename_perframe.replace(".fits", "_poly_centroid_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        poly_fluxcal_filename = fitpsf_filename_perframe.replace(".fits", "_poly_fluxcal_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        if overwrite or len(glob(poly_centroid_filename)) == 0:
            N_files_to_be_processed +=1
    if N_files_to_be_processed == 0:
        return

    if plot_combined:
        fig = plt.figure(figsize=(12, 10))
        fontsize = 12
        # gs = gridspec.GridSpec(8, 1, height_ratios=[1, 0.5, 0.3, 1, 0.5, 0.3, 1, 0.5], width_ratios=[1])
        gs = gridspec.GridSpec(5, 1, height_ratios=[1, 0.3, 1, 0.3, 1], width_ratios=[1])
        gs.update(left=0.1, right=0.95, bottom=0.07, top=0.95, wspace=0.0, hspace=0.0)
        ax1 = plt.subplot(gs[0, 0])
        if stis_spectrum is not None:
            stis_table = Table(fits.getdata(stis_spectrum, 1))
            stis_wvs = (np.array(stis_table["WAVELENGTH"]) * u.Angstrom).to(u.um).value  # angstroms -> mum
            stis_spec = np.array(
                stis_table["FLUX"]) * u.erg / u.s / u.cm ** 2 / u.Angstrom  # erg s-1 cm-2 A-1
            stis_spec = stis_spec.to(u.W * u.m ** -2 / u.um)
            stis_spec_Fnu = stis_spec * (stis_wvs * u.um) ** 2 / const.c  # from Flambda back to Fnu
            stis_spec_Fnu = stis_spec_Fnu.to(u.MJy).value
            plt.plot(stis_wvs, stis_spec_Fnu, linestyle=":", color="black", label="CALSPEC", linewidth=2)

    for filename in cal_files:
        fitpsf_filename_perframe = os.path.join(utils_dir, os.path.basename(filename).replace(".fits",fitpsf_filename_perframe_suffix + ".fits"))
        poly_centroid_filename = fitpsf_filename_perframe.replace(".fits", "_poly_centroid_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        poly_fluxcal_filename = fitpsf_filename_perframe.replace(".fits", "_poly_fluxcal_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        if overwrite or len(glob(poly_centroid_filename)) == 0:
            dataobj = JWSTNirspec_cal(filename, utils_dir=utils_dir)
            dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)
            # slice distortion (optional), on the preprocessed (cached, uncorrected) coordinates
            if slice_distortion:
                dataobj.apply_slice_distortion(distortion_filename=slice_distortion)
            # IFU coordinates (optional), before the centroid corrections, which are then in IFU coordinates too
            if ifu_coords:
                dataobj.set_coords2ifu()

            # Recentering with an existing centroid calibration (optional)
            if coords_filename is not None:
                dataobj.apply_coords_offset(coords_filename=coords_filename)
            elif coords_filename_filter is not None:
                if centroid_per_frame:
                    _basename = os.path.basename(filename)
                else:
                    _split = os.path.basename(filename).split("_")
                    _basename = _split[0] + "_" + _split[1] + "_" + _split[3] + ".fits"
                _coords_filename = glob(os.path.join(utils_dir, _basename.replace(".fits", coords_filename_filter)))[0]
                dataobj.apply_coords_offset(coords_filename=_coords_filename)

            if init_centroid is None:
                # Derive the first guess centrois from a narrow wavelength region
                bandpass = dataobj.wv_sampling[-1] - dataobj.wv_sampling[0]
                midwv = (dataobj.wv_sampling[-1] + dataobj.wv_sampling[0]) / 2.0
                debug_wv_range = [midwv - frac_init_bandpass * bandpass, midwv + frac_init_bandpass * bandpass]
                bestfit_paras, _, _, _ = fitpsf(dataobj,use_stpsf=use_stpsf, use_breadspsf=use_breadspsf,
                                                IWA=IWA_init, OWA=OWA_init, out_filename=None,
                                                overwrite=True, mppool=mppool, debug_wv_range=debug_wv_range,
                                                poly_deg_coords=0,
                                                ifu_x_min=ifu_x_min, ifu_x_max=ifu_x_max,
                                                ifu_y_min=ifu_y_min, ifu_y_max=ifu_y_max)
                _init_centroid = np.array([np.nanmedian(bestfit_paras[0, :, 2]), np.nanmedian(bestfit_paras[0, :, 3])])
            else:
                _init_centroid=  np.array(init_centroid)

            # Applying some rough coordinate correction before applying the masks
            if mask_charge_transfer_radius is not None or ra_dec_point_sources is not None:
                dataobj.apply_coords_offset(_init_centroid)

            # Do some masking
            if mask_charge_transfer_radius is not None:
                dataobj.compute_charge_bleeding_mask(threshold2mask=mask_charge_transfer_radius)
            # mask planets before computing the star spectrum
            if ra_dec_point_sources is not None:
                for ra_pl, dec_pl in ra_dec_point_sources:
                    where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], 0.16)
                    dataobj.bad_pixels[where_pl] = np.nan

            # undoing the rough coordinate correction because we don't want this to bias the centroid later
            if mask_charge_transfer_radius is not None or ra_dec_point_sources is not None:
                dataobj.apply_coords_offset(-_init_centroid)
            ######
            # Fit the whole wavelength range
            bestfit_paras, data, bestfit_model, residuals = fitpsf(dataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                                                   init_centroid=_init_centroid,
                                                                   IWA=IWA, OWA=OWA, out_filename=fitpsf_filename_perframe,
                                                                   overwrite=overwrite, mppool=mppool, debug_wv_range=None,
                                                                   stis_spectrum=stis_spectrum,
                                                                   poly_deg_coords=poly_deg_coords,
                                                                   wv_min = wv_min, wv_max = wv_max,
                                                                   ifu_x_min=ifu_x_min, ifu_x_max=ifu_x_max,
                                                                   ifu_y_min=ifu_y_min, ifu_y_max=ifu_y_max)

            if plot_combined:
                _med_bestfit_paras = np.nanmean(bestfit_paras, axis=0)

                plt.figure(fig.number)
                ax1 = plt.subplot(gs[0, 0])
                plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 1], linestyle="--",
                         label=os.path.basename(filename).replace(".fits", ""), linewidth=1)
                plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
                plt.ylim([np.nanmin(_med_bestfit_paras[:, 1]) * 0.8, np.nanmax(_med_bestfit_paras[:, 1]) * 1.2])
                plt.legend(loc="upper right")
                plt.ylabel("Flux density (MJy)", fontsize=fontsize)
                plt.xlabel(r"Wavelength ($\mu$m)", fontsize=fontsize)
                plt.gca().tick_params(axis='x', labelsize=fontsize)
                plt.gca().tick_params(axis='y', labelsize=fontsize)
                plt.legend(loc="upper right")

                if "ifu" in dataobj.breads_header['COORDS']:
                    xcoord_label = 'IFU x (arcsec)'
                    ycoord_label = 'IFU y (arcsec)'
                elif "sky" in dataobj.breads_header['COORDS']:
                    xcoord_label = r'$\Delta$RA (arcsec)'
                    ycoord_label = r'$\Delta$Dec (arcsec)'

                ax1 = plt.subplot(gs[2, 0])
                plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 2],
                         label=os.path.basename(filename).replace(".fits", ""))
                plt.legend(loc="upper right")
                plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
                plt.xlabel(r"Wavelength ($\mu$m)", fontsize=fontsize)
                plt.ylabel(xcoord_label, fontsize=fontsize)
                plt.gca().tick_params(axis='x', labelsize=fontsize)
                plt.gca().tick_params(axis='y', labelsize=fontsize)

                ax1 = plt.subplot(gs[4, 0])
                plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 3],
                         label=os.path.basename(filename).replace(".fits", ""))
                plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
                plt.xlabel(r"Wavelength ($\mu$m)", fontsize=fontsize)
                plt.ylabel(ycoord_label, fontsize=fontsize)
                plt.gca().tick_params(axis='x', labelsize=fontsize)
                plt.gca().tick_params(axis='y', labelsize=fontsize)

    if plot_combined:
        splitbasename = os.path.basename(cal_files[0]).split("_")
        out_filename = os.path.join(utils_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[3] + fitpsf_filename_perframe_suffix + "_all_in_one.png")
        plt.savefig(out_filename, dpi=200)
    plt.close('all')


###########################################################################
# Host Star PSF Subtraction


def get_contnorm_spec(dataobj_list, out_filename=None, load_utils=False, spec_R_sampling=None,
                      masking_radius = None, ra_planets=None,dec_planets=None,interpolation=None,save_plots=True):
    """ Combine the continuum normalized stellar spectra of a list of data objects.

    Parameters
    ----------
    dataobj_list : list
        List of data objects
    out_filename: str
        If not None, the combined spectrum will be saved to this file.
        If the file already exists and load_utils is True, the function will try to load the combined spectrum from this file instead of recomputing it.
    load_utils : bool
        Whether to try to load the combined spectrum from out_filename if it exists, instead of recomputing it.
    spec_R_sampling : float or None (optional)
        Spectral resolution to sample the continuum-normalized star spectrum
        If None, the spectral resolution will be set to 4 times the instrumental spectral resolution of the IFU.
    masking_radius : float
        If not None, radius (in arcsec) of the region to mask around each planet defined by ra_planets and dec_planets.
    ra_planets : list
        List of delta right ascension positions relative to the host star (in arcsec).
    dec_planets : list
        List of delta declination positions relative to the host star (in arcsec).
    interpolation : str
        Either "linear" or "spline" interpolation.
    save_plots : bool
        Whether to save a html plot. Default is True. out_filename should be defined.

    Returns
    -------
    new_wavelengths : 1d array
        Wavelength array in micron of the continuum normalized star spectrum.
    combined_fluxes : 1d array
        Flux array of the continuum normalized star spectrum. (without unit)
    combined_errors : 1d array
        Flux errors array of the continuum normalized star spectrum. (without unit)
    combined_star_func : Interp1d
        Interpolation function of the combined continuum normalized star spectrum.

    """
    if interpolation is None:
        interpolation = "linear"

    # Reload the combined spectrum if it already exists and load_utils is True
    if load_utils and len(glob(out_filename)):
        print(len(glob(out_filename)), out_filename)
        with fits.open(out_filename) as hdulist:
            new_wavelengths = hdulist["WAVE"].data
            combined_fluxes = hdulist['COM_FLUXES'].data
            combined_errors = hdulist['COM_ERRORS'].data
    else:
        wvs_list = []
        normalized_im_list = []
        normalized_err_list = []

        spline_to_compare = None
        for dataobj in dataobj_list:

            # Reload the individual continuum normalized spectra from the utils folder
            reload_outputs = dataobj.reload_starspectrum_contnorm()
            if reload_outputs is None:
                raise Exception("Need to run compute_starspectrum_contnorm first. Could not reload continuum normalized data.")
            new_wavelengths, combined_fluxes, combined_errors, spline_cont0, spline_paras0, wv_nodes = reload_outputs
            spline = dataobj.get_spline1d()

            # Checking that all spline nodes (and spline bases) are identical
            if spline_to_compare is None:
                spline_to_compare = spline
            else:
                if (spline.basis != spline_to_compare.basis or spline.n_params != spline_to_compare.n_params
                        or not np.allclose(np.concatenate(spline.nodes_list), np.concatenate(spline_to_compare.nodes_list))):
                    raise Exception("The wv_nodes (or spline basis) of the spline continuum fit are different for different data objects. This should not happen. Please check the compute_starspectrum_contnorm outputs for each data object.")

            # Mask pixels we don't want to use: eg pixels too noisy or pixels below median flux
            spline_cont0[np.where(spline_cont0 / dataobj.noise < 5)] = np.nan
            spline_cont0 = copy(spline_cont0)
            spline_cont0[np.where(spline_cont0 < np.median(spline_cont0))] = np.nan
            spline_cont0[np.where(np.isnan(dataobj.bad_pixels))] = np.nan

            # mask planets if needed
            if ra_planets is not None and dec_planets is not None:
                dra_as_array, ddec_as_array = dataobj.get_sky_coords()
                for pl_ra, pl_dec in zip(ra_planets,dec_planets):
                    dist2pointsource_as = np.sqrt((dra_as_array - pl_ra/1000) ** 2 + (ddec_as_array - pl_dec/1000.) ** 2)
                    where_pl =  np.where(dist2pointsource_as < masking_radius)
                    spline_cont0[where_pl] = np.nan

            # normalize the data
            normalized_im = dataobj.data / spline_cont0
            normalized_err = dataobj.noise / spline_cont0

            wvs_list.extend(dataobj.wavelengths.flatten())
            normalized_im_list.extend(normalized_im.flatten())
            normalized_err_list.extend(normalized_err.flatten())

        if spec_R_sampling is None:
            spec_R_sampling = dataobj.breads_header['STCONTRS']

        if interpolation == "linear":
            new_wavelengths, combined_fluxes, combined_errors = combine_spectrum(np.array(wvs_list),
                                                                                 np.array(normalized_im_list),
                                                                                 np.array(normalized_err_list),
                                                                                 np.nanmedian(wvs_list) / spec_R_sampling)
        elif interpolation == "spline":
            new_wavelengths, combined_fluxes, combined_errors, spl = combine_spectrum_1dspline(np.array(wvs_list),
                                                                                               np.array(normalized_im_list),
                                                                                               np.array(normalized_err_list),
                                                                                               np.nanmedian(wvs_list) / spec_R_sampling,
                                                                                               oversampling=10)


        if out_filename is not None:
            hdulist = fits.HDUList()
            _breads_header = dataobj_list[0].breads_header
            _breads_header["STCONTFN"] = out_filename
            _breads_header['STCONTRS'] = spec_R_sampling
            hdulist.append(fits.PrimaryHDU(header=dataobj_list[0].priheader))
            hdulist.append(fits.ImageHDU(data=new_wavelengths, header=dataobj_list[0].extheader, name="WAVE"))
            hdulist.append(fits.ImageHDU(data=combined_fluxes, name='COM_FLUXES'))
            hdulist.append(fits.ImageHDU(data=combined_errors, name='COM_ERRORS'))
            hdulist.append(spline_to_compare.to_hdu(name='wv_nodes'))
            hdulist.append(fits.ImageHDU(header=_breads_header, name='BREADS'))
            hdulist.writeto(out_filename, overwrite=True)
            hdulist.close()

        if save_plots:
            wl = np.asarray(new_wavelengths)
            fl = np.asarray(combined_fluxes)
            err = np.asarray(combined_errors)

            fig = go.Figure()

            # -- Spectrum envelope ------------------------------------------
            fig.add_trace(
                go.Scatter(
                    x=wl, y=fl,
                    mode="lines",
                    line=dict(color="royalblue", width=1.1),
                    name="Flux",
                    hovertemplate="? = %{x:.4f} µm<br>Flux = %{y:.4f}<extra></extra>",
                )
            )

            # Reference line at continuum = 1
            fig.add_hline(y=1.0, line=dict(color="gray", dash="dash", width=1))

            # -- Layout ------------------------------------------------------------
            fig.update_layout(
                title=dict(text="Continuum-Normalized Spectrum", font=dict(size=16)),
                template="plotly_white",
                legend=dict(orientation="h", yanchor="bottom", y=1.01,
                            xanchor="right", x=1),
                hovermode="x unified",
                height=500,
                margin=dict(l=70, r=30, t=70, b=60),
                xaxis=dict(title="Wavelength (µm)", showgrid=True),
                yaxis=dict(title="Normalized Flux", showgrid=True, zeroline=False),
            )
            fig.write_html(out_filename.replace(".fits",".html"))

    combined_star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False,fill_value=1)
    return new_wavelengths, combined_fluxes, combined_errors, combined_star_func

def _check_requested_spline_basis(saved_spline, wv_nodes, spline_basis, filename):
    """Raise an error if an existing (cached) product was computed with a different 1d spline basis than requested."""
    if saved_spline is None:
        return
    if isinstance(wv_nodes, Spline1D):
        requested_basis = wv_nodes.basis
    elif spline_basis is not None:
        requested_basis = Spline1D([0., 1.], basis=spline_basis).basis
    else:
        requested_basis = "cardinal"
    if saved_spline.basis != requested_basis:
        raise ValueError(f"{filename} already exists and was computed with {saved_spline}, but the '{requested_basis}' "
                         f"basis was requested. Use a different output/utils directory for each spline basis, "
                         f"or set overwrite=True.")


def compute_normalized_stellar_spectrum(cal_files, utils_dir, combined_contnorm_spec_filename,
                                        wv_nodes=None, suffix = None,
                                        coords_offset = None,coords_filename=None,coords_filename_filter=None,centroid_per_frame=False,
                                        mask_charge_transfer_radius=None, mppool=None,
                                        ra_dec_point_sources=None,aper_rad=None,
                                        overwrite=False,targetname=None,
                                        spline3d_prior_filename=None, spline_basis=None, threshold_badpix=10,
                                        slice_distortion=None):
    """

    Parameters
    ----------
    slice_distortion : None, True, str or dict
        Correction of the NIRSpec slice distortion (JWSTNirspec_cal.apply_slice_distortion), applied to the coordinates
        after they are computed and before the centroid correction, as in compute_3dsplines and compute_snr_grid. It
        only matters with a 3D spline prior (spline3d_prior_filename), which is evaluated at the pixel coordinates:
        use the same setting as for the fit of that 3D spline. None (default): no correction. True: the default file
        of the grating and detector in $BREADS_DATA/NIRSpec_slice_distortion.
    threshold_badpix : float
        Threshold of the bad pixel identification (compute_advanced_badpix), in units of the median absolute
        deviation of the residuals. Default 10. A higher value (e.g. 50) flags fewer pixels, e.g. for fields with
        several stars where the single star model leaves large residuals.
    wv_nodes : 1d array, Spline1D, or None
        Nodes of the 1d spline continuum model. If None, default.nodes_dict[grating][detector] is used.
        It can be a breads.jwst_tools.spline1d.Spline1D, which defines both the nodes and the spline basis.
    spline_basis : str or None
        "cardinal" (default), "bspline", "bspline_nak" or "catmull_rom". Basis of the 1d spline continuum model.
        The basis is saved in the combined_contnorm_spec_filename file, and later steps (compute_snr_grid,
        cube_extraction, extract_spectrum) read it from there.

    Returns
    -------

    """
    if not overwrite and len(glob(combined_contnorm_spec_filename)) >= 1:
        with fits.open(combined_contnorm_spec_filename) as hdulist:
            new_wavelengths = hdulist["WAVE"].data
            combined_fluxes = hdulist["COM_FLUXES"].data
            saved_spline = Spline1D.from_hdulist(hdulist)
        _check_requested_spline_basis(saved_spline, wv_nodes, spline_basis, combined_contnorm_spec_filename)

        combined_star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)
        return combined_star_func
    else:
        if not os.path.exists(utils_dir):
            os.makedirs(utils_dir)

        grating = fits.getheader(cal_files[0])['GRATING'].strip()
        detector = fits.getheader(cal_files[0])['DETECTOR'].strip().lower()

        if wv_nodes is None:
            wv_nodes = default.nodes_dict[grating][detector]
        wv_nodes = Spline1D.coerce(wv_nodes, basis=spline_basis)
        if coords_offset is None and coords_filename_filter is None and coords_filename is None:
            coords_offset = (0,0)

        dataobj_list = []
        for filename in cal_files:
            dataobj = JWSTNirspec_cal(filename, utils_dir=utils_dir)

            if suffix is not None:
                dataobj.default_filenames["compute_starspectrum_contnorm"] = dataobj.default_filenames["compute_starspectrum_contnorm"].replace(".fits","_"+suffix+".fits")
                dataobj.default_filenames["compute_starsubtraction"] = dataobj.default_filenames["compute_starsubtraction"].replace(".fits","_"+suffix+".fits")
                # the bad pixels are cached in (and reloaded from) the star subtraction file
                dataobj.default_filenames["compute_advanced_badpix"] = dataobj.default_filenames["compute_starsubtraction"]

            if coords_filename_filter is not None and centroid_per_frame and coords_filename is None:
                _coords_filename = glob(os.path.join(utils_dir,os.path.basename(dataobj.filename).replace(".fits", coords_filename_filter)))[0]
                coords_offset = None
            elif coords_filename is not None:
                _coords_filename = coords_filename
                coords_offset = None
            else:
                _coords_filename = None

            # Define a series of processing tasks to be performed on each input file.
            preproc_task_list = [
                ["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}, True, True],# True,True means "save data and load if you can"
                ["compute_coordinates_arrays", {'targname': targetname}, True, True]]
            if slice_distortion:
                # slice distortion on the cached (uncorrected) coordinates, before the centroid correction
                preproc_task_list.append(["apply_slice_distortion", {"distortion_filename": slice_distortion}])
            preproc_task_list += [
                ["apply_coords_offset", {"coords_offset": coords_offset,"coords_filename":_coords_filename}],
                ["compute_starspectrum_contnorm", {"wv_nodes": wv_nodes,"threshold_badpix": 100, "iterative": False,"spline3d_prior_filename":spline3d_prior_filename,
                                                   "mppool": mppool}, True, True],
                ["compute_advanced_badpix", {"threshold_badpix": threshold_badpix, "mppool": mppool, "iterative": False}, False, True],# don't save, but load, temporary reduction only
                ["compute_starspectrum_contnorm", {"wv_nodes": wv_nodes,"threshold_badpix": 100, "iterative": False,"spline3d_prior_filename":spline3d_prior_filename,
                                                   "mppool": mppool}, True,False]]  # Save, but don't load, always overwrite the previous reduction
            dataobj.run_preproc_list(preproc_task_list=preproc_task_list)

            # Do some masking
            if mask_charge_transfer_radius is not None:
                dataobj.compute_charge_bleeding_mask(threshold2mask=mask_charge_transfer_radius)
            # mask planets before computing the star spectrum
            if ra_dec_point_sources is not None:
                if aper_rad is None:
                    aper_rad = 0.16
                for ra_pl, dec_pl in ra_dec_point_sources:
                    where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], aper_rad)
                    dataobj.bad_pixels[where_pl] = np.nan

            dataobj_list.append(dataobj)

        _out = get_contnorm_spec(dataobj_list, load_utils=True,
                                 out_filename=combined_contnorm_spec_filename,
                                 spec_R_sampling=2700 * 4, interpolation="linear")
        new_wavelengths, combined_fluxes, combined_errors, combined_star_func = _out

        return combined_star_func




def _check_cached_spline3d(spline3d, combdataobj):
    """
    Raise an error if the cached 3D spline products of combdataobj (continuum normalization and star subtraction)
    were made with a different 3D spline than the requested one, so that they are not silently reused.
    """
    for key in ["compute_starspectrum_contnorm_3dspline", "compute_starsubtraction_3dspline"]:
        filename = combdataobj.default_filenames[key]
        if os.path.exists(filename):
            cached = Spline3D.from_file(filename)
            if cached != spline3d:
                raise ValueError(f"The cached file {filename} was computed with {cached}, but {spline3d} was requested. "
                                 f"Use a different spline3d_suffix (or utils_dir) for each 3D spline, or overwrite=True.")


def _prepare_cal_dataobj_list(cal_files, utils_dir, targetname, combined_contnorm_spec_filename,
                              coords_filename=None, coords_filename_filter=None, centroid_per_frame=True,
                              mask_charge_transfer_radius=None, ra_dec_point_sources=None, aper_rad=None,
                              slice_distortion=None):
    """
    Read and prepare the cal files of a 3D spline fit, one data object per file (used by compute_3dsplines and
    compute_3dsplines_joint): bad pixels and coordinates (cached in utils_dir), the centroid correction of each file
    (coords_filename_filter with centroid_per_frame=True and no coords_filename), the charge transfer mask and the
    point source masks. The centroid correction of a whole sequence (coords_filename, or centroid_per_frame=False) is
    applied by the caller.
    """
    dataobj_list = []
    # Define a series of processing tasks to be performed on each input file.
    preproc_task_list = [["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}],
                         ["compute_coordinates_arrays",{'targname':targetname}],
                         ["compute_advanced_badpix",{"threshold_badpix": 10, "mppool": None,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename}]]
    for filename in cal_files[:]:
        dataobj = JWSTNirspec_cal(filename, utils_dir=utils_dir)
        dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)
        # slice distortion (optional), on the preprocessed (cached, uncorrected) coordinates
        if slice_distortion:
            dataobj.apply_slice_distortion(distortion_filename=slice_distortion)

        if coords_filename_filter is not None and centroid_per_frame and coords_filename is None:
            _coords_filename = glob(os.path.join(utils_dir,os.path.basename(filename).replace(".fits", coords_filename_filter)))[0]
            dataobj.apply_coords_offset(coords_filename = _coords_filename)

        if mask_charge_transfer_radius is not None:
            dataobj.compute_charge_bleeding_mask(threshold2mask=mask_charge_transfer_radius)

        if ra_dec_point_sources is not None:
            if aper_rad is None:
                aper_rad = 0.16
            for ra_pl, dec_pl in ra_dec_point_sources:
                where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], aper_rad)
                dataobj.bad_pixels[where_pl] = np.nan

        dataobj_list.append(dataobj)
    return dataobj_list


def compute_3dsplines(cal_files, utils_dir, targetname,combined_contnorm_spec_filename,
                      spline3d=None,save_pickle=False, load_pickle=False,
                      coords_filename=None,coords_filename_filter = None,numthreads=1,spline3d_suffix = "",
                      centroid_per_frame=True, overwrite=False,mask_charge_transfer_radius=None,ra_dec_point_sources=None,aper_rad =None,
                      subtract_comp = None,iterative_3dspline=True, prior3d=None, prior3d_kwargs=None,
                      slice_distortion=None, fast_3dspline=True):
    """
    Fit a 3D spline (x, y, wavelength) to a sequence of NIRSpec IFU cal files (continuum normalization, then star
    subtraction), e.g. to build a BreadsPSF (see breads.jwst_tools.breadspsf.create_BreadsPSF).

    spline3d : breads.jwst_tools.spline3d.Spline3D or None
        3D spline basis (nodes, cardinal or bspline basis, stamp size, overlapping nodes). If None, the default for the
        grating/detector: wavelength nodes default.wv_nodes_3D_dict[grating][detector], x and y nodes
        default.x_nodes_3D_5x / y_nodes_3D_5x, cardinal basis, 0.2 arcsec stamps.
        Cached products made with another 3D spline raise an error (use another spline3d_suffix or overwrite=True).
    prior3d : str or None
        None: no prior on the 3D spline parameters. "radial": radial profile prior in the continuum normalization
        (compute_starspectrum_contnorm_3dspline, see breads.jwst_tools.splines.radial_prior_3dspline), and a loose prior
        centered on the continuum normalization parameters in the star subtraction (compute_starsubtraction_3dspline,
        prior3d="contnorm"). Cached products are reused whatever their prior: use a different spline3d_suffix.
    prior3d_kwargs : dict or None
        Optional settings of the "radial" prior, as a dictionary {setting name: value}, e.g.
        prior3d_kwargs=dict(annulus_width=0.1, prior_nsigma=5). Ignored if prior3d is None. None uses the defaults.
        The possible settings are the keyword arguments of breads.jwst_tools.splines.radial_prior_3dspline (see its
        docstring for the full list and the defaults); the main ones:
            annulus_width : width of the annuli of the radial profile (arcsec), e.g. the spaxel size (default 0.1).
            radial_nsigma : width of the prior in units of the scatter of the data in each annulus (default 5).
            prior_nsigma : width of the prior far from the star, in units of the noise floor (default 10).
            faint_fraction : fraction of the faintest pixels used to compute the noise floor (default 0.1).
        prior_nsigma and faint_fraction are also passed to the star subtraction (compute_starsubtraction_3dspline),
        where they set the minimum width of its prior; the other settings are only used by the continuum normalization.
    slice_distortion : None, True, str or dict
        Correction of the NIRSpec slice distortion (JWSTNirspec_cal.apply_slice_distortion). None (default): no
        correction. True: the default file of the grating and detector in $BREADS_DATA/NIRSpec_slice_distortion.
        A file name, or a dict {"nrs1": file, "nrs2": file}: that file. It is applied to each cal file right after
        run_preproc_list, before any centroid correction, mask or fit, as the recentering is: the cached
        preprocessing products always hold uncorrected coordinates.
    fast_3dspline : bool
        Faster implementation of the 3D spline fits, same results up to the rounding errors (see
        breads.jwst_tools.splines.fit_3dspline, keyword fast). Default True (user 2026-12-22); False: original implementation.
    """

    if prior3d not in (None, "radial"):
        raise ValueError(f"Unknown prior3d '{prior3d}'. Use None or 'radial'.")
    grating = fits.getheader(cal_files[0])['GRATING'].strip()
    detector = fits.getheader(cal_files[0])['DETECTOR'].strip().lower()
    if spline3d is None:
        spline3d = Spline3D(default.wv_nodes_3D_dict[grating][detector], default.x_nodes_3D_5x, default.y_nodes_3D_5x,
                            basis="cardinal", stamp_size=(0.2, 0.2))

    splitbasename = os.path.basename(cal_files[0]).split("_")
    pickle_filename = os.path.join(utils_dir,splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[3]+ "_sky"+spline3d_suffix+".pkl")
    if slice_distortion is not None:
        pickle_filename = pickle_filename.replace(".pkl", "_slicedist.pkl")
    if load_pickle and len(glob(pickle_filename)) >= 1:
        combdataobj = JWSTNirspec_multiple_cals.load(pickle_filename)
    else:
        dataobj_list = _prepare_cal_dataobj_list(cal_files, utils_dir, targetname, combined_contnorm_spec_filename,
                                                 coords_filename=coords_filename,
                                                 coords_filename_filter=coords_filename_filter,
                                                 centroid_per_frame=centroid_per_frame,
                                                 mask_charge_transfer_radius=mask_charge_transfer_radius,
                                                 ra_dec_point_sources=ra_dec_point_sources, aper_rad=aper_rad,
                                                 slice_distortion=slice_distortion)

        # combined data object
        combdataobj = JWSTNirspec_multiple_cals(dataobj_list)

        if coords_filename is not None:
            combdataobj.apply_coords_offset(coords_filename = coords_filename)
        elif coords_filename_filter is not None and not centroid_per_frame:
            _coords_filename = glob(os.path.join(utils_dir,os.path.basename(combdataobj.filename).replace(".fits", coords_filename_filter)))[0]
            combdataobj.apply_coords_offset(coords_filename = _coords_filename)

        combdataobj.default_filenames["compute_starspectrum_contnorm_3dspline"] = (
            combdataobj.default_filenames["compute_starspectrum_contnorm_3dspline"].replace(".fits",spline3d_suffix + ".fits"))
        combdataobj.default_filenames["compute_starsubtraction_3dspline"] = (
            combdataobj.default_filenames["compute_starsubtraction_3dspline"].replace(".fits",spline3d_suffix + ".fits"))

        if subtract_comp is not None:
            # dataobj, save_utils=False,centroid = None,OWA=None,spectrum_func=None,out_folder = "insert_psf",
            # mode=None,mppool=None,use_breadspsf=None,interpgrid=None
            projected_model = project_psf_model(combdataobj, save_utils=False, mode="breadspsf",
                                                centroid=subtract_comp["centroid"], OWA=subtract_comp["OWA"],
                                                spectrum_func=subtract_comp["spectrum_func"])

            combdataobj.data -= projected_model

        if save_pickle:
            combdataobj.save(filename=pickle_filename)


    if not overwrite:
        _check_cached_spline3d(spline3d, combdataobj)
    if not overwrite and os.path.exists(combdataobj.default_filenames["compute_starsubtraction_3dspline"]):
        return combdataobj

    _out = None if overwrite else combdataobj.reload_starspectrum_contnorm_3dspline()
    if _out is None:
        _out = combdataobj.compute_starspectrum_contnorm_3dspline(save_utils=True,max_cores=numthreads,
                                                                  spline3d=spline3d, prior3d=prior3d,
                                                                  prior3d_kwargs=prior3d_kwargs, fast=fast_3dspline)
    # new_wavelengths, combined_fluxes = _out[0],_out[1]
    new_wavelengths, combined_fluxes, combined_errors, spline_cont0, spline3d_paras,spline3d_paras_err,spline3d = _out
    # exit()

    # The prior of the star subtraction uses the same prior_nsigma and faint_fraction as the radial prior of the
    # continuum normalization (the other settings in prior3d_kwargs are only for the radial prior).
    if prior3d_kwargs is None:
        prior3d_kwargs = {}
    prior_nsigma = prior3d_kwargs.get("prior_nsigma", 10)
    faint_fraction = prior3d_kwargs.get("faint_fraction", 0.1)
    _out = combdataobj.compute_starsubtraction_3dspline(save_utils=True,max_cores=numthreads,iterative=iterative_3dspline,
                                                        threshold_badpix=10,only_identify_badpix=True,
                                                        prior3d=None if prior3d is None else "contnorm",
                                                        prior_nsigma=prior_nsigma, faint_fraction=faint_fraction,
                                                        fast=fast_3dspline)
    # plt.imshow(spline3d_paras[2,:,:],origin="lower")
    # plt.colorbar()
    # plt.show()

    return combdataobj


def compute_3dsplines_joint(cal_files_dict, utils_dir, targetname, combined_contnorm_spec_filename_dict, spline3d,
                            coords_filename=None,
                            coords_filename_filter=None, numthreads=1, spline3d_suffix="", overwrite=False,
                            mask_charge_transfer_radius=None, iterative_3dspline=True, prior3d=None,
                            prior3d_kwargs=None, slice_distortion=None, fast_3dspline=True, subtract_comp=None):
    """
    Fit one 3D spline to the nrs1 and nrs2 cal files of a NIRSpec IFU sequence together (continuum normalization, then
    star subtraction), instead of one 3D spline per detector as in compute_3dsplines.

    Why: the fit of the 3D spline (fit_3dspline, radial_prior_3dspline, evaluate_3dspline) only uses the pixels'
    coordinates, wavelengths, data and noise, and WV_REF, which is the same for both detectors of a grating; it does not
    depend on the detector. Fitting both detectors together removes the need to redo the wavelength nodes at the inner
    edges of the two detectors afterwards (extrapolate_3dspline_edges).

    How: the cal files of each detector are prepared as in compute_3dsplines (bad pixels with that detector's 1D
    stellar spectrum, centroid correction of each file, masks), then the data objects of both detectors are stacked
    along the rows in one JWSTNirspec_multiple_cals object (all nrs1 files, then all nrs2 files; that class simply
    concatenates the arrays), and the same methods as in compute_3dsplines are run on it
    (compute_starspectrum_contnorm_3dspline and compute_starsubtraction_3dspline).

    The output files have no detector in their name (e.g. jw03399001001_03106_starsub_combined_3Dspline<suffix>.fits
    in utils_dir); their primary header has DETECTOR = "NRS1+NRS2" and the BREADS header lists the cal files of both
    detectors (FILE0, FILE1, ...). Like the per-detector products, they can be given to create_BreadsPSF, once per
    detector with that detector's wavelength sampling.

    Parameters
    ----------
    cal_files_dict : dict
        {"nrs1": list of cal files, "nrs2": list of cal files}, same grating.
    utils_dir : str
        Utility folder (cached products of each cal file, and the outputs).
    targetname : str
        Target name, for the coordinates.
    combined_contnorm_spec_filename_dict : dict
        {"nrs1": file, "nrs2": file}: combined 1D stellar spectrum of each detector (compute_normalized_stellar_spectrum),
        used for the bad pixels of the files of that detector.
    spline3d : breads.jwst_tools.spline3d.Spline3D
        3D spline basis, with wavelength nodes spanning both detectors (e.g. default.wv_nodes_3D_joint_dict[grating]).
    coords_filename : str or None
        One centroid correction (a _poly_centroid_ text file, e.g. written by fit_joint_centroid_poly from the sequence
        fits of both detectors) applied to all the cal files of both detectors. If given, coords_filename_filter is
        ignored.
    coords_filename_filter : str or None
        End of the centroid correction file of each cal file (replaces ".fits" in the cal file name, in utils_dir),
        e.g. the files written by fit_joint_centroid_poly. None: no correction.
    numthreads, spline3d_suffix, overwrite, mask_charge_transfer_radius, iterative_3dspline, prior3d, prior3d_kwargs,
    fast_3dspline :
        Same as compute_3dsplines.
    slice_distortion : None, True, str or dict
        Correction of the NIRSpec slice distortion (JWSTNirspec_cal.apply_slice_distortion). None (default): no
        correction. True: the default file of the grating and detector in $BREADS_DATA/NIRSpec_slice_distortion.
        A file name, or a dict {"nrs1": file, "nrs2": file}: that file. It is applied to each cal file right after
        run_preproc_list, before any centroid correction, mask or fit, as the recentering is: the cached
        preprocessing products always hold uncorrected coordinates.
    subtract_comp : dict or None
        Companion model subtracted from the data before the fits, as in compute_3dsplines (e.g. for the iterative
        self-subtraction correction of ADI/SDI: the companion is removed so that the 3D spline of the star does not
        absorb it). None (default): nothing subtracted. Keys: "centroid" ([dRA, dDec] of the companion, arcsec),
        "OWA" (radius around it, arcsec, where the model is subtracted), "spectrum_func" (its flux in MJy versus
        wavelength in micron, covering both detectors), and optionally "use_breadspsf" (True, the default BreadsPSF
        of each detector, or {"nrs1": file, "nrs2": file}). The model (project_psf_model, mode "breadspsf") is computed
        for each cal file with the BreadsPSF of its detector, before the files are stacked. Since the output names do
        not say whether a companion was subtracted, use a different spline3d_suffix.

    Returns
    -------
    combdataobj : JWSTNirspec_multiple_cals
        Stacked data object of both detectors.
    """
    detectors = ["nrs1", "nrs2"]
    if prior3d not in (None, "radial"):
        raise ValueError(f"Unknown prior3d '{prior3d}'. Use None or 'radial'.")
    gratings = []
    for detector in detectors:
        for filename in cal_files_dict[detector]:
            header = fits.getheader(filename)
            if header['DETECTOR'].strip().lower() != detector:
                raise ValueError(f"{filename} is not a {detector} file.")
            gratings.append(header['GRATING'].strip())
    if len(np.unique(gratings)) != 1:
        raise ValueError(f"All the cal files must have the same grating, got {np.unique(gratings)}.")

    # Prepare the files of each detector as in compute_3dsplines, then stack all of them (nrs1 first)
    dataobj_list = []
    for detector in detectors:
        dataobj_list += _prepare_cal_dataobj_list(cal_files_dict[detector], utils_dir, targetname,
                                                  combined_contnorm_spec_filename_dict[detector],
                                                  coords_filename=coords_filename,
                                                  coords_filename_filter=coords_filename_filter,
                                                  centroid_per_frame=True,
                                                  mask_charge_transfer_radius=mask_charge_transfer_radius,
                                                  slice_distortion=slice_distortion)
    # Companion model subtracted from each file, with the BreadsPSF of its detector (optional). With coords_filename,
    # the centroid correction is then applied to each file here, before the model (on corrected coordinates), instead
    # of on the stacked object below.
    if subtract_comp is not None:
        from breads.jwst_tools.fitpsf import project_psf_model
        for dataobj in dataobj_list:
            if coords_filename is not None:
                dataobj.apply_coords_offset(coords_filename=coords_filename)
            psf = subtract_comp.get("use_breadspsf", True)
            if isinstance(psf, dict):
                psf = psf[dataobj.priheader["DETECTOR"].strip().lower()]
            projected_model = project_psf_model(dataobj, save_utils=False, mode="breadspsf",
                                                centroid=subtract_comp["centroid"], OWA=subtract_comp["OWA"],
                                                spectrum_func=subtract_comp["spectrum_func"], use_breadspsf=psf)
            dataobj.data = dataobj.data - projected_model
    combdataobj = JWSTNirspec_multiple_cals(dataobj_list)
    del dataobj_list  # the arrays are copied in combdataobj
    # One centroid correction for all the files of both detectors (optional; the per-file corrections are then skipped)
    if coords_filename is not None and subtract_comp is None:
        combdataobj.apply_coords_offset(coords_filename=coords_filename)

    # Names without the detector: <program/observation/visit>_<exposure sequence>
    splitbasename = os.path.basename(cal_files_dict["nrs1"][0]).split("_")
    detector_stem = splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[3]  # e.g. jw03399001001_03106_nrs1
    joint_stem = splitbasename[0] + "_" + splitbasename[1]  # e.g. jw03399001001_03106
    combdataobj.filename = os.path.join(os.path.dirname(combdataobj.filename), joint_stem + ".fits")
    for key in combdataobj.default_filenames:
        combdataobj.default_filenames[key] = combdataobj.default_filenames[key].replace(detector_stem, joint_stem)
    combdataobj.default_filenames["compute_starspectrum_contnorm_3dspline"] = os.path.join(
        utils_dir, joint_stem + "_starspec_contnorm_3Dspline" + spline3d_suffix + ".fits")
    combdataobj.default_filenames["compute_starsubtraction_3dspline"] = os.path.join(
        utils_dir, joint_stem + "_starsub_combined_3Dspline" + spline3d_suffix + ".fits")
    # Headers of the stacked object (copies: they are shared with the first data object)
    combdataobj.priheader = combdataobj.priheader.copy()
    combdataobj.priheader["DETECTOR"] = "NRS1+NRS2"
    combdataobj.breads_header = combdataobj.breads_header.copy()
    combdataobj.breads_header["JOINTDET"] = ("nrs1+nrs2", "3D spline fitted to both detectors together")

    # Same steps as compute_3dsplines
    if not overwrite:
        _check_cached_spline3d(spline3d, combdataobj)
    if not overwrite and os.path.exists(combdataobj.default_filenames["compute_starsubtraction_3dspline"]):
        return combdataobj

    _out = None if overwrite else combdataobj.reload_starspectrum_contnorm_3dspline()
    if _out is None:
        _out = combdataobj.compute_starspectrum_contnorm_3dspline(save_utils=True, max_cores=numthreads,
                                                                  spline3d=spline3d, prior3d=prior3d,
                                                                  prior3d_kwargs=prior3d_kwargs, fast=fast_3dspline)

    if prior3d_kwargs is None:
        prior3d_kwargs = {}
    prior_nsigma = prior3d_kwargs.get("prior_nsigma", 10)
    faint_fraction = prior3d_kwargs.get("faint_fraction", 0.1)
    combdataobj.compute_starsubtraction_3dspline(save_utils=True, max_cores=numthreads, iterative=iterative_3dspline,
                                                 threshold_badpix=10, only_identify_badpix=True,
                                                 prior3d=None if prior3d is None else "contnorm",
                                                 prior_nsigma=prior_nsigma, faint_fraction=faint_fraction,
                                                 fast=fast_3dspline)
    return combdataobj


def _edge_wavelength_indices(priheader, edges):
    """
    Convert the edges requested in extrapolate_3dspline_edges into wavelength parameter slices (0: first, -1: last).

    "blue" is the first slice and "red" the last one. "inner" and "outer" are only defined for NIRSpec: the inner edge
    is the one next to the gap between the two detectors (red edge of nrs1, blue edge of nrs2), the outer edge is the
    other one. The detector is read from the primary header (INSTRUME and DETECTOR keywords) of the 3D spline file.
    """
    if isinstance(edges, str):
        edges = [edges]
    instrument = str(priheader.get("INSTRUME", "")).strip().upper()
    detector = str(priheader.get("DETECTOR", "")).strip().lower()
    nirspec_inner = {"nrs1": -1, "nrs2": 0}

    indices = []
    for edge in edges:
        if edge == "blue":
            indices.append(0)
        elif edge == "red":
            indices.append(-1)
        elif edge in ("inner", "outer"):
            if instrument != "NIRSPEC" or detector not in nirspec_inner:
                raise ValueError(f"edges='{edge}' is only defined for NIRSpec nrs1 and nrs2 (here {instrument} "
                                 f"{detector}). Use 'blue' and/or 'red'.")
            inner_index = nirspec_inner[detector]
            if edge == "inner":
                indices.append(inner_index)
            else:
                indices.append(-1 - inner_index)  # 0 <-> -1
        else:
            raise ValueError(f"Unknown edge '{edge}'. Use 'inner', 'outer', 'blue' or 'red'.")
    return sorted(set(indices))


def extrapolate_3dspline_edges(spline3d_filename, edges=("inner",), suffix="_extrapolated", edge_flux="powerlaw",
                               other_detector_spline3d=None, joint_degree=2, weighted=True,
                               numthreads=1, overwrite=False, save_plots=True):
    """
    Optional step after compute_3dsplines (or compute_3dsplines_miri): replace the edge wavelength nodes of the 3D
    spline of the star subtraction by a fit of the middle nodes, before e.g. create_BreadsPSF. Optionally, the inner
    edge is interpolated across the gap with the 3D spline of the other detector (e.g. nrs2 for nrs1).

    Why: an edge wavelength node can be outside the data, e.g. the last node of NIRSpec nrs1 (4.12 um in G395H) or the
    first node of nrs2 (4.07 um). Its parameters are then poorly constrained, which makes the model (e.g. a BreadsPSF)
    noisy and negative near the edge of the band and biases the PSF centroid fits there.

    The star subtraction 3D spline file (spline3d_filename, in the utils folder) is copied, in the same folder, with
    suffix added to its name. In the copy, the edge slices of the parameters are replaced (see
    breads.jwst_tools.splines.extrapolate_3dspline_edge_paras: the PSF shape of each slice is its parameters divided by
    their total; a line is fitted to the shapes of the middle nodes and evaluated at the edge node, or, for the edge
    facing the other detector if other_detector_spline3d is given, a polynomial through the middle nodes of both
    detectors; the fits are weighted by the errors of the parameters by default, and the errors of the new parameters
    are propagated from those of the middle nodes). The stellar spectrum (e.g. STIS) is not needed. The name of the
    copy is returned, to be given to the code that uses the 3D spline (e.g. create_BreadsPSF) instead of the original
    file.

    The copy has no STARMODEL and IM_SUB extensions: they hold the star model of the original parameters, and the code
    that uses the 3D spline model (create_BreadsPSF, evaluate_3dspline) reads the parameters. So functions that read
    those two extensions (plot_3dspline_residuals, reload_starsubtraction_3dspline) need the original file.

    Designed for the interpolating bases (cardinal, catmull_rom), where the parameters are the model values at the
    nodes. With the B-spline bases, the first and last slices of coefficients are replaced the same way.

    Parameters
    ----------
    spline3d_filename : str
        Star subtraction 3D spline file, i.e. combdataobj.default_filenames["compute_starsubtraction_3dspline"] after
        compute_3dsplines (or compute_3dsplines_miri). Not modified. For "inner"/"outer", the detector is read from
        its primary header.
    edges : str or list of str
        Edges to replace: "inner" and/or "outer" (NIRSpec only; inner = next to the gap between the detectors, i.e.
        red edge of nrs1 and blue edge of nrs2), or "blue" and/or "red". Only the middle nodes are used for the
        extrapolation, so replacing one edge or both gives the same result for each edge. Default: ("inner",).
    suffix : str
        Added to the name of the star subtraction file for the copy (default "_extrapolated").
    edge_flux : str
        Total flux of a new edge node: "powerlaw" (default: power law fitted to the totals of the middle nodes; of
        both detectors for the inner edge if other_detector_spline3d is given) or "fitted" (that of the original
        node). See extrapolate_3dspline_edge_paras.
    other_detector_spline3d : str or None
        Star subtraction 3D spline file of the other detector (e.g. the nrs2 file when processing nrs1). Both detectors see the same PSF, so the edge node facing the other detector (inner edge for NIRSpec) is then
        interpolated through the middle nodes of both detectors instead of extrapolated from this detector only. Only
        the middle nodes of the other file are used, so it can be the original file or its extrapolated copy. It must
        have the same spatial nodes, stamps and WV_REF. The other edge is still extrapolated with a line. Not modified.
        Default None: this detector only.
    joint_degree : int
        Degree of the polynomial through the middle nodes of both detectors (default 2). Ignored without
        other_detector_spline3d.
    weighted : bool
        Weight the fits by 1/error^2 of the parameters (SPLINE_PARAS0_ERR), default True. False: unweighted fits.
        Either way, SPLINE_PARAS0_ERR and SPLINE_PARAS0_MERR of the new nodes are propagated from the middle nodes.
    numthreads : int
        Number of processes for the gif.
    overwrite : bool
        If False and the copy already exists, it is reused.
    save_plots : bool
        Save a gif of the new 3D spline model, as compute_starsubtraction_3dspline does.

    Returns
    -------
    out_filename : str
        The copy with the replaced edge nodes (reused if it exists and overwrite is False).
    """
    from breads.jwst_tools.splines import extrapolate_3dspline_edge_paras, save_3dspline_model_gif

    in_filename = str(spline3d_filename)
    out_filename = in_filename.replace(".fits", suffix + ".fits")
    if out_filename == in_filename:
        raise ValueError(f"suffix must be a non-empty string, not '{suffix}'.")
    edge_indices = _edge_wavelength_indices(fits.getheader(in_filename, 0), edges)
    other_filename = None if other_detector_spline3d is None else str(other_detector_spline3d)

    if overwrite or not os.path.exists(out_filename):
        other_wv_positions = None
        other_paras = None
        other_paras_err = None
        other_paras_merr = None
        if other_filename is not None:
            with fits.open(other_filename) as other_hdulist:
                other_spline3d = Spline3D.from_hdulist(other_hdulist)
                other_wv_ref = other_hdulist["BREADS"].header["WV_REF"]
                other_paras = other_hdulist["SPLINE_PARAS0"].data.astype(float)
                other_paras_err = other_hdulist["SPLINE_PARAS0_ERR"].data.astype(float)
                other_paras_merr = None
                if "SPLINE_PARAS0_MERR" in other_hdulist:
                    other_paras_merr = other_hdulist["SPLINE_PARAS0_MERR"].data.astype(float)
            other_wv_positions = other_spline3d.wv.param_positions

        with fits.open(in_filename) as hdulist:
            spline3d = Spline3D.from_hdulist(hdulist)
            if other_filename is not None:
                # The parameters of the two detectors must be values of the same PSF on the same scaled grid
                same_grid = (np.array_equal(spline3d.x_nodes, other_spline3d.x_nodes)
                             and np.array_equal(spline3d.y_nodes, other_spline3d.y_nodes)
                             and spline3d.basis == other_spline3d.basis
                             and spline3d.stamp_size == other_spline3d.stamp_size
                             and spline3d.N_overlap_nodes == other_spline3d.N_overlap_nodes
                             and hdulist["BREADS"].header["WV_REF"] == other_wv_ref)
                if not same_grid:
                    raise ValueError("other_detector_spline3d must have the same x/y nodes, basis, stamps and WV_REF "
                                     f"as {in_filename}.")
            paras = hdulist["SPLINE_PARAS0"].data
            paras_err = hdulist["SPLINE_PARAS0_ERR"].data
            paras_merr = hdulist["SPLINE_PARAS0_MERR"].data if "SPLINE_PARAS0_MERR" in hdulist else None
            _out = extrapolate_3dspline_edge_paras(spline3d.wv.param_positions, paras, paras_err, paras_merr,
                                                   edge_indices, edge_flux=edge_flux,
                                                   other_wv_positions=other_wv_positions, other_paras=other_paras,
                                                   other_paras_err=other_paras_err,
                                                   other_paras_merr=other_paras_merr, joint_degree=joint_degree,
                                                   weighted=weighted)
            new_paras, new_paras_err, new_paras_merr = _out

            hdulist["SPLINE_PARAS0"].data = new_paras.astype(np.float32)
            hdulist["SPLINE_PARAS0_ERR"].data = new_paras_err.astype(np.float32)
            if new_paras_merr is not None:
                hdulist["SPLINE_PARAS0_MERR"].data = new_paras_merr.astype(np.float32)
            # The star model of the original parameters is not kept (see the docstring)
            for name in ["STARMODEL", "IM_SUB"]:
                if name in hdulist:
                    del hdulist[name]

            breads_header = hdulist["BREADS"].header
            edge_names = ",".join(["first" if edge == 0 else "last" for edge in edge_indices])
            breads_header["3DSPLEXT"] = (edge_names, "3D spline wv nodes replaced by extrapolation")
            breads_header["3DSPLEXF"] = (edge_flux, "3D spline extrapolated nodes: total flux")
            breads_header["3DSPLEXW"] = (weighted, "3D spline extrapolated nodes: weighted fit")
            if other_filename is None:
                method = "a linear extrapolation of the middle nodes (PSF shape)"
            else:
                # 3D spline file of the other detector (no comment: the file name fills the card)
                breads_header["3DSPLEXO"] = os.path.basename(other_filename)
                breads_header["3DSPLEXD"] = (joint_degree, "3D spline extrapolated nodes: joint degree")
                method = ("a fit of the middle nodes (PSF shape; inner edge: polynomial of degree "
                          + str(joint_degree) + " through the middle nodes of both detectors, with "
                          + os.path.basename(other_filename) + ")")
            breads_header["HISTORY"] = ("extrapolate_3dspline_edges: wavelength node(s) " + edge_names
                                        + " replaced by " + method
                                        + (", weighted by the errors" if weighted else ", unweighted")
                                        + ", errors propagated, from "
                                        + os.path.basename(in_filename) + "; STARMODEL and IM_SUB removed")
            hdulist.writeto(out_filename, overwrite=True)

        if save_plots:
            save_3dspline_model_gif(out_filename, max_cores=numthreads)

    return out_filename


def compute_3dsplines_miri(cal_files, channel, utils_dir, targetname, combined_contnorm_spec_filename,
                      spline3d=None,save_pickle=False, load_pickle=False,
                      coords_filename_filter = None,numthreads=1,spline3d_suffix = "",
                      centroid_per_frame=True, overwrite=False, ra_dec_point_sources=None,aper_rad =None,
                      prior3d=None, prior3d_kwargs=None):
    """
    Fit a 3D spline (x, y, wavelength) to a sequence of MIRI MRS cal files (continuum normalization, then star
    subtraction). MIRI version of compute_3dsplines.

    spline3d : breads.jwst_tools.spline3d.Spline3D or None
        3D spline basis. If None, the default for the channel/band: wavelength nodes
        default_miri.wv_nodes_3D_dict[channel_band], x and y nodes default_miri.x_nodes_3D_5x / y_nodes_3D_5x,
        cardinal basis, 0.5 arcsec stamps.
    prior3d : str or None
        None: no prior on the 3D spline parameters. "radial": radial profile prior in the continuum normalization
        (compute_starspectrum_contnorm_3dspline, see breads.jwst_tools.splines.radial_prior_3dspline), and a loose prior
        centered on the continuum normalization parameters in the star subtraction (compute_starsubtraction_3dspline,
        prior3d="contnorm"). Cached products are reused whatever their prior: use a different spline3d_suffix.
    prior3d_kwargs : dict or None
        Optional settings of the "radial" prior, as a dictionary {setting name: value}, e.g.
        prior3d_kwargs=dict(annulus_width=0.1, prior_nsigma=5). Ignored if prior3d is None. None uses the defaults.
        The possible settings are the keyword arguments of breads.jwst_tools.splines.radial_prior_3dspline (see its
        docstring for the full list and the defaults); the main ones:
            annulus_width : width of the annuli of the radial profile (arcsec), set it to the spaxel size of the channel (default 0.1).
            radial_nsigma : width of the prior in units of the scatter of the data in each annulus (default 5).
            prior_nsigma : width of the prior far from the star, in units of the noise floor (default 10).
            faint_fraction : fraction of the faintest pixels used to compute the noise floor (default 0.1).
        prior_nsigma and faint_fraction are also passed to the star subtraction (compute_starsubtraction_3dspline),
        where they set the minimum width of its prior; the other settings are only used by the continuum normalization.
    """

    if prior3d not in (None, "radial"):
        raise ValueError(f"Unknown prior3d '{prior3d}'. Use None or 'radial'.")
    sub_band = sub_band_from_name(fits.getheader(cal_files[0])['BAND'])
    channel_band = channel + sub_band

    if spline3d is None:
        spline3d = Spline3D(default_miri.wv_nodes_3D_dict[channel_band], default_miri.x_nodes_3D_5x,
                            default_miri.y_nodes_3D_5x, basis="cardinal", stamp_size=(0.5, 0.5))

    splitbasename = os.path.basename(cal_files[0]).split("_")
    pickle_filename = os.path.join(utils_dir,splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[3]+ "_sky"+spline3d_suffix+".pkl")
    if load_pickle and len(glob(pickle_filename)) >= 1:
        combdataobj = JWSTMiri_multiple_cals.load(pickle_filename)
    else:
        dataobj_list = []
        # Define a series of processing tasks to be performed on each input file.
        preproc_task_list = [#["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}],
                             ["compute_coordinates_arrays",{'targname':targetname}],
                             ["compute_advanced_badpix",{"threshold_badpix": 10, "mppool": None,
                                                         "combined_contnorm_filename": combined_contnorm_spec_filename}]]
        for filename in cal_files[:]:
            dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir)
            dataobj.run_preproc_list(save_utils=True, load_utils=True,preproc_task_list=preproc_task_list)

            if coords_filename_filter is not None and centroid_per_frame:
                splitbasename = os.path.basename(filename).split("_")
                filename_coords = splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[2] + "_" + splitbasename[3] + "_cal" + coords_filename_filter
                coords_filename = glob(os.path.join(utils_dir, filename_coords))[0]
                dataobj.apply_coords_offset(coords_filename = coords_filename)


            if ra_dec_point_sources is not None:
                if aper_rad is None:
                    aper_rad = 0.16
                for ra_pl, dec_pl in ra_dec_point_sources:
                    where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], aper_rad)
                    dataobj.bad_pixels[where_pl] = np.nan

            dataobj_list.append(dataobj)

        # combined data object
        combdataobj = JWSTMiri_multiple_cals(dataobj_list)

        if coords_filename_filter is not None and not centroid_per_frame:
            splitbasename = os.path.basename(filename).split("_")
            filename_coords = splitbasename[0] + coords_filename_filter
            print("defbug filename coords", os.path.join(utils_dir, filename_coords))
            coords_filename = glob(os.path.join(utils_dir, filename_coords))[0]
            combdataobj.apply_coords_offset(coords_filename = coords_filename)

        combdataobj.default_filenames["compute_starspectrum_contnorm_3dspline"] = (
            combdataobj.default_filenames["compute_starspectrum_contnorm_3dspline"].replace(".fits",spline3d_suffix + ".fits"))
        combdataobj.default_filenames["compute_starsubtraction_3dspline"] = (
            combdataobj.default_filenames["compute_starsubtraction_3dspline"].replace(".fits",spline3d_suffix + ".fits"))

        if save_pickle:
            combdataobj.save(filename=pickle_filename)


    if not overwrite:
        _check_cached_spline3d(spline3d, combdataobj)
    if not overwrite and os.path.exists(combdataobj.default_filenames["compute_starsubtraction_3dspline"]):
        return combdataobj

    _out = None if overwrite else combdataobj.reload_starspectrum_contnorm_3dspline()
    if _out is None:
        _out = combdataobj.compute_starspectrum_contnorm_3dspline(save_utils=True,max_cores=numthreads,
                                                                  spline3d=spline3d, prior3d=prior3d,
                                                                  prior3d_kwargs=prior3d_kwargs)
    # new_wavelengths, combined_fluxes = _out[0],_out[1]
    new_wavelengths, combined_fluxes, combined_errors, spline_cont0, spline3d_paras,spline3d_paras_err,spline3d = _out

    # The prior of the star subtraction uses the same prior_nsigma and faint_fraction as the radial prior of the
    # continuum normalization (the other settings in prior3d_kwargs are only for the radial prior).
    if prior3d_kwargs is None:
        prior3d_kwargs = {}
    prior_nsigma = prior3d_kwargs.get("prior_nsigma", 10)
    faint_fraction = prior3d_kwargs.get("faint_fraction", 0.1)
    _out = combdataobj.compute_starsubtraction_3dspline(save_utils=True,max_cores=numthreads,iterative=True,
                                                        threshold_badpix=10,only_identify_badpix=True,
                                                        prior3d=None if prior3d is None else "contnorm",
                                                        prior_nsigma=prior_nsigma, faint_fraction=faint_fraction)
    subtracted_im, spline_cont0, spline3d_paras, spline3d_paras_err, spline3d = _out

    # plt.imshow(spline3d_paras[2,:,:],origin="lower")
    # plt.colorbar()
    # plt.show()

    return combdataobj


def cube_extraction(cal_files, utils_dir, out_dir, combined_contnorm_spec_filename, coords_filename_filter=None, coords_filename=None,
                    mode="raw", suffix=None, contnorm_suffix=None,
                    x_vec=None, y_vec=None, wv_sampling=None,
                    mask_charge_transfer_radius=None, ra_dec_point_sources=None,
                    aper_radius=0.15,
                    RDI_IWA=None, RDI_OWA=None, RDI_ann_width=0.5, RDI_use_stpsf=False, RDI_use_breadspsf=True,
                    RDI_ifu_x_min=None, RDI_ifu_x_max=None, RDI_ifu_y_min=None, RDI_ifu_y_max=None,
                    ASDI_contnorm_3dspline_filename=None, ASDI_starsub_3dspline_filename=None,
                    mppool=None,
                    overwrite=False,
                    targetname=None,
                    use_stpsf=False, use_breadspsf=True,
                    load_pickle=True,
                    save_pickle=True,
                    ifucoords=False,
                    threshold_badpix=10,
                    N_pix_min=None, slice_distortion=None, subtract_maps=None, subtract_maps_noise=None,
                    only_rows_near_grid=False, starsub_3dspline_filename=None, memory=None):
    # memory: None (default) or a dict, empty the first time, to repeat the extraction with other subtract_maps and the same
    # other arguments: the prepared exposures, star model and PSF values are kept in it. With mode "ASDI" and
    # only_rows_near_grid only.
    # starsub_3dspline_filename: star subtraction 3D spline of these data (compute_3dsplines or compute_3dsplines_joint):
    # the pixels that this fit rejected as bad are not used. None (default): they are used.
    # only_rows_near_grid: if True, only the detector rows that come within aper_radius of the grid are kept, after the
    # preprocessing. Same cube, but much faster for a small grid. Not with a pickle, nor in mode "RDI".
    # subtract_maps_noise: None (default) or a list of 2D noise maps (1 sigma), one per cal file, of subtract_maps,
    # added in quadrature to the noise of each cal file (as subtract_map_noise in compute_snr_grid).
    # subtract_maps: None (default) or a list of 2D detector maps, one per cal file (same order as cal_files), each
    # subtracted from the data of its cal file after the preprocessing (after the star subtraction in the "1dspline"
    # modes), as subtract_map in compute_snr_grid; e.g. the star-subtraction residual (IM_SUB) of the same exposure in
    # another roll. 0: nothing subtracted; nan: pixel not used. A cached pickle of the combined object is not used with it.
    # slice_distortion: None (default, no correction), True (default file of the grating and detector in
    # $BREADS_DATA/NIRSpec_slice_distortion), a file name, or a dict {detector: file name}. Applied to the coordinates
    # of each cal file after its preprocessing and before the centroid correction, as in compute_snr_grid: use the
    # same setting as for the fit of the centroids (coords_filename / coords_filename_filter).
    # RDI_ifu_x_min, RDI_ifu_x_max, RDI_ifu_y_min, RDI_ifu_y_max: box (arcsec from the star, IFU coordinates) of the pixels
    # used in the fit of the reference PSF, in addition to RDI_IWA and RDI_OWA, as in fitpsf. None (default): no limit.
    # Use it to leave out the edges of the field of the reference star: its 3D spline is not reliable there, and a few
    # extreme values can bias the brightness and the centroid.
    # - modes:
    # 	- raw
    # 	- 1dspline
    # 	- RDI
    # 	- ASDI
    # threshold_badpix: threshold of the bad pixel identification (compute_advanced_badpix, or compute_starsubtraction
    # in the 1dspline modes), in units of the median absolute deviation of the residuals (default 10). The bad pixels
    # are cached in the _starsub file of each cal file, and an existing cache file is reloaded whatever the threshold.
    # N_pix_min: minimum number of valid pixels within aper_radius of a grid point (at a given wavelength) to fit its
    # flux, passed to build_cube. None (default) is build_cube's default, half of the pixels expected if all the
    # cal files cover the grid point: (pi * aper_radius**2 / 0.1**2 * N_files) / 2. Use a smaller value when the cal
    # files do not all cover the same field (e.g. a scan of the field across the slices).

    if suffix is None:
        suffix = mode

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)

    if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
        use_stpsf = False

    grating = fits.getheader(cal_files[0])['GRATING'].strip()
    detector = fits.getheader(cal_files[0])['DETECTOR'].strip().lower()

    if x_vec is None:
        x_vec = np.arange(-2, 2, 0.05)
    if y_vec is None:
        y_vec = np.arange(-2, 2, 0.05)

    if wv_sampling is None:
        wv_sampling = default.wv_sampling_dict[grating][detector]

    splitbasename = os.path.basename(cal_files[0]).split("_")

    build_cube_filename = os.path.join(out_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[
        3] + "_" + grating + "_" + suffix + "_cube.fits")
    if not overwrite and os.path.exists(build_cube_filename):
        with fits.open(build_cube_filename) as hdulist:
            flux_cube = hdulist['FLUX'].data
            fluxerr_cube = hdulist['FLUXERR'].data
            x_grid = hdulist['X'].data
            y_grid = hdulist['Y'].data
            wv_sampling = hdulist['WAVE'].data
        return flux_cube, fluxerr_cube, x_grid, y_grid, wv_sampling

    if ifucoords:
        pickle_suffix = "_" + suffix + "_ifu_regwvs"
    else:
        pickle_suffix = "_" + suffix + "_sky_regwvs"
    pickle_filename = os.path.join(utils_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[
        3] + pickle_suffix + ".pkl")

    if subtract_maps_noise is not None:
        assert len(subtract_maps_noise) == len(cal_files), "subtract_maps_noise must have one map per cal file"
        load_pickle, save_pickle = False, False
    if subtract_maps is not None:
        assert len(subtract_maps) == len(cal_files), "subtract_maps must have one map per cal file"
        load_pickle, save_pickle = False, False  # the pickle would not know about the subtracted maps
    if only_rows_near_grid:
        if mode == "RDI":
            raise ValueError("only_rows_near_grid cannot be used with the mode RDI.")
        load_pickle, save_pickle = False, False  # the pickle would only have some of the rows
    if memory is not None and not (mode == "ASDI" and only_rows_near_grid):
        raise ValueError("memory is only for the mode ASDI with only_rows_near_grid.")
    if memory:
        combdataobj = deepcopy(memory["dataobj"])
    elif load_pickle and len(glob(pickle_filename)) >= 1:
        combdataobj = JWSTNirspec_multiple_cals.load(pickle_filename)
    else:
        dataobj_list, rows_list = [], []
        for file_index, filename in enumerate(cal_files):
            dataobj = JWSTNirspec_cal(filename, utils_dir=utils_dir)

            if contnorm_suffix is not None:
                dataobj.default_filenames["compute_starspectrum_contnorm"] = dataobj.default_filenames[
                    "compute_starspectrum_contnorm"].replace(".fits", "_" + contnorm_suffix + ".fits")
                dataobj.default_filenames["compute_starsubtraction"] = dataobj.default_filenames[
                    "compute_starsubtraction"].replace(".fits", "_" + contnorm_suffix + ".fits")
                # the bad pixels are cached in (and reloaded from) the star subtraction file
                dataobj.default_filenames["compute_advanced_badpix"] = dataobj.default_filenames["compute_starsubtraction"]

            # Define a series of processing tasks to be performed on each input file.
            # coords_filename = glob(fitpsf_filename.replace(".fits","_poly_centroid*.txt"))[0]
            preproc_task_list = [["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}],
                                 ["compute_coordinates_arrays", {'targname': targetname}]]

            if mode == "1dspline":
                _task = ["compute_starsubtraction", {"threshold_badpix": threshold_badpix, "mppool": mppool,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                     "load_starspectrum_contnorm": None}]
            elif mode == "1dspline_with_prior":
                _task = ["compute_starsubtraction", {"threshold_badpix": threshold_badpix, "mppool": mppool,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                     "load_starspectrum_contnorm": dataobj.default_filenames[
                                                         "compute_starspectrum_contnorm"]}]
            else:
                _task = ["compute_advanced_badpix", {"threshold_badpix": threshold_badpix, "mppool": mppool,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename}]
            preproc_task_list.append(_task)
            dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

            if starsub_3dspline_filename is not None:
                with fits.open(starsub_3dspline_filename, memmap=True) as hdulist:
                    file_ids = {value: int(key[4:]) for key, value in hdulist["BREADS"].header.items()
                                if key.startswith("FILE") and key[4:].isdigit()}
                    first_row = file_ids[os.path.basename(filename)] * dataobj.data.shape[0]
                    rows = slice(first_row, first_row + dataobj.data.shape[0])
                    # STARMODEL is nan where the pixel was not fitted (e.g. strongly negative), even if it is not in BADPIX
                    kept = np.isfinite(hdulist["BADPIX"].data[rows]) & np.isfinite(hdulist["STARMODEL"].data[rows])
                dataobj.bad_pixels = np.where(kept, dataobj.bad_pixels, np.nan)
            if subtract_maps is not None and memory is None:
                dataobj.data = dataobj.data - subtract_maps[file_index]
                # pixels without a valid value to subtract: not used (their full residual would end up in the cube)
                dataobj.bad_pixels = np.where(np.isfinite(subtract_maps[file_index]), dataobj.bad_pixels, np.nan)
            if subtract_maps_noise is not None and memory is None:
                dataobj.noise = np.sqrt(dataobj.noise ** 2 + subtract_maps_noise[file_index] ** 2)

            if slice_distortion:
                dataobj.apply_slice_distortion(distortion_filename=slice_distortion)

            # Recenter the coordinates with a single centroid file for all frames, or with the per-frame centroid files, if any
            if coords_filename is not None:
                dataobj.apply_coords_offset(coords_filename=coords_filename)
            elif coords_filename_filter is not None:
                _coords_filename = \
                glob(os.path.join(utils_dir, os.path.basename(filename).replace(".fits", coords_filename_filter)))[0]
                dataobj.apply_coords_offset(coords_filename=_coords_filename)

            if "RDI" in mode:
                dataobj.compute_interpdata_regwvs(wv_sampling=wv_sampling, save_utils=False)

            # Do some masking
            if mask_charge_transfer_radius is not None:
                dataobj.compute_charge_bleeding_mask(threshold2mask=mask_charge_transfer_radius)
            # mask point sources
            if ra_dec_point_sources is not None:
                _badpix_map_cp = copy(dataobj.bad_pixels)
                for ra_pl, dec_pl in ra_dec_point_sources:
                    if "sky" in dataobj.breads_header['COORDS']:
                        x_pl, y_pl = ra_pl, dec_pl
                    elif "ifu" in dataobj.breads_header['COORDS']:
                        _out = dataobj.get_ifu_coords(ras=ra_pl, decs=dec_pl)
                        x_pl, y_pl = float(_out[0]), float(_out[1])
                    where_pl = dataobj.where_point_source([x_pl / 1000., y_pl / 1000.], 0.16)
                    dataobj.bad_pixels[where_pl] = np.nan

            if ifucoords:
                dataobj.set_coords2ifu()

            if "RDI" in mode:
                rdi_filename_perframe = os.path.join(utils_dir, os.path.basename(filename).replace(".fits",
                                                                                                   "_fitpsf_" + suffix + ".fits"))
                if RDI_use_breadspsf:
                    RDI_use_stpsf = False
                if overwrite or len(glob(rdi_filename_perframe)) == 0:
                    bestfit_paras, data, bestfit_model, residuals = fitpsf(dataobj, use_stpsf=RDI_use_stpsf,
                                                                           use_breadspsf=RDI_use_breadspsf,
                                                                           IWA=RDI_IWA, OWA=RDI_OWA,
                                                                           ann_width=RDI_ann_width, padding=0.05,
                                                                           ifu_x_min=RDI_ifu_x_min, ifu_x_max=RDI_ifu_x_max,
                                                                           ifu_y_min=RDI_ifu_y_min, ifu_y_max=RDI_ifu_y_max,
                                                                           out_filename=rdi_filename_perframe,
                                                                           overwrite=overwrite, mppool=mppool,
                                                                           debug_wv_range=None,  # [4.5,4.51]
                                                                           poly_deg_coords=0, linear_interp=False)
                else:
                    with fits.open(rdi_filename_perframe) as hdulist:
                        bestfit_model = hdulist['BESTMODL'].data
                dataobj.data -= bestfit_model
                if ra_dec_point_sources is not None:
                    dataobj.bad_pixels = _badpix_map_cp

            if only_rows_near_grid:
                with np.errstate(invalid="ignore"):
                    near = ((dataobj.x > np.min(x_vec) - aper_radius) & (dataobj.x < np.max(x_vec) + aper_radius) &
                            (dataobj.y > np.min(y_vec) - aper_radius) & (dataobj.y < np.max(y_vec) + aper_radius))
                rows = np.flatnonzero(near.any(axis=1))
                if rows.size == 0:
                    rows = np.arange(1)  # nothing near the grid in this exposure: one row, no empty arrays
                shape = dataobj.data.shape
                for name, value in list(vars(dataobj).items()):
                    if isinstance(value, np.ndarray) and value.shape == shape:
                        setattr(dataobj, name, value[rows])
                rows_list.append(rows)

            dataobj_list.append(dataobj)

        combdataobj = JWSTNirspec_multiple_cals(dataobj_list)

        if memory is not None:
            memory.update(dataobj=deepcopy(combdataobj), rows=rows_list)
        elif mode != "RDI":
            combdataobj.compute_interpdata_regwvs(wv_sampling=wv_sampling)

        if use_stpsf:
            print("USE STPSF")
            webbpsf_reload = combdataobj.reload_webbpsf_model()
            if webbpsf_reload is None:
                print("# webbpsf not found, compute with following parameters:")
                webbpsf_reload = combdataobj.compute_webbpsf_model(
                    wv_sampling=wv_sampling,
                    image_mask=None,
                    oversample=10,
                    fov_arcsec=0.35, mppool=mppool,
                    save_utils=True)


        if save_pickle:
            combdataobj.save(suffix=pickle_suffix)

    if memory is not None:
        # as in the loop over the files above, on the rows that were kept
        if subtract_maps is not None:
            subtracted = np.concatenate([m[rows] for m, rows in zip(subtract_maps, memory["rows"])])
            combdataobj.data = combdataobj.data - subtracted
            combdataobj.bad_pixels = np.where(np.isfinite(subtracted), combdataobj.bad_pixels, np.nan)
        if subtract_maps_noise is not None:
            added = np.concatenate([m[rows] for m, rows in zip(subtract_maps_noise, memory["rows"])])
            combdataobj.noise = np.sqrt(combdataobj.noise ** 2 + added ** 2)
        combdataobj.compute_interpdata_regwvs(wv_sampling=wv_sampling)

    if mode == "ASDI" and memory is not None and "star_model" in memory:
        combdataobj.data -= memory["star_model"]
        combdataobj.bad_pixels[~np.isfinite(memory["star_model"])] = np.nan
    elif mode == "ASDI":
        hdulist = fits.open(ASDI_contnorm_3dspline_filename)
        new_wavelengths = hdulist["WAVE"].data
        combined_fluxes = hdulist["COM_FLUXES"].data
        hdulist.close()
        star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)
        # plt.figure()
        # plt.plot(wv_sampling, star_func(wv_sampling))
        # plt.show()

        # ASDI_contnorm_3dspline_filename,ASDI_starsub_3dspline_filename
        stellar_features = star_func(combdataobj.wavelengths)
        max_cores = 1 if mppool is None else mppool._processes
        _out = evaluate_3dspline_pointcloud(combdataobj, ASDI_starsub_3dspline_filename, max_cores=max_cores,
                                            stellar_features=stellar_features)
        ASDI_model, _ = _out
        # plt.plot(combdataobj.data[750,:])
        # plt.plot(ASDI_model[750,:])
        # plt.show()
        if memory is not None:
            memory["star_model"] = ASDI_model
        combdataobj.data -= ASDI_model
        combdataobj.bad_pixels[~np.isfinite(ASDI_model)] = np.nan

    out = build_cube(combdataobj, x_vec, y_vec,
                     use_breadspsf=use_breadspsf, use_stpsf=use_stpsf,
                     out_filename=build_cube_filename, overwrite=overwrite,
                     mppool=mppool, aper_radius=aper_radius,
                     debug_wv_range=None, N_pix_min=N_pix_min,
                     linear_interp=False, psf_memory=None if memory is None else memory.setdefault("psf", {}))

    flux_cube, fluxerr_cube, x_grid, y_grid, wv_sampling = out

    return flux_cube, fluxerr_cube, x_grid, y_grid, wv_sampling

def cube_extraction_miri(cal_files, channel, sub_band, utils_dir, out_dir, combined_contnorm_spec_filename, coords_filename_filter,
                    mode="raw", suffix=None, contnorm_suffix=None,
                    x_vec=None, y_vec=None, wv_sampling=None,
                    recenter=False,
                    aper_radius=None,
                    mppool=None,
                    overwrite=False,
                    targetname=None,
                    use_stpsf=True, use_breadspsf=False,
                    load_pickle=True,
                    save_pickle=True,
                    ifucoords=False):
    # - modes:
    # 	- raw
    # 	- 1dspline

    if suffix is None:
        suffix = mode

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)

    if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
        use_stpsf = False

    if x_vec is None:
        x_vec = np.arange(-2, 2, 0.05)
    if y_vec is None:
        y_vec = np.arange(-2, 2, 0.05)

    channel_band = channel + sub_band
    if wv_sampling is None:
        wv_sampling = default_miri.wv_sampling_dict[channel_band]
    if aper_radius is None:
        aper_radius = default_miri.aperture_dict[channel_band]


    splitbasename = os.path.basename(cal_files[0]).split("_")

    build_cube_filename = os.path.join(out_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[
        3] + "_" + channel_band + "_" + suffix + "_cube.fits")
    if not overwrite and os.path.exists(build_cube_filename):
        with fits.open(build_cube_filename) as hdulist:
            flux_cube = hdulist['FLUX'].data
            fluxerr_cube = hdulist['FLUXERR'].data
            x_grid = hdulist['X'].data
            y_grid = hdulist['Y'].data
            wv_sampling = hdulist['WAVE'].data
        return flux_cube, fluxerr_cube, x_grid, y_grid, wv_sampling

    if ifucoords:
        pickle_suffix = "_" + suffix + "_ifu_regwvs"
    else:
        pickle_suffix = "_" + suffix + "_sky_regwvs"
    pickle_filename = os.path.join(utils_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[
        3] + pickle_suffix + ".pkl")

    if load_pickle and len(glob(pickle_filename)) >= 1:
        combdataobj = JWSTMiri_multiple_cals.load(pickle_filename)
    else:
        dataobj_list = []
        for filename in cal_files:
            dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir)

            if contnorm_suffix is not None:
                dataobj.default_filenames["compute_starspectrum_contnorm"] = dataobj.default_filenames[
                    "compute_starspectrum_contnorm"].replace(".fits", "_" + contnorm_suffix + ".fits")
                dataobj.default_filenames["compute_starsubtraction"] = dataobj.default_filenames[
                    "compute_starsubtraction"].replace(".fits", "_" + contnorm_suffix + ".fits")
                # the bad pixels are cached in (and reloaded from) the star subtraction file
                dataobj.default_filenames["compute_advanced_badpix"] = dataobj.default_filenames["compute_starsubtraction"]

            # Define a series of processing tasks to be performed on each input file.
            # coords_filename = glob(fitpsf_filename.replace(".fits","_poly_centroid*.txt"))[0]
            preproc_task_list = [["compute_med_filt_badpix"],
                                 ["compute_coordinates_arrays", {'targname': targetname}]]

            if mode == "1dspline":
                _task = ["compute_starsubtraction", {"threshold_badpix": 10, "mppool": mppool,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                     "load_starspectrum_contnorm": None}]
            else:
                _task = ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename}]

            preproc_task_list.append(_task)
            dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

            if recenter:
                coords_filename = \
                glob(os.path.join(utils_dir, os.path.basename(filename).replace(".fits", coords_filename_filter)))[0]
                dataobj.apply_coords_offset(coords_filename=coords_filename)

            if ifucoords:
                dataobj.set_coords2ifu()
            dataobj_list.append(dataobj)

        combdataobj = JWSTMiri_multiple_cals(dataobj_list)

        combdataobj.compute_interpdata_regwvs(wv_sampling=wv_sampling)

        if use_stpsf:
            print("USE STPSF")
            webbpsf_reload = combdataobj.reload_webbpsf_model()
            if webbpsf_reload is None:
                print("# webbpsf not found, compute with following parameters:")
                fov_arcsec = default_miri.fov_dict[channel_band]
                webbpsf_reload = combdataobj.compute_webbpsf_model(
                    wv_sampling=wv_sampling,
                    image_mask=None,
                    oversample=10,
                    fov_arcsec=fov_arcsec, mppool=mppool,
                    save_utils=True)

        if save_pickle:
            combdataobj.save(suffix=pickle_suffix)

    out = build_cube(combdataobj, x_vec, y_vec,
                     use_breadspsf=use_breadspsf, use_stpsf=use_stpsf,
                     out_filename=build_cube_filename, overwrite=overwrite,
                     mppool=mppool, aper_radius=aper_radius,
                     debug_wv_range=None, N_pix_min=3,
                     linear_interp=False)

    flux_cube, fluxerr_cube, x_grid, y_grid, wv_sampling = out

    return flux_cube, fluxerr_cube, x_grid, y_grid, wv_sampling


def extract_spectrum(cube_filename, out_filename, xy_coords, labels=None, extract_speckles=False):
    """
    Extract the spectrum of one or more point sources (planets) from an IFU cube.
    A separate FITS file is written for each planet. An interactive Plotly HTML
    file is written for the combined 1D spectra, and a matplotlib PNG is written
    for the combined 2D image.

    Parameters
    ----------
    cube_filename : str
        Path to the input FITS cube (must have FLUX, FLUXERR, X, Y, WAVE extensions).
    out_filename : str
        Base path for the output FITS file (and diagnostic plots). When multiple
        planets are given, each planet's label is inserted before the ".fits"
        extension, e.g. "out.fits" -> "out_b.fits", "out_c.fits", ...
    xy_coords : tuple(float, float) or list of tuple(float, float)
        Either a single (x, y) coordinate, or a list of (x, y) coordinates,
        one per planet/companion to extract.
    labels : list of str, optional
        Labels to use for each companion (e.g. "b", "c", ...) in filenames and
        plots. Defaults to "0", "1", "2", ... if not provided. Ignored (no
        filename suffix added) when only a single planet is given and labels
        is not provided.
    extract_speckles : bool, optional
        If True, also extract the speckle spectra in an annulus at the separation
        of each companion and their standard deviation. This requires a cube
        covering that annulus. If False (default), the speckle extensions (STD_MJy, SPECKLES,
        STD_FLAM, SPECKLES_FLAM) are not written to the FITS file and the speckles
        are not plotted in the preview.

    Returns
    -------
    results : list of dict
        One entry per planet, each with keys:
        'label', 'out_filename', 'wv_sampling', 'spectrum_Flambda', 'speckle_std_Flambda'
        ('speckle_std_Flambda' is None if extract_speckles is False)
    """
    # --- Normalize input: allow either a single (x, y) tuple or a list of them ---
    if len(xy_coords) == 2 and np.isscalar(xy_coords[0]) and np.isscalar(xy_coords[1]):
        xy_coords_list = [tuple(xy_coords)]
    else:
        xy_coords_list = [tuple(xy) for xy in xy_coords]

    n_planets = len(xy_coords_list)
    single_planet_no_label = (n_planets == 1 and labels is None)

    if labels is None:
        labels = [str(i) for i in range(n_planets)]
    if len(labels) != n_planets:
        raise ValueError("labels must have the same length as xy_coords")

    with fits.open(cube_filename) as hdulist:
        flux_cube = hdulist['FLUX'].data
        fluxerr_cube = hdulist['FLUXERR'].data
        x_grid = hdulist['X'].data
        y_grid = hdulist['Y'].data
        wv_sampling = hdulist['WAVE'].data
        # 1d spline (nodes + basis) used for the starlight continuum. Cubes made before the B-spline option existed
        # have no SPLBASIS keyword and are cardinal.
        spline1d = Spline1D.from_hdulist(hdulist)
        wv_nodes = None if spline1d is None else np.concatenate(spline1d.nodes_list)

    r2star_grid = np.sqrt(x_grid ** 2 + y_grid ** 2)

    def to_Flambda(arr, wv=wv_sampling):
        return (arr * u.MJy * const.c / (wv * u.um) ** 2).to(u.W * u.m ** -2 / u.um).value

    # Qualitative color palette, one color per planet (cycles if > 10 planets)
    palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
               '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

    def hex_to_rgba(hex_color, alpha):
        hex_color = hex_color.lstrip('#')
        r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
        return 'rgba({0},{1},{2},{3})'.format(r, g, b, alpha)

    results = []
    # interactive 1D spectra figure, built up across planets: Flambda on top, Jansky below
    fig_spec = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06)

    # --- 2D image plot: built once (sum and std side by side), shared across all planets ---
    im_cube = flux_cube[100:(flux_cube.shape[0] - 100), :, :]
    all_nan_mask = np.all(np.isnan(im_cube), axis=0)
    im_sum = np.nansum(im_cube, axis=0)
    im_sum[all_nan_mask] = np.nan  # np.nansum returns 0, not nan, for all-nan slices
    im_std = np.nanstd(im_cube, axis=0)  # np.nanstd already returns nan for all-nan slices

    fig2, (ax_sum, ax_std) = plt.subplots(1, 2, num=2, figsize=(16, 6))
    fontsize = 12
    x_vec, y_vec = x_grid[0, :], y_grid[:, 0]
    dx, dy = x_vec[1] - x_vec[0], y_vec[1] - y_vec[0]
    extent = [x_vec[0] - dx / 2., x_vec[-1] + dx / 2., y_vec[0] - dy / 2., y_vec[-1] + dy / 2.]
    for ax, im, title in ((ax_sum, im_sum, "Sum"), (ax_std, im_std, "Std")):
        finite_im = im[np.isfinite(im)]
        med_im = np.nanmedian(im)
        mad_im = median_abs_deviation(finite_im) if finite_im.size > 0 else np.nan
        im_handle = ax.imshow(im, origin="lower", cmap="viridis", extent=extent,
                              vmin=med_im - 5 * mad_im, vmax=med_im + 5 * mad_im)
        cbar = fig2.colorbar(im_handle, ax=ax)
        cbar.set_label("{0} flux (MJy)".format(title), fontsize=fontsize)
        ax.set_xlim([-2, 2])
        ax.set_xticks([-2, -1, 0, 1, 2])
        ax.set_ylim([-2, 2])
        ax.set_yticks([-2, -1, 0, 1, 2])
        ax.invert_xaxis()
        ax.set_aspect('equal')
        ax.set_xlabel(r"$\Delta$RA (as)", fontsize=fontsize)
        ax.set_ylabel(r"$\Delta$Dec (as)", fontsize=fontsize)
        ax.tick_params(axis='x', labelsize=fontsize)
        ax.tick_params(axis='y', labelsize=fontsize)
        ax.set_title(title, fontsize=fontsize)

    for i_planet, ((x, y), label) in enumerate(zip(xy_coords_list, labels)):
        color = palette[i_planet % len(palette)]
        # Build a per-planet output filename
        if single_planet_no_label:
            planet_out_filename = out_filename
        else:
            planet_out_filename = out_filename.replace(".fits", "_{0}.fits".format(label))

        r2comp_grid = np.sqrt((x_grid - x) ** 2 + (y_grid - y) ** 2)
        kmax, lmax = np.unravel_index(np.nanargmin(r2comp_grid), r2comp_grid.shape)

        spectrum = flux_cube[:, kmax, lmax]
        err = fluxerr_cube[:, kmax, lmax]

        spectrum_Flambda = to_Flambda(spectrum)
        err_Flambda = to_Flambda(err)
        spectrum_Jy = (spectrum * u.MJy).to(u.Jy).value

        if extract_speckles:
            sep_comp = np.sqrt(x ** 2 + y ** 2)
            speckles_mask = (r2star_grid > (sep_comp - 0.05)) * (r2star_grid < (sep_comp + 0.05) * (r2comp_grid > 0.3))
            whereannulus = np.where(speckles_mask)

            speckles = flux_cube[:, whereannulus[0], whereannulus[1]]
            speckle_std = np.nanstd(speckles, axis=1)
            speckle_std[np.where(speckle_std == 0)] = np.nan

            speckle_std_Flambda = to_Flambda(speckle_std)
            speckles_Flambda = (speckles * u.MJy * const.c / (wv_sampling[:, None] * u.um) ** 2).to(u.W * u.m ** -2 / u.um).value
            speckle_std_Jy = (speckle_std * u.MJy).to(u.Jy).value
            speckles_Jy = (speckles * u.MJy).to(u.Jy).value
        else:
            speckle_std_Flambda = None

        # --- Write FITS output for this planet ---
        hdulist_out = fits.HDUList()
        hdulist_out.append(fits.ImageHDU(data=wv_sampling, name='WAVE'))
        hdulist_out.append(fits.ImageHDU(data=spectrum, name='FLUX_MJy'))
        hdulist_out.append(fits.ImageHDU(data=err, name='ERR_MJy'))
        if extract_speckles:
            hdulist_out.append(fits.ImageHDU(data=speckle_std, name='STD_MJy'))
            hdulist_out.append(fits.ImageHDU(data=speckles, name='SPECKLES'))
        hdulist_out.append(fits.ImageHDU(data=spectrum_Flambda, name='FLUX_FLAM'))
        hdulist_out.append(fits.ImageHDU(data=err_Flambda, name='ERR_FLAM'))
        if extract_speckles:
            hdulist_out.append(fits.ImageHDU(data=speckle_std_Flambda, name='STD_FLAM'))
            hdulist_out.append(fits.ImageHDU(data=speckles_Flambda, name='SPECKLES_FLAM'))
        if spline1d is not None:
            hdulist_out.append(spline1d.to_hdu(name='wv_nodes'))
        hdulist_out[0].header['LABEL'] = label
        hdulist_out[0].header['XCOORD'] = x
        hdulist_out[0].header['YCOORD'] = y
        if spline1d is not None:
            # Provenance: spline basis used to model the starlight continuum (SPLBASIS, SPLDEG, SPLNNODE, SPLNPAR, ...)
            spline1d.update_header(hdulist_out[0].header)
            basis_labels = {"cardinal": "cardinal spline", "bspline": "B-spline", "bspline_nak": "not-a-knot B-spline",
                            "catmull_rom": "Catmull-Rom spline"}
            _basis_str = basis_labels[spline1d.basis]
            hdulist_out[0].header['COMMENT'] = (f"Starlight continuum modeled with a degree {spline1d.degree} "
                                                f"{_basis_str} basis on the wv_nodes extension.")
        try:
            hdulist_out.writeto(planet_out_filename, overwrite=True)
        except TypeError:
            hdulist_out.writeto(planet_out_filename, clobber=True)
        hdulist_out.close()

        # --- 1D spectrum: add traces for this planet to the shared Plotly figure ---
        if extract_speckles:
            N_speckles = speckles_Flambda.shape[1]
            speckle_subset = speckles_Flambda[:, ::max(N_speckles // 5, 1)]
            for i in range(speckle_subset.shape[1]):
                fig_spec.add_trace(go.Scatter(
                    x=wv_sampling, y=speckle_subset[:, i], mode='lines',
                    name="speckles " + label, legendgroup=label,
                    opacity=0.5, showlegend=(i == 0),
                    line=dict(color="grey", width=1),
                ), row=1, col=1)
        if wv_nodes is not None:
            # Nodes are drawn above the spectrum, offset by the speckle std if available, else by the error
            node_offset_Flambda = speckle_std_Flambda if extract_speckles else err_Flambda
            marker = dict(symbol='line-ns', size=12, line=dict(color='black', width=2))
            fig_spec.add_trace(go.Scatter(
                x=wv_nodes, y=np.zeros(wv_nodes.shape)+np.nanmean(spectrum_Flambda + 5*node_offset_Flambda), mode='markers',
                marker=marker,
                showlegend=False, hoverinfo='skip', legendgroup=label,
            ), row=1, col=1)
        if extract_speckles:
            upper = spectrum_Flambda + speckle_std_Flambda
            lower = spectrum_Flambda - speckle_std_Flambda
            # Shaded noise band via the 'tonexty' pattern: an invisible upper-bound
            # trace, followed by a lower-bound trace that fills up to the previous one.
            # This is more robust to NaN gaps than the 'toself' polygon-concatenation
            # trick, which can self-intersect and balloon out where speckle_std is NaN.
            fig_spec.add_trace(go.Scatter(
                x=wv_sampling, y=upper, mode='lines', line=dict(width=0),
                connectgaps=True,
                showlegend=False, hoverinfo='skip', legendgroup=label,
            ), row=1, col=1)
            fig_spec.add_trace(go.Scatter(
                x=wv_sampling, y=lower, mode='lines', line=dict(width=0),
                fill='tonexty', fillcolor=hex_to_rgba(color, 0.15),
                connectgaps=True,
                showlegend=False, hoverinfo='skip', legendgroup=label,
            ), row=1, col=1)
        fig_spec.add_trace(go.Scatter(
            x=wv_sampling, y=spectrum_Flambda, mode='lines', name=label,
            legendgroup=label, line=dict(color=color, width=2),
        ), row=1, col=1)

        # --- Same panel, in Jansky, added below the Flambda panel ---
        if extract_speckles:
            speckle_subset_Jy = speckles_Jy[:, ::max(N_speckles // 5, 1)]
            for i in range(speckle_subset_Jy.shape[1]):
                fig_spec.add_trace(go.Scatter(
                    x=wv_sampling, y=speckle_subset_Jy[:, i], mode='lines',
                    name="speckles " + label, legendgroup=label,
                    opacity=0.5, showlegend=False,
                    line=dict(color="grey", width=1),
                ), row=2, col=1)
        if wv_nodes is not None:
            node_offset_Jy = speckle_std_Jy if extract_speckles else (err * u.MJy).to(u.Jy).value
            marker = dict(symbol='line-ns', size=12, line=dict(color='black', width=2))
            fig_spec.add_trace(go.Scatter(
                x=wv_nodes, y=np.zeros(wv_nodes.shape)+np.nanmean(spectrum_Jy + 5*node_offset_Jy), mode='markers',
                marker=marker,
                showlegend=False, hoverinfo='skip', legendgroup=label,
            ), row=2, col=1)
        if extract_speckles:
            upper_Jy = spectrum_Jy + speckle_std_Jy
            lower_Jy = spectrum_Jy - speckle_std_Jy
            fig_spec.add_trace(go.Scatter(
                x=wv_sampling, y=upper_Jy, mode='lines', line=dict(width=0),
                connectgaps=True,
                showlegend=False, hoverinfo='skip', legendgroup=label,
            ), row=2, col=1)
            fig_spec.add_trace(go.Scatter(
                x=wv_sampling, y=lower_Jy, mode='lines', line=dict(width=0),
                fill='tonexty', fillcolor=hex_to_rgba(color, 0.15),
                connectgaps=True,
                showlegend=False, hoverinfo='skip', legendgroup=label,
            ), row=2, col=1)
        fig_spec.add_trace(go.Scatter(
            x=wv_sampling, y=spectrum_Jy, mode='lines', name=label,
            legendgroup=label, showlegend=False, line=dict(color=color, width=2),
        ), row=2, col=1)

        # --- 2D image plot: per-planet annotations only (image itself plotted once, above) ---
        for ax in (ax_sum, ax_std):
            ax.plot(0, 0, "*", color="grey", markersize=10)
            txt = ax.text(0.2, -0.1, 'A', fontsize=fontsize, ha='center', va='top', color="grey")
            txt.set_path_effects([PathEffects.withStroke(linewidth=1, foreground='w')])

            circle = plt.Circle((x, y), 0.2, facecolor='#FFFFFF00', edgecolor='white')
            txt = ax.text(x - 0.2, y, label, fontsize=fontsize, ha='left', va='center', color="black")
            txt.set_path_effects([PathEffects.withStroke(linewidth=1, foreground='w')])
            ax.add_patch(circle)

        results.append({
            'label': label,
            'out_filename': planet_out_filename,
            'wv_sampling': wv_sampling,
            'spectrum_Flambda': spectrum_Flambda,
            'speckle_std_Flambda': speckle_std_Flambda,
        })

    # --- Save the combined interactive 1D spectra as HTML ---
    fig_spec.update_layout(
        template="plotly_white",
        width=1000, height=650,
        margin=dict(l=60, r=20, t=20, b=50),
    )
    fig_spec.update_xaxes(title_text="Wavelength (um)", row=2, col=1)
    # Force standard scientific notation (1.2e-14) instead of Plotly's default
    # SI-prefix ticks (12f, 12a, ...), which are unfamiliar for these units.
    fig_spec.update_yaxes(title_text="Flux (W/m2/um)", exponentformat='e', tickformat='.2e', row=1, col=1)
    fig_spec.update_yaxes(title_text="Flux (Jy)", exponentformat='e', tickformat='.2e', row=2, col=1)
    fig_spec.write_html(out_filename.replace(".fits", "_1dspec.html"))

    # --- Save the combined 2D image as PNG ---
    fig2.savefig(out_filename.replace(".fits", "_im.png"), dpi=200)
    plt.close(fig2)

    return results

def smooth_residual_rows(residual, wavelengths, noise, bad_pixels, star_model, stellar_features=None, nodes=40,
                         mppool=None):
    """
    Smooth each detector row of a star subtraction residual along the wavelengths, with a 1D spline.

    Used by iterative_adi_sdi: what a 3D spline gets wrong is smooth in wavelength, so the smoothed residual
    holds these errors without the noise of the pixels. Each row is fitted with a spline (times the stellar features)
    by normalize_rows, with a weak prior (mean 0, standard deviation: half of the brightest star flux of the row) that
    only matters where a row has no good pixels. The fit is then evaluated on all the pixels of the row between its
    first and last good pixels, so that the bad pixels are filled as well.

    Parameters
    ----------
    residual, wavelengths, noise, bad_pixels, star_model : 2d arrays
        Data minus star model, wavelength (micron), noise, bad pixels (nan = bad, 1 = good) and star model.
    stellar_features : 2d array or None
        Continuum-normalized stellar spectrum at each pixel (None: 1 everywhere).
    nodes : int, 1d array or Spline1D
        Number of evenly spaced Catmull-Rom nodes over the wavelengths of the array, or the nodes.
    mppool : multiprocessing pool or None

    Returns
    -------
    smooth : 2d array
        Smoothed residual, nan outside the first and last good pixels of each row.
    """
    if stellar_features is None:
        stellar_features = np.ones(residual.shape)
    if np.isscalar(nodes):
        nodes = Spline1D(np.linspace(np.nanmin(wavelengths), np.nanmax(wavelengths), int(nodes)), basis="catmull_rom")
    spline = Spline1D.coerce(nodes)
    good = np.isfinite(residual * bad_pixels * noise * star_model * stellar_features * wavelengths) & (noise > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # rows without data
        row_max = np.nanmax(np.where(good, np.abs(star_model), np.nan), axis=1)
    reg_std_map = np.tile(np.where(np.isfinite(row_max) & (row_max > 0), 0.5 * row_max, 1.0)[:, None],
                          (1, spline.n_params))
    _, _, _, _, paras = normalize_rows(np.where(good, residual, np.nan), wavelengths, noise=noise,
                                       badpixs=np.where(good, 1.0, np.nan), stellar_features=stellar_features,
                                       wv_nodes=spline, mppool=mppool, regularization=True,
                                       reg_mean_map=np.zeros(reg_std_map.shape), reg_std_map=reg_std_map)
    smooth = np.full(residual.shape, np.nan)
    for row in np.where(good.any(axis=1))[0]:
        cols = np.where(good[row])[0]
        inside = np.arange(cols[0], cols[-1] + 1)
        inside = inside[np.isfinite(wavelengths[row, inside] * stellar_features[row, inside])]
        model = np.dot(spline.get_spline_model(wavelengths[row, inside]), np.nan_to_num(paras[row]))
        smooth[row, inside] = model * stellar_features[row, inside]
    return smooth


def fit_companion_3dspline(pixels, stamps, spline3d, reg_std_map, wv_ref, companion, out_filename, max_cores=1):
    """
    3D spline fit of a companion model alone, with the noise, bad pixels and prior widths of the star subtraction: this
    is what the 3D spline of the star absorbed of the companion.

    Why: with these fixed, the 3D spline fit is a linear least squares fit, so the fit of (data - companion) is the fit
    of the data minus this one. The star does not have to be fitted again when the companion model changes.

    Parameters
    ----------
    pixels : dict of 1d arrays
        "wavelengths", "ifux", "ifuy", "noise", "bad_pixels" and "star" (stellar features) of the pixels to fit.
    stamps : list
        Stamps of spline3d to fit (those that contain the companion model).
    companion : 1d array
        Companion model at these pixels.
    out_filename : str
        File where the 3D spline is saved, for evaluate_3dspline.

    Returns
    -------
    absorbed : 1d array
        Value of the fit at the pixels (nan: not fitted).
    """
    image = {key: value[None, :] for key, value in pixels.items() if isinstance(value, np.ndarray)}  # 1 row
    dataobj = SimpleNamespace(data=companion[None, :], noise=image["noise"], wavelengths=image["wavelengths"],
                              bad_pixels=image["bad_pixels"], breads_header={"WV_REF": wv_ref},
                              get_ifu_coords=lambda: (image["ifux"], image["ifuy"]))
    model, _, _, _, paras, paras_err, _ = fit_3dspline(dataobj, spline3d, stellar_features=image["star"],
                                                       threshold=np.inf, reg_mean_map=np.zeros(reg_std_map.shape),
                                                       reg_std_map=reg_std_map, max_cores=max_cores, stamps=stamps,
                                                       min_snr=-np.inf)  # the companion model can be negative
    header = spline3d.update_header(fits.Header({"WV_REF": wv_ref}))
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(np.array(paras), name="SPLINE_PARAS0"),
                  fits.ImageHDU(np.array(paras_err), name="SPLINE_PARAS0_ERR")] + spline3d.to_hdus() +
                 [fits.ImageHDU(header=header, name="BREADS")]).writeto(out_filename, overwrite=True)
    return np.array(model[0])


def iterative_adi_sdi(rolls, targetname, start_spectrum, detectors=("nrs1", "nrs2"), n_iter=10, suffix="ADI",
                      sdi=False, subtract_residuals=False, smooth_nodes=40, subtract_OWA=0.3, x_vecs=None, y_vecs=None,
                      numthreads=1, slice_distortion=True, aper_radius=0.15, use_breadspsf=True,
                      two_starts=None, tolerance=0.01, residuals_only=None):
    """
    Spectrum of a companion with ADI (two rolls) or SDI (one roll), with an iterative correction of the
    self-subtraction.

    ADI: the star of each roll is modelled with the 3D spline of the other roll. With subtract_residuals, the residuals
    of that 3D spline in the same dither are subtracted too, pixel by pixel on the detector: one 3D spline assumes the
    same PSF in all the exposures, but it changes a little with the position of the star on the slices, and these
    errors are the same in two rolls with the same dithers and the star at the same position (see the HIP 65426
    tutorial). SDI: the star is modelled with the 3D spline of the same data, with fewer wavelength nodes.

    ADI only works if the PSF is the same in both rolls: take them the same day. Weeks apart, the speckles change by
    about 30% (programs 1414, 3399 and 4982).

    In both cases the 3D spline has absorbed a part of the companion. Each iteration:
      1. companion model = spectrum of the previous iteration x BreadsPSF; what the 3D spline absorbed of it is
         computed (fit_companion_3dspline) and removed from the star model (and from the residuals);
      2. the star is subtracted and the spectrum of the companion is extracted in each roll (cube_extraction in mode
         "ASDI", extract_spectrum), then averaged over the rolls (weights: pipeline errors).
    The 3D splines of the star are never fitted again. The pixels that they rejected as bad are not used.

    SDI converges slowly. The iterations are linear, so after 3 of them, the companion model of each new one is extrapolated
    from the previous ones (reduced rank extrapolation): it only jumps ahead, and a real iteration always follows. The
    spectrum returned is the one extracted in the last iteration, not an extrapolation.

    How it converges: with P_i the companion spectrum of iteration i and D_i its difference with the solution,
    D_i+1 = extract(3d_spline(PSF * D_i)). The spline cannot reproduce all of a point source, so D shrinks, but slowly where
    it nearly can (smooth continuum in SDI). There, the change between iterations is tiny while D is still large, so a small
    change does not mean that it has converged. two_starts is the safe check: the iterations are done from a too faint and
    from a too bright spectrum, on both sides of the solution, until they agree.

    Parameters
    ----------
    rolls : dict {label: dict}
        Two rolls for ADI, one or two for SDI. Keys of each roll:
        "cal_files": {"nrs1": list, "nrs2": list}, the files of the 3D spline fit;
        "utils_dir", "out_dir": folders (intermediate products; cubes and spectra);
        "contnorm": {"nrs1": file, "nrs2": file}, combined 1D stellar spectra;
        "spline3d_files": (contnorm file, starsub file), outputs of compute_3dsplines_joint without subtract_comp;
        "companion_xy": dRA, dDec (arcsec) of the companion in this roll;
        "coords_filename" (one centroid file) or "coords_filename_filter" (one per exposure), as for the 3D splines.
    targetname : str
        Name of the star for the coordinates.
    start_spectrum : dict {detector: (wavelengths, flux)}
        Companion spectrum (micron, MJy) of the first iteration, for both detectors, each used in the range of its detector
        only. A detector that is not in detectors keeps it in all the iterations.
    detectors : list of str
        Detectors to extract. The spectrum of the other one stays the starting one.
    n_iter : int
        Number of iterations, with the last one (SDI: at least 10); the largest number with two_starts. n_iter=1: one
        iteration with start_spectrum as the companion model.
    suffix : str
        Used in the names of the products: <suffix>_it<k>.
    sdi : bool
        If True, SDI in both rolls: the star of each roll is modelled with its own 3D spline, not the one of the other
        roll, and the two spectra are averaged. With one roll, it is always SDI.
    subtract_residuals : bool
        Also subtract the residuals of the other roll (needs two rolls with the same dithers).
    smooth_nodes : int or None
        Nodes of the splines that smooth these residuals along the wavelengths (smooth_residual_rows). None: not
        smoothed, and their noise is added to the noise of the data.
    subtract_OWA : float
        Radius (arcsec) of the companion model.
    x_vecs, y_vecs : dicts {label: 1d array} or None
        Grids (arcsec, sky) of the cubes of the last iteration. None: small grid around the companion, as for the other
        iterations (then without speckle spectra).
    numthreads, slice_distortion, aper_radius, use_breadspsf :
        As in cube_extraction and compute_3dsplines_joint.
    two_starts : None or (float, float)
        If not None, the iterations are done twice (twice the time), started from start_spectrum times these two factors,
        too faint and too bright, e.g. (0, 2). They stop when the two spectra agree (tolerance), or after n_iter iterations.
        The last iteration is then done once, with the average of the two as the companion model.
    tolerance : float
        two_starts only: the two spectra agree if they differ by less than tolerance x the median flux of start_spectrum (in
        the detectors extracted) at every wavelength, e.g. 0.01 for 1%.

    residuals_only : str or None
        sdi with subtract_residuals only: label of a roll used only for its residuals. Its spectrum is not extracted, nor
        averaged with the one of the other roll (e.g. if it is much noisier).

    Returns
    -------
    spectra : dict {detector: dict}
        "wv", "flux", "error" (last iteration, average of the rolls; error: noise of the pixels only, without its
        amplification by the correction nor the speckles: use the scatter of the same extraction at places without a
        companion), "model" (companion model of the last iteration) and
        "iterations" (flux of all the iterations). With two_starts, also "converged" (bool; if False, a warning is raised and
        the flux still depends on the start), "start_difference" (too bright - too faint, at the last comparison),
        "iterations_faint" and "iterations_bright"; "iterations" is then their average, and the last one. Also saved in the out_dir of the first roll,
        <suffix>_<detector>_1dspectrum.fits.
    """
    labels = list(rolls)
    if len(labels) not in (1, 2) or (subtract_residuals and len(labels) != 2):
        raise ValueError("rolls: two rolls for ADI or subtract_residuals, one or two for SDI.")
    if residuals_only is not None and not (sdi and subtract_residuals and residuals_only in labels):
        raise ValueError("residuals_only: label of one of the two rolls, with sdi and subtract_residuals.")
    extracted = [label for label in labels if label != residuals_only]
    other = dict(zip(labels, labels[::-1]))  # roll whose residuals are subtracted
    reference = dict(zip(labels, labels)) if sdi else other  # roll whose 3D spline models the star
    if two_starts is not None and n_iter < 2:
        raise ValueError("two_starts needs n_iter >= 2.")
    if subtract_residuals:
        for det in detectors:
            dithers = [[os.path.basename(f).split("_")[2] for f in rolls[label]["cal_files"][det]] for label in labels]
            if dithers[0] != dithers[1]:
                raise ValueError("The two rolls do not have the same dithers.")

    ##### Once: 3D spline, stamps that contain the companion model, and their limits in the scaled coordinates of the nodes
    fits_3d = {}
    for label, roll in rolls.items():
        os.makedirs(roll["out_dir"], exist_ok=True)
        contnorm_filename, starsub_filename = roll["spline3d_files"]
        with fits.open(contnorm_filename) as hdulist:
            star_func = interp1d(hdulist["WAVE"].data, hdulist["COM_FLUXES"].data, bounds_error=False, fill_value=1)
            _, reg_std_map = contnorm_prior_3dspline(hdulist["SPLINE_PARAS0"].data, hdulist["BREADS"].header["3DSPLNFL"])
        with fits.open(starsub_filename) as hdulist:
            spline3d = Spline3D.from_hdulist(hdulist)
            wv_ref = hdulist["BREADS"].header["WV_REF"]
            file_ids = {value: int(key[4:]) for key, value in hdulist["BREADS"].header.items()
                        if key.startswith("FILE") and key[4:].isdigit()}
        header = fits.getheader(roll["cal_files"][detectors[0]][0], 1)
        x, y = rotate_coordinates(*[np.array([c]) for c in roll["companion_xy"]],
                                  -(header["ROLL_REF"] + header["V3I_YANG"]), flipx=False)
        scales = wv_ref / np.array([np.min(spline3d.wv_nodes), np.max(spline3d.wv_nodes)])
        (x0, x1), (y0, y1) = [(np.min((c[0] - subtract_OWA) * scales), np.max((c[0] + subtract_OWA) * scales))
                              for c in (x, y)]
        xn, yn = spline3d.x_nodes, spline3d.y_nodes
        stamps = [(k0, k1, k2, k3, l0, l1, l2, l3, m0, m1) for k0, k1, k2, k3, l0, l1, l2, l3, m0, m1 in spline3d.stamps()
                  if xn[k3] > x0 and xn[k0] < x1 and yn[l3] > y0 and yn[l0] < y1]
        limits = (min(xn[s[0]] for s in stamps), max(xn[s[3]] for s in stamps),
                  min(yn[s[4]] for s in stamps), max(yn[s[7]] for s in stamps))
        fits_3d[label] = dict(star_func=star_func, reg_std_map=reg_std_map, spline3d=spline3d, wv_ref=wv_ref,
                              file_ids=file_ids, stamps=stamps, limits=limits)

    ##### Once: pixels of each roll around its companion (to fit it) and around the one of the reference roll (to correct
    ##### the star model), and residuals. Each pixel is known by its file (detector, dither) and its index in the image.
    own, near_reference, residuals = {}, {}, {}
    for label, roll in rolls.items():
        own[label], near_reference[label] = [], []
        with fits.open(roll["spline3d_files"][1], memmap=True) as hdulist:
            for det in ("nrs1", "nrs2"):
                dataobjs = _prepare_cal_dataobj_list(roll["cal_files"][det], roll["utils_dir"], targetname,
                                                     roll["contnorm"][det], coords_filename=roll.get("coords_filename"),
                                                     coords_filename_filter=roll.get("coords_filename_filter"),
                                                     slice_distortion=slice_distortion)
                for dither, dataobj in enumerate(dataobjs):
                    if roll.get("coords_filename") is not None:
                        dataobj.apply_coords_offset(coords_filename=roll["coords_filename"])
                    ifux, ifuy = dataobj.get_ifu_coords()
                    wavelengths, shape = dataobj.wavelengths, dataobj.data.shape
                    first_row = fits_3d[label]["file_ids"][os.path.basename(roll["cal_files"][det][dither])] * shape[0]
                    rows = slice(first_row, first_row + shape[0])
                    # fitted: pixels used by the last star fit (they have a star model), which the fit of the companion must use
                    # too. bad_pixels: also without those rejected after that fit, e.g. the brightest ones of the companion.
                    fitted = np.where(np.isfinite(hdulist["STARMODEL"].data[rows]), 1.0, np.nan)
                    bad_pixels = fitted * hdulist["BADPIX"].data[rows]
                    psf = np.nan_to_num(project_psf_model(dataobj, mode="breadspsf", centroid=list(roll["companion_xy"]),
                                                          OWA=subtract_OWA, use_breadspsf=use_breadspsf,
                                                          linear_interp=False))
                    for which, pixel_list in ((label, own[label]), (reference[label], near_reference[label])):
                        x0, x1, y0, y1 = fits_3d[which]["limits"]
                        with np.errstate(invalid="ignore"):
                            scale = fits_3d[which]["wv_ref"] / wavelengths
                            index = np.flatnonzero((ifux * scale > x0) & (ifux * scale < x1) &
                                                   (ifuy * scale > y0) & (ifuy * scale < y1))
                        pixels = {key: image.reshape(-1)[index].astype(float) for key, image in (
                            ("wavelengths", wavelengths), ("ifux", ifux), ("ifuy", ifuy), ("noise", dataobj.noise),
                            ("bad_pixels", fitted), ("psf", psf))}
                        pixels["star"] = fits_3d[which]["star_func"](pixels["wavelengths"])
                        pixel_list.append(((det, dither), index, pixels))
                    if subtract_residuals and det in detectors:
                        residual, star_model = [np.array(hdulist[name].data[rows], dtype=float)
                                                for name in ("IM_SUB", "STARMODEL")]
                        residual[~np.isfinite(residual * star_model * bad_pixels * dataobj.noise)] = np.nan
                        residuals[label, det, dither] = dict(
                            residual=residual, noise=dataobj.noise, wavelengths=wavelengths, bad_pixels=bad_pixels,
                            star_model=star_model, stellar_features=fits_3d[label]["star_func"](wavelengths))

    ##### Iterations. runs: {name: companion spectrum}, one run, or two that start too faint and too bright
    # each starting spectrum is cut to its detector: one that also covers the other detector would be mixed with its spectrum
    grating = fits.getheader(rolls[labels[0]]["cal_files"][detectors[0]][0])["GRATING"].strip()
    if sorted(start_spectrum) != ["nrs1", "nrs2"]:
        raise ValueError("start_spectrum: give both detectors (0 if there is no companion flux).")
    start = {}
    for det, (wv, flux) in start_spectrum.items():
        wv_range = default.wv_sampling_dict[grating][det][[0, -1]]
        inside = (np.array(wv) >= wv_range[0]) & (np.array(wv) <= wv_range[1])
        start[det] = (np.array(wv)[inside], np.array(flux)[inside])
    runs = {"": start}
    if two_starts is not None:
        if min(two_starts) >= 1 or max(two_starts) <= 1:
            raise ValueError("two_starts: one factor below 1 (too faint) and one above 1 (too bright).")
        # The two starts also have different shapes (waves of +-50%, 1.5 periods per detector): their difference must have all the
        # slow spectral shapes to show that they are forgotten. A detector that is not extracted keeps start_spectrum.
        reference_flux = np.nanmedian(np.abs(np.concatenate([start[det][1] for det in detectors])))
        wave = {det: 1 + 0.5 * np.sin(3 * np.pi * (wv - wv[0]) / np.ptp(wv)) for det, (wv, _) in start.items()}
        runs = {run: {det: (wv, flux * factor * wave[det] if det in detectors else flux)
                      for det, (wv, flux) in start.items()}
                for run, factor in (("_faint", min(two_starts)), ("_bright", max(two_starts)))}
    iterations, errors, wvs = {run: {det: [] for det in detectors} for run in runs}, {}, {}
    history = {run: ([], []) for run in runs}  # companion models (in) and extracted spectra (out), detectors concatenated
    iteration, converged = 0, False
    memories = {(label, det): {} for label in labels for det in detectors}  # prepared exposures, see cube_extraction
    while True:
        iteration += 1
        last = iteration == n_iter or converged
        full = last and x_vecs is not None  # full image for the last one

        if last and two_starts is not None:
            # last iteration: once, from the average of the two runs
            runs = {"": {det: (wv, (flux + runs["_bright"][det][1]) / 2) for det, (wv, flux) in runs["_faint"].items()}}
            iterations[""] = {det: [] for det in detectors}
        model = dict(runs.get("", {}))

        for run, spectra in runs.items():
            start_time = time.time()
            name = f"{suffix}_it{iteration}{run}"

            # 1. what the 3D spline of each roll absorbed of its companion; the rest is in its residuals
            companion_files = {}
            for label, roll in rolls.items():
                pixels = {key: np.concatenate([p[2][key] for p in own[label]]) for key in own[label][0][2]}
                # one spectrum for both detectors, interpolated where nothing is extracted between them (the companion is there too)
                wv, flux = [np.concatenate([spectrum[k] for spectrum in spectra.values()]) for k in range(2)]
                order = np.argsort(wv)
                order = order[np.isfinite(flux[order])]
                companion = pixels["psf"] * np.interp(pixels["wavelengths"], wv[order], flux[order])
                companion_files[label] = os.path.join(roll["out_dir"], f"{name}_{label}_companion_3dspline.fits")
                fit = fits_3d[label]
                absorbed = fit_companion_3dspline(pixels, fit["stamps"], fit["spline3d"], fit["reg_std_map"], fit["wv_ref"],
                                                  companion, companion_files[label], max_cores=numthreads)
                if subtract_residuals and other[label] in extracted:  # the residuals of this roll are used
                    left = np.split(np.nan_to_num(companion - absorbed), np.cumsum([p[1].size for p in own[label]])[:-1])
                    to_smooth = {}  # rows with the companion, all the exposures with the same wavelength range together
                    for ((det, dither), index, _), companion_left in zip(own[label], left):
                        if det not in detectors:
                            continue
                        r = residuals[label, det, dither]
                        clean = r["residual"].copy()
                        clean.reshape(-1)[index] -= companion_left
                        if smooth_nodes is None:
                            r["map"] = clean
                            continue
                        wv_range = (np.nanmin(r["wavelengths"]), np.nanmax(r["wavelengths"]))
                        if "map" in r:
                            to_smooth.setdefault(wv_range, []).append((r, clean, np.unique(index // clean.shape[1])))
                        else:  # the first time, all the rows
                            to_smooth[wv_range, det, dither] = [(r, clean, np.arange(clean.shape[0]))]
                            r["map"] = np.full(clean.shape, np.nan)
                    for key, exposures in to_smooth.items():
                        wv_min, wv_max = key[0] if len(key) == 3 else key
                        nodes = Spline1D(np.linspace(wv_min, wv_max, smooth_nodes), basis="catmull_rom")
                        rows = [changed for _, _, changed in exposures]
                        if sum(map(len, rows)) == 0:
                            continue
                        with Pool(numthreads) as mypool:
                            smooth = smooth_residual_rows(
                                np.concatenate([clean[changed] for _, clean, changed in exposures]),
                                *[np.concatenate([r[name_][changed] for r, _, changed in exposures]) for name_ in (
                                    "wavelengths", "noise", "bad_pixels", "star_model", "stellar_features")],
                                nodes=nodes, mppool=mypool)
                        for (r, _, changed), values in zip(exposures, np.split(smooth, np.cumsum([len(q) for q in rows])[:-1])):
                            r["map"][changed] = values

            # 2. star subtraction and extraction in each roll
            new = {det: ([], []) for det in detectors}
            for label in extracted:
                roll, ref = rolls[label], reference[label]
                pixels = {key: np.concatenate([p[2][key] for p in near_reference[label]]) for key in near_reference[label][0][2]}
                absorbed = evaluate_3dspline(pixels["ifux"][None, :], pixels["ifuy"][None, :], pixels["wavelengths"][None, :],
                                             companion_files[ref], stellar_features=pixels["star"][None, :],
                                             max_cores=numthreads)[0][0]
                absorbed = np.split(np.nan_to_num(absorbed), np.cumsum([p[1].size for p in near_reference[label]])[:-1])
                for det in detectors:
                    maps = []  # subtracted in addition to the 3D spline of the reference
                    for ((pixel_det, dither), index, _), correction in zip(near_reference[label], absorbed):
                        if pixel_det == det:
                            subtract_map = (residuals[other[label], det, dither]["map"].copy() if subtract_residuals
                                            else np.zeros(shape))
                            subtract_map.reshape(-1)[index] -= correction
                            maps.append(subtract_map)
                    noise_maps = None
                    if subtract_residuals and smooth_nodes is None:
                        others = [residuals[other[label], det, k] for k in range(len(maps))]
                        noise_maps = [np.where(np.isfinite(r["residual"]), r["noise"], 0) for r in others]
                    xy = roll["companion_xy"]
                    x_vec, y_vec = (x_vecs[label], y_vecs[label]) if full else [c + 0.05 * np.arange(-1, 2) for c in xy]
                    program, sequence = os.path.basename(roll["cal_files"][det][0]).split("_")[:2]
                    grating = fits.getheader(roll["cal_files"][det][0])["GRATING"].strip()
                    stem = os.path.join(roll["out_dir"], f"{program}_{sequence}_{det}_{grating}_{name}")
                    with Pool(numthreads) as mypool:
                        cube_extraction(roll["cal_files"][det], roll["utils_dir"], roll["out_dir"], roll["contnorm"][det],
                                        mode="ASDI", suffix=name, x_vec=x_vec, y_vec=y_vec, aper_radius=aper_radius,
                                        coords_filename=roll.get("coords_filename"),
                                        coords_filename_filter=roll.get("coords_filename_filter"),
                                        ASDI_contnorm_3dspline_filename=rolls[ref]["spline3d_files"][0],
                                        ASDI_starsub_3dspline_filename=rolls[ref]["spline3d_files"][1], mppool=mypool,
                                        targetname=targetname, use_stpsf=False, use_breadspsf=use_breadspsf, overwrite=True,
                                        load_pickle=False, save_pickle=False, slice_distortion=slice_distortion,
                                        subtract_maps=maps, subtract_maps_noise=noise_maps, only_rows_near_grid=not full,
                                        memory=None if full else memories[label, det],
                                        N_pix_min=None if full else 10,
                                        starsub_3dspline_filename=roll["spline3d_files"][1])
                    extract_spectrum(stem + "_cube.fits", stem + "_1dspectrum.fits", tuple(xy), extract_speckles=full)
                    with fits.open(stem + "_1dspectrum.fits") as hdulist:
                        new[det][0].append(hdulist["FLUX_MJy"].data.astype(float))
                        new[det][1].append(hdulist["ERR_MJy"].data.astype(float))
                        wvs[det] = hdulist["WAVE"].data.astype(float)
                    if label != extracted[-1]:
                        continue
                    # average of the rolls
                    flux, error = np.array(new[det][0]), np.array(new[det][1])
                    with np.errstate(invalid="ignore", divide="ignore"):
                        weights = np.where(np.isfinite(flux) & (error > 0), 1 / error ** 2, 0)
                        flux = np.where(weights.sum(0) > 0, np.sum(weights * np.nan_to_num(flux), 0) / weights.sum(0), np.nan)
                        errors[det] = np.where(weights.sum(0) > 0, 1 / np.sqrt(weights.sum(0)), np.nan)
                    iterations[run][det].append(flux)
            # change of the spectrum in this iteration
            changes, models = [], []
            for det in detectors:
                previous_wv, previous = spectra[det]
                good = np.isfinite(previous)
                models.append(np.interp(wvs[det], previous_wv[good], previous[good], left=np.nan, right=np.nan))
                difference = iterations[run][det][-1] - models[-1]
                changes.append(f"{det} {1e12 * np.sqrt(np.nanmean(difference ** 2)):.2f}")
                if two_starts is None and last and np.sqrt(np.nanmean(difference ** 2)) > 0.1 * np.nanmedian(errors[det]):
                    warnings.warn(f"{name} {det}: not converged, the last spectrum differs from its companion model by more "
                                  f"than 10% of the errors. Use more iterations.")
                # where no spectrum is extracted (ends of the detectors): nan, i.e. interpolated between the detectors, and constant
                # at the ends of the band (not the start, which would never be updated there)
                good = np.isfinite(iterations[run][det][-1])
                edges = (wvs[det] < wvs[det][good][0]) | (wvs[det] > wvs[det][good][-1])
                spectra[det] = (wvs[det], np.where(edges, np.nan, iterations[run][det][-1]))
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {name}: {(time.time() - start_time) / 60:.1f} min; rms change of "
                  f"the companion spectrum (uJy): {', '.join(changes)}", flush=True)
            if last:
                break

            # jump ahead: with 3 iterations or more, the model of the next one is extrapolated: the weighted sum of the last
            # spectra (weights that sum to 1) that minimizes the combined change (out - in)
            history[run][0].append(np.concatenate(models))
            history[run][1].append(np.concatenate([iterations[run][det][-1] for det in detectors]))
            inputs, outputs = [np.array(h[-6:]) for h in history[run]]
            if len(outputs) >= 3:
                good = np.isfinite(inputs).all(axis=0) & np.isfinite(outputs).all(axis=0)
                steps = (outputs - inputs)[:, good]
                products = np.dot(steps, steps.T)
                products += 1e-10 * np.trace(products) * np.eye(len(steps))
                weights = np.linalg.solve(products, np.ones(len(steps)))
                jump = np.concatenate([spectra[det][1] for det in detectors])
                jump[good] = np.dot(weights / weights.sum(), outputs[:, good])
                for det, values in zip(detectors, np.split(jump, np.cumsum([wvs[det].size for det in detectors])[:-1])):
                    spectra[det] = (wvs[det], values)

        if last:
            break
        if two_starts is not None:
            # difference between the two runs, at each wavelength. It has no noise: the data are the same.
            start_difference, fractions = {}, []  # fractions: largest difference over the wavelengths
            for det in detectors:
                start_difference[det] = iterations["_bright"][det][-1] - iterations["_faint"][det][-1]
                fractions.append(np.nanmax(np.abs(start_difference[det])) / reference_flux)
            converged = max(fractions) < tolerance
            print(f"{suffix}_it{iteration}: largest |too bright - too faint| = " + ", ".join(
                f"{det} {100 * fraction:.2f}%" for det, fraction in zip(detectors, fractions)) +
                f" of the median flux of start_spectrum ({1e12 * reference_flux:.0f} uJy){': converged' if converged else ''}", flush=True)
    if two_starts is not None and not converged:
        warnings.warn(f"{suffix}: NOT CONVERGED after {n_iter} iterations: the spectra started too faint and too bright still "
                      f"differ by more than {100 * tolerance:g}% of its median flux. The flux depends on the start; see "
                      "start_difference (START_DIFF_MJy).")

    results = {}
    grating = fits.getheader(rolls[labels[0]]["cal_files"][detectors[0]][0])["GRATING"].strip()
    for det in detectors:
        model_wv, model_flux = model[det]
        good = np.isfinite(model_flux)
        results[det] = dict(wv=wvs[det], flux=iterations[""][det][-1], error=errors[det],
                            model=np.interp(wvs[det], model_wv[good], model_flux[good], left=np.nan, right=np.nan),
                            iterations=np.array(iterations[""][det]))
        keys = [("wv", "WAVE"), ("flux", "FLUX_MJy"), ("error", "ERR_MJy"), ("model", "MODEL_MJy"), ("iterations", "ITERATIONS")]
        if two_starts is not None:
            faint, bright = [np.array(iterations[run][det]).reshape(-1, wvs[det].size) for run in ("_faint", "_bright")]
            results[det].update(iterations=np.vstack([(faint + bright) / 2, results[det]["iterations"]]), converged=converged,
                                iterations_faint=faint, iterations_bright=bright, start_difference=start_difference[det])
            keys += [("iterations_faint", "ITER_FAINT"), ("iterations_bright", "ITER_BRIGHT"),
                     ("start_difference", "START_DIFF_MJy")]
        hdulist = fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(results[det][key], name=hdu_name) for key, hdu_name in keys])
        hdulist[0].header["GRATING"], hdulist[0].header["N_ITER"] = grating, iteration
        if two_starts is not None:
            hdulist[0].header["CONVERGE"] = (bool(converged), "spectra from two starts agree within TOLERANC")
            hdulist[0].header["TOLERANC"] = (tolerance, "largest difference / median start_spectrum")
        hdulist[0].header["RESSUB"] = (subtract_residuals, "residuals of the other roll subtracted")
        hdulist.writeto(os.path.join(rolls[labels[0]]["out_dir"], f"{suffix}_{det}_1dspectrum.fits"), overwrite=True)
    return results


def _nanmedian_chunk_task(paras):
    rows_chunk, half_width = paras
    return generic_filter(
        rows_chunk,
        function=np.nanmedian,
        size=(1, 2 * half_width + 1),
        mode='reflect'
    )


def compute_breads_flatfield(cal_files, utils_dir,combined_contnorm_spec_filename,
                    suffix=None,contnorm_suffix=None,
                    mppool=None,
                    overwrite=False,
                    targetname=None,
                    smooth_kernel_half_width=None):

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)

    grating = fits.getheader(cal_files[0])['GRATING'].strip()
    detector = fits.getheader(cal_files[0])['DETECTOR'].strip().lower()

    if suffix is None:
        suffix = grating+"_flatfield"

    splitbasename = os.path.basename(cal_files[0]).split("_")
    flatfield_output_filename = os.path.join(utils_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + detector + "_" + suffix+".fits")
    if not overwrite and os.path.exists(flatfield_output_filename):
        with fits.open(flatfield_output_filename) as hdulist:
            _priheader = hdulist[0].header
            _extheader = hdulist[1].header
            breads_flatfield = hdulist['flat'].data
            breads_flatfield_err = hdulist['err'].data
            total_flux_map = hdulist['flux'].data
            med_res_map = hdulist['res'].data
            std_res_map = hdulist['res_std'].data
            wv_nodes = Spline1D.from_hdulist(hdulist) # nodes and spline basis
            _breads_header = hdulist['BREADS'].data

        return breads_flatfield,breads_flatfield_err,total_flux_map,med_res_map,std_res_map
    else:
        model_list = []
        res_list = []
        for filename in cal_files:
            print(filename)
            dataobj = JWSTNirspec_cal(filename, utils_dir=utils_dir)

            if contnorm_suffix is not None:
                dataobj.default_filenames["compute_starspectrum_contnorm"] = dataobj.default_filenames["compute_starspectrum_contnorm"].replace(".fits", "_" + contnorm_suffix + ".fits")
                dataobj.default_filenames["compute_starsubtraction"] = dataobj.default_filenames["compute_starsubtraction"].replace(".fits", "_" + contnorm_suffix + ".fits")
                # the bad pixels are cached in (and reloaded from) the star subtraction file
                dataobj.default_filenames["compute_advanced_badpix"] = dataobj.default_filenames["compute_starsubtraction"]

            hdulist = fits.open(dataobj.default_filenames["compute_starspectrum_contnorm"])
            spline_paras0 = hdulist['SPLINE_PARAS0'].data
            if 'STELLAR_FEATURES' in hdulist:
                stellar_features0 = hdulist['STELLAR_FEATURES'].data
                with_3dspline_prior = True
            else:
                stellar_features0 = None
                with_3dspline_prior = False
            wv_nodes = Spline1D.from_hdulist(hdulist) # nodes and spline basis
            hdulist.close()

            # Define a series of processing tasks to be performed on each input file.
            # coords_filename = glob(fitpsf_filename.replace(".fits","_poly_centroid*.txt"))[0]
            preproc_task_list = [
                                     ["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}],
                                     ["compute_coordinates_arrays", {'targname': targetname}]
                                ]

            if with_3dspline_prior:
                _task = ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                     "load_starspectrum_contnorm": None}]
            else:
                _task = ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool,
                                                     "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                     "load_starspectrum_contnorm": dataobj.default_filenames["compute_starspectrum_contnorm"]}]
            preproc_task_list.append(_task)

            dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

            with fits.open(dataobj.default_filenames["compute_starsubtraction"]) as hdul:
                model = hdul["STARMODEL"].data
                res = hdul["IM_SUB"].data


            if smooth_kernel_half_width is not None:
                n_chunks = mppool._processes*3  # or however many workers you have
                row_chunks = np.array_split(res, n_chunks, axis=0)
                paras_list = [(chunk, smooth_kernel_half_width) for chunk in row_chunks]
                pool_out = [o for o in progressbar.progressbar(mppool.imap(_nanmedian_chunk_task, paras_list),
                                                                max_value=len(paras_list), min_poll_interval=1)]
                smoothed = np.concatenate(pool_out, axis=0)

                res -= smoothed
                model += smoothed


            # plt.plot(res[740,:])
            # plt.plot(model[740,:])
            # plt.plot(res[740,:]/model[740,:])
            # plt.show()
            model_list.append(model)
            res_list.append(res)

            # plot_row = 740
            # plt.plot((res[plot_row, :] / model[plot_row, :]) + 1, color="grey")

            # plt.subplot(1,3,1)
            # plt.imshow(res,origin="lower")
            # plt.clim([100,100])
            # plt.subplot(1,3,2)
            # plt.imshow(model,origin="lower")
            # plt.clim([100,100])
            # plt.subplot(1,3,3)
            # plt.imshow(res/model,origin="lower")
            # plt.clim([-0.1,0.1])
            # plt.show()

        model_arr = np.array(model_list)
        res_arr = np.array(res_list)


        breads_flatfield_err = np.nanstd(res_arr / model_arr, axis=0)/np.sqrt(model_arr.shape[0])
        breads_flatfield = np.nanmedian(res_arr / model_arr, axis=0) + 1
        # breads_flatfield[np.where(breads_flatfield<=0.1)] = np.nan
        total_flux_map = np.nansum(model_arr, axis=0)
        med_res_map = np.nanmedian(res_arr, axis=0)
        std_res_map = np.nanstd(res_arr, axis=0)

        # print("coucou")
        # print(np.nanvar(res_arr[:,740,:]))
        # print(np.nanvar(res_arr[:,740,:]-med_res_map[None,740,:]))
        # print(np.nanvar(res_arr[:,740,:]-(np.nanmedian(res_arr / model_arr, axis=0))[None,740,:]*model_arr[:,740,:]))
        # exit()
        # plt.show()

        # filepath = "/stow/jruffio/data/JWST/crds_cache/references/jwst/nirspec/flat_backup/jwst_nirspec_sflat_0215.fits"
        # with fits.open(filepath) as hdul:
        #     crds_flat = hdul["SCI"].data
        #     DQ = hdul["DQ"].data
        # plt.plot(crds_flat[plot_row, :], color="orange", label="CRDS SFLAT")
        # plt.plot(breads_flatfield[plot_row,:],color="blue",label="Flat from residuals")
        # plt.legend()

        # plt.figure()
        # plt.imshow(breads_flatfield, origin="lower")
        # plt.clim(0.9, 1.1)
        # plt.show()

        hdulist = fits.HDUList()
        hdulist.append(fits.PrimaryHDU(header=dataobj.priheader))
        hdulist.append(fits.ImageHDU(data=breads_flatfield, header=dataobj.extheader, name="flat"))
        hdulist.append(fits.ImageHDU(data=breads_flatfield_err, name='err'))
        hdulist.append(fits.ImageHDU(data=total_flux_map, name='flux'))
        hdulist.append(fits.ImageHDU(data=med_res_map, name='res'))
        hdulist.append(fits.ImageHDU(data=std_res_map, name='res_std'))
        hdulist.append(wv_nodes.to_hdu(name='wv_nodes'))
        hdulist.append(fits.ImageHDU(header=dataobj.breads_header, name='BREADS'))
        hdulist.writeto(flatfield_output_filename, overwrite=True)
        hdulist.close()

        return breads_flatfield,breads_flatfield_err,total_flux_map,med_res_map,std_res_map

def compute_snr_grid(cal_files, utils_dir, out_dir,
                    combined_contnorm_spec_filename,
                     photfilter_filename,
                    coords_filename=None,coords_filename_filter=None,
                    model_dict=None,model_grid_h5py=None,grid_paras=None,grid_para_names=("temps","loggs"),
                     N_KL=3,
                    suffix=None,contnorm_suffix=None,
                    x_vec=None,y_vec=None,rv_vec=None,
                    mask_charge_transfer_radius=None,ra_dec_point_sources=None,fix_fitting_region_around_xy=None,
                    aper_radius=0.15,
                    mppool=None,
                    overwrite=False,
                    targetname=None,
                    use_stpsf=False, use_breadspsf=True,
                    ifucoords=False,
                     scale_noise=True,
                     flatfield = None,subtract_map=None, threshold_badpix=10, return_fm=False, slice_distortion=None,
                     subtract_map_noise=None):
    # subtract_map_noise: None (default) or a 2D noise map (1 sigma, same units as the data) of subtract_map, added in
    # quadrature to the noise of the data, since subtracting a noisy map adds its noise (e.g. the noise of the other
    # roll's exposure whose residual is subtracted; 0 where nothing is subtracted).
    # threshold_badpix: outlier threshold of the bad pixel identification (compute_advanced_badpix, cached in the
    # star subtraction file of each cal file; move that file aside to recompute it with another threshold).
    # return_fm: if True, skip the grid search and return (dataobj, fm_func, fm_paras) of the first cal file, set up
    # exactly as for the S/N map, e.g. to look at the forward model fit at one position with breads.fit.fitfm.
    # slice_distortion: None (default, no correction), True (default file of the grating and detector in
    # $BREADS_DATA/NIRSpec_slice_distortion), a file name, or a dict {detector: file name}. Applied to the coordinates
    # of each cal file after its preprocessing and before the centroid correction (JWSTNirspec_cal.apply_slice_distortion).

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
        use_stpsf = False

    if suffix is None:
        suffix = "snr"

    grating = fits.getheader(cal_files[0])['GRATING'].strip()
    detector = fits.getheader(cal_files[0])['DETECTOR'].strip().lower()

    if x_vec is None:
        x_vec = np.arange(-2, 2, 0.05)
    if y_vec is None:
        y_vec = np.arange(-2, 2, 0.05)
    if rv_vec is None:
        rv_vec = np.array([0])

    flux_arr_list=[]
    fluxerr_arr_list=[]
    log_prob_list=[]
    rchi2_list = []
    for filename in cal_files:
        print(filename)

        grid_search_output_filename = os.path.join(out_dir, os.path.basename(filename).replace(".fits", "_"+ suffix + ".fits"))
        if not overwrite and not return_fm and os.path.exists(grid_search_output_filename):
            with fits.open(grid_search_output_filename) as hdulist:
                _priheader = hdulist[0].header
                _extheader = hdulist[1].header
                flux_arr = hdulist['flux_arr'].data
                fluxerr_arr = hdulist['fluxerr_arr'].data
                log_prob = hdulist['log_prob'].data
                rchi2 = hdulist['rchi2'].data
                x_vec = hdulist['x_vec'].data
                y_vec = hdulist['y_vec'].data
                rv_vec = hdulist['rv_vec'].data
                wv_nodes = Spline1D.from_hdulist(hdulist) # nodes and spline basis
                _breads_header = hdulist['BREADS'].data

                # from scipy.ndimage import generic_filter
                # log_prob[0,:,:] = generic_filter(log_prob[0,:,:], np.nanmedian, size=3)
            flux_arr_list.append(flux_arr)
            fluxerr_arr_list.append(fluxerr_arr)
            log_prob_list.append(log_prob)
            rchi2_list.append(rchi2)

            continue

        dataobj = JWSTNirspec_cal(filename, utils_dir=utils_dir)

        if contnorm_suffix is not None:
            dataobj.default_filenames["compute_starspectrum_contnorm"] = dataobj.default_filenames["compute_starspectrum_contnorm"].replace(".fits", "_" + contnorm_suffix + ".fits")
            dataobj.default_filenames["compute_starsubtraction"] = dataobj.default_filenames["compute_starsubtraction"].replace(".fits", "_" + contnorm_suffix + ".fits")
            # the bad pixels are cached in (and reloaded from) the star subtraction file
            dataobj.default_filenames["compute_advanced_badpix"] = dataobj.default_filenames["compute_starsubtraction"]

        hdulist = fits.open(dataobj.default_filenames["compute_starspectrum_contnorm"])
        spline_paras0 = hdulist['SPLINE_PARAS0'].data
        if 'STELLAR_FEATURES' in hdulist:
            stellar_features0 = hdulist['STELLAR_FEATURES'].data
            with_3dspline_prior = True
            # plt.figure()
            # plt.imshow(stellar_features0,origin="lower")
            # plt.clim([0,1e4])
            # plt.show()
        else:
            stellar_features0 = None
            with_3dspline_prior = False
        wv_nodes = Spline1D.from_hdulist(hdulist) # nodes and spline basis
        hdulist.close()



        # Define a series of processing tasks to be performed on each input file.
        # coords_filename = glob(fitpsf_filename.replace(".fits","_poly_centroid*.txt"))[0]
        preproc_task_list = [
                                 ["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}],
                                 ["compute_coordinates_arrays", {'targname': targetname}]
                            ]

        if with_3dspline_prior:
            _task = ["compute_advanced_badpix", {"threshold_badpix": threshold_badpix, "mppool": mppool,
                                                 "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                 "load_starspectrum_contnorm": None}]
        else:
            _task = ["compute_advanced_badpix", {"threshold_badpix": threshold_badpix, "mppool": mppool,
                                                 "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                 "load_starspectrum_contnorm": dataobj.default_filenames["compute_starspectrum_contnorm"]}]
        preproc_task_list.append(_task)

        dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

        hdulist = fits.open(combined_contnorm_spec_filename)
        new_wavelengths = hdulist["WAVE"].data
        combined_fluxes = hdulist["COM_FLUXES"].data
        hdulist.close()
        dataobj.star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)
        # plt.plot(new_wavelengths, combined_fluxes)
        # plt.show()

        # slice distortion (optional), on the preprocessed (cached, uncorrected) coordinates, before the centroid
        if slice_distortion:
            dataobj.apply_slice_distortion(distortion_filename=slice_distortion)

        if coords_filename is not None:
            dataobj.apply_coords_offset(coords_filename = coords_filename)
        elif coords_filename_filter is not None:
            _coords_filename = glob(os.path.join(utils_dir,os.path.basename(dataobj.filename).replace(".fits", coords_filename_filter)))[0]
            dataobj.apply_coords_offset(coords_filename = _coords_filename)
        # coords_filename = glob(os.path.join(utils_dir, os.path.basename(filename).replace(".fits", coords_filename_filter)))[0]
        # dataobj.apply_coords_offset(coords_filename=coords_filename)

        # Do some masking
        if mask_charge_transfer_radius is not None:
            dataobj.compute_charge_bleeding_mask(threshold2mask=mask_charge_transfer_radius)

        if ifucoords:
            dataobj.set_coords2ifu()

        if use_stpsf:
            webbpsf_reload = dataobj.reload_quick_webbpsf_model()
            if webbpsf_reload is None:
                print("Did not find a quick STPSF, computing it now.")
                webbpsf_reload = dataobj.compute_quick_webbpsf_model(save_utils=True)
        elif use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
            BREADS_DATA_ENV = os.getenv('BREADS_DATA')
            if isinstance(use_breadspsf, bool) and use_breadspsf:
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
            dataobj.reload_breadspsf_model(breadsPSF_path)

        if flatfield is not None:
            dataobj.data /= flatfield
            dataobj.noise /= flatfield
        if subtract_map is not None:
            dataobj.data -= subtract_map
        if subtract_map_noise is not None:
            dataobj.noise = np.sqrt(dataobj.noise ** 2 + subtract_map_noise ** 2)

        if stellar_features0 is None:
            hdulist = fits.open(dataobj.default_filenames["compute_starsubtraction"])
            spline_paras0 = hdulist['SPLINE_PARAS0'].data
            starsub_spline = Spline1D.from_hdulist(hdulist)
            hdulist.close()
            # The spline parameters are used as priors in the forward model, so they must use the same spline
            if starsub_spline != wv_nodes or spline_paras0.shape[1] != wv_nodes.n_params:
                raise ValueError(f"{dataobj.default_filenames['compute_starsubtraction']} was computed with "
                                 f"{starsub_spline}, which is inconsistent with the continuum normalization "
                                 f"spline {wv_nodes}.")
            wherenan = np.where(np.isnan(spline_paras0))
            reg_mean_map = copy(spline_paras0)
            reg_mean_map[wherenan] = np.tile(np.nanmedian(spline_paras0, axis=1)[:, None], (1, spline_paras0.shape[1]))[wherenan]
            reg_std_map = np.abs(spline_paras0)
            reg_std_map[wherenan] = np.tile(np.nanmax(np.abs(spline_paras0), axis=1)[:, None], (1, spline_paras0.shape[1]))[wherenan]
            reg_std_map = reg_std_map
            reg_std_map = np.clip(reg_std_map, 1e-11/2.3504430539097893e-13, np.inf)
        else:
            reg_mean_map = None
            reg_std_map = None
        # reg_mean_map = None
        # reg_std_map = None

        # plt.imshow(reg_mean_map[1200:1300,:],origin="lower")
        # plt.clim(-50000,50000)
        # plt.show()
        # N_KL=0
        if N_KL is not None and N_KL != 0:
            tmp_badpixels = copy(dataobj.bad_pixels)
            # mask point sources
            if ra_dec_point_sources is not None:
                _badpix_map_cp = copy(dataobj.bad_pixels)
                for ra_pl, dec_pl in ra_dec_point_sources:
                    if "sky" in dataobj.breads_header['COORDS']:
                        x_pl, y_pl = ra_pl, dec_pl
                    elif "ifu" in dataobj.breads_header['COORDS']:
                        _out = dataobj.get_ifu_coords(ras=ra_pl, decs=dec_pl)
                        x_pl, y_pl = float(_out[0]), float(_out[1])
                    where_pl = dataobj.where_point_source([x_pl / 1000., y_pl / 1000.], 0.16)
                    # dataobj.bad_pixels[where_pl] = np.nan
                tmp_badpixels[where_pl] = np.nan

            hdulist = fits.open(dataobj.default_filenames["compute_starsubtraction"])
            subtracted_im = hdulist["IM_SUB"].data
            hdulist.close()

            if flatfield is not None:
                subtracted_im /= flatfield
            if subtract_map is not None:
                subtracted_im -= subtract_map
            # plt.figure()
            # plt.subplot(1,2,1)
            # plt.imshow(subtracted_im,origin="lower")
            # plt.clim([-500,500])
            # plt.subplot(1,2,2)
            # plt.imshow(dataobj.data,origin="lower")
            # plt.clim([-100000,100000])
            # # plt.show()

            # N_KL = 5
            first_half = np.where(dataobj.wavelengths < np.nanmedian(dataobj.wavelengths))
            second_half = np.where(dataobj.wavelengths > np.nanmedian(dataobj.wavelengths))
            wv4pca, im4pcs, n4pca, bp4pca = copy(dataobj.wavelengths), copy(subtracted_im), copy(dataobj.noise), copy(tmp_badpixels)
            bp4pca[second_half] = np.nan
            KLs_wvs_left, KLs_left = PCA_wvs_axis(wv4pca, im4pcs, n4pca, bp4pca,
                                                  np.nanmedian(dataobj.wavelengths) / (4 * dataobj.R),
                                                  N_KL=N_KL)
            wv4pca, im4pcs, n4pca, bp4pca = copy(dataobj.wavelengths), copy(subtracted_im), copy(dataobj.noise), copy(tmp_badpixels)
            bp4pca[first_half] = np.nan
            KLs_wvs_right, KLs_right = PCA_wvs_axis(wv4pca, im4pcs, n4pca, bp4pca,
                                                    np.nanmedian(dataobj.wavelengths) / (4 * dataobj.R),
                                                    N_KL=N_KL)
            # wv4pca, im4pcs, n4pca, bp4pca = copy(dataobj.wavelengths), copy(subtracted_im), copy(dataobj.noise), copy(tmp_badpixels)
            # KLs_wvs_all, KLs_all = PCA_wvs_axis(wv4pca, im4pcs, n4pca, bp4pca,
            #                                     np.nanmedian(dataobj.wavelengths) / (4 * dataobj.R), N_KL=N_KL)

            # plt.figure()
            wvs_KLs_f_list = []
            for k in range(KLs_left.shape[1]):
                # print(k,np.where(np.isnan(KLs_left[:, k]))[0])
                # plt.plot(KLs_wvs_left, KLs_left[:, k],label=f"{k}")
                KL_f = interp1d(KLs_wvs_left, KLs_left[:, k], bounds_error=False, fill_value=0.0, kind="cubic")
                wvs_KLs_f_list.append(KL_f)
                # plt.plot(KLs_wvs_left, KLs_left[:, k])
            for k in range(KLs_right.shape[1]):
                # print("l",k,np.where(np.isnan(KLs_right[:, k]))[0])
                # plt.plot(KLs_wvs_right, KLs_right[:, k],label=f"{k}")
                KL_f = interp1d(KLs_wvs_right, KLs_right[:, k], bounds_error=False, fill_value=0.0,
                                kind="cubic")
                wvs_KLs_f_list.append(KL_f)
                # plt.plot(KLs_wvs_right, KLs_right[:, k])
            # plt.legend()
            # plt.show()
        else:
            wvs_KLs_f_list = None

        # Read and normalize BT settl grid
        filter_arr = np.loadtxt(photfilter_filename)
        trans_wvs = filter_arr[:, 0] / 1e4
        trans = filter_arr[:, 1]
        photfilter_f = interp1d(trans_wvs, trans, bounds_error=False, fill_value=0)
        photfilter_wv0 = np.nansum(trans_wvs * photfilter_f(trans_wvs)) / np.nansum(photfilter_f(trans_wvs))
        bandpass = np.where(photfilter_f(trans_wvs) / np.nanmax(photfilter_f(trans_wvs)) > 0.01)
        photfilter_wvmin, photfilter_wvmax = trans_wvs[bandpass[0][0]], trans_wvs[bandpass[0][-1]]
        # print(photfilter_wvmin, photfilter_wvmax)

        # Define planet model grid from BTsettl
        minwv, maxwv = np.min(dataobj.wavelengths), np.max(dataobj.wavelengths)
        if model_grid_h5py is not None:
            print(model_grid_h5py)
            with h5py.File(model_grid_h5py,'r') as hf:
                grid_specs = np.array(hf.get("spec"))
                # grid_temps = np.array(hf.get("temps"))
                # grid_loggs = np.array(hf.get("loggs"))
                grid_wvs = np.array(hf.get("wvs"))

                # plt.plot(grid_wvs, grid_specs[1, 5, 1, :])
                # plt.show()
                # grid_para_names lists the hdf5 extensions of the grid parameters in the same order as the axes of
                # the spec array (and as grid_paras). hdf5 keys cannot be used for this because they are sorted alphabetically.
                n_other = len(grid_para_names)
                if len(grid_specs.shape) != n_other+1:
                    raise ValueError("Shape {0} of spec array does not match the number of grid parameters {1}".format(
                        grid_specs.shape, grid_para_names))

                para_vec_list = []
                print("Model grid parameters:")
                for para_id, name in enumerate(grid_para_names):
                    para_vec = np.array(hf.get(name))
                    if grid_specs.shape[para_id] != np.size(para_vec):
                        err_msg = "Shape {0} of spec array do not match the size of the vector for extension (expecting {1}, finding {2}): {3}".format(
                            grid_specs.shape,np.size(para_vec),grid_specs.shape[para_id],name)
                        raise ValueError(err_msg)
                    print(name,para_vec)
                    para_vec_list.append(para_vec)

            grid_dwvs = grid_wvs[1::] - grid_wvs[0:np.size(grid_wvs) - 1]
            grid_dwvs = np.insert(grid_dwvs, 0, grid_dwvs[0])
            filter_norm = np.nansum((grid_dwvs * u.um) * photfilter_f(grid_wvs))
            # print(grid_dwvs.shape)
            # print(grid_dwvs[(None,) * n_other + (...,)].shape)
            # exit()
            Flambda = np.nansum((grid_dwvs * u.um)[(None,) * n_other + (...,)] * photfilter_f(grid_wvs)[(None,) * n_other + (...,)] * (
                        grid_specs * u.W * u.m ** -2 / u.um), axis=-1) / filter_norm
            Fnu = Flambda * (photfilter_wv0 * u.um) ** 2 / const.c  # from Flambda back to Fnu
            # print(Fnu.shape)
            # print(Fnu[...,None].shape)
            # exit()
            print(grid_dwvs[(None,) * n_other + (...,)].shape)
            grid_specs = grid_specs / Fnu[...,None].to(u.MJy).value

            # plt.plot(grid_wvs,grid_specs[1,5,1,:])
            # plt.show()

            myinterpgrid = RegularGridInterpolator(para_vec_list, grid_specs, method="linear",
                                                   bounds_error=False, fill_value=np.nan)
            #example:  teff, logg, vsini = grid_paras
            rv, dra_comp, ddec_comp = None, None, None
            fix_parameters = list(grid_paras)+[rv, dra_comp, ddec_comp]
        elif model_dict is not None:
            raise Exception("model_dict not yet implemented")
            # atm_model_func = interp1d(atm_wvs,atm_model)
        else:
            raise Exception("No valid atmospheric model given")

        fm_paras = {"atm_grid": myinterpgrid, "atm_grid_wvs": grid_wvs,#"atm_model_func": atm_model_func,
                    "star_func": dataobj.star_func,
                    "radius_as": aper_radius, "badpixfraction": 0.5, "nodes": wv_nodes,
                    "fix_parameters": fix_parameters,
                    "wvs_KLs_f": wvs_KLs_f_list,
                    "regularization": "user","reg_mean_map":reg_mean_map, "reg_std_map":reg_std_map,"stellar_features0":stellar_features0,
                    "use_stpsf":use_stpsf,
                    "fix_fitting_region_around_xy":fix_fitting_region_around_xy}
        fm_func_used = hc_atmgrid_splinefm_jwst_ifu_cal


        if 0:
            print("ra_dec_point_sources",ra_dec_point_sources)
            # nonlin_paras = [16.84, ra_dec_point_sources[0][1]/1000., ra_dec_point_sources[0][0]/1000.]  # rv (km/s),y (pix), x (pix),
            # print("nonlin_paras",nonlin_paras)
            nonlin_paras = [16.376,-1.3,1.2]  # rv (km/s),y (pix), x (pix),
            # nonlin_paras = [16.376,-2.35,-1.60]  # rv (km/s),y (pix), x (pix),
            # nonlin_paras = (np.float64(16.84), np.float64(0.35000000000000003), np.float64(0.2500000000000011))
            print("nonlin_paras",nonlin_paras)
            # exit()
            # nonlin_paras = [0.0, ra_dec_point_sources[1][1]/1000., ra_dec_point_sources[1][0]/1000.]
            # d is the data vector a the specified location
            # M is the linear component of the model. M is a function of the non linear parameters x,y,rv
            # s is the vector of uncertainties corresponding to d
            d, M, s, extra_outputs = fm_func_used(nonlin_paras, dataobj, **fm_paras)
            where_finite = extra_outputs["where_trace_finite"]
            w = extra_outputs["wvs"]
            x = extra_outputs["ras"]
            y = extra_outputs["decs"]
            rows = extra_outputs["rows"]
            d_reg, s_reg = extra_outputs["regularization"]
            reg_wvs = extra_outputs["regularization_wvs"]
            reg_rows = extra_outputs["regularization_rows"]

            hdulist = fits.open(dataobj.default_filenames["compute_starsubtraction"])
            subtracted_im = hdulist["IM_SUB"].data
            hdulist.close()
            # plt.subplot(1,2,1)
            # plt.imshow(subtracted_im,origin="lower")
            # plt.clim([-500,500])
            # plt.ylim([1300,1500])
            # plt.xlim([800,1000])
            # plt.subplot(1,2,2)
            # canvas = np.zeros(subtracted_im.shape)
            # canvas[where_finite] = M[:,0]
            # plt.imshow(canvas,origin="lower")
            # # plt.clim([-500,500])
            # plt.ylim([1300,1500])
            # plt.xlim([800,1000])
            # plt.show()


            # M[:,0] = 0s

            # validpara = np.where(np.max(np.abs(M), axis=0) != 0)
            validpara = np.where(~np.isclose(np.nansum(np.abs(M/ s[:, None]), axis=0), 0, atol=1e-10))
            M = M[:, validpara[0]]
            print(M.shape)

            d = d / s
            M = M / s[:, None]

            from breads.fit import fitfm
            # log_prob, rchi2, linparas, linparas_err = fitfm(nonlin_paras, dataobj, fm_func, fm_paras,scale_noise=False, bounds=None)
            # print("best fit", linparas[0:5])
            # print("best fit err", linparas_err[0:5])
            # print("best fit snr", linparas[0:5] / linparas_err[0:5])
            # print("rchi2", rchi2)
            # print("log_prob", log_prob)
            # nonlin_paras = [nonlin_paras[0],nonlin_paras[1]+1e-5,nonlin_paras[2]]
            log_prob, rchi2, linparas, linparas_err = fitfm(nonlin_paras, dataobj, fm_func_used, fm_paras,scale_noise=False, bounds=None)

            paras = linparas[validpara]
            print("best fit", linparas[0:5])
            print("best fit err", linparas_err[0:5])
            print("best fit snr", linparas[0:5] / linparas_err[0:5])
            print("rchi2", rchi2)
            print("log_prob", log_prob)
            plt.figure()
            plt.plot(np.nanmax(np.abs(M),axis=0))
            plt.figure()
            plt.plot(linparas[validpara], label="linparas")
            plt.plot(linparas_err[validpara], label="linparas_err")
            plt.legend()
            # plt.show()

            # logdet_Sigma = np.sum(2 * np.log(s))
            m = np.dot(M, paras)
            r = d - m
            # chi2 = np.nansum(r ** 2)
            # N_data = np.size(d)
            # rchi2 = chi2 / N_data
            # res = r * s
            # plt.plot(d,label="d")
            # plt.plot(m,label="m")
            # plt.legend()
            # plt.show()


            canvas = np.zeros(subtracted_im.shape)
            canvas[where_finite] = m*s
            # row_id = 1841
            row_id = np.argmax(np.nansum(canvas,axis=1))
            print(row_id)
            # canvas[where_finite] = M[:,0]
            # plt.imshow(canvas,origin="lower")
            # plt.clim([0,2e-6])
            # plt.show()
            steradians_to_arcsec2 = 1 / (2. * np.pi / (360. * 3600.)) ** 2
            print(((0.1)**2/steradians_to_arcsec2))
            # scaling = ((0.1)**2/steradians_to_arcsec2)/0.3
            scaling = 1.
            plt.figure()
            plt.subplot(3,1,1)
            plt.plot(dataobj.wavelengths[row_id,:], subtracted_im[row_id,:]*scaling,label="subtracted_im")
            plt.plot(dataobj.wavelengths[row_id,:], dataobj.data[row_id,:]*scaling,label="data")
            plt.plot(dataobj.wavelengths[row_id,:], dataobj.noise[row_id,:]*rchi2*scaling,label="noise")
            plt.plot(dataobj.wavelengths[row_id,:], canvas[row_id,:]*scaling,label="model")
            plt.plot(dataobj.wavelengths[row_id,:], (dataobj.data[row_id,:]-canvas[row_id,:])*scaling,label="res",linestyle="--")
            where_reg_row = np.where(reg_rows==row_id)
            d_reg, s_reg = extra_outputs["regularization"]
            reg_wvs = extra_outputs["regularization_wvs"]
            reg_rows = extra_outputs["regularization_rows"]
            plt.plot(reg_wvs[where_reg_row],d_reg[where_reg_row]*scaling,label="reg")
            plt.errorbar(reg_wvs[where_reg_row],d_reg[where_reg_row]*scaling,yerr=s_reg[where_reg_row]*scaling,label="regerr")
            plt.legend()

            plt.subplot(3,1,2)
            canvas = np.zeros(subtracted_im.shape)
            canvas[where_finite] = M[:,0]*s
            plt.plot(dataobj.wavelengths[row_id,:], canvas[row_id,:])

            plt.subplot(3,1,3)
            # plt.plot(dataobj.bad_pixels[row_id,:],label="bad_pixels")
            for k in np.arange(1,M.shape[1]):
                # print(reg_rows[validpara[0]][k])
                canvas = np.zeros(subtracted_im.shape)
                canvas[where_finite] = M[:,k]*s
                plt.plot(canvas[row_id,:])


            plt.figure()
            plt.plot( d * s, label="data")
            plt.plot( m * s, label="Combined model")
            plt.plot( paras[0] * M[:, 0] * s, label="planet model")
            plt.plot( (m - paras[0] * M[:, 0]) * s, label="starlight model")
            plt.plot( d * s-m * s, label="residuals")
            plt.plot(s*rchi2, label="noise")
            if stellar_features0 is not None:
                plt.plot(stellar_features0[where_finite]/np.nanmax(stellar_features0[where_finite])*np.nanmax(m * s),label="stellar psf")
            # where_even_rows = np.where((reg_rows % 2) == 0)
            # plt.errorbar(reg_wvs[where_even_rows], d_reg[where_even_rows], yerr=s_reg[where_even_rows],
            #              label="even rows prior")
            # where_odd_rows = np.where((reg_rows % 2) == 1)
            # plt.errorbar(reg_wvs[where_odd_rows], d_reg[where_odd_rows], yerr=s_reg[where_odd_rows],
            #              label="odd rows prior")
            plt.ylabel("Flux (MJy)")
            plt.xlabel("Column pixels")
            plt.legend()

            plt.figure()
            plt.subplot(2,1,1)
            plt.plot((d-m)/rchi2)
            plt.subplot(2,1,2)
            plt.plot(np.cumsum(d-m))


            plt.figure()
            canvas = np.zeros(subtracted_im.shape)
            canvas[where_finite] = r
            plt.imshow(canvas,origin="lower")
            plt.show()

        if return_fm:
            return dataobj, fm_func_used, fm_paras

        if mppool is not None:
            numthreads = mppool._processes
        else:
            numthreads = None
        log_prob, rchi2, linparas, linparas_err = grid_search([rv_vec, y_vec, x_vec], dataobj, fm_func_used, fm_paras,
                                                                           numthreads=numthreads, scale_noise=scale_noise)
        N_linpara = linparas.shape[-1]

        _priheader = dataobj.priheader
        _extheader = dataobj.extheader
        _breads_header = dataobj.breads_header

        flux_arr = linparas[:, :, :, 0]
        fluxerr_arr = linparas_err[:, :, :, 0]
        snr_arr = flux_arr/fluxerr_arr
        hdulist = fits.HDUList()
        hdulist.append(fits.PrimaryHDU(header=wv_nodes.update_header(copy(_priheader)))) # with the spline basis keywords
        hdulist.append(fits.ImageHDU(data=flux_arr,header=_extheader,name="flux_arr"))
        hdulist.append(fits.ImageHDU(data=fluxerr_arr, name='fluxerr_arr'))
        hdulist.append(fits.ImageHDU(data=log_prob, name='log_prob'))
        hdulist.append(fits.ImageHDU(data=rchi2, name='rchi2'))
        hdulist.append(fits.ImageHDU(data=rv_vec, name='rv_vec'))
        hdulist.append(fits.ImageHDU(data=x_vec, name='x_vec'))
        hdulist.append(fits.ImageHDU(data=y_vec, name='y_vec'))
        hdulist.append(wv_nodes.to_hdu(name='wv_nodes'))
        hdulist.append(fits.ImageHDU(header=_breads_header, name='BREADS'))
        hdulist.writeto(grid_search_output_filename, overwrite=True)
        hdulist.close()


        flux_arr_list.append(flux_arr)
        fluxerr_arr_list.append(fluxerr_arr)
        log_prob_list.append(log_prob)
        rchi2_list.append(rchi2)


        fig0 = plt.figure(figsize=(12,12))
        dx, dy = x_vec[1] - x_vec[0], y_vec[1] - y_vec[0]
        extent = [x_vec[0] - dx / 2., x_vec[-1] + dx / 2., y_vec[0] - dy / 2., y_vec[-1] + dy / 2.]
        rv0_id = len(rv_vec)//2
        im_list = [flux_arr[rv0_id,:,:],fluxerr_arr[rv0_id,:,:],snr_arr[rv0_id,:,:],log_prob[rv0_id,:,:]]
        im_names = ["flux_arr", "fluxerr_arr", "snr_arr", "log_prob"]
        fontsize=12
        for k,(im,title) in enumerate(zip(im_list,im_names)):
            plt.subplot(2,2,k+1)
            ax = plt.gca()
            finite_im = im[np.isfinite(im)]
            med_im = np.nanmedian(im)
            mad_im = median_abs_deviation(finite_im) if finite_im.size > 0 else np.nan
            vmin = med_im - 5 * mad_im
            vmax = med_im + 5 * mad_im
            im_handle = ax.imshow(im, origin="lower", cmap="viridis", extent=extent,
                                  vmin=vmin, vmax=vmax)
            cbar = plt.colorbar(im_handle, ax=ax)
            cbar.set_label("{0}".format(title), fontsize=fontsize)
            ax.invert_xaxis()
            ax.set_aspect('equal')
            ax.set_xlabel(r"$\Delta$x (as)", fontsize=fontsize)
            ax.set_ylabel(r"$\Delta$y (as)", fontsize=fontsize)
            ax.tick_params(axis='x', labelsize=fontsize)
            ax.tick_params(axis='y', labelsize=fontsize)
            ax.set_title(title, fontsize=fontsize)
        # --- Save the combined 2D image as PNG ---
        fig0.tight_layout(pad=3.0, w_pad=3.0, h_pad=3.0)
        fig0.savefig(grid_search_output_filename.replace(".fits", ".png"), dpi=200)
        # plt.show()
        plt.close(fig0)

    # print("coucou")

    fluxmap_arr = np.array(flux_arr_list)
    fluxerrmap_arr = np.array(fluxerr_arr_list)
    rchi2_arr = np.array(rchi2_list)
    # print(rchi2_arr.shape)
    # print(fluxerrmap_arr.shape)
    # exit()
    if 0:
        fluxerrmap_arr *= rchi2_arr
    fluxmap_combined = np.nansum(fluxmap_arr / fluxerrmap_arr ** 2, axis=0) / np.nansum(1 / fluxerrmap_arr ** 2, axis=0)
    fluxerrmap_combined = 1 / np.sqrt(np.nansum(1 / fluxerrmap_arr ** 2, axis=0))
    snrmap_combined=fluxmap_combined/fluxerrmap_combined

    log_prob_arr = np.array(log_prob_list)
    log_prob_combined = np.sum(log_prob_arr, axis=0)

    rchi2_combined = np.nanmean(rchi2_arr, axis=0)

    splitbasename = os.path.basename(cal_files[0]).split("_")
    grid_search_combined_filename = os.path.join(out_dir,splitbasename[0] + "_" + splitbasename[1]+ "_" + detector+ "_" + grating+"_"+suffix + "_combined.fits")

    hdulist = fits.HDUList()
    hdulist.append(fits.PrimaryHDU(header=wv_nodes.update_header(copy(_priheader)))) # with the spline basis keywords
    hdulist.append(fits.ImageHDU(data=fluxmap_combined, header=_extheader, name="flux_arr"))
    hdulist.append(fits.ImageHDU(data=fluxerrmap_combined, name='fluxerr_arr'))
    hdulist.append(fits.ImageHDU(data=log_prob_combined, name='log_prob'))
    hdulist.append(fits.ImageHDU(data=rchi2_combined, name='rchi2'))
    hdulist.append(fits.ImageHDU(data=rv_vec, name='rv_vec'))
    hdulist.append(fits.ImageHDU(data=x_vec, name='x_vec'))
    hdulist.append(fits.ImageHDU(data=y_vec, name='y_vec'))
    hdulist.append(wv_nodes.to_hdu(name='wv_nodes'))
    hdulist.append(fits.ImageHDU(header=_breads_header, name='BREADS'))
    hdulist.writeto(grid_search_combined_filename, overwrite=True)
    hdulist.close()

    fig0 = plt.figure(figsize=(12,12))
    dx, dy = x_vec[1] - x_vec[0], y_vec[1] - y_vec[0]
    extent = [x_vec[0] - dx / 2., x_vec[-1] + dx / 2., y_vec[0] - dy / 2., y_vec[-1] + dy / 2.]
    rv0_id = len(rv_vec) // 2
    im_list = [fluxmap_combined[rv0_id, :, :], fluxerrmap_combined[rv0_id, :, :], snrmap_combined[rv0_id, :, :], log_prob_combined[rv0_id, :, :]]
    im_names = ["flux_arr", "fluxerr_arr", "snr_arr", "log_prob"]
    fontsize = 12
    for k, (im, title) in enumerate(zip(im_list, im_names)):
        plt.subplot(2, 2, k + 1)
        ax = plt.gca()
        finite_im = im[np.isfinite(im)]
        med_im = np.nanmedian(im)
        mad_im = median_abs_deviation(finite_im) if finite_im.size > 0 else np.nan
        vmin = med_im - 5 * mad_im
        vmax = med_im + 5 * mad_im
        im_handle = ax.imshow(im, origin="lower", cmap="viridis", extent=extent,
                              vmin=vmin, vmax=vmax)
        cbar = plt.colorbar(im_handle, ax=ax)
        cbar.set_label("{0}".format(title), fontsize=fontsize)
        ax.invert_xaxis()
        ax.set_aspect('equal')
        ax.set_xlabel(r"$\Delta$x (as)", fontsize=fontsize)
        ax.set_ylabel(r"$\Delta$y (as)", fontsize=fontsize)
        ax.tick_params(axis='x', labelsize=fontsize)
        ax.tick_params(axis='y', labelsize=fontsize)
        ax.set_title(title, fontsize=fontsize)
    # --- Save the combined 2D image as PNG ---
    fig0.tight_layout(pad=3.0, w_pad=3.0, h_pad=3.0)
    fig0.savefig(grid_search_combined_filename.replace(".fits", ".png"), dpi=200)
    # plt.show()
    plt.close(fig0)

    coords = (rv_vec,y_vec,x_vec)
    return fluxmap_combined, fluxerrmap_combined,log_prob_combined,coords


def compute_snr_grid_miri(cal_files, channel, utils_dir, out_dir,
                    combined_contnorm_spec_filename, coords_filename_filter,
                    model_grid_h5py, grid_paras, photfilter_filename=None,
                    suffix=None,contnorm_suffix=None,
                    x_vec=None, y_vec=None, rv_vec=None,
                    ra_dec_point_sources=None,fix_fitting_region_around_xy=None,
                    aper_radius=0.15,
                    mppool=None,
                    overwrite=False,
                    targetname=None,
                    use_stpsf=True, use_breadspsf=False,
                    ifucoords=False):

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
        use_stpsf = False

    if suffix is None:
        suffix = "snr"

    sub_band = sub_band_from_name(fits.getheader(cal_files[0])['BAND'])
    channel_band = channel + sub_band



    if x_vec is None:
        x_vec = np.arange(-2, 2, 0.05)
    if y_vec is None:
        y_vec = np.arange(-2, 2, 0.05)
    if rv_vec is None:
        rv_vec = np.array([0])

    flux_arr_list=[]
    fluxerr_arr_list=[]
    log_prob_list=[]
    for filename in cal_files:
        print(filename)

        grid_search_output_filename = os.path.join(out_dir, os.path.basename(filename).replace(".fits", "_"+ suffix + ".fits"))
        if not overwrite and os.path.exists(grid_search_output_filename):
            with fits.open(grid_search_output_filename) as hdulist:
                _priheader = hdulist[0].header
                _extheader = hdulist[1].header
                flux_arr = hdulist['flux_arr'].data
                fluxerr_arr = hdulist['fluxerr_arr'].data
                log_prob = hdulist['log_prob'].data
                x_vec = hdulist['x_vec'].data
                y_vec = hdulist['y_vec'].data
                rv_vec = hdulist['rv_vec'].data
                wv_nodes = Spline1D.from_hdulist(hdulist) # nodes and spline basis
                _breads_header = hdulist['BREADS'].data


            flux_arr_list.append(flux_arr)
            fluxerr_arr_list.append(fluxerr_arr)
            log_prob_list.append(log_prob)

            continue

        dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir)

        if contnorm_suffix is not None:
            dataobj.default_filenames["compute_starspectrum_contnorm"] = dataobj.default_filenames["compute_starspectrum_contnorm"].replace(".fits", "_" + contnorm_suffix + ".fits")
            dataobj.default_filenames["compute_starsubtraction"] = dataobj.default_filenames["compute_starsubtraction"].replace(".fits", "_" + contnorm_suffix + ".fits")
            # the bad pixels are cached in (and reloaded from) the star subtraction file
            dataobj.default_filenames["compute_advanced_badpix"] = dataobj.default_filenames["compute_starsubtraction"]

        hdulist = fits.open(dataobj.default_filenames["compute_starspectrum_contnorm"])
        spline_paras0 = hdulist['SPLINE_PARAS0'].data
        if 'STELLAR_FEATURES' in hdulist:
            stellar_features0 = hdulist['STELLAR_FEATURES'].data
            with_3dspline_prior = True
        else:
            stellar_features0 = None
            with_3dspline_prior = False
        wv_nodes = Spline1D.from_hdulist(hdulist) # nodes and spline basis
        hdulist.close()


        # Define a series of processing tasks to be performed on each input file.
        # coords_filename = glob(fitpsf_filename.replace(".fits","_poly_centroid*.txt"))[0]
        preproc_task_list = [
                                 ["compute_med_filt_badpix"],
                                 ["compute_coordinates_arrays", {'targname': targetname}]
                            ]

        if with_3dspline_prior:
            _task = ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool,
                                                 "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                 "load_starspectrum_contnorm": None}]
        else:
            _task = ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool,
                                                 "combined_contnorm_filename": combined_contnorm_spec_filename,
                                                 "load_starspectrum_contnorm": dataobj.default_filenames["compute_starspectrum_contnorm"]}]
        preproc_task_list.append(_task)

        dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

        hdulist = fits.open(combined_contnorm_spec_filename)
        new_wavelengths = hdulist["WAVE"].data
        combined_fluxes = hdulist["COM_FLUXES"].data
        hdulist.close()
        dataobj.star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)
        # plt.plot(new_wavelengths, combined_fluxes)
        # plt.show()

        if coords_filename_filter is not None:
            coords_filename = glob(os.path.join(utils_dir, os.path.basename(filename).replace(".fits", coords_filename_filter)))[0]
            dataobj.apply_coords_offset(coords_filename=coords_filename)

        if ifucoords:
            dataobj.set_coords2ifu()

        if use_stpsf:
            webbpsf_reload = dataobj.reload_quick_webbpsf_model()
            if webbpsf_reload is None:
                print("Did not find a quick STPSF, computing it now.")
                webbpsf_reload = dataobj.compute_quick_webbpsf_model(save_utils=True)
        elif use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
            raise NotImplementedError("No BREADS PSF is available for MRS yet")

        if stellar_features0 is None:
            hdulist = fits.open(dataobj.default_filenames["compute_starsubtraction"])
            spline_paras0 = hdulist['SPLINE_PARAS0'].data
            starsub_spline = Spline1D.from_hdulist(hdulist)
            hdulist.close()
            # The spline parameters are used as priors in the forward model, so they must use the same spline
            if starsub_spline != wv_nodes or spline_paras0.shape[1] != wv_nodes.n_params:
                raise ValueError(f"{dataobj.default_filenames['compute_starsubtraction']} was computed with "
                                 f"{starsub_spline}, which is inconsistent with the continuum normalization "
                                 f"spline {wv_nodes}.")
            wherenan = np.where(np.isnan(spline_paras0))
            reg_mean_map = copy(spline_paras0)
            reg_mean_map[wherenan] = np.tile(np.nanmedian(spline_paras0, axis=1)[:, None], (1, spline_paras0.shape[1]))[wherenan]
            reg_std_map = np.abs(spline_paras0)
            reg_std_map[wherenan] = np.tile(np.nanmax(np.abs(spline_paras0), axis=1)[:, None], (1, spline_paras0.shape[1]))[wherenan]
            reg_std_map = reg_std_map
            reg_std_map = np.clip(reg_std_map, 1e-11/2.3504430539097893e-13, np.inf)
        else:
            reg_mean_map = None
            reg_std_map = None

        wvs_KLs_f_list = None

        # Read and normalize BT settl grid
        if photfilter_filename is not None:
            filter_arr = np.loadtxt(photfilter_filename)
            trans_wvs = filter_arr[:, 0] / 1e4
            trans = filter_arr[:, 1]
            photfilter_f = interp1d(trans_wvs, trans, bounds_error=False, fill_value=0)
            photfilter_wv0 = np.nansum(trans_wvs * photfilter_f(trans_wvs)) / np.nansum(photfilter_f(trans_wvs))
            bandpass = np.where(photfilter_f(trans_wvs) / np.nanmax(photfilter_f(trans_wvs)) > 0.01)
            photfilter_wvmin, photfilter_wvmax = trans_wvs[bandpass[0][0]], trans_wvs[bandpass[0][-1]]

        # Define planet model grid from BTsettl
        minwv, maxwv = np.min(dataobj.wavelengths), np.max(dataobj.wavelengths)
        with h5py.File(model_grid_h5py,'r') as hf:
            grid_specs = np.array(hf.get("spec"))
            grid_temps = np.array(hf.get("temps"))
            grid_loggs = np.array(hf.get("loggs"))
            grid_wvs = np.array(hf.get("wvs"))

        grid_dwvs = grid_wvs[1::] - grid_wvs[0:np.size(grid_wvs) - 1]
        grid_dwvs = np.insert(grid_dwvs, 0, grid_dwvs[0])
        if photfilter_filename is not None:
            print(photfilter_filename)
            filter_norm = np.nansum((grid_dwvs * u.um) * photfilter_f(grid_wvs))
            print(filter_norm)
            Flambda = np.nansum((grid_dwvs * u.um)[None, None, :] * photfilter_f(grid_wvs)[None, None, :] * (
                    grid_specs * u.W * u.m ** -2 / u.um), axis=2) / filter_norm
            Fnu = Flambda * (photfilter_wv0 * u.um) ** 2 / const.c  # from Flambda back to Fnu
            grid_specs = grid_specs / Fnu[:, :, None].to(u.MJy).value

        myinterpgrid = RegularGridInterpolator((grid_temps, grid_loggs), grid_specs, method="linear",
                                               bounds_error=False, fill_value=np.nan)

        teff, logg, vsini = grid_paras
        rv, dra_comp, ddec_comp = None, None, None
        fix_parameters = [teff, logg, vsini, rv, dra_comp, ddec_comp]

        fm_paras = {"atm_grid": myinterpgrid, "atm_grid_wvs": grid_wvs, "star_func": dataobj.star_func,
                    "radius_as": aper_radius, "badpixfraction": 0.5, "nodes": wv_nodes,
                    "fix_parameters": fix_parameters,
                    "wvs_KLs_f": wvs_KLs_f_list,
                    "regularization": "user","reg_mean_map":None, "reg_std_map":None,"stellar_features0":stellar_features0,#
                    "use_stpsf":use_stpsf,
                    "fix_fitting_region_around_xy":fix_fitting_region_around_xy}
        fm_func = hc_atmgrid_splinefm_jwst_ifu_cal

        if mppool is not None:
            numthreads = mppool._processes
        else:
            numthreads = None
        log_prob, rchi2, linparas, linparas_err = grid_search([rv_vec, y_vec, x_vec], dataobj, fm_func, fm_paras,
                                                                           numthreads=numthreads, scale_noise=True)
        N_linpara = linparas.shape[-1]

        _priheader = dataobj.priheader
        _extheader = dataobj.extheader
        _breads_header = dataobj.breads_header

        flux_arr = linparas[:, :, :, 0]
        fluxerr_arr = linparas_err[:, :, :, 0]
        snr_arr = flux_arr/fluxerr_arr
        hdulist = fits.HDUList()
        hdulist.append(fits.PrimaryHDU(header=wv_nodes.update_header(copy(_priheader)))) # with the spline basis keywords
        hdulist.append(fits.ImageHDU(data=flux_arr,header=_extheader,name="flux_arr"))
        hdulist.append(fits.ImageHDU(data=fluxerr_arr, name='fluxerr_arr'))
        hdulist.append(fits.ImageHDU(data=log_prob, name='log_prob'))
        hdulist.append(fits.ImageHDU(data=rchi2, name='rchi2'))
        hdulist.append(fits.ImageHDU(data=rv_vec, name='rv_vec'))
        hdulist.append(fits.ImageHDU(data=x_vec, name='x_vec'))
        hdulist.append(fits.ImageHDU(data=y_vec, name='y_vec'))
        hdulist.append(wv_nodes.to_hdu(name='wv_nodes'))
        hdulist.append(fits.ImageHDU(header=_breads_header, name='BREADS'))
        hdulist.writeto(grid_search_output_filename, overwrite=True)
        hdulist.close()


        flux_arr_list.append(flux_arr)
        fluxerr_arr_list.append(fluxerr_arr)
        log_prob_list.append(log_prob)


        fig0 = plt.figure(figsize=(12,12))
        dx, dy = x_vec[1] - x_vec[0], y_vec[1] - y_vec[0]
        extent = [x_vec[0] - dx / 2., x_vec[-1] + dx / 2., y_vec[0] - dy / 2., y_vec[-1] + dy / 2.]
        rv0_id = len(rv_vec)//2
        im_list = [flux_arr[rv0_id,:,:],fluxerr_arr[rv0_id,:,:],snr_arr[rv0_id,:,:],log_prob[rv0_id,:,:]]
        im_names = ["flux_arr", "fluxerr_arr", "snr_arr", "log_prob"]
        fontsize=12
        for k,(im,title) in enumerate(zip(im_list,im_names)):
            plt.subplot(2,2,k+1)
            ax = plt.gca()
            finite_im = im[np.isfinite(im)]
            med_im = np.nanmedian(im)
            mad_im = median_abs_deviation(finite_im) if finite_im.size > 0 else np.nan
            vmin = med_im - 5 * mad_im
            vmax = med_im + 5 * mad_im
            im_handle = ax.imshow(im, origin="lower", cmap="viridis", extent=extent,
                                  vmin=vmin, vmax=vmax)
            cbar = plt.colorbar(im_handle, ax=ax)
            cbar.set_label("{0}".format(title), fontsize=fontsize)
            ax.invert_xaxis()
            ax.set_aspect('equal')
            ax.set_xlabel(r"$\Delta$x (as)", fontsize=fontsize)
            ax.set_ylabel(r"$\Delta$y (as)", fontsize=fontsize)
            ax.tick_params(axis='x', labelsize=fontsize)
            ax.tick_params(axis='y', labelsize=fontsize)
            ax.set_title(title, fontsize=fontsize)
        # --- Save the combined 2D image as PNG ---
        fig0.tight_layout(pad=3.0, w_pad=3.0, h_pad=3.0)
        fig0.savefig(grid_search_output_filename.replace(".fits", ".png"), dpi=200)
        # plt.show()
        plt.close(fig0)


    fluxmap_arr = np.array(flux_arr_list)
    fluxerrmap_arr = np.array(fluxerr_arr_list)
    fluxmap_combined = np.nansum(fluxmap_arr / fluxerrmap_arr ** 2, axis=0) / np.nansum(1 / fluxerrmap_arr ** 2, axis=0)
    fluxerrmap_combined = 1 / np.sqrt(np.nansum(1 / fluxerrmap_arr ** 2, axis=0))
    snrmap_combined=fluxmap_combined/fluxerrmap_combined

    log_prob_arr = np.array(log_prob_list)
    log_prob_combined = np.sum(log_prob_arr, axis=0)


    splitbasename = os.path.basename(cal_files[0]).split("_")
    grid_search_combined_filename = os.path.join(out_dir,splitbasename[0] + "_" + splitbasename[1]+ "_" + channel_band +"_"+suffix + "_combined.fits")

    hdulist = fits.HDUList()
    hdulist.append(fits.PrimaryHDU(header=wv_nodes.update_header(copy(_priheader)))) # with the spline basis keywords
    hdulist.append(fits.ImageHDU(data=fluxmap_combined, header=_extheader, name="flux_arr"))
    hdulist.append(fits.ImageHDU(data=fluxerrmap_combined, name='fluxerr_arr'))
    hdulist.append(fits.ImageHDU(data=log_prob_combined, name='log_prob'))
    hdulist.append(fits.ImageHDU(data=rv_vec, name='rv_vec'))
    hdulist.append(fits.ImageHDU(data=x_vec, name='x_vec'))
    hdulist.append(fits.ImageHDU(data=y_vec, name='y_vec'))
    hdulist.append(wv_nodes.to_hdu(name='wv_nodes'))
    hdulist.append(fits.ImageHDU(header=_breads_header, name='BREADS'))
    hdulist.writeto(grid_search_combined_filename, overwrite=True)
    hdulist.close()

    fig0 = plt.figure(figsize=(12,12))
    dx, dy = x_vec[1] - x_vec[0], y_vec[1] - y_vec[0]
    extent = [x_vec[0] - dx / 2., x_vec[-1] + dx / 2., y_vec[0] - dy / 2., y_vec[-1] + dy / 2.]
    rv0_id = len(rv_vec) // 2
    im_list = [fluxmap_combined[rv0_id, :, :], fluxerrmap_combined[rv0_id, :, :], snrmap_combined[rv0_id, :, :], log_prob_combined[rv0_id, :, :]]
    im_names = ["flux_arr", "fluxerr_arr", "snr_arr", "log_prob"]
    fontsize = 12
    for k, (im, title) in enumerate(zip(im_list, im_names)):
        plt.subplot(2, 2, k + 1)
        ax = plt.gca()
        finite_im = im[np.isfinite(im)]
        med_im = np.nanmedian(im)
        mad_im = median_abs_deviation(finite_im) if finite_im.size > 0 else np.nan
        vmin = med_im - 5 * mad_im
        vmax = med_im + 5 * mad_im
        im_handle = ax.imshow(im, origin="lower", cmap="viridis", extent=extent,
                              vmin=vmin, vmax=vmax)
        cbar = plt.colorbar(im_handle, ax=ax)
        cbar.set_label("{0}".format(title), fontsize=fontsize)
        ax.invert_xaxis()
        ax.set_aspect('equal')
        ax.set_xlabel(r"$\Delta$x (as)", fontsize=fontsize)
        ax.set_ylabel(r"$\Delta$y (as)", fontsize=fontsize)
        ax.tick_params(axis='x', labelsize=fontsize)
        ax.tick_params(axis='y', labelsize=fontsize)
        ax.set_title(title, fontsize=fontsize)
    # --- Save the combined 2D image as PNG ---
    fig0.tight_layout(pad=3.0, w_pad=3.0, h_pad=3.0)
    fig0.savefig(grid_search_combined_filename.replace(".fits", ".png"), dpi=200)
    plt.close(fig0)

    coords = (rv_vec,y_vec,x_vec)
    return fluxmap_combined, fluxerrmap_combined,log_prob_combined,coords

############################################################################
#  Function to invoke all reduction steps in one go


def pair_leakcal_rate_files(rate_files, max_offset_difference=1e-3):
    """
    Split NIRSpec IFU rate files into science and leakcal exposures (header IS_IMPRT = True), and give each science
    exposure its leakcal: the one with the same detector, grating, filter, observation and background target flag,
    taken at the same pointing (dither offsets XOFFSET, YOFFSET within max_offset_difference arcsec).

    The pairing is done here instead of by the jwst imprint step, which matches the dither position number (PATT_NUM):
    some programs (e.g. 6641) scan the field with separate exposures that all have PATT_NUM = 1.

    Returns
    -------
    science_files : list of str
        The science rate files, in the input order.
    leakcal_files : dict
        {science rate file: its leakcal rate file}
    """
    science_files = []
    all_leakcal_files = []
    headers = {}
    for rate_file in rate_files:
        header = fits.getheader(rate_file, 0)
        headers[rate_file] = header
        if bool(header.get("IS_IMPRT", False)):
            all_leakcal_files.append(rate_file)
        else:
            science_files.append(rate_file)

    def setup(header):
        return (header["DETECTOR"], header["GRATING"], header["FILTER"], str(header["OBSERVTN"]),
                bool(header.get("BKGDTARG", False)))

    leakcal_files = {}
    for science_file in science_files:
        science_header = headers[science_file]
        best_file, best_distance = None, np.inf
        for leakcal_file in all_leakcal_files:
            leakcal_header = headers[leakcal_file]
            if setup(leakcal_header) != setup(science_header):
                continue
            distance = np.hypot(float(leakcal_header["XOFFSET"]) - float(science_header["XOFFSET"]),
                                float(leakcal_header["YOFFSET"]) - float(science_header["YOFFSET"]))
            if distance < best_distance:
                best_file, best_distance = leakcal_file, distance
        if best_file is None or best_distance > max_offset_difference:
            raise ValueError(f"No leakcal exposure at the pointing of {os.path.basename(science_file)} "
                             f"(closest: {best_file}, {best_distance} arcsec).")
        leakcal_files[science_file] = best_file
    return science_files, leakcal_files


def run_complete_stage1_2_nirspec(uncal_files, output_root_dir, utils_dir, overwrite=False,numthreads=1,
                          clean_1f_noise = True, model_charge_transfer=False,mppool=None,targetname=None,
                                  extend_sat=2, sflat_nrs1=None, sflat_nrs2=None, use_breadspsf=True, leakcal=False):
    """
    Overarching top-level function to invoke stage1, stage2, 1/f noise cleaning code on rate maps, and stage2 again with cleaned rate maps.

    This will run the complete reduction from uncal files to cal files. It will take a while.

    If files already exist, repeat reductions are skipped, unless overwrite is set True

    Parameters
    ----------
    sflat_nrs1 : str or None
        Path to a custom S-flat for NRS1, passed to both run_stage2_nirspec calls. Default is None (CRDS S-flat).
    sflat_nrs2 : str or None
        Same as sflat_nrs1, for NRS2.
    use_breadspsf : bool or str
        PSF of the charge transfer model (model_charge_transfer=True): True (default) for the default BreadsPSF of
        $BREADS_DATA/BreadsPSF, or a BreadsPSF file name, or a dict {"nrs1": file, "nrs2": file} (one per detector).
    leakcal : bool
        If True, uncal_files contains science exposures and their leakcal exposures (header IS_IMPRT = True), for
        the subtraction of the MSA shutter leakage by the imprint_subtract step of stage 2. Science and leakcal
        exposures are processed the same way, except for the charge transfer subtraction (science only):
        1. stage 1 for all the files;
        2. each science exposure is paired with the leakcal taken at the same pointing (pair_leakcal_rate_files);
           stage 2 of the science exposures only, each with its (uncleaned) leakcal subtracted;
        3. cleaning of the rate files: science exposures as requested (1/f noise, charge transfer); leakcal exposures
           1/f noise only (if clean_1f_noise), with the cal file of their science exposure for the slice footprint;
        4. stage 2 of the cleaned science exposures, each with its cleaned leakcal subtracted. When the jwst
           clean_flicker_noise step runs (second stage 2), it is applied to the leakcal exposure too.
        The stage 2 folders and the returned cal files contain the science exposures only.
        Default False: every input file is processed as a science exposure (as before).

    Returns
    -------

    """
    grating_list = []
    for filename in uncal_files:
        grating_list.append(fits.getheader(filename)['GRATING'].strip())
    grating_list = np.array(grating_list)
    unique_gratings = np.unique(grating_list)
    uncal_files_dict = {}
    for grating in unique_gratings:
        uncal_files_dict[grating] = np.array(uncal_files)[np.where(grating_list == grating)]

    cal_files = {}
    for grating in unique_gratings:
        stage1_outdir = os.path.join(output_root_dir, grating + "_stage1")
        stage2_outdir = os.path.join(output_root_dir, grating + "_stage2")
        if clean_1f_noise or model_charge_transfer:
            stage1_clean_outdir = os.path.join(output_root_dir, grating + "_stage1_cleaned")
            stage2_clean_outdir = os.path.join(output_root_dir, grating + "_stage2_cleaned")

        _rate_files = run_stage1_nirspec(uncal_files_dict[grating], stage1_outdir, overwrite=overwrite,maximum_cores=f"{numthreads}")
        # Leakcal (optional): only the science exposures go through stage 2, with their leakcal subtracted
        leakcal_files = None
        if leakcal:
            _rate_files, leakcal_files = pair_leakcal_rate_files(_rate_files)
            print(f"{grating}: {len(_rate_files)} science exposures, each with its leakcal exposure")
        cal_files[grating] = run_stage2_nirspec(_rate_files, stage2_outdir, skip_cubes=True, overwrite=overwrite, TA=False,
                                       cleanflicker_skip=True, save_plots=True,
                                       sflat_nrs1=sflat_nrs1, sflat_nrs2=sflat_nrs2, leakcal_files=leakcal_files)
        if model_charge_transfer or clean_1f_noise:
            # Subtract charge transfer
            if isinstance(use_breadspsf, dict):
                # one BreadsPSF per detector: clean the files of each detector with its own PSF (same order as before)
                _cleaned_rate_files = []
                for _rate_file in _rate_files:
                    _detector = fits.getheader(_rate_file)['DETECTOR'].strip().lower()
                    _cleaned_rate_files += clean_rate_nirspec([_rate_file], stage2_outdir, stage1_clean_outdir, N_nodes=40,
                                                              utils_dir=utils_dir, overwrite=overwrite, save_plots=True,
                                                              mppool=mppool, targetname=targetname,
                                                              clean_1f_noise=clean_1f_noise,
                                                              model_charge_transfer=model_charge_transfer,
                                                              extend_sat=extend_sat, use_breadspsf=use_breadspsf[_detector])
                _rate_files = _cleaned_rate_files
            else:
                _rate_files = clean_rate_nirspec(_rate_files, stage2_outdir, stage1_clean_outdir, N_nodes=40,utils_dir=utils_dir,
                                                 overwrite=overwrite, save_plots=True,mppool=mppool,targetname=targetname,
                                                 clean_1f_noise=clean_1f_noise,model_charge_transfer=model_charge_transfer,
                                                 extend_sat=extend_sat, use_breadspsf=use_breadspsf)

            # leakcal: the leakcal rate files are cleaned like the science ones, but without the charge transfer
            # subtraction, using the cal file of their science exposure; then each cleaned science rate file gets its
            # cleaned leakcal (matched by file name)
            if leakcal_files is not None:
                science_cal_of_leakcal = {}
                for science_rate, leakcal_rate in leakcal_files.items():
                    science_cal_of_leakcal[leakcal_rate] = os.path.join(
                        stage2_outdir, os.path.basename(science_rate).replace("_rate.fits", "_cal.fits"))
                leakcal_rates = sorted(set(leakcal_files.values()))
                if clean_1f_noise:
                    cleaned_leakcal_rates = clean_rate_nirspec(leakcal_rates, stage2_outdir, stage1_clean_outdir,
                                                               N_nodes=40, utils_dir=utils_dir, overwrite=overwrite,
                                                               save_plots=True, mppool=mppool, targetname=targetname,
                                                               clean_1f_noise=True, model_charge_transfer=False,
                                                               extend_sat=extend_sat, cal_files=science_cal_of_leakcal)
                    cleaned_leakcal_of = dict(zip(leakcal_rates, cleaned_leakcal_rates))
                else:
                    cleaned_leakcal_of = {f: f for f in leakcal_rates}  # no 1/f noise cleaning requested
                leakcal_files_by_name = {os.path.basename(k): cleaned_leakcal_of[v] for k, v in leakcal_files.items()}
                leakcal_files = {f: leakcal_files_by_name[os.path.basename(f)] for f in _rate_files}
            cal_files[grating] = run_stage2_nirspec(_rate_files, stage2_clean_outdir, skip_cubes=True,
                                                   overwrite=overwrite, TA=False, cleanflicker_skip=False, save_plots=True,
                                                   sflat_nrs1=sflat_nrs1, sflat_nrs2=sflat_nrs2,
                                                   leakcal_files=leakcal_files)

    return cal_files

###########################################################################
# Functions for invoking the MIRI/MRS pipeline

def sort_by_target_name(input_dir, filetype='uncal.fits'):
    files = find_files_to_process(input_dir, filetype)
    targname_groups = defaultdict(list)

    for file in files:
        header = fits.getheader(file)
        targname = header.get('TARGNAME', 'UNKNOWN')
        targname_groups[targname].append(file)

    return dict(targname_groups)

def retrieve_mrs_data(uncaldir, target_name, combined_channel_band):
    """Function to select the stage 2 MRS files for a desired band and target name for the default output path."""
    cal_dir = os.path.join(uncaldir, target_name, combined_channel_band, 'stage2')
    print(f'Searching cal files in {cal_dir}')
    filelist = find_files_to_process(cal_dir, filetype='cal.fits')
    return filelist


def select_miri_output_directory(output_dir, target_name, combined_channel, sub_band_name):
    """Short function to select the right MIRI output directory"""
    return os.path.join(output_dir, target_name, combined_channel + sub_band_from_name(sub_band_name), 'stage1')


def run_stage1_miri(uncal_path, output_dir=None, list_bands=None, overwrite=False, maximum_cores="1", skip_dark=False,
                    save_rateints=False, verbose=False):
    """Run pipeline stage 1, with some customizations for MIRI MRS reductions

    Input uncal files are discovered by scanning uncal_path and are grouped by
    target name. Outputs are organized into subdirectories
    ``output_dir/<target_name>/<combined_channel_band>/stage1``.

    For each input file, before doing any reduction, the expected output filename
    is inferred, and it checks whether that output file already exists.
    If so, then it is NOT reduced again by default.
    Set the overwrite flag to True to re-reduce files

    Parameters
    ----------
    uncal_path : string
        Directory path to scan for uncal files to reduce
    output_dir : string
        Root directory path for where to put the output files. Outputs are written
        to ``output_dir/<target_name>/<combined_channel_band>/stage1``. Defaults to uncal_path.
    list_bands : list of strings
        MIRI MRS bands to process. Defaults to all bands.
    overwrite : bool
        Re-reduce and overwrite outputs, if these data were already reduced before?
        Default is to SKIP re-reducing anything already reduced.
    maximum_cores : string
        Passed to JWST pipeline functions that use multiprocessing, such as ramp fit
    skip_dark : bool
        Skip the dark current subtraction step?
    save_rateints : bool
        Keep the rateints files written by the pipeline? Default is to remove them.
    verbose : bool
        If False, the INFO log of the JWST pipeline is not printed (warnings and errors still are).
    """

    if output_dir is None:
        output_dir = uncal_path

    if list_bands is None:
        list_bands = ['12A', '12B', '12C', '34A', '34B', '34C']

    dict_files_by_target_names = sort_by_target_name(uncal_path)
    target_names = list(dict_files_by_target_names.keys())

    time0 = time.perf_counter()
    rate_files = []

    for target_name in target_names:
        print(f"Processing uncal data of {target_name}")
        uncal_files = dict_files_by_target_names[target_name]

        for combined_channel_band in list_bands:
            os.makedirs(os.path.join(output_dir, target_name, combined_channel_band, 'stage1'), exist_ok=True)

        for i, file in enumerate(uncal_files):
            print(f"Processing file {i + 1} of {len(uncal_files)}.")
            hdu_uncal = fits.open(file)
            sub_band_name = hdu_uncal[0].header['BAND']
            combined_channel = hdu_uncal[0].header['CHANNEL']
            band_output_dir = select_miri_output_directory(output_dir, target_name, combined_channel, sub_band_name)

            new_name = os.path.basename(file).replace('uncal.fits', 'rate.fits')
            out_name = os.path.join(band_output_dir, new_name)

            rate_files.append(out_name)

            if os.path.exists(out_name) and not overwrite:
                print(f"Output file {out_name} already exists in output dir;\n\tskipping {file}.")
            else:
                det1 = Detector1Pipeline()  # Instantiate the pipeline
                # defining used pipeline steps
                # This version only shows the step parameters which are changes from defaults.
                step_parameters = {
                    # group_scale - run with defaults
                    # dq_init - run with defaults
                    'saturation': {'n_pix_grow_sat': 0},
                    # check for saturated pixels, but do not expand to adjacent pixels
                    # ipc - run with defaults
                    # superbias - run with defaults
                    # linearity - run with defaults
                    'emicorr': {'skip': False},
                    'persistence': {'skip': True},
                    # This step does nothing; there are no nonzero parameters in the reference files yet
                    'dark_current': {'skip': skip_dark},
                    'jump': {'maximum_cores': maximum_cores},  # parallelize
                    'ramp_fit': {'maximum_cores': maximum_cores},  # parallelize
                    # gain_scale : run with defaults
                }

                det1.call(file, save_results=True, output_dir=band_output_dir,
                          steps=step_parameters, configure_log=verbose)

                if save_rateints is False:
                    # Remove the rateints file that det1 just saved for this exposure
                    rateints_file = os.path.join(band_output_dir,
                                                 os.path.basename(file).replace('uncal.fits', 'rateints.fits'))
                    if os.path.exists(rateints_file):
                        os.remove(rateints_file)
                        print(f"Removed {rateints_file}")

    # Print out the time benchmark
    time1 = time.perf_counter()

    print(f"Total Runtime: {time1 - time0:0.4f} seconds")

    return rate_files, target_names

def run_bkg_subtraction(uncal_path, target_name, output_dir=None, list_bands=None, overwrite=False):
    """Custom background subtraction for MIRI MRS rate files.

    Reads rate files from ``output_dir/<target_name>/<combined_channel_band>/stage1`` and writes
    background-subtracted rate files to ``output_dir/<target_name>/<combined_channel_band>/stage1_sub_bkg``.
    output_dir defaults to uncal_path.
    """
    if output_dir is None:
        output_dir = uncal_path

    if list_bands is None:
        list_bands = ['12A', '12B', '12C', '34A', '34B', '34C']

    for combined_channel_band in list_bands:
        band_output_dir = os.path.join(output_dir, target_name, combined_channel_band, 'stage1_sub_bkg')
        os.makedirs(band_output_dir, exist_ok=True)
        background_outputdir = os.path.join(output_dir, target_name, combined_channel_band, 'master_bkg')
        os.makedirs(background_outputdir, exist_ok=True)
        rate_files_all = find_files_to_process(os.path.join(output_dir, target_name, combined_channel_band, 'stage1'), filetype='rate.fits')

        bkg_files = [f for f in rate_files_all if 'BACKGROUND' in fits.getheader(f)['OBSLABEL']
                     or 'BKG' in fits.getheader(f)['OBSLABEL']]
        rate_files = [f for f in rate_files_all if f not in bkg_files]

        bkg_master = np.zeros((len(bkg_files), 1024, 1032))
        for i, bkg_file in enumerate(bkg_files):
            bkg_master[i, :, :] = fits.getdata(bkg_file)
        bkg_master = np.nanmedian(bkg_master, axis=0)
        plt.imshow(bkg_master, origin='lower')
        plt.show()
        fits.writeto(os.path.join(background_outputdir,f"background_master_{combined_channel_band}.fits"), bkg_master, overwrite=overwrite)

        for fid, rate_file in enumerate(rate_files):
            out_name = os.path.join(band_output_dir, os.path.basename(rate_file))
            rate = fits.getdata(rate_file)
            with fits.open(rate_file, mode="readonly") as hdu:
                hdu_copy = fits.HDUList([hd.copy() for hd in hdu])
                hdu_copy[1].data = rate - bkg_master
                hdu_copy[0].header['BKG_SUB'] = 'CUSTOM'
                hdu_copy.writeto(out_name, overwrite=overwrite)


def flat_fringing_stage1(uncal_path, target_name, output_dir=None, list_bands=None, flat_path=None, flat_extended=False, bkg_sub=False,
                         overwrite=False):
    """Apply custom fringe flats to MIRI MRS rate files.

    Reads rate files from ``output_dir/<target_name>/<combined_channel_band>/stage1`` (or
    ``stage1_sub_bkg`` if bkg_sub is True) and writes fringe-corrected rate files
    to ``output_dir/<target_name>/<combined_channel_band>/stage1_flat``. output_dir defaults to uncal_path.
    """
    if output_dir is None:
        output_dir = uncal_path

    if list_bands is None:
        list_bands = ['12A', '12B', '12C', '34A', '34B', '34C']

    for combined_channel_band in list_bands:
        os.makedirs(os.path.join(output_dir, target_name, combined_channel_band, 'stage1_flat'), exist_ok=True)

    # Start a timer to keep track of runtime
    time0 = time.perf_counter()
    print(time0)

    for combined_channel_band in list_bands:
        if bkg_sub:
            rate_files = find_files_to_process(os.path.join(output_dir, target_name, combined_channel_band, 'stage1_sub_bkg'), filetype='rate.fits')
        else:
            rate_files = find_files_to_process(os.path.join(output_dir, target_name, combined_channel_band, 'stage1'), filetype='rate.fits')
        band_output_dir = os.path.join(output_dir, target_name, combined_channel_band, 'stage1_flat')
        rate_filtered_files = []
        for fid, rate_file in enumerate(rate_files):
            print(fid, rate_file)

            out_name = os.path.join(band_output_dir, os.path.basename(rate_file))
            rate_filtered_files.append(out_name)

            if os.path.exists(out_name) and not overwrite:
                print(f"Output file {out_name} already exists;\n\tskipping {rate_file}.")
                continue

            hdr = fits.getheader(rate_file)
            detector = hdr['DETECTOR']
            sub_band = sub_band_from_name(hdr['BAND'])

            if flat_path is None:
                flat_path_rate = os.getenv("FLAT_PATH")
                if flat_path_rate is None:
                    raise ValueError("No FLAT_PATH specified to apply the fringe flat")
            else:
                flat_path_rate = flat_path

            print("Searching fringes flat files in:", flat_path_rate)

            # The best flat is selected on the brightest column of the channel on the right half of the detector
            if detector == 'MIRIFUSHORT':
                flat_path_rate = os.path.join(flat_path_rate, '12' + sub_band)
                channel = '2'
            else:
                flat_path_rate = os.path.join(flat_path_rate, '34' + sub_band)
                channel = '3'

            best_flat, flat_name, std_min = best_flat_selection(rate_file, flat_path_rate, channel,
                                                                flat_extended=flat_extended)
            best_flat[np.isnan(best_flat)] = 1
            rate_file_data = fits.getdata(rate_file)

            with fits.open(rate_file, mode="readonly") as hdu:
                hdu_copy = fits.HDUList([hd.copy() for hd in hdu])
                hdu_copy[1].data = rate_file_data / best_flat
                hdu_copy['ERR'].data /= best_flat
                hdu_copy[0].header['S_FLAT'] = flat_name
                hdu_copy[0].header['FLAT_STD_MIN'] = std_min

                hdu_copy.writeto(out_name, overwrite=overwrite)
                print(f"==> Wrote fringe-corrected file to {out_name}")

def flat_pixel_stage1(uncal_path, target_name, output_dir=None, list_bands=None, pixel_flat_path=None):
    """Apply a pixel flat to the fringe-corrected MIRI MRS rate files of
    ``output_dir/<target_name>/<combined_channel_band>/stage1_flat``, in place. output_dir defaults to uncal_path.
    """
    if output_dir is None:
        output_dir = uncal_path

    if list_bands is None:
        list_bands = ['12A', '12B', '12C', '34A', '34B', '34C']

    # Start a timer to keep track of runtime
    time0 = time.perf_counter()
    print(time0)

    if pixel_flat_path is None:
        pixel_flat_path = os.getenv("PIXEL_FLAT_PATH")

    for combined_channel_band in list_bands:
        filedir = os.path.join(output_dir, target_name, combined_channel_band, 'stage1_flat')
        rate_files = find_files_to_process(filedir, filetype='rate.fits')

        for fid, rate_file in enumerate(rate_files):
            print(fid, rate_file)

            out_name = os.path.join(filedir, os.path.basename(rate_file))

            hdu_rate = fits.open(rate_file)
            prim_hdr = hdu_rate[0].header

            if 'S_PIXFLAT' in prim_hdr:
                print(f"Pixel flat already applied to file {rate_file};\n\tskipping {rate_file}.")
                continue

            pixel_flat_band_path = os.path.join(pixel_flat_path, combined_channel_band)
            print("Searching pixel flat files in:", pixel_flat_path)

            pixel_flat_name = os.listdir(pixel_flat_band_path)[0]
            pixel_flat = fits.getdata(os.path.join(pixel_flat_band_path, pixel_flat_name))

            rate_file_data = fits.getdata(rate_file)
            with fits.open(rate_file, mode="readonly") as hdu:
                hdu_copy = fits.HDUList([hd.copy() for hd in hdu])
                hdu_copy[1].data = rate_file_data / pixel_flat
                hdu_copy['ERR'].data /= pixel_flat
                hdu_copy['VAR_POISSON'].data /= pixel_flat ** 2
                hdu_copy['VAR_RNOISE'].data /= pixel_flat ** 2
                hdu_copy[0].header['S_PIXFLAT'] = pixel_flat_name
                hdu_copy.writeto(out_name, overwrite=True)
                print(f"==> Wrote pixel flat-corrected file to {out_name}")

def run_stage2_miri(uncal_path, target_name, output_dir=None, list_bands=None, custom_flatted=True, custom_bkg_sub=False, skip_cubes=True, skip_fringe=False,
                    skip_residual_fringes=False,
                    skip_flatfield=False, skip_straylight=True, overwrite=False, verbose=False):
    """Run pipeline stage 2, with some customizations for MIRI MRS reductions

    Input rate files are discovered under ``output_dir/<target_name>/<combined_channel_band>/stage1*``
    (as written by run_stage1_miri). Outputs are written to
    ``output_dir/<target_name>/<combined_channel_band>/stage2``.

    Parameters
    ----------
    uncal_path : string
        Root directory path of the reduction (where the uncal files were found)
    target_name : string
        Target name used to select the subdirectory of files to process
    output_dir : string
        Root directory path for where to find stage1 outputs and put the stage2
        output files. Defaults to uncal_path.
    list_bands : list of strings
        MIRI MRS bands to process. Defaults to all bands.
    overwrite : bool
        Re-reduce and overwrite outputs, if these data were already reduced before?
        Default is to SKIP re-reducing anything already reduced.
    verbose : bool
        If False, the INFO log of the JWST pipeline is not printed (warnings and errors still are).
    """
    if output_dir is None:
        output_dir = uncal_path

    if list_bands is None:
        list_bands = ['12A', '12B', '12C', '34A', '34B', '34C']

    for combined_channel_band in list_bands:
        os.makedirs(os.path.join(output_dir, target_name, combined_channel_band, 'stage2'), exist_ok=True)

    time0 = time.perf_counter()

    cal_files = []
    for combined_channel_band in list_bands:
        if custom_flatted:
            rate_file_band_path = os.path.join(output_dir, target_name, combined_channel_band, 'stage1_flat')
            print(f"Processing the custom flatted rate files in {rate_file_band_path} for stage 2.")
        else:
            if custom_bkg_sub:
                rate_file_band_path = os.path.join(output_dir, target_name, combined_channel_band, 'stage1_sub_bkg')
                print(f"Processing the background subtracted rate files in {rate_file_band_path} for stage 2.")
            else:
                rate_file_band_path = os.path.join(output_dir, target_name, combined_channel_band, 'stage1')
                print(f"Processing the rate files in {rate_file_band_path} for stage 2.")

        rate_files = find_files_to_process(rate_file_band_path, filetype='rate.fits')

        for fid, rate_file in enumerate(rate_files):
            print(fid, rate_file)

            # Setting up steps and running the Spec2 portion of the pipeline.
            band_output_dir = os.path.join(output_dir, target_name, combined_channel_band, 'stage2')
            out_name = os.path.join(band_output_dir, os.path.basename(rate_file).replace('rate.fits', 'cal.fits'))
            cal_files.append(out_name)
            if os.path.exists(out_name) and not overwrite:
                print(f"Output file {out_name} already exists;\n\tskipping {rate_file}.")
                continue

            spec2 = Spec2Pipeline()
            # spec2.output_dir = spec2_dir
            step_parameters = {
                # spec2.imprint_subtract.skip = False
                # spec2.msa_flagging.skip = False
                # # spec2.srctype.source_type = 'POINT'
                # spec2.flat_field.skip = False
                # spec2.pathloss.skip = False
                # spec2.photom.skip = False
                'straylight': {'skip': skip_straylight},
                'flat_field': {'skip': skip_flatfield},
                'fringe': {'skip': skip_fringe},
                'residual_fringe': {'skip': skip_residual_fringes},
                'cube_build': {'skip': skip_cubes},  # We do not want or need interpolated cubes
                'extract_1d': {'skip': True},
                # spec3.cube_build.coord_system = 'skyalign'
            }
            spec2.save_bsub = True

            spec2.call(rate_file, save_results=True, output_dir=band_output_dir,
                       steps=step_parameters, configure_log=verbose)

        # Print out the time benchmark
        time1 = time.perf_counter()
        print(f"Runtime so far: {time1 - time0:0.4f} seconds")

    time1 = time.perf_counter()
    print(f"Total Runtime: {time1 - time0:0.4f} seconds")
    return cal_files


def run_stage3_miri(uncal_path, target_name, output_dir=None, list_bands=None, overwrite=False, verbose=False):
    """Run pipeline stage 3 for MIRI MRS reductions.

    Reads cal files from ``output_dir/<target_name>/<combined_channel_band>/stage2`` and writes
    stage 3 outputs to ``output_dir/<target_name>/<combined_channel_band>/stage3``.
    output_dir defaults to uncal_path.
    If verbose is False, the INFO log of the JWST pipeline is not printed (warnings and errors still are).
    """
    if output_dir is None:
        output_dir = uncal_path

    if list_bands is None:
        list_bands = ['12A', '12B', '12C', '34A', '34B', '34C']
    for combined_channel_band in list_bands:
        outputdir = os.path.join(output_dir, target_name, combined_channel_band, 'stage3')
        os.makedirs(outputdir, exist_ok=True)
        if os.path.exists(os.path.join(outputdir, f'Level3_ch{combined_channel_band[0]}-short_s3d.fits')) and overwrite is False:
            print(f"Output file Level3_ch{combined_channel_band[0]}-short_s3d.fits already exists;\n\tskipping.")
            continue

        inputdir = os.path.join(output_dir, target_name, combined_channel_band, 'stage2')

        # Start a timer to keep track of runtime
        time0 = time.perf_counter()
        print(time0)
        calfiles = find_files_to_process(inputdir, filetype='mirifushort_cal.fits')
        sstring = calfiles  # cal_files_dir + '*cal.fits'
        print(sstring)
        calfiles = np.array(sorted(sstring))
        print(calfiles)
        sortfiles = sort_calfiles(calfiles)  # Split them up into bands
        print('Found ' + str(len(calfiles)) + ' input files to process for stage 3')

        asnlist = []
        bands = ['12A', '12B', '12C', '34A', '34B', '34C']
        for ii in range(0, len(sortfiles)):
            thesefiles = sortfiles[ii]
            ninband = len(thesefiles)
            if (ninband > 0):
                filename = 'l3asn-' + bands[ii] + '.json'
                asnlist.append(filename)
                writel3asn(thesefiles, filename, 'Level3')
        print("asnlist", asnlist)

        runspec3(asnlist[0], outputdir, verbose=verbose)


def run_full_miri_default_pipeline(uncal_path, target_name, output_dir=None, list_bands=None, overwrite=False,
                                   verbose=False):
    run_stage1_miri(uncal_path, output_dir=output_dir, list_bands=list_bands, overwrite=overwrite, maximum_cores="1",
                    skip_dark=False, verbose=verbose)
    run_stage2_miri(uncal_path, target_name, output_dir=output_dir, list_bands=list_bands, custom_flatted=False, skip_cubes=False,
                    skip_fringe=False, skip_residual_fringes=True, skip_flatfield=False, skip_straylight=False,
                    overwrite=overwrite, verbose=verbose)
    run_stage3_miri(uncal_path, target_name, output_dir=output_dir, list_bands=list_bands, overwrite=overwrite,
                    verbose=verbose)

    return 1


# Define a useful function to write out a Lvl3 association file from an input list
def writel3asn(files, asnfile, prodname, **kwargs):
    # Define the basic association of science files
    asn = afl.asn_from_list(files, rule=DMS_Level3_Base, product_name=prodname)
    # Add any background files to the association
    if ('bg' in kwargs):
        print("bg in kwargs")
        for bgfile in kwargs['bg']:
            asn['products'][0]['members'].append({'expname': bgfile, 'exptype': 'background'})
    # Write the association to a json file
    _, serialized = asn.dump()
    with open(asnfile, 'w') as outfile:
        outfile.write(serialized)


def sort_calfiles(files):
    combined_channel = []
    sub_band_name = []

    for file in files:
        hdr = (fits.open(file))[0].header
        combined_channel.append(hdr['CHANNEL'])
        sub_band_name.append(hdr['BAND'])
    combined_channel = np.array(combined_channel)
    sub_band_name = np.array(sub_band_name)

    indx = np.where((combined_channel == '12') & (sub_band_name == 'SHORT'))
    files12A = files[indx]
    indx = np.where((combined_channel == '12') & (sub_band_name == 'MEDIUM'))
    files12B = files[indx]
    indx = np.where((combined_channel == '12') & (sub_band_name == 'LONG'))
    files12C = files[indx]
    indx = np.where((combined_channel == '34') & (sub_band_name == 'SHORT'))
    files34A = files[indx]
    indx = np.where((combined_channel == '34') & (sub_band_name == 'MEDIUM'))
    files34B = files[indx]
    indx = np.where((combined_channel == '34') & (sub_band_name == 'LONG'))
    files34C = files[indx]

    return files12A, files12B, files12C, files34A, files34B, files34C


def runspec3(filename, output_dir, verbose=False):
    # This initial setup is just to make sure that we get the latest parameter reference files
    # pulled in for our files.  This is a temporary workaround to get around an issue with
    # how this pipeline calling method works.
    crds_config = Spec3Pipeline.get_config_from_reference('l3asn-12A.json')  # The exact asn file used doesn't matter
    spec3 = Spec3Pipeline.from_config_section(crds_config)

    spec3.output_dir = output_dir
    spec3.save_results = True

    spec3.master_background.skip = True  # Computes and subtracts a master background signal
    spec3.outlier_detection.skip = False  # Identifies and flags any pixels with values that produce outliers in overlapping regions of cube space
    spec3.mrs_imatch.skip = False  # Ensure that there are no jumps in the background between individual exposures
    spec3.cube_build.skip = False  # Build the composite data cubes
    spec3.extract_1d.skip = False  # Extract 1d spectra from the composite data cubes

    # process() does not configure the stpipe log handlers (unlike call()), so the log is silent by default
    if verbose:
        import logging
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
        loggers = [logging.getLogger(name) for name in ("stpipe", "jwst")]
        previous_levels = [log.level for log in loggers]
        for log in loggers:
            log.addHandler(handler)
            log.setLevel(logging.INFO)
        try:
            spec3.process(filename)
        finally:
            for log, level in zip(loggers, previous_levels):
                log.removeHandler(handler)
                log.setLevel(level)
    else:
        spec3.process(filename)


def best_flat_selection(cal_file, flat_dir, channel, flat_extended=False, save_png=True, full_output=False):
    """ For MIRI, look at a selection of possible fringe flats and find the best match for a given science file

    Parameters
    ----------
    cal_file
    flat_dir
    channel : str
        MRS channel ('1', '2', '3' or '4') used to find the brightest column
    flat_extended : bool
        use the FLAT_EXTENDED extension, instead of regular FLAT?
    save_png : bool
        Save a PNG showing the fringes used to determine the best match
    full_output : bool
    """
    hdu = fits.open(cal_file)
    data = hdu[1].data

    hdr = hdu[0].header
    pattern_type = hdr['PATTTYPE']
    dither_direction = hdr['DITHDIRC']
    dither_numero = hdr['PATT_NUM']
    sub_band_name = hdr['BAND']

    print(f"Band: {sub_band_name}")

    filenames = os.listdir(flat_dir)

    std = []
    file = []

    brightest_col = column_median_max_channel(data, channel=channel)
    print(f"Brightest column for Channel {channel}: {brightest_col}")
    if save_png:
        xlim = [450, 500]
        plt.title(f"Best fringes flat pattern selection\nFor channel {channel} {sub_band_name}, using brighest column: {brightest_col} ")
        plt.xlabel("Row index")
        plt.ylabel("Fringes transmission")
        plt.xlim(*xlim)
        plt.ylim([0.5, 1.5])
        file_name = hdr['FILENAME']
        col_data = data[:, brightest_col]
        while np.any(np.isnan(col_data)):
            import astropy
            col_data = astropy.convolution.interpolate_replace_nans(col_data, kernel=[1,1,1])
        continuum = gaussian_filter(col_data, sigma=8)
        fringe_data = col_data / continuum
        plt.plot(fringe_data, label='data')

    for filename in filenames:
        if filename.startswith("jw") and filename.endswith(".fits"):
            flat_hdu = fits.open(os.path.join(flat_dir, filename))
            hdr_flat = flat_hdu[0].header

            if flat_extended:
                flat = flat_hdu['FLAT_EXTENDED'].data
            else:
                flat = flat_hdu['FLAT'].data

            if hdr_flat['PATT_NUM'] == dither_numero and hdr_flat['PATTTYPE'] == pattern_type and hdr_flat[
                'DITHDIRC'] == dither_direction and hdr_flat['BAND'] == sub_band_name:
                d_f = data[:, brightest_col] / flat[:, brightest_col]
                d_f_hf = d_f - gaussian_filter(d_f, sigma=8)
                fringe_residuals_std = np.nanstd(d_f_hf)
                std.append(fringe_residuals_std)
                file.append(filename)
                print(filename, fringe_residuals_std)

                if save_png:
                    if std[-1] < 40:
                        plt.plot(flat[:, brightest_col], label=filename)
            flat_hdu.close()

    idx = np.nanargmin(std)
    std_min = np.nanmin(std)
    flat_name = file[idx]
    print("Flat selected:", flat_name)

    if save_png:
        plt.text(0.05, 0.05, "Flat selected: "+flat_name, transform=plt.gca().transAxes)
        plt.legend()
        plt.tight_layout()
        out_name = f"./fig_fringes_{os.path.splitext(os.path.basename(file_name))[0]}.png"

        plt.savefig(out_name)
        print(f"==> Plot saved to {out_name}")
        plt.close()

    hdu_best_flat = fits.open(os.path.join(flat_dir, flat_name))
    if flat_extended:
        best_flat = hdu_best_flat['FLAT_EXTENDED'].data
    else:
        best_flat = hdu_best_flat['FLAT'].data
    if full_output:
        return best_flat, flat_name, std_min, file, std
    else:
        return best_flat, flat_name, std_min

def column_median_max(mat):
    medianes = np.nanmedian(mat, axis=0)
    col_index = np.nanargmax(medianes)
    return col_index


def column_median_max_channel(data, channel='1'):
    if channel == '1' or channel == '4':
        brightest_col = column_median_max(data[:, :500])
    elif channel == '2' or channel == '3':
        brightest_col = column_median_max(data[:, 500:]) + 500
    else:
        raise ValueError("Channel must be '1', '2', '3' or '4'")

    return brightest_col

## Breads function functions for miri

def compute_coordinates_offset(path_cal_files, channel, utils_dir, target_name=None, IWA=None, OWA=None):
    from breads.instruments.jwstmiri_cal import JWSTMiri_cal
    from breads.instruments.jwstmiri_multiple_cals import JWSTMiri_multiple_cals

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)

    def find_observation_numbers(cal_files):
        observation_numbers = []
        for filename in cal_files:
            base = os.path.basename(filename).split('_')[0]
            observation_number = base[-6:-3]
            if observation_number not in observation_numbers:
                observation_numbers.append(observation_number)
        return observation_numbers

    cal_files = find_files_to_process(path_cal_files, filetype="cal.fits")
    observation_numbers = find_observation_numbers(cal_files)

    print('Observation numbers:', observation_numbers)
    coords_offset = []
    for observation_number in observation_numbers:
        dataobj_list = []
        for filename in cal_files:
            base = os.path.basename(filename).split('_')[0]
            obs_number_file = base[-6:-3]
            print(filename, 'Observation number:', obs_number_file)
            if obs_number_file == observation_number:
                print('yes', filename)

                preproc_task_list = []
                preproc_task_list.append(["compute_med_filt_badpix", {"window_size": 10, "mad_threshold": 20}, True, True])
                if target_name is not None:
                    preproc_task_list.append(["compute_coordinates_arrays", {"targname": target_name}])
                else:
                    preproc_task_list.append(["compute_coordinates_arrays"])
                preproc_task_list.append(["convert_MJy_per_sr_to_MJy"])
                preproc_task_list.append(["compute_quick_webbpsf_model"])

                dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir,
                                       save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

                dataobj_list.append(dataobj)
        dataobj_combined = JWSTMiri_multiple_cals(dataobj_list)
        ra_offset, dec_offset = dataobj_combined.compute_new_coords_from_webbPSFfit(IWA=IWA, OWA=OWA)
        print(observation_number, ra_offset, dec_offset)
        coords_offset.append([observation_number, ra_offset, dec_offset])

    return coords_offset

def compute_normalized_stellar_spectrum_miri(cal_files, channel, utils_dir, combined_contnorm_spec_filename, odd_even_correction=False,
                                        wv_nodes=None, suffix=None,
                                        coords_offset=None, coords_filename_filter=None,
                                        mppool=None,
                                        ra_dec_point_sources=None, aper_rad=None,
                                        overwrite=False, targetname=None,
                                        spline3d_prior_filename=None, spline_basis=None):
    """

    Parameters
    ----------
    wv_nodes : 1d array, Spline1D, or None
        Nodes of the 1d spline continuum model. If None, default_miri.nodes_dict[channel_band] is used.
    spline_basis : str or None
        "cardinal" (default), "bspline", "bspline_nak" or "catmull_rom". Basis of the 1d spline continuum model.

    Returns
    -------

    """
    if not overwrite and len(glob(combined_contnorm_spec_filename)) >= 1:
        with fits.open(combined_contnorm_spec_filename) as hdulist:
            new_wavelengths = hdulist["WAVE"].data
            combined_fluxes = hdulist["COM_FLUXES"].data
            saved_spline = Spline1D.from_hdulist(hdulist)
        _check_requested_spline_basis(saved_spline, wv_nodes, spline_basis, combined_contnorm_spec_filename)

        combined_star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False,
                                      fill_value=1)
        return combined_star_func
    else:
        if not os.path.exists(utils_dir):
            os.makedirs(utils_dir)

        sub_band = sub_band_from_name(fits.getheader(cal_files[0])['BAND'])
        channel_band = channel + sub_band

        if wv_nodes is None:
            wv_nodes = default_miri.nodes_dict[channel_band]
        wv_nodes = Spline1D.coerce(wv_nodes, basis=spline_basis)
        if coords_offset is None:
            coords_offset = (0, 0)

        dataobj_list = []
        for filename in cal_files:
            print(filename)
            dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir)

            if suffix is not None:
                dataobj.default_filenames["compute_starspectrum_contnorm"] = dataobj.default_filenames[
                    "compute_starspectrum_contnorm"].replace(".fits", "_" + suffix + ".fits")
                dataobj.default_filenames["compute_starsubtraction"] = dataobj.default_filenames[
                    "compute_starsubtraction"].replace(".fits", "_" + suffix + ".fits")
                # the bad pixels are cached in (and reloaded from) the star subtraction file
                dataobj.default_filenames["compute_advanced_badpix"] = dataobj.default_filenames["compute_starsubtraction"]

            if coords_filename_filter is not None:
                coords_filename = glob(os.path.join(utils_dir, os.path.basename(dataobj.filename).replace(".fits",
                                                                                                          coords_filename_filter)))[
                    0]
                coords_offset = None
            else:
                coords_filename = None

            # Define a series of processing tasks to be performed on each input file.
            preproc_task_list = [
                ["compute_med_filt_badpix"],
                # True,True means "save data and load if you can"
                ["compute_coordinates_arrays", {'targname': targetname}, True, True],
                ["apply_coords_offset", {"coords_offset": coords_offset, "coords_filename": coords_filename}]]

            if odd_even_correction:
                preproc_task_list.append(["compute_odd_even_correction",{"wv_nodes": wv_nodes}, True, True])

            preproc_task_list.append(["compute_starspectrum_contnorm", {"wv_nodes": wv_nodes, "threshold_badpix": 100, "iterative": False,
                  "spline3d_prior_filename": spline3d_prior_filename,
                  "mppool": mppool}, True, True])
            preproc_task_list.append(["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool, "iterative": False}, False,
                 True]) # don't save, but load, temporary reduction only
            preproc_task_list.append(["compute_starspectrum_contnorm",
                 {"wv_nodes": wv_nodes, "threshold_badpix": 100, "iterative": False,
                  "spline3d_prior_filename": spline3d_prior_filename,
                  "mppool": mppool}, True, False])  # Save, but don't load, always overwrite the previous reduction
            dataobj.run_preproc_list(preproc_task_list=preproc_task_list)


            # mask planets before computing the star spectrum
            if ra_dec_point_sources is not None:
                if aper_rad is None:
                    aper_rad = 0.16
                for ra_pl, dec_pl in ra_dec_point_sources:
                    where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], aper_rad)
                    dataobj.bad_pixels[where_pl] = np.nan

            dataobj_list.append(dataobj)

        _out = get_contnorm_spec(dataobj_list, load_utils=True,
                                 out_filename=combined_contnorm_spec_filename,
                                 spec_R_sampling=2700 * 4, interpolation="linear")
        new_wavelengths, combined_fluxes, combined_errors, combined_star_func = _out

        return combined_star_func

def compute_starlight_subtraction_miri(cal_files, channel, utils_dir, wv_nodes=None, target_name=None,
                                       combined_star_func=None, star_hf_subtraction=True, coords_offset=(0, 0), mppool=None):
    from breads.instruments.jwstmiri_cal import JWSTMiri_cal

    dataobj_list = []
    for filename in cal_files[0::]:
        print(filename)

        preproc_task_list = []
        preproc_task_list.append(["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}, True, True])
        preproc_task_list.append(["compute_coordinates_arrays", {"targname": target_name}, True, True])
        preproc_task_list.append(["convert_MJy_per_sr_to_MJy"])
        preproc_task_list.append(["apply_coords_offset", {"coords_offset": coords_offset}])
        if combined_star_func is None:
            preproc_task_list.append(["compute_starspectrum_contnorm", {"x_nodes": wv_nodes,
                                                                        "threshold_badpix": 100,
                                                                        "mppool": mppool, "star_hf_subtraction":star_hf_subtraction}, True, True])

        dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir,
                               save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

        if combined_star_func is not None:
            if star_hf_subtraction:
                dataobj.reload_starspectrum_contnorm()
            else:
                combined_star_func = interp1d(np.arange(0,30,100), np.ones_like(np.arange(0,30,100)), kind="linear", bounds_error=False, fill_value=1)
            dataobj.star_func = combined_star_func

        outputs = dataobj.reload_starsubtraction()

        if outputs is None:
            outputs = dataobj.compute_starsubtraction(save_utils=True, starsub_dir="starsub1d",
                                                      threshold_badpix=10, mppool=mppool)
        dataobj_list.append(dataobj)

    return dataobj_list

def get_combined_regwvs_miri(dataobj_list, channel, wv_sampling=None, use_starsub1d=False, reload=False):
    from breads.instruments.jwstmiri_cal import JWSTMiri_cal
    from breads.instruments.jwstmiri_multiple_cals import JWSTMiri_multiple_cals

    regwvs_dataobj_list = []
    for dataobj in dataobj_list:

        if use_starsub1d:
            starsub_filename = os.path.join(dataobj.utils_dir, "starsub1d", os.path.basename(dataobj.filename))
            print("starsub1d path for combined regwvs miri:", starsub_filename)
            starsub_dataobj = JWSTMiri_cal(starsub_filename, channel_reduction=channel, utils_dir=dataobj.utils_dir)
            if dataobj.data_unit == 'MJy':
                replace_data = dataobj.convert_MJy_per_sr_to_MJy(data_in_MJy_per_sr=starsub_dataobj.data)
            elif dataobj.data_unit == "MJy/sr":
                replace_data = starsub_dataobj.data
            regwvs_filename = dataobj.default_filenames["compute_interpdata_regwvs"].replace("_regwvs.fits",
                                                                                             "_starsub1d_regwvs.fits")
        else:
            replace_data = None
            regwvs_filename = dataobj.default_filenames["compute_interpdata_regwvs"]
        print("regwvs path for combined regwvs miri:", regwvs_filename)
        if reload == True:
            regwvs_dataobj = dataobj.reload_interpdata_regwvs(load_filename=regwvs_filename)
        else:
            regwvs_dataobj = None

        if regwvs_dataobj is None:
            regwvs_dataobj = dataobj.compute_interpdata_regwvs(save_utils=regwvs_filename, wv_sampling=wv_sampling,
                                                               replace_data=replace_data)
        regwvs_dataobj_list.append(regwvs_dataobj)

    regwvs_combdataobj = JWSTMiri_multiple_cals(regwvs_dataobj_list)

    return regwvs_combdataobj

def recenter_coordinates_of_sequence_miri(cal_files, channel, utils_dir,combined_contnorm_spec_filename,fitpsf_filename,
                                             init_centroid=None,
                                             wv_sampling=None,
                                             ra_dec_point_sources=None,
                                             IWA_init=0.0, OWA_init=1.0, frac_init_bandpass=0.005,
                                             IWA=0.0, OWA=0.5,
                                             mppool=None,
                                             overwrite=False,
                                             targetname=None,
                                             save_pickle=False,
                                             load_pickle=False,
                                             stis_spectrum=None,
                                             use_stpsf = True,
                                             use_breadspsf = None,
                                             poly_deg_coords = 2,
                                             wv_min = None, wv_max = None):
    """


    Parameters
    ----------

    Returns
    -------

    """
    poly_centroid_filename = fitpsf_filename.replace(".fits", "_poly_centroid_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
    poly_fluxcal_filename = fitpsf_filename.replace(".fits", "_poly_fluxcal_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
    if overwrite or len(glob(poly_centroid_filename)) == 0:

        if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
            use_stpsf = False

        if not os.path.exists(utils_dir):
            os.makedirs(utils_dir)

        if init_centroid is None:
            _tmp_centroid = np.array([0,0])
        else:
            _tmp_centroid = np.array(init_centroid)

        sub_band = sub_band_from_name(fits.getheader(cal_files[0])['BAND'])
        channel_band = channel + sub_band

        if wv_sampling is None:
            wv_sampling = default_miri.wv_sampling_dict[channel_band]

        splitbasename = os.path.basename(cal_files[0]).split("_")
        pickle_filename = os.path.join(utils_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[3] + "_regwvs" + ".pkl")

        if load_pickle and len(glob(pickle_filename)) >= 1:
            regwvs_combdataobj = JWSTMiri_multiple_cals.load(pickle_filename)
        else:
            preproc_task_list = [
                #["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 1000}, True, True],
                ["compute_coordinates_arrays", {'targname': targetname}, True, True],
                #["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": mppool,
                #                             "combined_contnorm_filename": combined_contnorm_spec_filename}, True, True],
                ["compute_interpdata_regwvs", {"wv_sampling": wv_sampling}, True, True]]
            dataobj_list = []
            for filename in cal_files:
                dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir)
                dataobj.run_preproc_list(preproc_task_list=preproc_task_list)

                # Applying some rough coordinate correction before applying the masks
                if ra_dec_point_sources is not None:
                    dataobj.apply_coords_offset(_tmp_centroid)

                # mask planets before computing the star spectrum
                if ra_dec_point_sources is not None:
                    for ra_pl, dec_pl in ra_dec_point_sources:
                        where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], 0.16)
                        dataobj.bad_pixels[where_pl] = np.nan

                # undoing the rough coordinate correction because we don't want this to bias the centroid later
                if ra_dec_point_sources is not None:
                    dataobj.apply_coords_offset(-_tmp_centroid)

                dataobj_list.append(dataobj)

            # combined data object
            regwvs_combdataobj = JWSTMiri_multiple_cals(dataobj_list)
            regwvs_combdataobj.plot_2D_point_cloud_html(save_plot=True, overlay_pointcloud=False)
            if save_pickle:
                regwvs_combdataobj.save()

        # Derive the first guess centroids from a narrow wavelength region
        if init_centroid is None:
            bandpass = regwvs_combdataobj.wv_sampling[-1] - regwvs_combdataobj.wv_sampling[0]
            midwv = (regwvs_combdataobj.wv_sampling[-1] + regwvs_combdataobj.wv_sampling[0]) / 2.0
            debug_wv_range = [midwv - frac_init_bandpass * bandpass, midwv + frac_init_bandpass * bandpass]
            bestfit_paras, _, _, _ = fitpsf(regwvs_combdataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                            IWA=IWA_init, OWA=OWA_init, out_filename=None,
                                            overwrite=False, mppool=mppool, debug_wv_range=debug_wv_range,
                                            poly_deg_coords=0)
            init_centroid = (np.nanmedian(bestfit_paras[0, :, 2]), np.nanmedian(bestfit_paras[0, :, 3]))
            print('here centroid',init_centroid)

        ######
        # Fit the whole wavelength range
        bestfit_paras, data, bestfit_model, residuals = fitpsf(regwvs_combdataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                                               init_centroid=init_centroid,
                                                               IWA=IWA, OWA=OWA, out_filename=fitpsf_filename,
                                                               overwrite=overwrite, mppool=mppool, debug_wv_range=None,
                                                               stis_spectrum=stis_spectrum, poly_deg_coords=poly_deg_coords, wv_min=wv_min, wv_max=wv_max)
    return poly_centroid_filename, poly_fluxcal_filename

def recenter_coordinates_per_frame_miri(cal_files, channel, utils_dir,combined_contnorm_spec_filename,fitpsf_filename_perframe_suffix,
                                           init_centroid=None,
                                             wv_sampling=None,
                                             mask_charge_transfer_radius=None,ra_dec_point_sources=None,
                                             IWA_init=0.0, OWA_init=1.0, frac_init_bandpass=0.005,
                                             IWA=0.0, OWA=0.5,
                                             mppool=None,
                                             overwrite=False,
                                             targetname=None,
                                             stis_spectrum=None,
                                             use_stpsf = True,
                                             use_breadspsf = None,
                                             poly_deg_coords = 2,
                                           plot_combined = True,
                                           wv_min = None, wv_max = None,):
    """

        cal_files:
        utils_dir:
        combined_contnorm_spec_filename:
        fitpsf_filename_perframe_suffix:
        init_centroid:
        wv_sampling:
        mask_charge_transfer_radius:
        ra_dec_point_sources:
        IWA_init:
        OWA_init:
        frac_init_bandpass:
        IWA:
        OWA:
        mppool:
        overwrite:
        targetname:
        stis_spectrum:
        use_stpsf:
        use_breadspsf:
        poly_deg_coords:
        plot_combined:
        wv_min : float
            Don't include wavelength less than wv_min in the fit. If None, default is 10% of the bandpass mask on the edges.
        wv_max : float
            Don't include wavelength greater than wv_max in the fit. If None, default is 10% of the bandpass mask on the edges.

    """

    if not os.path.exists(utils_dir):
        os.makedirs(utils_dir)

    if use_breadspsf is not None and not (isinstance(use_breadspsf, bool) and not use_breadspsf):
        use_stpsf = False

    if init_centroid is None:
        _tmp_centroid = np.array([0, 0])
    else:
        _tmp_centroid = np.array(init_centroid)

    sub_band = sub_band_from_name(fits.getheader(cal_files[0])['BAND'])
    channel_band = channel + sub_band

    if wv_sampling is None:
        wv_sampling = default_miri.wv_sampling_dict[channel_band]


    # Define a series of processing tasks to be performed on each input file.
    # coords_filename = glob(fitpsf_filename.replace(".fits","_poly_centroid*.txt"))[0]
    preproc_task_list = [#["compute_med_filt_badpix", {"window_size": 50, "mad_threshold": 50}],
                         ["compute_coordinates_arrays", {'targname': targetname}],
                         ["compute_advanced_badpix", {"threshold_badpix": 10, "mppool": None,
                                                      "combined_contnorm_filename": combined_contnorm_spec_filename}],
                         ["compute_interpdata_regwvs", {"wv_sampling": wv_sampling}]]

    N_files_to_be_processed = 0
    for filename in cal_files:
        fitpsf_filename_perframe = os.path.join(utils_dir, os.path.basename(filename).replace(".fits",fitpsf_filename_perframe_suffix + ".fits"))
        poly_centroid_filename = fitpsf_filename_perframe.replace(".fits", "_poly_centroid_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        poly_fluxcal_filename = fitpsf_filename_perframe.replace(".fits", "_poly_fluxcal_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        if overwrite or len(glob(poly_centroid_filename)) == 0:
            N_files_to_be_processed +=1
    if N_files_to_be_processed == 0:
        return

    if plot_combined:
        fig = plt.figure(figsize=(12, 10))
        fontsize = 12
        # gs = gridspec.GridSpec(8, 1, height_ratios=[1, 0.5, 0.3, 1, 0.5, 0.3, 1, 0.5], width_ratios=[1])
        gs = gridspec.GridSpec(5, 1, height_ratios=[1, 0.3, 1, 0.3, 1], width_ratios=[1])
        gs.update(left=0.1, right=0.95, bottom=0.07, top=0.95, wspace=0.0, hspace=0.0)
        ax1 = plt.subplot(gs[0, 0])
        if stis_spectrum is not None:
            stis_table = Table(fits.getdata(stis_spectrum, 1))
            stis_wvs = (np.array(stis_table["WAVELENGTH"]) * u.Angstrom).to(u.um).value  # angstroms -> mum
            stis_spec = np.array(
                stis_table["FLUX"]) * u.erg / u.s / u.cm ** 2 / u.Angstrom  # erg s-1 cm-2 A-1
            stis_spec = stis_spec.to(u.W * u.m ** -2 / u.um)
            stis_spec_Fnu = stis_spec * (stis_wvs * u.um) ** 2 / const.c  # from Flambda back to Fnu
            stis_spec_Fnu = stis_spec_Fnu.to(u.MJy).value
            plt.plot(stis_wvs, stis_spec_Fnu, linestyle=":", color="black", label="CALSPEC", linewidth=2)

    for filename in cal_files:
        fitpsf_filename_perframe = os.path.join(utils_dir, os.path.basename(filename).replace(".fits",fitpsf_filename_perframe_suffix + ".fits"))
        poly_centroid_filename = fitpsf_filename_perframe.replace(".fits", "_poly_centroid_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        poly_fluxcal_filename = fitpsf_filename_perframe.replace(".fits", "_poly_fluxcal_IWA{0:.2f}_OWA{1:.2f}.txt".format(IWA,OWA))
        if overwrite or len(glob(poly_centroid_filename)) == 0:
            dataobj = JWSTMiri_cal(filename, channel_reduction=channel, utils_dir=utils_dir)
            dataobj.run_preproc_list(save_utils=True, load_utils=True, preproc_task_list=preproc_task_list)

            if init_centroid is None:
                # Derive the first guess centrois from a narrow wavelength region
                bandpass = dataobj.wv_sampling[-1] - dataobj.wv_sampling[0]
                midwv = (dataobj.wv_sampling[-1] + dataobj.wv_sampling[0]) / 2.0
                debug_wv_range = [midwv - frac_init_bandpass * bandpass, midwv + frac_init_bandpass * bandpass]
                bestfit_paras, _, _, _ = fitpsf(dataobj,use_stpsf=use_stpsf, use_breadspsf=use_breadspsf,
                                                IWA=IWA_init, OWA=OWA_init, out_filename=None,
                                                overwrite=True, mppool=mppool, debug_wv_range=debug_wv_range,
                                                poly_deg_coords=0)
                _init_centroid = np.array([np.nanmedian(bestfit_paras[0, :, 2]), np.nanmedian(bestfit_paras[0, :, 3])])
            else:
                _init_centroid=  np.array(init_centroid)

            # Applying some rough coordinate correction before applying the masks
            if ra_dec_point_sources is not None:
                dataobj.apply_coords_offset(_init_centroid)


            # mask planets before computing the star spectrum
            if ra_dec_point_sources is not None:
                for ra_pl, dec_pl in ra_dec_point_sources:
                    where_pl = dataobj.where_point_source([ra_pl / 1000., dec_pl / 1000.], 0.16)
                    dataobj.bad_pixels[where_pl] = np.nan

            # undoing the rough coordinate correction because we don't want this to bias the centroid later
            if ra_dec_point_sources is not None:
                dataobj.apply_coords_offset(-_init_centroid)

            ######
            # Fit the whole wavelength range
            bestfit_paras, data, bestfit_model, residuals = fitpsf(dataobj, use_stpsf=use_stpsf,use_breadspsf=use_breadspsf,
                                                                   init_centroid=_init_centroid,
                                                                   IWA=IWA, OWA=OWA, out_filename=fitpsf_filename_perframe,
                                                                   overwrite=overwrite, mppool=mppool, debug_wv_range=None,
                                                                   stis_spectrum=stis_spectrum,
                                                                   poly_deg_coords=poly_deg_coords,
                                                                   wv_min = wv_min, wv_max = wv_max)

            if plot_combined:
                _med_bestfit_paras = np.nanmean(bestfit_paras, axis=0)

                plt.figure(fig.number)
                ax1 = plt.subplot(gs[0, 0])
                plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 1], linestyle="--",
                         label=os.path.basename(filename).replace(".fits", ""), linewidth=1)
                plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
                plt.ylim([np.nanmin(_med_bestfit_paras[:, 1]) * 0.8, np.nanmax(_med_bestfit_paras[:, 1]) * 1.2])
                plt.legend(loc="upper right")
                plt.ylabel("Flux density (MJy)", fontsize=fontsize)
                plt.xlabel(r"Wavelength ($\mu$m)", fontsize=fontsize)
                plt.gca().tick_params(axis='x', labelsize=fontsize)
                plt.gca().tick_params(axis='y', labelsize=fontsize)
                plt.legend(loc="upper right")

                if "ifu" in dataobj.breads_header['COORDS']:
                    xcoord_label = 'IFU x (arcsec)'
                    ycoord_label = 'IFU y (arcsec)'
                elif "sky" in dataobj.breads_header['COORDS']:
                    xcoord_label = r'$\Delta$RA (arcsec)'
                    ycoord_label = r'$\Delta$Dec (arcsec)'

                ax1 = plt.subplot(gs[2, 0])
                plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 2],
                         label=os.path.basename(filename).replace(".fits", ""))
                plt.legend(loc="upper right")
                plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
                plt.xlabel(r"Wavelength ($\mu$m)", fontsize=fontsize)
                plt.ylabel(xcoord_label, fontsize=fontsize)
                plt.gca().tick_params(axis='x', labelsize=fontsize)
                plt.gca().tick_params(axis='y', labelsize=fontsize)

                ax1 = plt.subplot(gs[4, 0])
                plt.plot(dataobj.wv_sampling, _med_bestfit_paras[:, 3],
                         label=os.path.basename(filename).replace(".fits", ""))
                plt.xlim([dataobj.wv_sampling[0], dataobj.wv_sampling[-1]])
                plt.xlabel(r"Wavelength ($\mu$m)", fontsize=fontsize)
                plt.ylabel(ycoord_label, fontsize=fontsize)
                plt.gca().tick_params(axis='x', labelsize=fontsize)
                plt.gca().tick_params(axis='y', labelsize=fontsize)

    if plot_combined:
        splitbasename = os.path.basename(cal_files[0]).split("_")
        out_filename = os.path.join(utils_dir, splitbasename[0] + "_" + splitbasename[1] + "_" + splitbasename[3] + fitpsf_filename_perframe_suffix + "_all_in_one.png")
        plt.savefig(out_filename, dpi=200)
    plt.close('all')