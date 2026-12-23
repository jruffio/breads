import itertools
import os.path
from copy import copy
from glob import glob

import astropy.io.fits as pyfits
import matplotlib.tri as tri
import numpy as np
import scipy.linalg as la
import stpsf as webbpsf

from scipy.interpolate import interp1d, splev, splrep
from scipy.ndimage import generic_filter, median_filter
from scipy.optimize import lsq_linear
from scipy.stats import median_abs_deviation
import progressbar

from breads.utils import get_spline_model
from breads.instruments.jwst_IFUs import JWST_IFUs
from breads.jwst_tools.plotting import filter_big_triangles
from breads.jwst_tools.spectra import combine_spectrum
from breads.jwst_tools.default_nirspec import wv_ref_dict


# Types of slice distortion files, in the order of preference of the default file (user 2026-12-10): with the chromatic
# trend common to all slices (STPSF), chromatic relative to a reference slice, one constant per slice; then the former
# names of the last two.
SLICE_DISTORTION_KINDS = ["chromatic_n_trend", "chromatic", "broadband", "polynomial", "constant"]

# Header keywords of the CRDS reference files that define the NIRSpec IFU coordinates (assign_wcs). A slice distortion
# calibration is only valid for data whose coordinates were computed with the same files.
SLICE_DISTORTION_WCS_KEYWORDS = ["R_IFUSLI", "R_IFUPOS", "R_IFUFOR", "R_FORE", "R_OTE", "R_FPA", "R_CAMERA", "R_COLLIM",
                                 "R_DISPER", "R_MSA"]


def read_slice_distortion_metadata(filename):
    """
    Versions recorded in a slice distortion file: the comment lines "# key: value" at the top of the file, e.g.
    "# CAL_VER: 3.0.0", "# CRDS_CTX: jwst_1584.pmap", "# R_IFUSLI: crds://jwst_nirspec_ifuslicer_0019.asdf". Returns a
    dict (empty for a file without such lines, e.g. older files). Also "# IFU_Y_SCALE: <float>" (a plate scale error
    along the slices, see apply_slice_distortion), read as a float.
    """
    metadata = {}
    with open(filename) as f:
        for line in f:
            if not line.startswith("#"):
                break
            content = line[1:].strip()
            if ":" in content:
                key, value = content.split(":", 1)
                key = key.strip()
                if key == "CAL_VER" or key == "CRDS_CTX" or key in SLICE_DISTORTION_WCS_KEYWORDS:
                    metadata[key] = value.strip()
                elif key == "IFU_Y_SCALE":
                    metadata[key] = float(value.split()[0])
    return metadata


class JWSTNirspec_cal(JWST_IFUs):
    def __init__(self, filename=None, utils_dir=None, save_utils=True,
                 load_utils=True,
                 preproc_task_list = None,
                 verbose=True):
        """JWST NIRSpec 2D calibrated data class.


        Parameters
        ----------
        utils_dir: str or None
            Path to the folder saving the intermediate products of each preprocessing step.
        save_utils: bool (default=True)
            Whether to save intermediate products.
        load_utils: bool (default=True)
            Whether to load intermediate products.
        preproc_task_list: list or None
            List of preprocessing tasks to run.
        verbose: bool (default=True)
            If True, the code is returning more printing.
        wv_ref : float
            Reference wavelength. If not set, the shortest wavelength will be used by default.



        About the "preproc_task_list" parameter. Each task should be a list containing:
            task[0] = the name of the class method
            task[1] = a dictionary with any relevant method arguments (but not including save_utils, see task[2])
                If not defined, it assumes no parameters are needed (task[1] = {}).
            task[2] = a boolean saying if the outputs should be saved in the utils folder.
                Default to class save_utils if not defined for the task.
                If it is a string instead, it will be saved with the string as the filename.
            task[3] = a boolean saying if we should attempt to load the data from the utils folder.
                Default to class load_utils if not defined for the task.

        """
        self.ifu_name = 'nirspec'
        super().__init__(filename, utils_dir, verbose)
        self._init_additional_default_filenames()
        self.R = 2700 #TODO change
        self.breads_header['WV_REF'] = wv_ref_dict[self.priheader['GRATING'].strip()]
        super().run_preproc_list(save_utils=save_utils, load_utils=load_utils, preproc_task_list=preproc_task_list)


    def _init_wave_wcs(self, filename):

        ## Part 1: Loading information from the FITS file and its header metadata
        hdulist_sc = pyfits.open(filename)
        self.wavelengths = hdulist_sc["WAVELENGTH"].data
        hdulist_sc.close()
        return self.wavelengths

    def _init_wcs(self, filename):
        "Hook for nirspec subclass to compute World Coordinates System."
        from stdatamodels.jwst import datamodels
        import jwst.assign_wcs
        from jwst.photom.photom import DataSet
        from gwcs import wcstools

        hdulist = pyfits.open(filename)
        calfile = datamodels.open(filename)
        photom_dataset = DataSet(calfile)

        # Compute 2D wavelength and pixel area arrays for the whole image
        # Use WCS to compute RA, Dec for each pixel

        self.trace_id_map = np.zeros(self.data.shape) + np.nan

        if self.opmode == "FIXEDSLIT":
            print('Using FixedSlit methods...')

            pxarea_as2 = calfile.slits[0].meta.photometry.pixelarea_arcsecsq
            area2d = np.ones(self.data.shape) * pxarea_as2  # constant area

            if len(calfile.slits) != 1:
                raise Exception("Multiple slits in data model not implemented.")
            slitwcs = calfile.slits[0].meta.wcs
            x, y = wcstools.grid_from_bounding_box(slitwcs.bounding_box, step=(1, 1), center=True)
            ra_array, dec_array, wavelen_array = slitwcs(x, y)

            self.trace_id_map[np.where(np.isfinite(ra_array))] = 0

        elif self.opmode == "IFU":
            ## Determine pixel areas for each pixel, retrieved from a CRDS reference file
            area_fname = hdulist[0].header["R_AREA"].replace("crds://",
                                                             os.path.join(self.crds_dir, "references", "jwst",
                                                                          "nirspec") + os.path.sep)
            # Load the pixel area table for the IFU slices
            area_model = datamodels.open(area_fname)
            area_data = area_model.area_table

            wave2d, area2d, dqmap = photom_dataset.calc_nrs_ifu_sens2d(area_data)
            area2d[np.where(area2d == 1)] = np.nan
            wcses = jwst.assign_wcs.nrs_ifu_wcs(calfile)  # returns a list of 30 WCSes, one per slice. This is slow.

            #Initializing coordinates arrays
            ra_array = np.zeros(self.data.shape) + np.nan
            dec_array = np.zeros(self.data.shape) + np.nan
            wavelen_array = np.zeros(self.data.shape) + np.nan

            new_badpix = np.ones(self.data.shape)
            print(f"Computing coords for {len(wcses)} slices...")
            for i in progressbar.progressbar(range(len(wcses)), min_poll_interval=1):
                # Set up 2D X, Y index arrays spanning across the full area of the slice WCS
                xmin = max(int(np.round(wcses[i].bounding_box.intervals[0][0])), 0)
                xmax = int(np.round(wcses[i].bounding_box.intervals[0][1]))
                ymin = max(int(np.round(wcses[i].bounding_box.intervals[1][0])), 0)
                ymax = int(np.round(wcses[i].bounding_box.intervals[1][1]))

                x = np.arange(xmin, xmax)
                x = x.reshape(1, x.shape[0]) * np.ones((ymax - ymin, 1))
                y = np.arange(ymin, ymax)
                y = y.reshape(y.shape[0], 1) * np.ones((1, xmax - xmin))

                # Transform all those pixels to RA, Dec, wavelength
                skycoords, speccoord = wcses[i].pixel_to_world(x, y)
                ra_array[ymin:ymax, xmin:xmax] = skycoords.ra
                dec_array[ymin:ymax, xmin:xmax] = skycoords.dec
                wavelen_array[ymin:ymax, xmin:xmax] = speccoord

                self.trace_id_map[ymin:ymax, xmin:xmax][np.where(np.isfinite(ra_array[ymin:ymax, xmin:xmax]))] = i

        arcsec2_to_steradians = (2.*np.pi/(360.*3600.))**2

        self.ra_array = ra_array*new_badpix
        self.dec_array = dec_array*new_badpix
        self.area2d = area2d * arcsec2_to_steradians #convert area2d in steradians

        return ra_array, dec_array, wavelen_array, area2d


    def _init_additional_default_filenames(self):
        """Initializes the default filenames used only for nirspec preprocessing."""
        self.default_filenames["compute_charge_bleeding_mask"] = \
                os.path.join(self.utils_dir, os.path.basename(self.filename).replace(".fits", "_barmask.fits"))
        self.default_filenames["compute_starspectrum_contnorm_2dspline"] = \
                os.path.join(self.utils_dir, os.path.basename(self.filename).replace(".fits", "_starspec_2dcontnorm.fits"))
        self.default_filenames["compute_starsubtraction_2dspline"] = \
                os.path.join(self.utils_dir, os.path.basename(self.filename).replace(".fits", "_2dstarsub.fits"))

    def compute_med_filt_badpix(self, save_utils=False, window_size=50, mad_threshold=50):
        """ Quick bad pixel identification.

        The data is first high-pass filtered row by row with a median filter with a window size of 50 (window_size)
        pixels. The median absolute deviation (MAP) is then calculated row by row, and any pixel deviating by more than
        50x the MAP are identified as bad.

        Only returns (or save) the newly identified bad pixels, the ones already included in self.bad_pixels won't be in
        new_badpix.
        But this map is automatically applied to self.bad_pixels:  self.bad_pixels *= new_badpix

        Parameters
        ----------
        save_utils : bool or string
            Save the computed bad pixel map (nans=bad) into the utils directory
            Default filename (set save_utils as a string instead of bool to override filename):
            os.path.join(self.utils_dir, os.path.basename(self.filename).replace(".fits", "_med_filt_badpix.fits"))
        window_size : int
            Window size for the median filter. Default is 50 pixels.
        mad_threshold : float
            Threshold in units of the median absolute deviation (MAD) to identify bad pixels. Default is 50.

        Returns
        -------
        new_badpix : np.array
            Values that are nans mean "bad pixel".

        """
        self.breads_header["QKBADWIN"] = window_size
        self.breads_header["QKBADTHR"] = mad_threshold

        if self.verbose:
            print("Initializing row_err and bad_pixels for nirspec")
        new_badpix = np.ones(self.bad_pixels.shape)
        for rowid in range(self.bad_pixels.shape[0]):
            row_err = self.noise[rowid,:]
            row_err = row_err - generic_filter(row_err, np.nanmedian, size=window_size)
            row_err_masking = row_err/median_abs_deviation(row_err[np.where(np.isfinite(self.bad_pixels[rowid,:]))])
            new_badpix[rowid,np.where((row_err_masking>mad_threshold))[0]] = np.nan
        self.bad_pixels *= new_badpix


        if save_utils:
            self._save_med_filt_badpix(save_utils, new_badpix)

        return new_badpix

    def reload_med_filt_badpix(self, load_filename=None):
        new_badpix = super().reload_med_filt_badpix()

        if load_filename is None:
            load_filename = self.default_filenames["compute_med_filt_badpix"]
        if len(glob(load_filename)) == 0:
            return None

        with pyfits.open(load_filename) as hdulist:
            self.breads_header["QKBADWIN"] = hdulist['BREADS'].header["QKBADWIN"]
            self.breads_header["QKBADTHR"] = hdulist['BREADS'].header["QKBADTHR"]

        return new_badpix

    def _get_webbpsf_model_inputs(self, image_mask, pixel_scale):
        """Hook for nirspec subclass, returns webbpsf parameters for nirspec simulation"""
        nrs = webbpsf.NIRSpec()
        nrs.load_wss_opd_by_date(self.priheader["DATE-BEG"])  # Load telescope state as of our observation date
        nrs.image_mask = image_mask  # optional: model opaque field stop outside of the IFU aperture
        nrs.pixelscale = pixel_scale
        return nrs


    def compute_charge_bleeding_mask(self, save_utils=False, threshold2mask=0.15):
        """ Compute charge bleeding bar mask

        Parameters
        ----------
        save_utils: bool (default is False)
            if True, save the computed charge bleeding mask.
        threshold2mask: float (default is 0.15) in arcsec
            Separation threshold to mask the traces sitting in the charge bleeding region.

        Returns
        -------

        """
        if self.verbose:
            msg = "Computing charge bleeding mask."
            if save_utils:
                msg += f" Will save to {self.default_filenames['compute_charge_bleeding_mask']}"
            print(msg)

        ifuX, ifuY = self.get_ifu_coords()

        bar_mask = np.ones(self.bad_pixels.shape)
        bar_mask[np.where(np.abs(ifuX) < threshold2mask)] = np.nan
        if save_utils:
            self.save_charge_bleeding_mask(save_utils, bar_mask)

        self.bad_pixels *= bar_mask
        return bar_mask

    def save_charge_bleeding_mask(self, save_utils, bar_mask):
        """Save charge bleeding bar mask"""
        if isinstance(save_utils, str):
            out_filename = save_utils
        else:
            out_filename = self.default_filenames["compute_charge_bleeding_mask"]

        hdulist = pyfits.HDUList()
        hdulist.append(pyfits.PrimaryHDU(data=bar_mask))
        hdulist.writeto(out_filename, overwrite=True)
        hdulist.close()

    def reload_charge_bleeding_mask(self, load_filename=None):
        """ Reload charge bleeding bar mask

        Parameters
        ----------
        load_filename : str or None
            Filename to load mask data from, or leave None to use default filename

        Returns
        -------
        bar_mask : ndarray

        Also modifies self.badpixels, by multiplying that times the bar_mask

        """
        if load_filename is None:
            load_filename = self.default_filenames["compute_charge_bleeding_mask"]
        if len(glob(load_filename)) ==0:
            return None

        hdulist = pyfits.open(load_filename)
        bar_mask = hdulist[0].data
        hdulist.close()

        self.bad_pixels *= bar_mask
        return bar_mask

    #herenow
    def compute_starspectrum_contnorm_2dspline(self,  save_utils=False,im=None, im_wvs=None, err=None, mppool=None,
                                               spec_R_sampling=None, threshold_badpix=10,
                                               wv_nodes=None,N_wvs_nodes=20,ifuy_nodes=None,delta_ifuy=0.05,
                                               apply_new_bad_pixels = False, iterative = True,independent_trace = True):
        """ Compute star spectrum continuum normalized by 2d spline

        Parameters
        ----------
        save_utils
        im
        im_wvs
        err
        mppool
        spec_R_sampling
        threshold_badpix
        wv_nodes
        N_wvs_nodes
        ifuy_nodes
        delta_ifuy
        apply_new_bad_pixels
        iterative
        independent_trace

        Returns
        -------

        """
        if im is None:
            im = self.data
        if im_wvs is None:
            im_wvs = self.wavelengths
        if err is None:
            err = self.noise
        if spec_R_sampling is None:
            spec_R_sampling = self.R*4
        if wv_nodes is None:
            wv_nodes = np.linspace(np.nanmin(im_wvs), np.nanmax(im_wvs), N_wvs_nodes, endpoint=True)

        _, im_ifuy = self.get_ifu_coords()

        if ifuy_nodes is None:
            ifuy_min, ifuy_max = np.nanmin(im_ifuy), np.nanmax(im_ifuy)
            ifuy_min, ifuy_max = np.floor(ifuy_min * 10) / 10, np.ceil(ifuy_max * 10) / 10
            ifuy_nodes = np.arange(ifuy_min, ifuy_max + 0.1, delta_ifuy)

        if self.verbose:
            print(f"Computing stellar spectrum with 2d spline (continuum normalized)")

        if independent_trace:
            _trace_id_map = self.trace_id_map
        else:
            _trace_id_map = np.zeros(self.trace_id_map.shape)

        if 1:
            unique_trace_ids = np.unique(_trace_id_map[np.where(np.isfinite(_trace_id_map))])

            ifuy_nodes_grid, wv_nodes_grid = np.meshgrid(ifuy_nodes, wv_nodes, indexing="ij")

            # Define the window size
            w = 10
            window_size = (1, w)
            # Apply median filter
            data_all_LPF = median_filter(self.data * self.bad_pixels, size=window_size, mode='constant', cval=np.nan)

            reg_mean_map0 = np.zeros((np.size(unique_trace_ids),np.size(ifuy_nodes),np.size(wv_nodes))) + np.nan
            for traceid in range(np.size(unique_trace_ids)):

                where_good = np.where((_trace_id_map == traceid) *np.isfinite(data_all_LPF) * np.isfinite(im_ifuy) * np.isfinite(self.wavelengths))
                X = im_ifuy[where_good]
                Y = self.wavelengths[where_good]
                Z = data_all_LPF[where_good]
                filtered_triangles = filter_big_triangles(X * self.wv_ref / Y, Y, 0.2)
                # Create filtered triangulation
                filtered_tri = tri.Triangulation(X * self.wv_ref / Y, Y, triangles=filtered_triangles)
                # Perform LinearTriInterpolator for filtered triangulation
                pointcloud_interp = tri.LinearTriInterpolator(filtered_tri, Z)

                reg_mean_map0[traceid,:,:] = pointcloud_interp(ifuy_nodes_grid, wv_nodes_grid)

            # replace nans in horizontal rows by extending the last value
            for traceid in range(reg_mean_map0.shape[0]):
                for k in range(reg_mean_map0.shape[1]):
                    row = reg_mean_map0[traceid,k, :]
                    finite_indices = np.where(np.isfinite(row))[0]
                    if len(finite_indices) == 0:
                        continue
                    min_id = np.min(finite_indices)
                    max_id = np.max(finite_indices)
                    reg_mean_map0[traceid,k, 0:min_id] = reg_mean_map0[traceid,k, min_id]
                    reg_mean_map0[traceid,k, max_id + 1::] = reg_mean_map0[traceid,k, max_id]

            # replace nans in  vertical columns by extending the last value
            for traceid in range(reg_mean_map0.shape[0]):
                for l in range(reg_mean_map0.shape[2]):
                    col = reg_mean_map0[traceid,:, l]
                    finite_indices = np.where(np.isfinite(col))[0]
                    if len(finite_indices) == 0:
                        continue
                    min_id = np.min(finite_indices)
                    max_id = np.max(finite_indices)
                    reg_mean_map0[traceid,0:min_id, l] = reg_mean_map0[traceid,min_id, l]
                    reg_mean_map0[traceid,max_id + 1::, l] = reg_mean_map0[traceid,max_id, l]

            reg_std_map0 = np.abs(reg_mean_map0)#/2

        spline_cont0, _, new_badpixs, new_res, spline_paras0 = normalize_slices_2dspline(im,
                                                                                         im_wvs,
                                                                                         im_ifuy,
                                                                                         noise=err,
                                                                                         badpixs=self.bad_pixels,
                                                                                         trace_id_map = _trace_id_map,
                                                                                         wv_nodes = wv_nodes,
                                                                                         ifuy_nodes=ifuy_nodes,
                                                                                         threshold=threshold_badpix,
                                                                                         reg_mean_map=reg_mean_map0,
                                                                                         reg_std_map=reg_std_map0,
                                                                                         wv_ref=self.wv_ref,
                                                                                         mypool=mppool)
        if iterative:
            reg_mean_map1 = copy(spline_paras0)
            where_nan = np.where(np.isnan(reg_mean_map1))
            reg_mean_map1[where_nan] = reg_mean_map0[where_nan]
            reg_std_map1 = np.abs(reg_mean_map1)/2
            spline_cont0, _, new_badpixs, new_res, spline_paras0 = normalize_slices_2dspline(im,
                                                                                             im_wvs,
                                                                                             im_ifuy,
                                                                                             noise=err,
                                                                                             badpixs=self.bad_pixels*new_badpixs,
                                                                                             trace_id_map = _trace_id_map,
                                                                                             wv_nodes = wv_nodes,
                                                                                             ifuy_nodes=ifuy_nodes,
                                                                                             threshold=threshold_badpix,
                                                                                             reg_mean_map=reg_mean_map1,
                                                                                             reg_std_map=reg_std_map1,
                                                                                             wv_ref=self.wv_ref,
                                                                                             mypool=mppool)
        continuum = copy(spline_cont0)
        continuum[np.where(continuum / err < 5)] = np.nan
        continuum[np.where(continuum < np.median(continuum))] = np.nan
        continuum[np.where(np.isnan(self.bad_pixels))] = np.nan
        normalized_im = im / continuum
        normalized_err = err / continuum

        new_wavelengths, combined_fluxes, combined_errors = combine_spectrum(im_wvs.flatten(),
                                                                             normalized_im.flatten(),
                                                                             normalized_err.flatten(),
                                                                             np.nanmedian(im_wvs) / spec_R_sampling)

        if apply_new_bad_pixels:
            self.bad_pixels *= new_badpixs

        if save_utils:
            if isinstance(save_utils,str):
                out_filename = save_utils
            else:
                out_filename = self.default_filenames["compute_starspectrum_contnorm_2dspline"]

            hdulist = pyfits.HDUList()
            hdulist.append(pyfits.PrimaryHDU(data=new_wavelengths))
            hdulist.append(pyfits.ImageHDU(data=combined_fluxes, name='COM_FLUXES'))
            hdulist.append(pyfits.ImageHDU(data=combined_errors, name='COM_ERRORS'))
            hdulist.append(pyfits.ImageHDU(data=spline_cont0, name='SPLINE_CONT0'))
            hdulist.append(pyfits.ImageHDU(data=spline_paras0, name='SPLINE_PARAS0'))
            hdulist.append(pyfits.ImageHDU(data=new_badpixs, name='NEW_BADPIX'))
            hdulist.append(pyfits.ImageHDU(data=wv_nodes, name='wv_nodes'))
            hdulist.append(pyfits.ImageHDU(data=ifuy_nodes, name='ifuy_nodes'))
            hdulist.writeto(out_filename, overwrite=True)
            hdulist.close()

        self.wv_nodes = wv_nodes
        self.ifuy_nodes = ifuy_nodes
        self.star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)
        return new_wavelengths,combined_fluxes,combined_errors,spline_cont0,spline_paras0,wv_nodes,ifuy_nodes

    def reload_starspectrum_contnorm_2dspline(self, load_filename=None, apply_new_bad_pixels = False):
        """ Reload star spectrum continuum normalized by 2d spline

        Parameters
        ----------
        load_filename : str or None
            Filename to load spectrum data from, or leave None to use default filename
        apply_new_bad_pixels : bool
            If set, multiply self.badpixels times the NEW_BADPIX extension of the spectrum


        Returns
        -------
        new_wavelengths,combined_fluxes,combined_errors,spline_cont0,spline_paras0,wv_nodes,ifuy_nodes

        """
        if load_filename is None:
            load_filename = self.default_filenames["compute_starspectrum_contnorm_2dspline"]
        if len(glob(load_filename)) ==0:
            return None

        hdulist = pyfits.open(load_filename)
        new_wavelengths = hdulist[0].data
        combined_fluxes = hdulist['COM_FLUXES'].data
        combined_errors = hdulist['COM_ERRORS'].data
        spline_cont0 = hdulist['SPLINE_CONT0'].data
        spline_paras0 = hdulist['SPLINE_PARAS0'].data
        new_badpixs = hdulist['NEW_BADPIX'].data
        wv_nodes = hdulist['wv_nodes'].data
        ifuy_nodes = hdulist['ifuy_nodes'].data
        hdulist.close()

        if apply_new_bad_pixels:
            self.bad_pixels *= new_badpixs

        self.wv_nodes = wv_nodes
        self.ifuy_nodes = ifuy_nodes
        self.star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)
        return new_wavelengths,combined_fluxes,combined_errors,spline_cont0,spline_paras0,wv_nodes,ifuy_nodes


    def compute_starsubtraction_2dspline(self,  save_utils=False, im=None, im_wvs=None, err=None, threshold_badpix=10,
                                mppool=None,starsub_dir="starsub2d", iterative = True,independent_trace = True):
        """ Compute Star Subtraction with 2D Spline

        Parameters
        ----------
        save_utils
        im
        im_wvs
        err
        threshold_badpix
        mppool
        starsub_dir
        iterative
        independent_trace

        Returns
        -------
        subtracted_im, star_model, spline_paras0, self.wv_nodes, self.ifuy_nodes

        """

        if self.verbose:
            print(f"Computing star subtraction 2d spline.")

        if im is None:
            im = self.data
        if im_wvs is None:
            im_wvs = self.wavelengths
        if err is None:
            err = self.noise

        _, im_ifuy = self.get_ifu_coords()

        if independent_trace:
            _trace_id_map = self.trace_id_map
        else:
            _trace_id_map = np.zeros(self.trace_id_map.shape)

        if 1:
            unique_trace_ids = np.unique(_trace_id_map[np.where(np.isfinite(_trace_id_map))])

            ifuy_nodes_grid, wv_nodes_grid = np.meshgrid(self.ifuy_nodes, self.wv_nodes, indexing="ij")

            # Define the window size
            w = 10
            window_size = (1, w)
            # Apply median filter
            data_all_LPF = median_filter(self.data * self.bad_pixels, size=window_size, mode='constant', cval=np.nan)

            reg_mean_map0 = np.zeros((np.size(unique_trace_ids),np.size(self.ifuy_nodes),np.size(self.wv_nodes))) + np.nan
            for traceid in range(np.size(unique_trace_ids)):

                where_good = np.where((_trace_id_map == traceid) *np.isfinite(data_all_LPF) * np.isfinite(im_ifuy) * np.isfinite(self.wavelengths))
                X = im_ifuy[where_good]
                Y = self.wavelengths[where_good]
                Z = data_all_LPF[where_good]
                filtered_triangles = filter_big_triangles(X * self.wv_ref / Y, Y, 0.2)
                # Create filtered triangulation
                filtered_tri = tri.Triangulation(X * self.wv_ref / Y, Y, triangles=filtered_triangles)
                # Perform LinearTriInterpolator for filtered triangulation
                pointcloud_interp = tri.LinearTriInterpolator(filtered_tri, Z)

                reg_mean_map0[traceid,:,:] = pointcloud_interp(ifuy_nodes_grid, wv_nodes_grid)

            # replace nans in horizontal rows by extending the last value
            for traceid in range(reg_mean_map0.shape[0]):
                for k in range(reg_mean_map0.shape[1]):
                    row = reg_mean_map0[traceid,k, :]
                    finite_indices = np.where(np.isfinite(row))[0]
                    if len(finite_indices) == 0:
                        continue
                    min_id = np.min(finite_indices)
                    max_id = np.max(finite_indices)
                    reg_mean_map0[traceid,k, 0:min_id] = reg_mean_map0[traceid,k, min_id]
                    reg_mean_map0[traceid,k, max_id + 1::] = reg_mean_map0[traceid,k, max_id]

            # replace nans in  vertical columns by extending the last value
            for traceid in range(reg_mean_map0.shape[0]):
                for l in range(reg_mean_map0.shape[2]):
                    col = reg_mean_map0[traceid,:, l]
                    finite_indices = np.where(np.isfinite(col))[0]
                    if len(finite_indices) == 0:
                        continue
                    min_id = np.min(finite_indices)
                    max_id = np.max(finite_indices)
                    reg_mean_map0[traceid,0:min_id, l] = reg_mean_map0[traceid,min_id, l]
                    reg_mean_map0[traceid,max_id + 1::, l] = reg_mean_map0[traceid,max_id, l]

            reg_std_map0 = np.abs(reg_mean_map0)/2

        if self.verbose:
            print(f"Running 2d spline fit for the first time")
        star_model, _, new_badpixs, subtracted_im, spline_paras0 = normalize_slices_2dspline(im,
                                                                                         im_wvs,
                                                                                         im_ifuy,
                                                                                         noise=err,
                                                                                         badpixs=self.bad_pixels,
                                                                                         stellar_features=self.star_func(im_wvs),
                                                                                         trace_id_map = _trace_id_map,
                                                                                         wv_nodes = self.wv_nodes,
                                                                                         ifuy_nodes=self.ifuy_nodes,
                                                                                         threshold=threshold_badpix,
                                                                                         reg_mean_map=reg_mean_map0,
                                                                                         reg_std_map=reg_std_map0,
                                                                                         wv_ref=self.wv_ref,
                                                                                         mypool=mppool)
        if iterative:
            reg_mean_map1 = copy(spline_paras0)
            where_nan = np.where(np.isnan(reg_mean_map1))
            reg_mean_map1[where_nan] = reg_mean_map0[where_nan]
            reg_std_map1 = np.abs(reg_mean_map1)/2
            if self.verbose:
                print(f"Running 2d spline fit for the second time after removing outliers")
            star_model, _, new_badpixs, subtracted_im, spline_paras0 = normalize_slices_2dspline(im,
                                                                                             im_wvs,
                                                                                             im_ifuy,
                                                                                             noise=err,
                                                                                             badpixs=self.bad_pixels*new_badpixs,
                                                                                             stellar_features=self.star_func(im_wvs),
                                                                                             trace_id_map = _trace_id_map,
                                                                                             wv_nodes = self.wv_nodes,
                                                                                             ifuy_nodes=self.ifuy_nodes,
                                                                                             threshold=threshold_badpix,
                                                                                             reg_mean_map=reg_mean_map1,
                                                                                             reg_std_map=reg_std_map1,
                                                                                             wv_ref=self.wv_ref,
                                                                                             mypool=mppool)
        self.bad_pixels = self.bad_pixels * new_badpixs


        subtracted_im[np.where(np.isnan(subtracted_im))] = 0

        if save_utils:
            if isinstance(save_utils,str):
                out_filename = save_utils
            else:
                out_filename = self.default_filenames["compute_starsubtraction_2dspline"]

            hdulist = pyfits.HDUList()
            hdulist.append(pyfits.PrimaryHDU(data=subtracted_im))
            hdulist.append(pyfits.ImageHDU(data=im, name='IM'))
            hdulist.append(pyfits.ImageHDU(data=star_model, name='STARMODEL'))
            hdulist.append(pyfits.ImageHDU(data=self.bad_pixels, name='BADPIX'))
            hdulist.append(pyfits.ImageHDU(data=spline_paras0, name='SPLINE_PARAS0'))
            hdulist.append(pyfits.ImageHDU(data=self.wv_nodes, name='wv_nodes'))
            hdulist.append(pyfits.ImageHDU(data=self.ifuy_nodes, name='ifuy_nodes'))
            hdulist.writeto(out_filename, overwrite=True)

            if starsub_dir is not None:
                if not os.path.exists(os.path.join(self.utils_dir,starsub_dir)):
                    os.makedirs(os.path.join(self.utils_dir,starsub_dir))
                hdulist_sc = pyfits.open(self.filename)
                du = self.breads_header["DATAUNIT"]
                bu = self.extheader["BUNIT"].strip()

                if du == 'MJy'    and bu == 'MJy':
                    hdulist_sc["SCI"].data = subtracted_im
                if du == 'MJy/sr' and bu == 'MJy/sr':
                    hdulist_sc["SCI"].data = subtracted_im
                if du == 'MJy/sr' and bu == 'MJy':
                    hdulist_sc["SCI"].data = subtracted_im* self.area2d
                if du == 'MJy' and bu == 'MJy/sr':
                    hdulist_sc["SCI"].data = subtracted_im/self.area2d
                hdulist_sc["DQ"].data[np.where(np.isnan(self.bad_pixels))] = 1
                hdulist_sc.writeto(os.path.join(self.utils_dir,starsub_dir, os.path.basename(self.filename)), overwrite=True)
                hdulist_sc.close()
        return subtracted_im, star_model, spline_paras0, self.wv_nodes, self.ifuy_nodes


    def reload_starsubtraction_2dspline(self, load_filename=None):
        """ Reload Star Subtraction with 2D spline

        Parameters
        ----------
        load_filename : str or None
            Filename to load PSF subtracted data from, or leave None to use default filename

        Returns
        -------
        subtracted_im, star_model, spline_paras0, wv_nodes, ifuy_nodes

        """
        if load_filename is None:
            load_filename = self.default_filenames["compute_starsubtraction_2dspline"]
        if len(glob(load_filename)) ==0:
            return None

        hdulist = pyfits.open(load_filename)
        subtracted_im = hdulist[0].data
        star_model = hdulist[2].data
        fmderived_bad_pixels = hdulist[3].data
        spline_paras0 = hdulist[4].data
        wv_nodes = hdulist[5].data
        ifuy_nodes = hdulist[6].data
        hdulist.close()

        self.bad_pixels = self.bad_pixels * fmderived_bad_pixels
        self.wv_nodes = wv_nodes
        self.ifuy_nodes = ifuy_nodes
        return subtracted_im, star_model, spline_paras0, wv_nodes, ifuy_nodes


    def apply_slice_distortion(self, distortion_filename=None, kind=None, check_detector=True, check_versions="error"):
        """
        Correct the coordinates of each slice for its distortion: an offset in IFU x and y that is a polynomial in
        wavelength, one per slice. Like apply_coords_offset (which applies one offset to all the pixels), but slice by
        slice:
            x -= P_x,s(wavelength), y -= P_y,s(wavelength) for the pixels of slice s.

        The calibration is a csv file (one per grating and detector, e.g. made by the program 6641 distortion
        calibration). By default (distortion_filename=None), it is taken from the BREADS_DATA folder (environment
        variable), as for the default BreadsPSF:
            $BREADS_DATA/NIRSpec_slice_distortion/<grating>_<detector>_slice_distortion_<kind>_jwst<version>_<date>.csv
        (e.g. G395H_nrs1_slice_distortion_chromatic_jwst3.0.0_20261208.csv; see default_slice_distortion_filename), where
        kind is the type of correction (SLICE_DISTORTION_KINDS, in the order of preference of the default):
        "chromatic_n_trend" (polynomial in wavelength per slice, including the chromatic trend common to all slices
        measured with STPSF), "chromatic" (polynomial in wavelength per slice, relative to a reference slice; the trend
        common to all slices is left to the recentering) and "broadband" (one constant offset per slice); kind can force
        one of them. The file has one
        row per slice, with the columns slice, x_c0, x_c1, ..., y_c0, y_c1, ... where x_ck (y_ck) is the coefficient of
        wavelength**k (wavelength in micron) of the offset in IFU x (y) in arcsec. Missing powers are 0; other columns
        (errors, detector, grating, ...) are allowed; lines starting with # are comments. If the file has detector or
        grating columns, they are checked against the header (check_detector=True).

        The offsets are in IFU coordinates. If the coordinates of the object are in sky coordinates, the offset of each
        pixel is rotated to sky coordinates (as get_sky_coords) before it is subtracted. The slice of each pixel is
        given by trace_id_map (modulo N_traces for a combined object, whose trace ids continue from one file to the
        next; rounded for interpolated maps). Pixels of slices not in the file are not corrected (a warning is
        printed).

        IFU y plate scale: if the file has a comment line "# IFU_Y_SCALE: e" (e.g. -0.0087), the IFU y coordinates
        (along the slices) measured by the pipeline are e too large relative to the field center (a point at field
        position y is measured at y + e y), so after the per-slice offsets they are corrected as
            y -= e (y - y_center),
        with y_center the middle of the IFU y range of the pixels of this cal file (the field center; the same
        reference as the eps Eri measurement of 2026-12-23, report claude_test/20261223_platescale_report). Files
        without that line: no correction (as before).
        Versions: the distortion is measured on coordinates computed by the JWST pipeline (assign_wcs) with given CRDS
        reference files, so it is only valid for data reduced the same way. The file records, in comment lines
        "# key: value", the pipeline version (CAL_VER), the CRDS context (CRDS_CTX) and the reference files of the IFU
        coordinates (SLICE_DISTORTION_WCS_KEYWORDS: R_IFUSLI, R_IFUPOS, ...), and they are compared with the primary
        header of the data (check_versions):
        - a different reference file: error (check_versions="error", default) or warning (check_versions="warn");
        - a different pipeline version only: warning;
        - the CRDS context is not checked (it changes for any reference file of any instrument), only reported;
        - no version information in the file or in the header: warning.
        check_versions=False skips these checks.

        The name of the file applied is recorded in the BREADS header (keyword SLICDIST, and its pipeline version in
        SLICDJWS), so that the products saved with that header keep track of the correction.
        Can only be called after compute_coordinates_arrays (coordinates and trace_id_map defined).

        Parameters
        ----------
        distortion_filename : None, True, str or dict
            Csv file of the slice distortion. None (default) or True: the file of the grating and detector in
            $BREADS_DATA/NIRSpec_slice_distortion (see above). A dict {detector: file name} (e.g. {"nrs1": ...,
            "nrs2": ...}) gives the file of the detector of the data (header DETECTOR).
        kind : str or None
            Only with distortion_filename=None: "chromatic_n_trend", "chromatic" or "broadband" to choose the default
            file; None (default): the first of them that exists.
        check_detector : bool
            Check the detector and grating columns of the file (if any) against the header. Default True.
        check_versions : "error", "warn" or False
            What to do if the reference files of the IFU coordinates recorded in the file differ from those of the data
            (see above). Default "error".

        Returns
        -------
        x, y : 2d arrays
            The corrected coordinates (also modifies self.x and self.y).
        """
        import pandas as pd
        # True means the default file; a dict gives one file per detector
        if distortion_filename is True:
            distortion_filename = None
        if isinstance(distortion_filename, dict):
            detector = str(self.priheader["DETECTOR"]).strip().lower()
            distortion_filename = distortion_filename[detector]
        if distortion_filename is None:
            distortion_filename = self.default_slice_distortion_filename(kind=kind)
        table = pd.read_csv(distortion_filename, comment="#")
        if check_detector:
            for column, keyword in [("detector", "DETECTOR"), ("grating", "GRATING")]:
                if column in table.columns:
                    expected = str(self.priheader[keyword]).strip().upper()
                    values = set(str(v).strip().upper() for v in table[column])
                    if values != {expected}:
                        raise ValueError(f"{distortion_filename}: {column} {sorted(values)} does not match the data "
                                         f"({keyword} = {expected})")
        metadata = read_slice_distortion_metadata(distortion_filename)
        if check_versions:
            self._check_slice_distortion_versions(distortion_filename, metadata, check_versions)
        if getattr(self, "trace_id_map", None) is None or np.shape(self.trace_id_map) != np.shape(self.x):
            raise ValueError("trace_id_map is not defined or does not match the coordinates: run "
                             "compute_coordinates_arrays first")

        slice_map = np.round(np.array(self.trace_id_map, dtype=float))
        n_traces = getattr(self, "N_traces", None)
        if n_traces is not None:
            slice_map = np.mod(slice_map, n_traces)

        def coefficients(row, axis):
            # coefficient of wavelength**k for k = 0, 1, ... (missing powers: 0)
            powers = sorted(int(c.split("_c")[1]) for c in table.columns
                            if c.startswith(axis + "_c") and c.split("_c")[1].isdigit())
            coeffs = np.zeros(max(powers) + 1 if len(powers) > 0 else 1)
            for k in powers:
                coeffs[k] = row[f"{axis}_c{k}"]
            return coeffs

        offset_x = np.zeros(np.shape(self.x))
        offset_y = np.zeros(np.shape(self.y))
        corrected = np.zeros(np.shape(self.x), dtype=bool)
        for _, row in table.iterrows():
            in_slice = slice_map == int(row["slice"])
            if not np.any(in_slice):
                continue
            wavelengths = self.wavelengths[in_slice]
            offset_x[in_slice] = np.polynomial.polynomial.polyval(wavelengths, coefficients(row, "x"))
            offset_y[in_slice] = np.polynomial.polynomial.polyval(wavelengths, coefficients(row, "y"))
            corrected[in_slice] = True
        missing = np.isfinite(slice_map) & ~corrected
        if np.any(missing):
            print(f"WARNING apply_slice_distortion: slices {sorted(set(slice_map[missing].astype(int)))} are not in "
                  f"{os.path.basename(distortion_filename)}; not corrected")

        if self.verbose:
            print(f"Applying the slice distortion of {distortion_filename}")
        # record which correction was applied (kept in the products that save the BREADS header)
        self.breads_header["SLICDIST"] = (os.path.basename(distortion_filename), "apply_slice_distortion file")
        self.breads_header["SLICDJWS"] = (metadata.get("CAL_VER", "unknown"), "jwst version of the SLICDIST file")
        # The offsets are defined in IFU coordinates: correct there, then convert back to the frame of the data
        # (get_ifu_coords raises an error for an unknown frame)
        ifux, ifuy = self.get_ifu_coords()
        ifux = ifux - offset_x
        ifuy = ifuy - offset_y
        # plate scale along the slices, about the field center of this cal file
        y_scale = metadata.get("IFU_Y_SCALE", 0.0)
        if y_scale != 0:
            finite = np.isfinite(ifuy) & np.isfinite(slice_map)
            y_center = 0.5 * (np.min(ifuy[finite]) + np.max(ifuy[finite]))
            ifuy = np.array(ifuy, dtype=float)
            ifuy[finite] = ifuy[finite] - y_scale * (ifuy[finite] - y_center)  # pixels in the slices only
        self.breads_header["SLICDYSC"] = (float(y_scale), "IFU y plate scale corrected (SLICDIST file)")
        if "ifu" in self.breads_header['COORDS']:
            self.x, self.y = ifux, ifuy
        else:
            self.x, self.y = self.get_sky_coords(ifux=ifux, ifuy=ifuy)
        return self.x, self.y

    def default_slice_distortion_filename(self, kind=None):
        """
        Default slice distortion file of the grating and detector of the data (header GRATING and DETECTOR), in
        $BREADS_DATA/NIRSpec_slice_distortion/: <grating>_<detector>_slice_distortion_<kind>_jwst<version>_<YYYYMMDD>.csv
        (the type of correction, the jwst pipeline version of the data the calibration was made with, and the date the
        file was made, so that the history of the corrections is kept). Among the files of a kind: the most recent one
        made with the jwst version of the data (header CAL_VER) if there is one, otherwise the most recent one of any
        version (its versions are then checked by apply_slice_distortion). Older names without the version
        (..._<kind>_<YYYYMMDD>.csv) or without the date (..._<kind>.csv) are still accepted (oldest). Kind: the first of
        SLICE_DISTORTION_KINDS ("chromatic_n_trend", "chromatic", "broadband"; then the former names "polynomial",
        "constant") that has a file, or the kind given. Raises an error if there is no file.
        """
        breads_data = os.getenv("BREADS_DATA")
        if breads_data is None:
            raise ValueError("The environment variable BREADS_DATA is not defined: give distortion_filename instead.")
        folder = os.path.join(breads_data, "NIRSpec_slice_distortion")
        grating = str(self.priheader["GRATING"]).strip().upper()
        detector = str(self.priheader["DETECTOR"]).strip().lower()
        kinds = SLICE_DISTORTION_KINDS if kind is None else [kind]
        data_version = str(self.priheader["CAL_VER"]).strip() if "CAL_VER" in self.priheader else None
        looked_for = []
        for k in kinds:
            stem = f"{grating}_{detector}_slice_distortion_{k}"
            looked_for.append(stem + "_jwst<version>_<YYYYMMDD>.csv")
            candidates = []  # (date, version or None, file)
            for filename in glob(os.path.join(folder, stem + "*.csv")):
                end = os.path.basename(filename)[len(stem):-4]  # "", "_<date>" or "_jwst<version>_<date>"
                parts = end.split("_")[1:]
                if len(parts) == 0:
                    candidates.append(("0", None, filename))
                elif len(parts) == 1 and parts[0].isdigit():
                    candidates.append((parts[0], None, filename))
                elif len(parts) == 2 and parts[0].startswith("jwst") and parts[1].isdigit():
                    candidates.append((parts[1], parts[0][4:], filename))
            if len(candidates) == 0:
                continue
            matching = [c for c in candidates if data_version is not None and c[1] == data_version]
            # most recent date (YYYYMMDD sorts as text; undated files count as "0")
            return max(matching if len(matching) > 0 else candidates, key=lambda c: (c[0], c[2]))[2]
        raise FileNotFoundError(f"No slice distortion file for {grating} {detector}: looked for "
                                f"{', '.join(looked_for)} in {folder}")

    def _check_slice_distortion_versions(self, distortion_filename, metadata, check_versions="error"):
        """
        Compare the versions recorded in a slice distortion file (read_slice_distortion_metadata) with the primary
        header of the data (see apply_slice_distortion): a different reference file of the IFU coordinates is an error
        (check_versions="error") or a warning ("warn"); a different jwst version is a warning; missing information is a
        warning; the CRDS context is only reported.
        """
        name = os.path.basename(distortion_filename)
        header = self.priheader
        if len(metadata) == 0:
            print(f"WARNING apply_slice_distortion: {name} has no version information (jwst version, reference files); "
                  f"cannot check that it matches the data")
            return
        context = (f"(file: jwst {metadata.get('CAL_VER', '?')}, {metadata.get('CRDS_CTX', '?')}; data: jwst "
                   f"{header.get('CAL_VER', '?')}, {header.get('CRDS_CTX', '?')})")
        different, unknown = [], []
        for keyword in SLICE_DISTORTION_WCS_KEYWORDS:
            if keyword not in metadata:
                continue
            if keyword not in header:
                unknown.append(keyword)
            elif str(header[keyword]).strip() != metadata[keyword]:
                different.append(f"{keyword}: file {metadata[keyword]}, data {str(header[keyword]).strip()}")
        if len(different) > 0:
            message = (f"{name} was made with other reference files of the IFU coordinates than the data "
                       f"{context}: " + "; ".join(different) + ". The slice distortion depends on them: measure it "
                       f"again for these reference files, or use check_versions='warn' to apply it anyway.")
            if check_versions == "error":
                raise ValueError(message)
            print("WARNING apply_slice_distortion: " + message)
        if len(unknown) > 0:
            print(f"WARNING apply_slice_distortion: the data header has no {', '.join(unknown)}; cannot check that "
                  f"{name} matches the data {context}")
        if "CAL_VER" in metadata and "CAL_VER" in header and str(header["CAL_VER"]).strip() != metadata["CAL_VER"]:
            print(f"WARNING apply_slice_distortion: {name} was made with another jwst pipeline version {context}; the "
                  f"reference files of the IFU coordinates " + ("differ (see above)." if different else "are the same."))

    def mask_interp_elements_too_far_from_bin_edges(self, dwv_threshold):
        """ Mask interpolated elements too far from the edge bins

        Parameters
        ----------
        dwv_threshold

        Returns
        -------
        mask : ndarray
            Mask of which pixels are masked

        Also modifies self.bad_pixels

        """
        if "regwvs" not in self.coords:
            raise Exception("'regwvs' in self.coords. This data object needs to be interpolated first.")
        dist_to_bin_edges = np.nanmin(np.abs(self.leftnright_wavelengths-self.wavelengths),axis=0)
        mask = dist_to_bin_edges>dwv_threshold
        self.bad_pixels[np.where(mask)] = np.nan
        return mask


def _task_normslice_2dspline(paras):
    """ Worker function for normalizing slices via 2d spline, for use in parallelized calculations

    Parameters
    ----------
    paras : tuple containing many values
        im, im_wvs, im_ifuy, noise, badpix, wv_nodes,ifuy_nodes, wv_ref, stellar_features, threshold, reg_mean_map, reg_std_map

    Returns
    -------

    """
    im, im_wvs, im_ifuy, noise, badpix, wv_nodes,ifuy_nodes, wv_ref, stellar_features, threshold, reg_mean_map, reg_std_map = paras

    new_im = np.zeros(im.shape)+np.nan#np.array(copy(im), '<f4')  # .byteswap().newbyteorder()
    new_noise = copy(noise)
    new_badpix = copy(badpix)
    res = np.zeros(im.shape) + np.nan

    bool_map = np.isfinite(new_badpix) * np.isfinite(im) * np.isfinite(noise) * (noise != 0) * np.isfinite(stellar_features) * np.isfinite(im_ifuy)
    where_data_finite = np.where(bool_map)
    if np.size(where_data_finite[0]) != 0:
        ravel_im_ifuy = im_ifuy[where_data_finite]
    ravel_im_wvs = im_wvs[where_data_finite]
    # M_spline_ifuy = get_spline_model(ifuy_nodes, ravel_im_ifuy, spline_degree=3)
    M_spline_ifuy = get_spline_model(ifuy_nodes, ravel_im_ifuy/ravel_im_wvs*wv_ref, spline_degree=3)
    M_spline_wvs = get_spline_model(wv_nodes, ravel_im_wvs, spline_degree=3)
    M_spline_ifuy_repeated = np.repeat(M_spline_ifuy, np.size(wv_nodes), axis=1)
    M_spline_wvs_tiled = np.tile(M_spline_wvs, (1, np.size(ifuy_nodes)))
    M_2dspline = M_spline_ifuy_repeated * M_spline_wvs_tiled

    d = im[where_data_finite]
    d_err = noise[where_data_finite]

    M = M_2dspline * stellar_features[where_data_finite][:, None]

    validpara = np.where(np.nansum(M > np.nanmax(M) * 0.005, axis=0) != 0)
    M = M[:, validpara[0]]

    if 1:
        d_reg, s_reg = np.ravel(reg_mean_map), np.ravel(reg_std_map)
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

    p = lsq_linear(M4fit / s4fit[:, None], d4fit / s4fit).x
    m = np.dot(M, p)
    res[where_data_finite] = d - m
    new_im[where_data_finite] = m
    new_noise[where_data_finite] = d_err
    norm_res = copy(res)
    norm_res[where_data_finite] = norm_res[where_data_finite] / d_err

    meddev = median_abs_deviation(norm_res[where_data_finite])
    where_bad = np.where((np.abs(norm_res) / meddev > threshold) | np.isnan(norm_res))
    new_badpix[where_bad] = np.nan

    paras_out = np.zeros((np.size(ifuy_nodes), np.size(wv_nodes))) + np.nan
    paras_out = np.ravel(paras_out)
    paras_out[validpara] = p
    paras_out = np.reshape(paras_out,(np.size(ifuy_nodes), np.size(wv_nodes)))

    return new_im, new_noise, new_badpix, res, paras_out


def normalize_slices_2dspline(image, im_wvs,im_ifuy, noise=None, badpixs=None,trace_id_map=None,
                              stellar_features=None,  mypool=None,
                              threshold=10,
                              N_wvs_nodes=20, wv_nodes=None, delta_ifuy=0.05, ifuy_nodes=None,
                              reg_mean_map=None, reg_std_map=None, wv_ref = None):
    """ Normalize sliaces using a 2D spline

    Parameters
    ----------
    image
    im_wvs
    im_ifuy
    noise
    badpixs
    trace_id_map
    stellar_features
    mypool
    threshold
    N_wvs_nodes
    wv_nodes
    delta_ifuy
    ifuy_nodes
    reg_mean_map
    reg_std_map
    wv_ref

    Returns
    -------
    new_image, new_noise, new_badpixs, new_res, new_spline_paras

    """

    if noise is None:
        noise = np.ones(image.shape)
    if badpixs is None:
        badpixs = np.ones(image.shape)
    if stellar_features is None:
        stellar_features = np.ones(image.shape)
    if trace_id_map is None:
        trace_id_map = np.zeros(image.shape)


    if wv_nodes is None:
        wv_nodes = np.linspace(np.nanmin(im_wvs), np.nanmax(im_wvs), N_wvs_nodes, endpoint=True)

    if ifuy_nodes is None:
        ifuy_min, ifuy_max = np.nanmin(im_ifuy), np.nanmax(im_ifuy)
        ifuy_min, ifuy_max = np.floor(ifuy_min * 10) / 10, np.ceil(ifuy_max * 10) / 10
        ifuy_nodes = np.arange(ifuy_min, ifuy_max + 0.1, delta_ifuy)

    if wv_ref is None:
        wv_ref = np.nanmin(im_wvs)

    parallel_flag = True

    unique_trace_ids = np.unique(trace_id_map[np.where(np.isfinite(trace_id_map))])

    new_image = copy(image)
    new_noise = copy(noise)
    new_res = np.zeros(image.shape) + np.nan
    new_badpixs = np.zeros(image.shape) + np.nan
    new_spline_paras = np.zeros((np.size(unique_trace_ids),np.size(ifuy_nodes), np.size(wv_nodes)))

    scaled_cloud = im_ifuy * wv_ref / im_wvs
    bool_map = (scaled_cloud<np.min(ifuy_nodes)) | (scaled_cloud>np.max(ifuy_nodes)) | \
               (im_wvs<np.min(wv_nodes)) | (im_wvs>np.max(wv_nodes))
    where2mask = np.where(bool_map)
    badpixs_nodes_mask = np.ones(badpixs.shape)
    badpixs_nodes_mask[where2mask] = np.nan

    if (mypool is None) or (parallel_flag == False):
        print("\tPerforming serial normalize_slices_2dspline...")
        for id,trace_id in enumerate(unique_trace_ids):
            trace_mask = trace_id_map == trace_id
            where_in_trace = np.where(trace_mask)
            tmp_badpixs = np.zeros(badpixs.shape)+np.nan
            tmp_badpixs[where_in_trace] = (badpixs_nodes_mask*badpixs)[where_in_trace]
            row_id_min,row_id_max = np.min(where_in_trace[0]),np.max(where_in_trace[0])

            paras = new_image[row_id_min:row_id_max,:], im_wvs[row_id_min:row_id_max,:], im_ifuy[row_id_min:row_id_max,:], \
                new_noise[row_id_min:row_id_max,:], tmp_badpixs[row_id_min:row_id_max,:], wv_nodes,ifuy_nodes,wv_ref, \
                stellar_features[row_id_min:row_id_max,:], threshold, reg_mean_map[id], reg_std_map[id]

            outputs = _task_normslice_2dspline(paras)
            partial_new_image, partial_new_noise, partial_new_badpixs, partial_new_res, partial_new_spline_paras = outputs

            new_image[row_id_min:row_id_max,:] = partial_new_image
            new_noise[row_id_min:row_id_max,:] = partial_new_noise
            new_badpixs[row_id_min:row_id_max,:] = partial_new_badpixs
            new_res[row_id_min:row_id_max,:] = partial_new_res
            new_spline_paras[id,:,:] = partial_new_spline_paras
    else:
        print("\tPerforming parallelized normalize_slices_2dspline...")
        row_indices_list = []
        image_list = []
        wvs_list = []
        im_ifuy_list = []
        noise_list = []
        badpixs_list = []
        stellar_features_list = []
        for id, trace_id in enumerate(unique_trace_ids):
            trace_mask = (trace_id_map == trace_id)
            where_in_trace = np.where(trace_mask)
            tmp_badpixs = np.zeros(badpixs.shape)+np.nan
            tmp_badpixs[where_in_trace] = (badpixs_nodes_mask*badpixs)[where_in_trace]
            row_id_min,row_id_max = np.min(where_in_trace[0]),np.max(where_in_trace[0])
            row_indices_list.append((row_id_min,row_id_max ))

            image_list.append(new_image[row_id_min:row_id_max, :])
            wvs_list.append(im_wvs[row_id_min:row_id_max, :])
            im_ifuy_list.append(im_ifuy[row_id_min:row_id_max, :])
            noise_list.append(new_noise[row_id_min:row_id_max, :])
            badpixs_list.append(tmp_badpixs[row_id_min:row_id_max, :])
            stellar_features_list.append(stellar_features[row_id_min:row_id_max, :])

        outputs_list = mypool.map(_task_normslice_2dspline, zip(image_list, wvs_list, im_ifuy_list, noise_list, badpixs_list,
                                                      itertools.repeat(wv_nodes),
                                                      itertools.repeat(ifuy_nodes),
                                                      itertools.repeat(wv_ref),
                                                      stellar_features_list,
                                                      itertools.repeat(threshold),
                                                      reg_mean_map,reg_std_map))
        for id,((row_id_min,row_id_max), outputs) in enumerate(zip(row_indices_list, outputs_list)):
            partial_new_image, partial_new_noise, partial_new_badpixs, partial_new_res, partial_new_spline_paras = outputs
            new_image[row_id_min:row_id_max, :] = partial_new_image
            new_noise[row_id_min:row_id_max, :] = partial_new_noise
            new_badpixs[row_id_min:row_id_max, :] = partial_new_badpixs
            new_res[row_id_min:row_id_max, :] = partial_new_res
            new_spline_paras[id, :, :] = partial_new_spline_paras

    return new_image, new_noise, new_badpixs, new_res, new_spline_paras


def PCA_detec(im, im_err, im_badpixs, N_KL=5):
    """ Detect (something??) using Princople Component Analyses

    Parameters
    ----------
    im
    im_err
    im_badpixs
    N_KL : int
        Number of KL modes

    Returns
    -------
    kls

    """
    im_cp = im * im_badpixs / im_err

    new_im = im_cp[np.where(np.nansum(np.isfinite(im_cp), axis=1) > im.shape[1] // 2)[0], :]
    ny, nx = new_im.shape
    med_spec = np.nanmedian(new_im, axis=0)
    where_nan = np.where(np.isnan(new_im))
    new_im[where_nan] = med_spec[where_nan[1]]

    X = new_im
    X = X[np.where(np.nansum(X, axis=1) != 0)[0], :]
    X = X / np.nanstd(X, axis=1)[:, None]
    X[np.where(np.isnan(X))] = np.tile(np.nanmedian(X, axis=0)[None, :], (X.shape[0], 1))[np.where(np.isnan(X))]
    X[np.where(np.isnan(X))] = 0

    C = np.cov(X)
    tot_basis = C.shape[0]
    tmp_res_numbasis = np.clip(np.abs(N_KL) - 1, 0,
                               tot_basis - 1)  # clip values, for output consistency we'll keep duplicates
    max_basis = np.max(
        tmp_res_numbasis) + 1  # maximum number of eigenvectors/KL basis we actually need to use/calculate
    evals, evecs = la.eigh(C, subset_by_index=[tot_basis - max_basis, tot_basis - 1])
    evals = np.copy(evals[::-1])
    evecs = np.copy(evecs[:, ::-1], order='F')  # fortran order to improve memory caching in matrix multiplication
    # calculate the KL basis vectors
    kl_basis = np.dot(X.T, evecs)
    kls = kl_basis * (1. / np.sqrt(evals * (nx - 1)))[None, :]  # multiply a value for each row
    print(kls.shape)

    return kls


def PCA_wvs_axis(wavelengths, im, im_err, im_badpixs, bin_size, N_KL=5):
    """Perform PCA along the wavelength axis

    Parameters
    ----------
    wavelengths
    im
    im_err
    im_badpixs
    bin_size
    N_KL : int
        Number of KL modes

    Returns
    -------
    new_wvs, kls

    """
    ny, nx = im.shape

    new_wvs = np.arange(np.nanmin(wavelengths*im_badpixs), np.nanmax(wavelengths*im_badpixs), bin_size)
    nz = np.size(new_wvs)
    new_im = np.zeros((ny, nz))+  np.nan
    for k in range(ny):
        x = wavelengths[k]
        y = im[k]/im_err[k]
        q = im_badpixs[k]
        s = im_err[k]

        where_finite = np.where(np.isfinite(q) * np.isfinite(y) * (s != 0.0))
        if np.size(where_finite[0]) < nx // 4:
            continue
        f = interp1d(x[where_finite], y[where_finite], bounds_error=False, fill_value=np.nan, kind="linear")
        new_im[k, :] = f(new_wvs)
    new_im[:,np.where(np.sum(np.isfinite(new_im),axis=0)<100)[0]]=np.nan
    new_im = new_im[np.where(np.sum(np.isfinite(new_im),axis=1)!=0)[0],:]

    new_im = new_im / np.nanstd(new_im, axis=1)[:, None]
    where_nan = np.where(np.isnan(new_im))
    new_im[where_nan] = 0

    X = new_im
    C = np.cov(X)

    tot_basis = C.shape[0]
    tmp_res_numbasis = np.clip(np.abs(N_KL) - 1, 0,
                               tot_basis - 1)  # clip values, for output consistency we'll keep duplicates
    max_basis = np.max(
        tmp_res_numbasis) + 1  # maximum number of eigenvectors/KL basis we actually need to use/calculate
    evals, evecs = la.eigh(C, subset_by_index=[tot_basis - max_basis, tot_basis - 1])
    evals = np.copy(evals[::-1])
    evecs = np.copy(evecs[:, ::-1], order='F')  # fortran order to improve memory caching in matrix multiplication
    # calculate the KL basis vectors
    kl_basis = np.dot(X.T, evecs)
    kls = kl_basis * (1. / np.sqrt(evals * (nz - 1)))[None, :]  # multiply a value for each row
    print(kls.shape)

    return new_wvs, kls


def combine_spectrum_1dspline(wavelengths, fluxes, errors, bin_size, oversampling=10):
    """Combine a spectrum using a 1d epline

    Parameters
    ----------
    wavelengths
    fluxes
    errors
    bin_size
    oversampling

    Returns
    -------
    hd_wvs
    splev(hd_wvs, spl)
    err_func(hd_wvs)
    spl

    """
    new_wavelengths, combined_fluxes, combined_errors = combine_spectrum(wavelengths, fluxes, errors, bin_size)
    star_func = interp1d(new_wavelengths, combined_fluxes, kind="linear", bounds_error=False, fill_value=1)
    err_func = interp1d(new_wavelengths, combined_errors, kind="linear", bounds_error=False, fill_value=1)

    tmp = (fluxes - star_func(wavelengths)) / errors
    tmp_std = np.nanstd(tmp)
    where_outliers = np.where(np.abs(tmp) > (5 * tmp_std))
    fluxes[where_outliers] = np.nan

    # Remove NaN values from the input arrays
    nan_mask = np.logical_or(np.isnan(wavelengths), np.isnan(fluxes))
    where_mask = np.where(~nan_mask)
    wavelengths = wavelengths[where_mask]
    fluxes = fluxes[where_mask]
    errors = errors[where_mask]

    # Sort the arrays by wavelength
    sort_indices = np.argsort(wavelengths)
    wavelengths = wavelengths[sort_indices]
    fluxes = fluxes[sort_indices]
    errors = errors[sort_indices]

    spl = splrep(wavelengths, fluxes, k=3, t=new_wavelengths[1:(np.size(new_wavelengths)-1)], task=-1, s=None, w=1 / errors)

    hd_wvs = np.arange(new_wavelengths[0],new_wavelengths[-1], bin_size / oversampling)
    return hd_wvs, splev(hd_wvs, spl),err_func(hd_wvs),spl
