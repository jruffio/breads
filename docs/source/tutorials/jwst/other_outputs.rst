Other output types
==================

This page lists the files BREADS writes outside the utility folder (:doc:`utils`): cleaned stage 1 products,
BreadsPSF models, cubes, extracted spectra, detection maps and contrast curves. Most of them go to a directory given by
the user (``out_dir``, ``output_dir`` or ``clean_dir``). The conventions are the same as in :doc:`utils`: ``<cal>`` is
the name of a cal file without ``.fits``, ``<comb>`` is ``<program>_<obs>_<detector>`` (e.g.
``jw03399001001_03106_nrs1``), and shapes are in numpy order.

Cleaned rate files
------------------

<clean_dir>/<rate file name>
^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``clean_rate_nirspec()``. Copy of the JWST ``_rate.fits`` file with the 1/f noise (column-wise spline fit of the
background pixels) and, optionally, the charge transfer from saturated pixels subtracted from ``SCI``. All the other
extensions are unchanged. The primary header gets ``BREDDATE`` (date), ``BREDCOMI`` (BREADS git commit) and
``HISTORY`` lines listing the corrections. A ``plots_noiseclean_<prefix>_<detector>.pdf`` compares the images before
and after cleaning.

The JWST pipeline wrappers (``run_stage1_nirspec()``, ``run_stage2_nirspec()``, ``run_complete_stage1_2_nirspec()``)
write the standard JWST products (``_rate.fits``, ``_cal.fits``, ...) and a preview PDF per detector
(``plots_stage2_<prefix>_<detector>.pdf``).

BreadsPSF
---------

BreadsPSF file
^^^^^^^^^^^^^^
From ``create_BreadsPSF(spline3d_filename, x_vec, y_vec, wv_sampling, basename=...)``. Empirical PSF made by evaluating
the 3D spline of a star subtraction (``<comb>_starsub_combined_3Dspline*.fits``) on a regular (x, y) grid at every
wavelength. A bare ``basename`` is written in ``$BREADS_DATA/BreadsPSF``; a full path is used as is. The PSF is in
[MJy/sr] per [1 MJy] of star flux, so the model of a source of flux F (MJy) is ``F * EPSFS``. A ``.gif`` preview is
saved next to it. The spline parameters are kept, so the PSF can be evaluated at any position
(``evaluate_3dspline()``), as done by ``fitpsf(use_breadspsf=...)`` and ``build_cube()``.

.. list-table::
   :header-rows: 1
   :widths: 5 18 22 10 45

   * - Ext.
     - Name
     - Shape (example)
     - dtype
     - Content
   * - 0
     - PRIMARY
     - ()
     -
     - ``BREADS`` header of the 3D spline file (3D spline definition, reference wavelength ``WV_REF``, ...).
   * - 1
     - EPSFS
     - (2268, 100, 100)
     - float32
     - Effective PSF at each wavelength (``BUNIT`` = ``[MJy/sr]/[1MJy]``).
   * - 2
     - EPSFS_ERR
     - (2268, 100, 100)
     - float32
     - Model error of ``EPSFS``.
   * - 3
     - WAVE
     - (2268,)
     - float64
     - Wavelengths (micron).
   * - 4
     - X
     - (100, 100)
     - float64
     - X coordinates of the grid (arcsec).
   * - 5
     - Y
     - (100, 100)
     - float64
     - Y coordinates of the grid (arcsec).
   * - 6
     - WV_NODES
     - (5,)
     - float64
     - Wavelength nodes of the 3D spline.
   * - 7
     - X_NODES
     - (201,)
     - float64
     - X nodes (coordinates scaled to ``WV_REF``, arcsec).
   * - 8
     - Y_NODES
     - (201,)
     - float64
     - Y nodes (scaled coordinates, arcsec).
   * - 9
     - SPLINE_PARAS
     - (2, 2, 5, 201, 201)
     - float32
     - 3D spline parameters (y parity, x parity, wavelength node, y node, x node).
   * - 10
     - SPLINE_PARAS_ERR
     - (2, 2, 5, 201, 201)
     - float32
     - Uncertainties of the parameters.
   * - 11
     - SPLINE_PARAS_MERR
     - (2, 2, 5, 201, 201)
     - float32
     - Spline parameters of the model error (absent in older files).

Merged BreadsPSF
^^^^^^^^^^^^^^^^
From ``merge_breadspsfs()`` (which calls ``merge_3dsplines()``). Combines the 3D spline parameters of an inner PSF
with those of an outer PSF. The inner PSF (e.g. J1757132, or the merged HD163466 + J1757132 BreadsPSF) is the flux
reference: its core is not saturated and it is calibrated in [MJy/sr]/[1MJy], and the merged PSF inherits that
calibration. The outer PSF (e.g. HD163466, or the mosaic tiles of eps Eri) gives the wings, where its S/N is much
higher. The outer PSF can be several files of the same star, first combined node by node with an inverse-variance
weighted mean. The inputs are full paths to BreadsPSF files or 3D spline files of the utility folder; the inner PSF
can have a smaller node grid than the outer PSF, and the merged PSF is on the outer PSF grid.

The stamps of the two splines must line up (same number of nodes per stamp and of overlap nodes, inner grid starting
at the first node of an outer stamp); the parity copies of the inner PSF are flipped if it starts an odd number of
stamps into the outer grid. Otherwise the merge stops with an error, unless ``allow_flatten_stamps=True``: the inner
PSF stamps are then flattened (one value per node) and spread into the outer PSF stamps.

Edge parameters: the valid parameters within ``edge_kernel_size // 2`` nodes (default 11, i.e. 5 nodes) of a NaN
parameter of an input (e.g. the edge of the field of view of a tile) are often outliers with underestimated errors.
They are only used where no other input has a non-edge value, both when combining the outer PSF files and when merging
the outer PSF with the inner PSF.

The regions are square half-widths in coordinates scaled to ``WV_REF`` (square radius = max(\|u_x\|, \|u_y\|)):

- the outer PSF is scaled to the inner PSF, one factor per wavelength node, by a weighted least-squares fit between
  ``IWA_scaling`` (included) and ``OWA_scaling`` (excluded);
- the outer PSF is dropped inside ``IWA_outer`` and in its charge transfer region (``mask_charge_transfer_radius_outer``,
  none by default);
- the inner PSF is dropped beyond ``OWA_inner``, except in the charge transfer strip;
- the two are averaged with inverse-variance weights.

Files written:

- the merged BreadsPSF (``merged_breadspsf_filename``), with the same extensions as above, and a ``.gif`` of it;
- the merged 3D spline (``merged_spline3d_filename``): ``SPLINE_PARAS0``, ``SPLINE_PARAS0_ERR``,
  ``SPLINE_PARAS0_MERR``, ``WV_NODES``, ``X_NODES``, ``Y_NODES`` and ``BREADS``, i.e. the format of a 3D spline
  file in the utility folder without the images, so it can be evaluated like one. Next to it: a ``.gif`` of the
  model, ``_merge_cut_preview.png`` and ``_merge_im_preview.png``;
- when several outer PSF files are given, their combination (``outer_psf_combined_filename``, default: the merged 3D
  spline name with the suffix ``_outer_psf``), in the same format plus an ``N_USED`` extension (number of files
  used at each node), and its ``.gif``.

Header cards of the merge (BREADS header of the merged 3D spline, primary header of the merged BreadsPSF):
``MRGSCLk`` (scaling of the outer PSF at wavelength node k), ``MRGOWAI``, ``MRGIWAO``, ``MRGIWAS``, ``MRGOWAS``,
``MRGCTR`` (the region parameters), ``MRGEDGK`` (``edge_kernel_size``, 0 if the edges are not treated
differently), ``MRGFLAT`` (True if the inner PSF stamps were flattened), ``MRGINNER`` (inner PSF file) and ``MRGOUTk``
(outer PSF files, when there are several).

Spectral cubes
--------------

<out_dir>/<comb>_<grating>_<suffix>_cube.fits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``cube_extraction()`` (NIRSpec) or ``cube_extraction_miri()``, which call ``build_cube()``. Point-source
cube: at every wavelength and every position of the (x, y) grid, a PSF (BreadsPSF or STPSF) is fitted to the data
of all the dithers within ``aper_radius``. Each spaxel is therefore the flux of a point source at that position, not a
surface brightness. ``mode`` sets the starlight subtraction applied before (``raw``: none, ``1dspline``: per-row
spline, ``RDI``: subtraction of a PSF fit, ``ASDI``: subtraction of the 3D spline model), and the default ``suffix``
is the mode.

.. list-table::
   :header-rows: 1
   :widths: 5 18 22 10 45

   * - Ext.
     - Name
     - Shape (example)
     - dtype
     - Content
   * - 0
     - PRIMARY
     - ()
     -
     - ``BREADS`` header of the dataset, with the 1D spline basis keywords when relevant.
   * - 1
     - FLUX
     - (2268, 80, 80)
     - float64
     - Point-source flux (``BUNIT``, MJy) per wavelength, y, x.
   * - 2
     - FLUXERR
     - (2268, 80, 80)
     - float64
     - Uncertainty of ``FLUX``.
   * - 3
     - X
     - (80, 80)
     - float64
     - X coordinate of each spaxel (arcsec; RA offset in sky coordinates).
   * - 4
     - Y
     - (80, 80)
     - float64
     - Y coordinate of each spaxel (arcsec).
   * - 5
     - WAVE
     - (2268,)
     - float64
     - Wavelengths (micron).
   * - 6
     - WV_NODES
     - (40,)
     - float64
     - Optional: wavelength nodes of the 1D starlight spline (``1dspline`` mode).

When ``debug_wv_range`` is used, only part of the wavelengths is computed and the name gets
``_from<wv0>_to_<wv1>um_<i0>_<i1>id``.

Extracted 1D spectra
--------------------

<out_filename>.fits
^^^^^^^^^^^^^^^^^^^
From ``extract_spectrum(cube_filename, out_filename, xy_coords, labels=...)``. Spectrum of a companion read from the
spaxel of a cube closest to its position. With several companions, one file per companion named
``<out_filename>_<label>.fits``. An interactive plot of all the spectra (``_1dspec.html``) and an image of the cube
with the extraction positions (``_im.png``) are saved next to it.

.. list-table::
   :header-rows: 1
   :widths: 5 18 22 10 45

   * - Ext.
     - Name
     - Shape (example)
     - dtype
     - Content
   * - 0
     - WAVE
     - (2268,)
     - float64
     - Wavelengths (micron). Header: ``LABEL``, ``XCOORD``, ``YCOORD`` (arcsec) and the 1D spline basis keywords.
   * - 1
     - FLUX_MJy
     - (2268,)
     - float64
     - Spectrum (MJy).
   * - 2
     - ERR_MJy
     - (2268,)
     - float64
     - Uncertainty (MJy).
   * - 3
     - STD_MJy
     - (2268,)
     - float64
     - Optional (``extract_speckles=True``): standard deviation of the spaxels in an annulus at the same separation.
   * - 4
     - SPECKLES
     - (2268, N)
     - float64
     - Optional: spectra of the N spaxels of that annulus (MJy).
   * - 5
     - FLUX_FLAM
     - (2268,)
     - float64
     - Spectrum in F\ :sub:`lambda` (W m\ :sup:`-2` micron\ :sup:`-1`).
   * - 6
     - ERR_FLAM
     - (2268,)
     - float64
     - Uncertainty in F\ :sub:`lambda`.
   * - 7
     - STD_FLAM
     - (2268,)
     - float64
     - Optional: ``STD_MJy`` in F\ :sub:`lambda`.
   * - 8
     - SPECKLES_FLAM
     - (2268, N)
     - float64
     - Optional: ``SPECKLES`` in F\ :sub:`lambda`.
   * - last
     - WV_NODES
     - (40,)
     - float64
     - Wavelength nodes of the 1D starlight spline, when the cube has them.

The extension numbers shift when the optional speckle extensions are not written; use the names.

Detection maps (forward model grid search)
------------------------------------------

<out_dir>/<cal>_<suffix>.fits and <out_dir>/<comb>_<grating>_<suffix>_combined.fits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``compute_snr_grid()`` (NIRSpec) or ``compute_snr_grid_miri()`` (MIRI: ``<prefix>_<band>_<suffix>_combined.fits``).
A planet + starlight forward model is fitted with ``grid_search()`` at every position of the (x, y) grid and every RV
of ``rv_vec``, for each cal file. The combined file is the inverse-variance weighted mean of the per-file maps. The
default ``suffix`` is ``snr``. The S/N map is ``flux_arr / fluxerr_arr``; a ``.png`` preview of the maps is saved next
to each file.

.. list-table::
   :header-rows: 1
   :widths: 5 18 22 10 45

   * - Ext.
     - Name
     - Shape (example)
     - dtype
     - Content
   * - 0
     - PRIMARY
     - ()
     -
     - Primary header of the cal file, with the 1D spline basis keywords.
   * - 1
     - FLUX_ARR
     - (N_rv, N_y, N_x)
     - float64
     - Fitted planet flux (first linear parameter of the forward model).
   * - 2
     - FLUXERR_ARR
     - (N_rv, N_y, N_x)
     - float64
     - Uncertainty of the planet flux (rescaled by the reduced chi2 when ``scale_noise=True``).
   * - 3
     - LOG_PROB
     - (N_rv, N_y, N_x)
     - float64
     - Log-likelihood of the fit (summed over files in the combined file).
   * - 4
     - RCHI2
     - (N_rv, N_y, N_x)
     - float64
     - Reduced chi2 (mean over files in the combined file; absent from the MIRI combined file).
   * - 5
     - RV_VEC
     - (N_rv,)
     - float64
     - RV grid (km/s).
   * - 6
     - X_VEC
     - (N_x,)
     - float64
     - X grid (arcsec).
   * - 7
     - Y_VEC
     - (N_y,)
     - float64
     - Y grid (arcsec).
   * - 8
     - WV_NODES
     - (N_nodes,)
     - float64
     - Wavelength nodes of the starlight spline.
   * - 9
     - BREADS
     - ()
     -
     - BREADS header.

Matched filter maps
^^^^^^^^^^^^^^^^^^^
From ``cube_matchedfilter()`` (``out_filename`` given by the user). A planet spectrum is
fitted to every spaxel of a cube. Extensions: the flux map in the primary HDU, then ``FLUXERR``, ``SNR``, ``RA`` and
``DEC``, all (N_y, N_x).

Contrast curves (MIRI)
----------------------

<targetname>_contrast_curves.fits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``save_contrast_curves_fits()``. Empty primary HDU, then one binary table per band and photometric filter
(``EXTNAME`` = ``<band>_<filter>``, header keywords ``BAND`` and ``FILTER``) with the columns ``sep`` (separation,
arcsec) and ``contrast_med`` (median contrast).

Other files
-----------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - File
     - Written by
     - Content
   * - ``<utils_dir>/<out_folder>/<cal file name>``
     - ``project_psf_model(save_utils=True)``
     - Copy of a cal file with the projected PSF model in ``SCI`` (default folder ``insert_psf``).
   * - ``background_master_<band>.fits`` and background-subtracted / flat-corrected copies of the rate files
     - ``run_bkg_subtraction()``, ``flat_fringing_stage1()``, ``flat_pixel_stage1()`` (MIRI)
     - Custom MIRI stage 1 corrections, written in the output directory of each band.
   * - ``*.png`` from ``best_flat_selection()``
     - MIRI
     - Comparison of the candidate fringe flats for a cal file.
