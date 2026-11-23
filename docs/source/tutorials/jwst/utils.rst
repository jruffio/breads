Content of utility folder
=========================

The JWST data classes (``JWSTNirspec_cal``, ``JWSTNirspec_multiple_cals``, ``JWSTMiri_cal``, ...) save the output of
their pre-processing steps in a utility folder (``utils_dir``, e.g. ``<target>/<obs>/G395H_utils``). A step whose output
file exists is not recomputed; the file is reloaded instead (``load_utils=True``). Delete a file (or the folder) to
force a step to run again.

Conventions used in the tables below:

- File names start with the name of the input cal file without ``.fits`` (written ``<cal>``, e.g.
  ``jw03399001001_03106_00001_nrs1_cal``) for per-file products, or with
  ``<program>_<obs>_<detector>`` (written ``<comb>``, e.g. ``jw03399001001_03106_nrs1``) for products of a combined
  dataset (all the dithers of one detector, ``JWSTNirspec_multiple_cals``).
- Shapes are given in numpy order (``hdul[ext].data.shape``), which is the reverse of the FITS ``NAXIS`` order.
  The example shapes are from a NIRSpec G395H nrs1 sequence of 16 dithers, regridded on 2268 wavelengths.
- Bad pixel maps use the BREADS convention: ``1`` for good pixels and ``NaN`` for bad pixels.
- Most files end with a ``BREADS`` extension: an empty image whose header records the BREADS version, git commit,
  reduction date and the settings of the steps applied so far (units, coordinate system, spline basis and nodes,
  input file names, ...). The primary header is a copy of the primary header of the cal file.
- In the combined dataset, the 2048 x 2048 images of the N files are stacked along the first axis
  (N x 2048 rows, e.g. 32768 for 16 files).

Bad pixels and coordinates
--------------------------

\*_roughbadpix.fits
^^^^^^^^^^^^^^^^^^^
From ``compute_med_filt_badpix()``. Quick bad pixel map, made by flagging the pixels that deviate from a running
median along each detector row by more than ``mad_threshold`` median absolute deviations.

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
     - Primary header of the cal file.
   * - 1
     - BADPIXEL
     - (2048, 2048)
     - float64
     - Bad pixel map (1 or NaN).
   * - 2
     - BREADS
     - ()
     -
     - BREADS header (``QKBADWIN``, ``QKBADTHR``: window size and threshold).

\*_relcoords.fits
^^^^^^^^^^^^^^^^^
From ``compute_coordinates_arrays()``. Wavelength and on-sky coordinates of every detector pixel, computed with the
JWST pipeline WCS. The coordinates are offsets from the star (``TARGNAME`` resolved and propagated to
the observation date); the centroid correction (``apply_coords_offset()``) is applied after loading and is not saved here.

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
     - Primary header of the cal file.
   * - 1
     - WAVE
     - (2048, 2048)
     - float32
     - Wavelength of each pixel (micron).
   * - 2
     - X
     - (2048, 2048)
     - float64
     - X coordinate (arcsec): RA offset from the star times cos(Dec), east positive.
   * - 3
     - Y
     - (2048, 2048)
     - float64
     - Y coordinate (arcsec): Dec offset from the star.
   * - 4
     - AREA2D
     - (2048, 2048)
     - float32
     - Solid angle of each pixel (unit in ``BUNIT``, steradian by default).
   * - 5
     - TRACE_ID_MAP
     - (2048, 2048)
     - float64
     - Index of the IFU slice each pixel belongs to (NIRSpec: 0 to 29), NaN outside the traces.
   * - 6
     - BREADS
     - ()
     -
     - BREADS header (``COORDS``, ``COORUNIT``, ``AREAUNIT``, ...).

MIRI files have two extra extensions after ``Y``: ``ALPHA`` and ``BETA``, the MRS local slice coordinates.

1D spline star subtraction (per file)
-------------------------------------

\*_starspec_contnorm.fits
^^^^^^^^^^^^^^^^^^^^^^^^^
From ``compute_starspectrum_contnorm()``. Each detector row is divided by a 1D spline fit of its continuum, and the
continuum-normalized rows are combined into a high resolution, continuum-normalized stellar spectrum.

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
     - Primary header of the cal file.
   * - 1
     - WAVE
     - (3817,)
     - float64
     - Wavelength grid of the combined stellar spectrum (micron).
   * - 2
     - COM_FLUXES
     - (3817,)
     - float64
     - Continuum-normalized stellar spectrum.
   * - 3
     - COM_ERRORS
     - (3817,)
     - float64
     - Uncertainty of ``COM_FLUXES``.
   * - 4
     - SPLINE_CONT0
     - (2048, 2048)
     - float32
     - Continuum model of each detector row (1D spline fit).
   * - 5
     - SPLINE_PARAS0
     - (2048, 40)
     - float64
     - Spline parameters of each detector row (one per node).
   * - 6
     - WV_NODES
     - (40,)
     - float64
     - Wavelength nodes of the 1D spline; the header holds the spline basis (``SPLBASIS``, ``SPLDEG``, ...).
   * - 7
     - CONT_NORM_IM
     - (2048, 2048)
     - float32
     - Data divided by ``SPLINE_CONT0``.
   * - 8
     - STELLAR_FEATURES
     - (2048, 2048)
     - float32
     - Optional: stellar spectrum used in the fit, evaluated at each pixel.
   * - 9
     - BREADS
     - ()
     -
     - BREADS header.

\*_starsub.fits
^^^^^^^^^^^^^^^
From ``compute_starsubtraction()`` and ``compute_advanced_badpix()`` (same file). Each detector row is fitted with the
combined stellar spectrum times a 1D spline (the slowly varying PSF and throughput), and the model is subtracted. Pixels
with outlying residuals are flagged in ``BADPIX``.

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
     - Primary header of the cal file.
   * - 1
     - IM_SUB
     - (2048, 2048)
     - float64
     - Star-subtracted image (``IM - STARMODEL``).
   * - 2
     - IM
     - (2048, 2048)
     - float32
     - Input image.
   * - 3
     - STARMODEL
     - (2048, 2048)
     - float32
     - Model of the starlight.
   * - 4
     - BADPIX
     - (2048, 2048)
     - float32
     - Updated bad pixel map (1 or NaN), including the outliers of the fit.
   * - 5
     - SPLINE_PARAS0
     - (2048, 40)
     - float64
     - Spline parameters of each detector row.
   * - 6
     - WV_NODES
     - (40,)
     - float64
     - Wavelength nodes of the 1D spline.
   * - 7
     - BREADS
     - ()
     -
     - BREADS header (``STCONTFN``: stellar spectrum file used, ``HPF_TYPE``, ...).

If ``starsub_dir`` is given, a copy of the cal file with the star-subtracted image in ``SCI`` (and the bad pixels set
in ``DQ``) is also written in ``<utils_dir>/<starsub_dir>/``.

\*_regwvs.fits
^^^^^^^^^^^^^^
From ``compute_interpdata_regwvs()``. The data of each detector row (one row of a slice trace) interpolated on a regular
wavelength grid (``wv_sampling``), so that every sample of a row has the same wavelength. Used for the PSF fits and the
cube extraction.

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
     - Primary header of the cal file.
   * - 1
     - INTERP_DATA
     - (2268, 2048)
     - float64
     - Interpolated data (row: wavelength sample, column: detector row).
   * - 2
     - INTERP_ERR
     - (2268, 2048)
     - float64
     - Interpolated uncertainties.
   * - 3
     - INTERP_X
     - (2268, 2048)
     - float64
     - X coordinate at each sample (arcsec).
   * - 4
     - INTERP_Y
     - (2268, 2048)
     - float64
     - Y coordinate at each sample (arcsec).
   * - 5
     - INTERP_WAVE
     - (2268, 2048)
     - float64
     - Wavelength of each sample (micron).
   * - 6
     - INTERP_BADPIX
     - (2268, 2048)
     - float64
     - Bad pixel map (1 or NaN).
   * - 7
     - INTERP_AREA2D
     - (2268, 2048)
     - float64
     - Pixel solid angle.
   * - 8
     - INTERP_LEFTNRIGHT
     - (2, 2268, 2048)
     - float64
     - Wavelengths of the two original pixels on each side of each sample.
   * - 9
     - BREADS
     - ()
     -
     - BREADS header (``COORDS`` ends with ``regwvs``).

The combined dataset writes ``<comb>_regwvs_combined.fits`` with the same structure.

PSF models and PSF fits
-----------------------

<comb>_webbpsf.fits
^^^^^^^^^^^^^^^^^^^
From ``compute_webbpsf_model()``. STPSF (WebbPSF) simulation of the PSF at every wavelength of ``wv_sampling``.
``compute_quick_webbpsf_model()`` writes ``<comb>_quick_webbpsf.fits``, a single-wavelength version without ``WAVE``.

.. list-table::
   :header-rows: 1
   :widths: 5 18 22 10 45

   * - Ext.
     - Name
     - Shape (example)
     - dtype
     - Content
   * - 0
     - OVERSAMP
     - ()
     -
     - STPSF header (oversampling, pixel scale, OPD, ...).
   * - 1
     - PSFS
     - (2268, 600, 600)
     - float64
     - Oversampled PSF at each wavelength.
   * - 2
     - EPSFS
     - (2268, 600, 600)
     - float64
     - Effective PSF: PSF integrated over the spaxel area, sampled on the oversampled grid.
   * - 3
     - WAVE
     - (2268,)
     - float64
     - Wavelengths (micron).
   * - 4
     - X
     - (600, 600)
     - float64
     - X coordinates of the PSF grid (arcsec).
   * - 5
     - Y
     - (600, 600)
     - float64
     - Y coordinates of the PSF grid (arcsec).
   * - 6
     - BREADS
     - ()
     -
     - BREADS header.

\*_fitpsf_<suffix>.fits
^^^^^^^^^^^^^^^^^^^^^^^
From ``fitpsf()``, called by ``recenter_coordinates_of_sequence_nirspec()`` (``<comb>_fitspsf_<psf>.fits``, all dithers
together), ``recenter_coordinates_per_frame_nirspec()`` (``<cal>_fitspsf_<psf>.fits``, one per file) and the RDI mode
of ``cube_extraction()`` (``<cal>_fitpsf_<suffix>.fits``). A PSF model (STPSF or BreadsPSF) is fitted to the
regridded data at each wavelength, giving the flux and centroid of the star.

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
     - Primary header of the cal file.
   * - 1
     - BESTPARA
     - (1, 2268, 5)
     - float64
     - Best-fit parameters per sector and wavelength: initial flux, flux (MJy), x, y (arcsec) and rotation angle.
       There is one sector unless ``ann_width`` is set.
   * - 2
     - BESTMODL
     - (2268, 2048)
     - float64
     - Best-fit PSF model, same layout as ``INTERP_DATA`` (stacked rows for the combined dataset).
   * - 3
     - RESIDUAL
     - (2268, 2048)
     - float64
     - Data minus ``BESTMODL``.
   * - 4
     - BREADS
     - ()
     -
     - BREADS header (``INIT_X``, ``INIT_Y``, ``INIT_ANG``: initial guesses).

\*_fitspsf_<psf>_poly_centroid_IWA<IWA>_OWA<OWA>.txt
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``analyze_fitpsf_results()``. Polynomial fit of the centroid versus wavelength, from the ``BESTPARA`` of the
matching fit with the region between ``IWA`` and ``OWA`` (arcsec). Two lines of ``numpy.polyfit`` coefficients
(highest degree first): x, then y. Read by ``apply_coords_offset(coords_filename=...)`` to recenter the coordinates on
the star.

\*_fitspsf_<psf>_poly_fluxcal_IWA<IWA>_OWA<OWA>.txt
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``analyze_fitpsf_results()``, only when a CALSPEC spectrum is given (``stis_spectrum``). One line of
``numpy.polyfit`` coefficients of the flux calibration factor (CALSPEC flux / fitted flux) versus wavelength.

3D spline star subtraction (combined dataset)
---------------------------------------------

<comb>_starspec_contnorm_combined_1dspline<suffix>.fits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``compute_normalized_stellar_spectrum()``. Continuum-normalized stellar spectrum combined from all the dithers of
one detector, used as the stellar spectrum in the 3D spline fits. An interactive plot is saved next to it (``.html``).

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
     - Primary header of the first cal file.
   * - 1
     - WAVE
     - (3817,)
     - float64
     - Wavelength grid (micron).
   * - 2
     - COM_FLUXES
     - (3817,)
     - float64
     - Continuum-normalized stellar spectrum.
   * - 3
     - COM_ERRORS
     - (3817,)
     - float64
     - Uncertainty of ``COM_FLUXES``.
   * - 4
     - WV_NODES
     - (40,)
     - float64
     - Wavelength nodes of the 1D continuum spline (basis in the header).
   * - 5
     - BREADS
     - ()
     -
     - BREADS header.

<comb>_starspec_contnorm_3Dspline<suffix>.fits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``compute_starspectrum_contnorm_3dspline()`` (run by ``compute_3dsplines()``). The continuum of the starlight is
fitted with a 3D spline in (wavelength, x, y), the data are divided by it, and the result is combined into a
continuum-normalized stellar spectrum. A ``.gif`` of the model and an ``_starspec.html`` plot are saved next to it.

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
     - Primary header of the first cal file.
   * - 1
     - WAVE
     - (3817,)
     - float64
     - Wavelength grid of the stellar spectrum (micron).
   * - 2
     - COM_FLUXES
     - (3817,)
     - float64
     - Continuum-normalized stellar spectrum.
   * - 3
     - COM_ERRORS
     - (3817,)
     - float64
     - Uncertainty of ``COM_FLUXES``.
   * - 4
     - SPLINE_CONT0
     - (32768, 2048)
     - float32
     - 3D spline continuum model at every pixel of all the files.
   * - 5
     - SPLINE_PARAS0
     - (2, 2, 5, 201, 201)
     - float32
     - 3D spline parameters: (y parity, x parity, wavelength node, y node, x node). The stamps are fitted separately
       and stored in 4 copies according to the parity of their indices; NaN where a copy has no stamp.
   * - 6
     - SPLINE_PARAS0_ERR
     - (2, 2, 5, 201, 201)
     - float32
     - Uncertainties of the parameters.
   * - 7
     - SPLINE_PARAS0_MERR
     - (2, 2, 5, 201, 201)
     - float32
     - Spline parameters of the model error: evaluated with the same basis, they give the uncertainty of the model at
       any position.
   * - 8
     - WV_NODES
     - (5,)
     - float64
     - Wavelength nodes.
   * - 9
     - X_NODES
     - (201,)
     - float64
     - X nodes, in coordinates scaled to the reference wavelength ``WV_REF`` (arcsec).
   * - 10
     - Y_NODES
     - (201,)
     - float64
     - Y nodes (scaled coordinates, arcsec).
   * - 11
     - CONT_NORM_IM
     - (32768, 2048)
     - float32
     - Data divided by ``SPLINE_CONT0``.
   * - 12
     - BREADS
     - ()
     -
     - BREADS header: the 3D spline definition (``3DSPLBAS``, ``3DSPLSSX/Y``: stamp size, ``3DSPLNOV``, ``WV_REF``,
       ...) and the list of cal files (``FILE0``, ``FILE1``, ...).

<comb>_starsub_combined_3Dspline<suffix>.fits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``compute_starsubtraction_3dspline()`` (run by ``compute_3dsplines()``). The starlight is modeled as a 3D spline
(the PSF) times the continuum-normalized stellar spectrum and subtracted. The 3D spline is the input of
``create_BreadsPSF()`` (see :doc:`other_outputs`). Previews saved next to it: ``.gif`` (model), ``_before_after.png``,
``_cut.html``, and a folder of the same name with residual plots per file and slice (``plot_3dspline_residuals()``).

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
     - Primary header of the first cal file.
   * - 1
     - IM_SUB
     - (32768, 2048)
     - float32
     - Star-subtracted data (``IM - STARMODEL``; 0 where the model is undefined).
   * - 2
     - IM
     - (32768, 2048)
     - float32
     - Input data.
   * - 3
     - STARMODEL
     - (32768, 2048)
     - float32
     - Starlight model.
   * - 4
     - BADPIX
     - (32768, 2048)
     - float32
     - Updated bad pixel map (1 or NaN).
   * - 5
     - SPLINE_PARAS0
     - (2, 2, 5, 201, 201)
     - float32
     - 3D spline parameters (same layout as above). Unit: [MJy/sr] per [1 MJy] of star at ``WV_REF``.
   * - 6
     - SPLINE_PARAS0_ERR
     - (2, 2, 5, 201, 201)
     - float32
     - Uncertainties of the parameters.
   * - 7
     - SPLINE_PARAS0_MERR
     - (2, 2, 5, 201, 201)
     - float32
     - Spline parameters of the model error.
   * - 8
     - WV_NODES
     - (5,)
     - float64
     - Wavelength nodes.
   * - 9
     - X_NODES
     - (201,)
     - float64
     - X nodes (scaled coordinates, arcsec).
   * - 10
     - Y_NODES
     - (201,)
     - float64
     - Y nodes (scaled coordinates, arcsec).
   * - 11
     - BREADS
     - ()
     -
     - BREADS header (3D spline definition, prior ``3DSPLPRI``, ``3DSPL_FN``: continuum normalization file used, ...).

<comb>_starsub_combined_3Dspline<suffix>_extrapolated.fits
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
From ``extrapolate_3dspline_edges()``. Copy of the file above where the parameters of the edge wavelength nodes are
replaced by a polynomial fit through the neighbouring nodes (optionally of both NIRSpec detectors). Same extensions
without ``IM_SUB`` and ``STARMODEL``, which are not updated. The ``BREADS`` header records the step (``3DSPLEXT``,
``3DSPLEXF``, ``3DSPLEXW``, ``3DSPLEXO``, ``3DSPLEXD``).

Other utility files
-------------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - File
     - Written by
     - Content
   * - ``<comb>_<psf>_<suffix>_all_in_one.png``, ``*_results.png``, ``*2d_plot.png``
     - PSF fits
     - Centroid and flux versus wavelength, and 2D images of data, model and residuals.
   * - ``<comb>_2D_point_cloud_wv<wv>.html``
     - ``plot_2D_point_cloud_html()``
     - Interactive view of the data around one wavelength in IFU coordinates.
   * - ``<comb>_<suffix>_sky_regwvs.pkl``, ``<comb>_sky<suffix>.pkl``
     - ``cube_extraction()``, ``compute_3dsplines()``
     - Pickled combined dataset (``JWSTNirspec_multiple_cals.save()``), to skip the pre-processing on a rerun.
   * - ``<comb>_<grating>_flatfield.fits``
     - ``compute_breads_flatfield()``
     - Flat field from the residuals of the star subtraction: ``flat``, ``err``, ``flux`` (total model flux),
       ``res`` and ``res_std`` (median and scatter of the residuals), all (2048, 2048), and ``BREADS``.
   * - ``<cal>_barmask.fits``
     - ``compute_charge_bleeding_mask()`` (NIRSpec)
     - Mask of the columns affected by charge bleeding from saturated pixels (primary HDU only).
   * - ``<cal>_starspec_2dcontnorm.fits``, ``<cal>_2dstarsub.fits``
     - ``compute_starspectrum_contnorm_2dspline()``, ``compute_starsubtraction_2dspline()`` (NIRSpec)
     - Equivalents of ``_starspec_contnorm`` and ``_starsub`` with a 2D spline in (wavelength, y) per slice;
       extensions ``wv_nodes`` and ``ifuy_nodes`` hold the nodes.
   * - ``<cal>_odd_even_correction.fits``
     - ``compute_odd_even_correction()`` (MIRI)
     - Odd/even row correction: ``MEAN_CORR`` and the normalized image ``CONT_NORM_IM``.
   * - ``*_combined.fits``
     - combined dataset
     - For the combined dataset, the files above get ``_combined`` before ``.fits`` (except the STPSF models).
