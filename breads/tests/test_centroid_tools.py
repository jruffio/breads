"""Tests of the joint nrs1 + nrs2 centroid polynomial (fit_joint_centroid_poly) and of the trace id map of the data
interpolated on a regular wavelength grid (regwvs_trace_id_map)."""
import os

import numpy as np
import pytest
from astropy.io import fits


def _write_fake_fitpsf(fn, grating, detector, wv, cx, cy):
    bestfit_paras = np.zeros((1, len(wv), 5))
    bestfit_paras[0, :, 2] = cx
    bestfit_paras[0, :, 3] = cy
    hdr = fits.Header({"GRATING": grating, "DETECTOR": detector.upper()})
    fits.HDUList([fits.PrimaryHDU(header=hdr), fits.ImageHDU(bestfit_paras, name="BESTPARA")]).writeto(fn)


def test_fit_joint_centroid_poly(tmp_path):
    """A degree 6 polynomial shared by both detectors is recovered from their centroids, ignoring bad values at the
    masked inner edges, and the same coefficients are written to every output file; a constant (degree 0) too."""
    pytest.importorskip("jwst")
    from breads.jwst_reduction.reduction_utils import fit_joint_centroid_poly
    import breads.jwst_tools.default_nirspec as default
    grating = "G395H"
    knots = [2.9, 3.3, 3.7, 4.1, 4.5, 4.9, 5.3]
    true_x = np.polyfit(knots, [0.090, 0.091, 0.089, 0.088, 0.0895, 0.087, 0.088], 6)
    true_y = np.polyfit(knots, [0.121, 0.122, 0.123, 0.124, 0.124, 0.1245, 0.125], 6)
    rng = np.random.default_rng(1)
    filenames = {}
    for detector in ["nrs1", "nrs2"]:
        wv = default.wv_sampling_dict[grating][detector]
        cx = np.polyval(true_x, wv) + 1e-5 * rng.normal(size=len(wv))
        cy = np.polyval(true_y, wv) + 1e-5 * rng.normal(size=len(wv))
        # bad centroids within the inner 8% of each detector (masked: 10% at the inner edge)
        bandpass = wv[-1] - wv[0]
        bad = (wv > wv[-1] - 0.08 * bandpass) if detector == "nrs1" else (wv < wv[0] + 0.08 * bandpass)
        cx[bad] += 0.01
        cy[bad] -= 0.01
        filenames[detector] = os.path.join(tmp_path, f"{detector}_fitpsf.fits")
        _write_fake_fitpsf(filenames[detector], grating, detector, wv, cx, cy)
    out_filenames = [os.path.join(tmp_path, "a_poly_centroid.txt"), os.path.join(tmp_path, "b_poly_centroid.txt")]
    poly_p_x, poly_p_y = fit_joint_centroid_poly(filenames["nrs1"], filenames["nrs2"], out_filenames, poly_deg=6,
                                                 plot_filename=os.path.join(tmp_path, "plot.png"))
    wv_test = np.linspace(3.0, 5.2, 50)
    np.testing.assert_allclose(np.polyval(poly_p_x, wv_test), np.polyval(true_x, wv_test), atol=2e-5)
    np.testing.assert_allclose(np.polyval(poly_p_y, wv_test), np.polyval(true_y, wv_test), atol=2e-5)
    for fn in out_filenames:
        np.testing.assert_array_equal(np.loadtxt(fn, delimiter=" "), [poly_p_x, poly_p_y])

    # degree 0: one constant per axis, the clipped mean over both detectors
    poly_x0, poly_y0 = fit_joint_centroid_poly(filenames["nrs1"], filenames["nrs2"],
                                               [os.path.join(tmp_path, "c_poly_centroid.txt")], poly_deg=0)
    assert np.size(poly_x0) == 1 and np.size(poly_y0) == 1
    assert abs(poly_x0[0] - 0.089) < 2e-3 and abs(poly_y0[0] - 0.1235) < 2e-3


def test_regwvs_trace_id_map():
    """Each regular wavelength of a row gets the trace covering it; overlapping traces in one row give NaN."""
    from breads.instruments.jwst_IFUs import regwvs_trace_id_map
    wv_sampling = np.linspace(1.0, 2.0, 11)
    trace_id_map = np.full((3, 20), np.nan)
    detector_wavelengths = np.full((3, 20), np.nan)
    # row 0: trace 4 from 1.0 to 1.5 um; row 1: trace 7 from 1.2 to 2.0 um; row 2: traces 1 and 2 overlapping in 1.4-1.6
    trace_id_map[0, :10] = 4
    detector_wavelengths[0, :10] = np.linspace(1.0, 1.5, 10)
    trace_id_map[1, :] = 7
    detector_wavelengths[1, :] = np.linspace(1.2, 2.0, 20)
    trace_id_map[2, :10] = 1
    detector_wavelengths[2, :10] = np.linspace(1.0, 1.6, 10)
    trace_id_map[2, 10:] = 2
    detector_wavelengths[2, 10:] = np.linspace(1.4, 2.0, 10)
    nan = np.nan
    trace_ids = regwvs_trace_id_map(trace_id_map, detector_wavelengths, wv_sampling)
    np.testing.assert_array_equal(trace_ids[0], [4, 4, 4, 4, 4, 4, nan, nan, nan, nan, nan])
    np.testing.assert_array_equal(trace_ids[1], [nan, nan, 7, 7, 7, 7, 7, 7, 7, 7, 7])
    np.testing.assert_array_equal(trace_ids[2], [1, 1, 1, 1, nan, nan, nan, 2, 2, 2, 2])
