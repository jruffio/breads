"""Tests of merge_3dsplines and merge_breadspsfs (breads.jwst_tools.breadspsf) on small synthetic 3D splines."""
import os

import numpy as np
import pytest
from astropy.io import fits

from breads.jwst_tools.breadspsf import merge_3dsplines, merge_breadspsfs, _write_spline_file
from breads.jwst_tools.spline3d import Spline3D

WV_NODES = np.array([4.0, 4.5, 5.0])
OUTER_NODES = np.round(np.arange(-0.6, 0.6001, 0.05), 6)  # 25 nodes, stamps of 4 nodes (0.2 / 0.05)
# Inner grids (smaller than the outer one), by offset in the outer grid:
# 4 nodes = 1 outer stamp: the stamps line up, parity copies flipped; 8 nodes = 2 stamps: line up, no flip;
# 6 nodes: the stamps do not line up (only allowed with allow_flatten_stamps=True).
INNER_SLICES = {"flip": slice(4, 21), "no_flip": slice(8, 17), "not_aligned": slice(6, 19)}
TRUE_SCALING = np.array([2.0, 3.0, 4.0])  # inner = scaling * outer, per wavelength node


def true_psf(wv, y, x):
    return np.exp(-(x ** 2 + y ** 2) / 0.1) * (1 + 0.1 * wv)


def write_synthetic_psf(filename, nodes, scaling):
    """
    Write a 3D spline file (catmull_rom) whose parameters are true_psf / scaling at the nodes. Like a real fit, each
    stamp only fills its own parity copy over its extended node range; the rest is NaN.
    """
    spline3d = Spline3D(WV_NODES, nodes, nodes, basis="catmull_rom", stamp_size=(0.2, 0.2))
    wv_pos, y_pos, x_pos = spline3d.param_positions
    ww, yy, xx = np.meshgrid(wv_pos, y_pos, x_pos, indexing="ij")
    values = true_psf(ww, yy, xx) / np.asarray(scaling)[:, None, None]
    paras = np.full((2, 2) + values.shape, np.nan)
    for (k0, k1, k2, k3, l0, l1, l2, l3, m0, m1) in spline3d.stamps():
        paras[m0, m1, :, l0:l3 + 1, k0:k3 + 1] = values[:, l0:l3 + 1, k0:k3 + 1]
    paras_err = 1e-3 * np.abs(paras) + 1e-6 / np.asarray(scaling)[None, None, :, None, None]
    header = fits.Header({"WV_REF": 4.0})
    _write_spline_file(filename, paras, paras_err, paras_err.copy(), spline3d, header)
    return spline3d


def make_synthetic_psfs(tmp_path, inner_case="flip"):
    inner_filename = str(tmp_path / "inner.fits")
    outer_filename = str(tmp_path / "outer.fits")
    write_synthetic_psf(inner_filename, OUTER_NODES[INNER_SLICES[inner_case]], np.ones(3))
    spline3d_out = write_synthetic_psf(outer_filename, OUTER_NODES, TRUE_SCALING)
    return inner_filename, outer_filename, spline3d_out, tmp_path


@pytest.fixture
def synthetic_psfs(tmp_path):
    return make_synthetic_psfs(tmp_path, "flip")


@pytest.mark.parametrize("inner_case", ["flip", "no_flip", "not_aligned"])
def test_merge_3dsplines_scaling_and_parity(tmp_path, inner_case):
    inner_filename, outer_filename, spline3d_out, tmp_path = make_synthetic_psfs(tmp_path, inner_case)
    merged_filename = str(tmp_path / "merged_spline3d.fits")
    merge_3dsplines(outer_filename, inner_filename, merged_filename, OWA_inner=0.25, IWA_outer=0.1,
                    IWA_scaling=0.1, OWA_scaling=0.25, allow_flatten_stamps=(inner_case == "not_aligned"))

    with fits.open(merged_filename) as hdulist:
        header = hdulist["BREADS"].header
        paras = hdulist["SPLINE_PARAS0"].data
        assert "SPLINE_PARAS0_MERR" in hdulist
    scaling = np.array([header[f"MRGSCL{k}"] for k in range(3)])
    np.testing.assert_allclose(scaling, TRUE_SCALING, rtol=1e-8)
    assert header["MRGINNER"] == "inner.fits"
    assert header["MRGOWAI"] == 0.25 and header["MRGIWAO"] == 0.1
    assert header["MRGFLAT"] == (inner_case == "not_aligned")
    assert header["MRGEDGK"] == 11

    # Every outer stamp reads the true PSF over its extended node range, in its own parity copy, including the
    # region where only the inner PSF is used (square radius < IWA_outer)
    wv_pos, y_pos, x_pos = spline3d_out.param_positions
    ww, yy, xx = np.meshgrid(wv_pos, y_pos, x_pos, indexing="ij")
    expected = true_psf(ww, yy, xx)
    for (k0, k1, k2, k3, l0, l1, l2, l3, m0, m1) in spline3d_out.stamps():
        np.testing.assert_allclose(paras[m0, m1, :, l0:l3 + 1, k0:k3 + 1], expected[:, l0:l3 + 1, k0:k3 + 1],
                                   rtol=1e-8)
    assert os.path.exists(merged_filename.replace(".fits", "_merge_cut_preview.png"))
    assert os.path.exists(merged_filename.replace(".fits", "_merge_im_preview.png"))
    assert os.path.exists(merged_filename.replace(".fits", ".gif"))


def test_merge_3dsplines_several_outer_files(synthetic_psfs):
    inner_filename, outer_filename, spline3d_out, tmp_path = synthetic_psfs
    outer_filename_2 = str(tmp_path / "outer_2.fits")
    write_synthetic_psf(outer_filename_2, OUTER_NODES, TRUE_SCALING)
    merged_filename = str(tmp_path / "merged_spline3d.fits")
    merge_3dsplines([outer_filename, outer_filename_2], inner_filename, merged_filename, OWA_inner=0.25,
                    IWA_outer=0.1, IWA_scaling=0.1, OWA_scaling=0.25)

    combined_filename = merged_filename.replace(".fits", "_outer_psf.fits")
    with fits.open(combined_filename) as hdulist:
        n_used = hdulist["N_USED"].data
    assert set(np.unique(n_used)) <= {0, 2}
    with fits.open(merged_filename) as hdulist:
        header = hdulist["BREADS"].header
    assert header["MRGOUT0"] == "outer.fits" and header["MRGOUT1"] == "outer_2.fits"
    np.testing.assert_allclose([header[f"MRGSCL{k}"] for k in range(3)], TRUE_SCALING, rtol=1e-8)


def test_merge_3dsplines_stamps_not_aligned(tmp_path):
    """Stamps that do not line up raise a ValueError, unless allow_flatten_stamps=True (tested above)."""
    inner_filename, outer_filename, spline3d_out, tmp_path = make_synthetic_psfs(tmp_path, "not_aligned")
    with pytest.raises(ValueError, match="do not line up"):
        merge_3dsplines(outer_filename, inner_filename, str(tmp_path / "merged_spline3d.fits"), OWA_inner=0.25,
                        IWA_outer=0.1, IWA_scaling=0.1, OWA_scaling=0.25)


def test_merge_3dsplines_edge_parameters(tmp_path):
    """An outlier at the edge of one outer PSF file is not used where another file has a non-edge value there."""
    inner_filename, outer_filename, spline3d_out, tmp_path = make_synthetic_psfs(tmp_path, "flip")
    # Second outer file covering the whole field; first one cut (NaN) at x > 0.3, with an outlier next to its edge
    outer_filename_2 = str(tmp_path / "outer_2.fits")
    write_synthetic_psf(outer_filename_2, OUTER_NODES, TRUE_SCALING)
    with fits.open(outer_filename, mode="update") as hdulist:
        paras = hdulist["SPLINE_PARAS0"].data
        paras[..., OUTER_NODES > 0.3] = np.nan
        paras[..., np.argmin(np.abs(OUTER_NODES - 0.3))] *= 10  # outlier on the last valid column
    for edge_kernel_size, expect_outlier in [(5, False), (None, True)]:
        merged_filename = str(tmp_path / f"merged_{edge_kernel_size}.fits")
        merge_3dsplines([outer_filename, outer_filename_2], inner_filename, merged_filename, OWA_inner=0.25,
                        IWA_outer=0.1, IWA_scaling=0.1, OWA_scaling=0.25, edge_kernel_size=edge_kernel_size)
        with fits.open(merged_filename.replace(".fits", "_outer_psf.fits")) as hdulist:
            combined = hdulist["SPLINE_PARAS0"].data[..., np.argmin(np.abs(OUTER_NODES - 0.3))]
        wv_pos = spline3d_out.param_positions[0]
        expected = true_psf(wv_pos[:, None], OUTER_NODES[None, :], 0.3) / TRUE_SCALING[:, None]
        # Rows away from the top and bottom of the grid (there the second file is at its own grid edge too, so both
        # values are edge values and both are kept)
        finite = np.isfinite(combined)
        finite[..., :3] = False
        finite[..., -3:] = False
        is_outlier = not np.allclose(combined[finite], np.broadcast_to(expected, combined.shape)[finite], rtol=1e-6)
        assert is_outlier == expect_outlier


def test_merge_3dsplines_region_checks(synthetic_psfs):
    inner_filename, outer_filename, spline3d_out, tmp_path = synthetic_psfs
    merged_filename = str(tmp_path / "merged_spline3d.fits")
    with pytest.raises(ValueError):
        merge_3dsplines(outer_filename, inner_filename, merged_filename, OWA_inner=0.1, IWA_outer=0.2,
                        IWA_scaling=0.1, OWA_scaling=0.25)
    with pytest.raises(ValueError):
        merge_3dsplines(outer_filename, inner_filename, merged_filename, OWA_inner=0.25, IWA_outer=0.1,
                        IWA_scaling=0.25, OWA_scaling=0.25)


def test_merge_breadspsfs_evaluation(synthetic_psfs):
    inner_filename, outer_filename, spline3d_out, tmp_path = synthetic_psfs
    merged_breadspsf_filename = str(tmp_path / "merged_breadspsf.fits")
    merged_spline3d_filename = str(tmp_path / "merged_spline3d.fits")
    # At 4.5 um (a wavelength node), these x/y values are on the spatial nodes in scaled coordinates
    x_vec = OUTER_NODES[4:21] * 4.5 / 4.0
    y_vec = OUTER_NODES[4:21] * 4.5 / 4.0
    wv_sampling = np.array([4.25, 4.5, 4.75])
    merge_breadspsfs(outer_filename, inner_filename, merged_breadspsf_filename, merged_spline3d_filename, x_vec, y_vec,
                     wv_sampling, OWA_inner=0.25, IWA_outer=0.1, IWA_scaling=0.1, OWA_scaling=0.25)

    with fits.open(merged_breadspsf_filename) as hdulist:
        epsfs = hdulist["EPSFS"].data
        assert hdulist["EPSFS"].header["BUNIT"] == "[MJy/sr]/[1MJy]"
        assert "MRGSCL0" in hdulist[0].header
    # The interpolating basis gives the parameters at the nodes: the true PSF
    xx, yy = np.meshgrid(OUTER_NODES[4:21], OUTER_NODES[4:21])
    np.testing.assert_allclose(epsfs[1], true_psf(4.5, yy, xx), rtol=1e-6)
