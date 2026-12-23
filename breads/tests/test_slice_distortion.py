"""
Tests of JWSTNirspec_cal.apply_slice_distortion on a synthetic data object (no cal file): per-slice polynomial offsets
in IFU coordinates, sky coordinates, combined objects (trace ids modulo N_traces) and the detector check.
"""
import os

import numpy as np
import pytest

pytest.importorskip("stpsf")  # imported by breads.instruments.jwstnirspec_cal (optional [jwst] dependency)
from breads.instruments.jwstnirspec_cal import JWSTNirspec_cal
from breads.utils import rotate_coordinates

N_SLICES = 4


def make_dataobj(coords="ifu", n_files=1, east2V2_deg=0.0):
    """Data object with the attributes used by apply_slice_distortion: 2 rows per slice, 50 wavelengths per row."""
    dataobj = JWSTNirspec_cal.__new__(JWSTNirspec_cal)
    n_rows = 2 * N_SLICES * n_files
    rng = np.random.default_rng(0)
    dataobj.x = rng.uniform(-1, 1, (n_rows, 50))
    dataobj.y = rng.uniform(-1, 1, (n_rows, 50))
    dataobj.wavelengths = np.tile(np.linspace(3, 5, 50)[None, :], (n_rows, 1))
    slice_of_row = np.tile(np.repeat(np.arange(N_SLICES), 2), n_files)
    file_of_row = np.repeat(np.arange(n_files), 2 * N_SLICES)
    dataobj.trace_id_map = np.tile((slice_of_row + N_SLICES * file_of_row)[:, None], (1, 50)).astype(float)
    if n_files > 1:
        dataobj.N_traces = N_SLICES
    dataobj.trace_id_map[0, 0] = np.nan  # a pixel outside of the slices
    dataobj.breads_header = {"COORDS": coords}
    dataobj.priheader = {"DETECTOR": "NRS1", "GRATING": "G395H"}
    dataobj.east2V2_deg = east2V2_deg
    dataobj.verbose = False
    return dataobj


def write_distortion(tmp_path, detector="NRS1", slices=range(N_SLICES)):
    """Distortion file: slice s has x offset 0.001 * s + 0.0005 * wavelength and y offset -0.002 * s (arcsec)."""
    filename = str(tmp_path / "distortion.csv")
    with open(filename, "w") as f:
        f.write("# test file\n")
        f.write("detector,grating,slice,x_c0,x_c1,y_c0,x_c0_err\n")
        for s in slices:
            f.write(f"{detector},G395H,{s},{0.001 * s},0.0005,{-0.002 * s},0.0001\n")
    return filename


def expected_offsets(dataobj):
    slices = np.mod(dataobj.trace_id_map, N_SLICES)
    return 0.001 * slices + 0.0005 * dataobj.wavelengths, -0.002 * slices


def test_ifu_coordinates(tmp_path):
    """IFU coordinates: each slice gets its own polynomial offset in wavelength."""
    dataobj = make_dataobj()
    x0, y0 = dataobj.x.copy(), dataobj.y.copy()
    dataobj.apply_slice_distortion(write_distortion(tmp_path))
    dx, dy = expected_offsets(dataobj)
    finite = np.isfinite(dataobj.trace_id_map)
    assert np.allclose(dataobj.x[finite], (x0 - dx)[finite])
    assert np.allclose(dataobj.y[finite], (y0 - dy)[finite])
    assert dataobj.x[0, 0] == x0[0, 0] and dataobj.y[0, 0] == y0[0, 0]  # pixel outside of the slices: unchanged


def test_combined_object(tmp_path):
    """Combined object of 3 files: the trace ids continue from one file to the next, the slice is the modulo."""
    dataobj = make_dataobj(n_files=3)
    x0 = dataobj.x.copy()
    dataobj.apply_slice_distortion(write_distortion(tmp_path))
    dx, _ = expected_offsets(dataobj)
    finite = np.isfinite(dataobj.trace_id_map)
    assert np.allclose(dataobj.x[finite], (x0 - dx)[finite])


def test_sky_coordinates(tmp_path):
    """Sky coordinates: the correction is the IFU one rotated to the sky (same result as correcting in IFU)."""
    sky = make_dataobj(coords="sky", east2V2_deg=30.0)
    ifu_x, ifu_y = rotate_coordinates(sky.x, sky.y, sky.east2V2_deg, flipx=False)  # as get_ifu_coords
    ifu = make_dataobj(coords="ifu")
    ifu.x, ifu.y = ifu_x, ifu_y
    filename = write_distortion(tmp_path)
    sky.apply_slice_distortion(filename)
    ifu.apply_slice_distortion(filename)
    corrected_x, corrected_y = rotate_coordinates(sky.x, sky.y, sky.east2V2_deg, flipx=False)
    assert np.allclose(corrected_x, ifu.x) and np.allclose(corrected_y, ifu.y)


def test_missing_slice_and_detector_check(tmp_path):
    """A slice missing from the file is not corrected; a file of the other detector is refused."""
    dataobj = make_dataobj()
    x0 = dataobj.x.copy()
    dataobj.apply_slice_distortion(write_distortion(tmp_path, slices=[0, 1, 2]))
    in_slice3 = dataobj.trace_id_map == 3
    assert np.allclose(dataobj.x[in_slice3], x0[in_slice3])
    with pytest.raises(ValueError):
        make_dataobj().apply_slice_distortion(write_distortion(tmp_path, detector="NRS2"))


def test_default_file_from_breads_data(tmp_path, monkeypatch):
    """Without a file name, the file of the grating and detector is taken from $BREADS_DATA/NIRSpec_slice_distortion:
    the polynomial one if it exists, otherwise the constant one; an error if none exists."""
    folder = tmp_path / "NIRSpec_slice_distortion"
    folder.mkdir()
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        make_dataobj().apply_slice_distortion()
    constant = write_distortion(tmp_path)
    os.rename(constant, folder / "G395H_nrs1_slice_distortion_constant.csv")
    dataobj = make_dataobj()
    assert dataobj.default_slice_distortion_filename().endswith("G395H_nrs1_slice_distortion_constant.csv")
    x0 = dataobj.x.copy()
    dataobj.apply_slice_distortion()
    dx, _ = expected_offsets(dataobj)
    finite = np.isfinite(dataobj.trace_id_map)
    assert np.allclose(dataobj.x[finite], (x0 - dx)[finite])
    (folder / "G395H_nrs1_slice_distortion_polynomial.csv").write_text(
        (folder / "G395H_nrs1_slice_distortion_constant.csv").read_text())
    assert dataobj.default_slice_distortion_filename().endswith("_polynomial.csv")
    assert dataobj.default_slice_distortion_filename(kind="constant").endswith("_constant.csv")


def test_header_keyword(tmp_path):
    """The name of the distortion file applied is recorded in the BREADS header (SLICDIST)."""
    dataobj = make_dataobj()
    filename = write_distortion(tmp_path)
    dataobj.apply_slice_distortion(filename)
    value = dataobj.breads_header["SLICDIST"]
    value = value[0] if isinstance(value, tuple) else value
    assert value == os.path.basename(filename)


def test_default_file_dated(tmp_path, monkeypatch):
    """Dated files <..>_<kind>_<YYYYMMDD>.csv: the most recent date is used, a dated file wins over an undated one, and
    a polynomial file wins over a constant one whatever their dates."""
    folder = tmp_path / "NIRSpec_slice_distortion"
    folder.mkdir()
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    content = open(write_distortion(tmp_path)).read()
    for name in ["G395H_nrs1_slice_distortion_constant.csv", "G395H_nrs1_slice_distortion_constant_20261205.csv",
                 "G395H_nrs1_slice_distortion_constant_20261208.csv", "G395H_nrs1_slice_distortion_constant_old.csv"]:
        (folder / name).write_text(content)
    dataobj = make_dataobj()
    assert dataobj.default_slice_distortion_filename().endswith("_constant_20261208.csv")
    (folder / "G395H_nrs1_slice_distortion_polynomial_20261201.csv").write_text(content)
    assert dataobj.default_slice_distortion_filename().endswith("_polynomial_20261201.csv")
    assert dataobj.default_slice_distortion_filename(kind="constant").endswith("_constant_20261208.csv")


VERSION_LINES = ("# CAL_VER: 3.0.0\n# CRDS_CTX: jwst_1584.pmap\n"
                 "# R_IFUSLI: crds://jwst_nirspec_ifuslicer_0019.asdf\n# R_IFUPOS: crds://jwst_nirspec_ifupost_0018.asdf\n")


def write_versioned_distortion(tmp_path, name="distortion_versioned.csv"):
    """write_distortion with the version lines at the top of the file."""
    content = open(write_distortion(tmp_path)).read()
    filename = str(tmp_path / name)
    with open(filename, "w") as f:
        f.write(VERSION_LINES + content)
    return filename


def versioned_dataobj(cal_ver="3.0.0", ifuslicer="crds://jwst_nirspec_ifuslicer_0019.asdf"):
    dataobj = make_dataobj()
    dataobj.priheader.update({"CAL_VER": cal_ver, "CRDS_CTX": "jwst_1600.pmap", "R_IFUSLI": ifuslicer,
                              "R_IFUPOS": "crds://jwst_nirspec_ifupost_0018.asdf"})
    return dataobj


def test_versions_match(tmp_path, capsys):
    """Same jwst version and reference files: applied without warning (a different CRDS context is not checked);
    the jwst version of the file is recorded in the header."""
    dataobj = versioned_dataobj()
    dataobj.apply_slice_distortion(write_versioned_distortion(tmp_path))
    assert "WARNING" not in capsys.readouterr().out
    value = dataobj.breads_header["SLICDJWS"]
    assert (value[0] if isinstance(value, tuple) else value) == "3.0.0"


def test_versions_reference_file_differs(tmp_path, capsys):
    """Another reference file of the IFU coordinates: error by default, warning with check_versions='warn'."""
    filename = write_versioned_distortion(tmp_path)
    with pytest.raises(ValueError, match="R_IFUSLI"):
        versioned_dataobj(ifuslicer="crds://jwst_nirspec_ifuslicer_0020.asdf").apply_slice_distortion(filename)
    dataobj = versioned_dataobj(ifuslicer="crds://jwst_nirspec_ifuslicer_0020.asdf")
    x0 = dataobj.x.copy()
    dataobj.apply_slice_distortion(filename, check_versions="warn")
    assert "R_IFUSLI" in capsys.readouterr().out
    assert not np.allclose(dataobj.x, x0)  # applied anyway


def test_versions_jwst_differs(tmp_path, capsys):
    """Another jwst version with the same reference files: a warning only."""
    versioned_dataobj(cal_ver="3.1.0").apply_slice_distortion(write_versioned_distortion(tmp_path))
    out = capsys.readouterr().out
    assert "jwst pipeline version" in out and "are the same" in out


def test_default_file_prefers_jwst_version(tmp_path, monkeypatch):
    """Default file: the most recent file made with the jwst version of the data, otherwise the most recent one."""
    folder = tmp_path / "NIRSpec_slice_distortion"
    folder.mkdir()
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    content = open(write_versioned_distortion(tmp_path)).read()
    for name in ["G395H_nrs1_slice_distortion_polynomial_jwst3.0.0_20261208.csv",
                 "G395H_nrs1_slice_distortion_polynomial_jwst3.0.0_20261201.csv",
                 "G395H_nrs1_slice_distortion_polynomial_jwst3.1.0_20270101.csv",
                 "G395H_nrs1_slice_distortion_polynomial_20261205.csv"]:
        (folder / name).write_text(content)
    assert versioned_dataobj().default_slice_distortion_filename().endswith("_jwst3.0.0_20261208.csv")
    assert versioned_dataobj(cal_ver="3.1.0").default_slice_distortion_filename().endswith("_jwst3.1.0_20270101.csv")
    assert versioned_dataobj(cal_ver="4.0.0").default_slice_distortion_filename().endswith("_jwst3.1.0_20270101.csv")


def test_default_file_kinds(tmp_path, monkeypatch):
    """Default file by type of correction: chromatic_n_trend, then chromatic, then broadband (then the former names
    polynomial and constant); 'chromatic' does not pick up 'chromatic_n_trend' files when forced."""
    folder = tmp_path / "NIRSpec_slice_distortion"
    folder.mkdir()
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    content = open(write_versioned_distortion(tmp_path)).read()
    names = ["G395H_nrs1_slice_distortion_broadband_jwst3.0.0_20261210.csv",
             "G395H_nrs1_slice_distortion_constant_jwst3.0.0_20261211.csv",
             "G395H_nrs1_slice_distortion_chromatic_jwst3.0.0_20261208.csv"]
    for name in names:
        (folder / name).write_text(content)
    dataobj = versioned_dataobj()
    assert dataobj.default_slice_distortion_filename().endswith("_chromatic_jwst3.0.0_20261208.csv")
    (folder / "G395H_nrs1_slice_distortion_chromatic_n_trend_jwst3.0.0_20261209.csv").write_text(content)
    assert dataobj.default_slice_distortion_filename().endswith("_chromatic_n_trend_jwst3.0.0_20261209.csv")
    assert dataobj.default_slice_distortion_filename(kind="chromatic").endswith("_chromatic_jwst3.0.0_20261208.csv")
    assert dataobj.default_slice_distortion_filename(kind="broadband").endswith("_broadband_jwst3.0.0_20261210.csv")


def test_filename_true_and_per_detector(tmp_path, monkeypatch):
    """distortion_filename=True means the default file; a dict gives the file of the detector of the data (the forms
    accepted by the slice_distortion keyword of the reduction wrappers)."""
    filename = write_distortion(tmp_path)
    expected = make_dataobj()
    expected.apply_slice_distortion(filename)

    with_true = make_dataobj()
    monkeypatch.setattr(JWSTNirspec_cal, "default_slice_distortion_filename", lambda self, kind=None: filename)
    with_true.apply_slice_distortion(True)
    assert np.array_equal(with_true.x, expected.x) and np.array_equal(with_true.y, expected.y)

    with_dict = make_dataobj()
    with_dict.apply_slice_distortion({"nrs1": filename, "nrs2": "not_this_one.csv"})
    assert np.array_equal(with_dict.x, expected.x) and np.array_equal(with_dict.y, expected.y)


def test_ifu_y_scale(tmp_path):
    """A file with "# IFU_Y_SCALE: e": after the per-slice offsets, y -= e (y - y_center) for the pixels in the slices,
    y_center = middle of their IFU y range; files without the line are unchanged (previous test)."""
    filename = write_distortion(tmp_path)
    text = open(filename).read()
    with open(filename, "w") as f:
        f.write("# IFU_Y_SCALE: -0.0087\n" + text)
    dataobj = make_dataobj()
    x0, y0 = dataobj.x.copy(), dataobj.y.copy()
    dataobj.apply_slice_distortion(filename)
    dx, dy = expected_offsets(dataobj)
    finite = np.isfinite(dataobj.trace_id_map)
    y1 = (y0 - dy)[finite]
    center = 0.5 * (y1.min() + y1.max())
    assert np.allclose(dataobj.x[finite], (x0 - dx)[finite])
    assert np.allclose(dataobj.y[finite], y1 + 0.0087 * (y1 - center))
    assert dataobj.y[0, 0] == y0[0, 0]  # pixel outside of the slices: unchanged
    assert dataobj.breads_header["SLICDYSC"][0] == -0.0087
