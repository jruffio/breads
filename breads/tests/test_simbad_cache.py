"""
Tests of the SIMBAD cache of breads.utils.utils.propagate_coordinates_at_epoch (no network): when no SIMBAD mirror
answers, the values saved for the target are used; without a saved file, the ConnectionError is raised as before.
"""
import json
import os

import pytest

import breads.utils.utils as utils


def no_mirror(**kwargs):
    raise ConnectionError("no SIMBAD mirror available (test)")


def test_cache_filename(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    filename = utils.simbad_cache_filename("2MASS J17571324+6703409")
    assert filename == os.path.join(str(tmp_path), "simbad_cache", "2MASS_J17571324+6703409.json")


def test_fallback_to_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    filename = utils.simbad_cache_filename("HD 163466")
    os.makedirs(os.path.dirname(filename))
    with open(filename, "w") as f:
        json.dump({"target": "HD 163466", "ra": 268.10572548194, "dec": 60.39637181587, "pmra": -1.983,
                   "pmdec": 42.78, "plx_value": 5.2084, "server": "test", "retrieved": "test"}, f)
    monkeypatch.setattr(utils, "select_simbad_server", no_mirror)
    coordinates = utils.propagate_coordinates_at_epoch("HD 163466", "2000-01-01", verbose=False)
    # at J2000 the position is the cached one (the proper motion moves it by less than 1 mas in 0 days)
    assert coordinates.ra.deg == pytest.approx(268.10572548194, abs=1e-6)
    assert coordinates.dec.deg == pytest.approx(60.39637181587, abs=1e-6)


def test_no_cache_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    monkeypatch.setattr(utils, "select_simbad_server", no_mirror)
    with pytest.raises(ConnectionError):
        utils.propagate_coordinates_at_epoch("a star without cache", "2024-07-15", verbose=False)


class BusyTAP(Exception):
    """Stands in for pyvo's DALQueryError("TAP service too busy!")."""


def mirror_up(**kwargs):
    return "test.server"


def busy_query(*args, **kwargs):
    raise BusyTAP("TAP service too busy! (test)")


def test_query_failure_falls_back_to_cache(tmp_path, monkeypatch):
    # a mirror reports itself available but refuses the query (2026-12-16): the cached values are used
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    filename = utils.simbad_cache_filename("HD 163466")
    os.makedirs(os.path.dirname(filename))
    with open(filename, "w") as f:
        json.dump({"target": "HD 163466", "ra": 268.10572548194, "dec": 60.39637181587, "pmra": -1.983,
                   "pmdec": 42.78, "plx_value": 5.2084, "server": "test", "retrieved": "test"}, f)
    monkeypatch.setattr(utils, "select_simbad_server", mirror_up)
    monkeypatch.setattr(utils.Simbad, "add_votable_fields", busy_query)
    coordinates = utils.propagate_coordinates_at_epoch("HD 163466", "2000-01-01", verbose=False)
    assert coordinates.ra.deg == pytest.approx(268.10572548194, abs=1e-6)
    assert coordinates.dec.deg == pytest.approx(60.39637181587, abs=1e-6)


def test_query_failure_without_cache_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    monkeypatch.setattr(utils, "select_simbad_server", mirror_up)
    monkeypatch.setattr(utils.Simbad, "add_votable_fields", busy_query)
    with pytest.raises(BusyTAP):
        utils.propagate_coordinates_at_epoch("a star without cache", "2024-07-15", verbose=False)


def test_unknown_target_not_hidden_by_cache(tmp_path, monkeypatch):
    # a target SIMBAD does not know still raises ValueError, even if a cache file exists
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    filename = utils.simbad_cache_filename("no such star")
    os.makedirs(os.path.dirname(filename))
    with open(filename, "w") as f:
        json.dump({"target": "no such star", "ra": 0., "dec": 0., "pmra": 0., "pmdec": 0., "plx_value": 1.,
                   "server": "test", "retrieved": "test"}, f)
    monkeypatch.setattr(utils, "select_simbad_server", mirror_up)
    monkeypatch.setattr(utils.Simbad, "add_votable_fields", lambda *a, **k: None)
    monkeypatch.setattr(utils.Simbad, "query_object", lambda *a, **k: None)
    with pytest.raises(ValueError):
        utils.propagate_coordinates_at_epoch("no such star", "2024-07-15", verbose=False)
