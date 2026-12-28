"""
Tests of the SIMBAD cache of breads.utils.utils.propagate_coordinates_at_epoch (no network): the values saved for a
target are used without contacting SIMBAD; without a saved file, SIMBAD is queried, again if it refuses the query.
"""
import json
import os

import pytest
from astropy.table import Table
from pyvo.dal.exceptions import DALQueryError

import breads.utils.utils as utils


def no_mirror(**kwargs):
    raise ConnectionError("no SIMBAD mirror available (test)")


def test_cache_filename(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    filename = utils.simbad_cache_filename("2MASS J17571324+6703409")
    assert filename == os.path.join(str(tmp_path), "simbad_cache", "2MASS_J17571324+6703409.json")


HD163466 = {"target": "HD 163466", "ra": 268.10572548194, "dec": 60.39637181587, "pmra": -1.983, "pmdec": 42.78,
            "plx_value": 5.2084, "server": "test", "retrieved": "test"}


def write_cache(values):
    filename = utils.simbad_cache_filename(values["target"])
    os.makedirs(os.path.dirname(filename))
    with open(filename, "w") as f:
        json.dump(values, f)
    return filename


class FakeSimbad:
    """Stands for astroquery's Simbad: refuses the first n_refused queries, then answers with ra = 100 deg."""
    server = "test"

    def __init__(self, n_refused):
        self.n_refused = n_refused
        self.n_queries = 0

    def add_votable_fields(self, *names):
        self.n_queries += 1
        if self.n_queries <= self.n_refused:
            raise DALQueryError("TAP service too busy! (test)")

    def query_object(self, targetname):
        return Table({"ra": [100.], "dec": [20.], "pmra": [1.], "pmdec": [2.], "plx_value": [10.]})


def use_fake_simbad(monkeypatch, n_refused):
    simbad = FakeSimbad(n_refused)
    monkeypatch.setattr(utils, "Simbad", simbad)
    monkeypatch.setattr(utils, "select_simbad_server", lambda **kwargs: "test")  # "available", as on 2026-12-27
    monkeypatch.setattr(utils.time, "sleep", lambda seconds: None)
    return simbad


def test_cache_used_without_contacting_simbad(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    write_cache(HD163466)
    monkeypatch.setattr(utils, "select_simbad_server", no_mirror)
    monkeypatch.setattr(utils, "query_simbad_coordinates", lambda *args, **kwargs: pytest.fail("SIMBAD was queried"))
    coordinates = utils.propagate_coordinates_at_epoch("HD 163466", "2000-01-01", verbose=False)
    # at J2000 the position is the cached one (the proper motion moves it by less than 1 mas in 0 days)
    assert coordinates.ra.deg == pytest.approx(268.10572548194, abs=1e-6)
    assert coordinates.dec.deg == pytest.approx(60.39637181587, abs=1e-6)


def test_refused_query_is_tried_again_and_saved(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    simbad = use_fake_simbad(monkeypatch, n_refused=2)
    coordinates = utils.propagate_coordinates_at_epoch("a star", "2000-01-01", verbose=False)
    assert coordinates.ra.deg == pytest.approx(100., abs=1e-6)
    assert simbad.n_queries == 3
    with open(utils.simbad_cache_filename("a star")) as f:
        assert json.load(f)["ra"] == 100.
    utils.propagate_coordinates_at_epoch("a star", "2024-07-15", verbose=False)
    assert simbad.n_queries == 3  # second call: saved values


def test_refused_query_without_cache_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    use_fake_simbad(monkeypatch, n_refused=1000)
    with pytest.raises(DALQueryError):
        utils.propagate_coordinates_at_epoch("a star", "2024-07-15", verbose=False)


def test_update_of_the_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    filename = write_cache(HD163466)
    # refused queries: the saved values are used and kept
    use_fake_simbad(monkeypatch, n_refused=1000)
    coordinates = utils.propagate_coordinates_at_epoch("HD 163466", "2000-01-01", verbose=False, use_cache=False)
    assert coordinates.ra.deg == pytest.approx(268.10572548194, abs=1e-6)
    # accepted query: new values, saved
    use_fake_simbad(monkeypatch, n_refused=0)
    coordinates = utils.propagate_coordinates_at_epoch("HD 163466", "2000-01-01", verbose=False, use_cache=False)
    assert coordinates.ra.deg == pytest.approx(100., abs=1e-6)
    with open(filename) as f:
        assert json.load(f)["ra"] == 100.


def test_no_cache_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BREADS_DATA", str(tmp_path))
    monkeypatch.setattr(utils, "select_simbad_server", no_mirror)
    with pytest.raises(ConnectionError):
        utils.propagate_coordinates_at_epoch("a star without cache", "2024-07-15", verbose=False)
