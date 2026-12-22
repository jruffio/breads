"""Tests of the faster helper functions of the S/N map (2026-12-22): they must give the same results, to the last bit, as
the former implementations, which are copied here as references. These tests do not require the [jwst] optional
dependencies."""
import numpy as np
from astropy.stats import sigma_clip
from scipy.interpolate import CubicHermiteSpline

from breads.utils.splines import get_catmull_rom_model


def _catmull_rom_model_loop(x_knots, x_samples):
    """Former get_catmull_rom_model (one CubicHermiteSpline per node), kept as the reference."""
    x_samples = np.asarray(x_samples)
    if type(x_knots[0]) is list or type(x_knots[0]) is np.ndarray:
        x_knots_list = x_knots
    else:
        x_knots_list = [x_knots]
    if np.size(x_knots_list) <= 1:
        return np.ones((np.size(x_samples), 1))
    M_list = []
    for nodes in x_knots_list:
        nodes = np.asarray(nodes, dtype=float)
        n_nodes = np.size(nodes)
        inbounds = np.where((np.min(nodes) < x_samples) & (x_samples < np.max(nodes)))
        _x = x_samples[inbounds]
        edge_order = 2 if n_nodes >= 3 else 1
        M = np.zeros((np.size(x_samples), n_nodes))
        for chunk in range(n_nodes):
            values = np.zeros(n_nodes)
            values[chunk] = 1
            slopes = np.gradient(values, nodes, edge_order=edge_order)
            M[inbounds[0], chunk] = CubicHermiteSpline(nodes, values, slopes)(_x)
        M_list.append(M)
    return np.concatenate(M_list, axis=1)


def _assert_bit_identical(a, b):
    """Same shape, same values to the last bit, NaNs at the same places."""
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert np.array_equal(a, b, equal_nan=True)


def test_catmull_rom_model_identical_to_loop():
    rng = np.random.default_rng(1)
    for n_nodes in [2, 3, 4, 7, 20, 40]:
        for _ in range(3):
            nodes = np.sort(rng.uniform(2.8, 5.3, n_nodes))
            x = rng.uniform(2.7, 5.4, 3000)
            x[::50] = np.nan  # NaN samples give rows of zeros
            x[1::97] = nodes[rng.integers(0, n_nodes, x[1::97].size)]  # samples exactly on the nodes
            for x_samples in [x, x.astype(np.float32), np.sort(x), x[:1], x[:0]]:
                _assert_bit_identical(get_catmull_rom_model(nodes, x_samples),
                                      _catmull_rom_model_loop(nodes, x_samples))
    # evenly spaced nodes (the usual case), list input, and discontinuous segments
    nodes = np.linspace(2.87, 5.27, 40)
    x = np.linspace(2.8, 5.3, 2048)
    _assert_bit_identical(get_catmull_rom_model(nodes, x), _catmull_rom_model_loop(nodes, x))
    _assert_bit_identical(get_catmull_rom_model(list(nodes), x), _catmull_rom_model_loop(list(nodes), x))
    segments = [nodes[:20], nodes[20:]]  # segments of equal length (np.size of a ragged list fails, old and new)
    _assert_bit_identical(get_catmull_rom_model(segments, x), _catmull_rom_model_loop(segments, x))
    # a single node: constant model
    _assert_bit_identical(get_catmull_rom_model(np.array([3.0]), x), _catmull_rom_model_loop(np.array([3.0]), x))
