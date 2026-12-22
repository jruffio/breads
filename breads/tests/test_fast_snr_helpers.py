"""Tests of the faster helper functions of the S/N map (2026-12-22): they must give the same results, to the last bit, as
the former implementations, which are copied here as references. These tests do not require the [jwst] optional
dependencies."""
import numpy as np
from astropy.stats import sigma_clip
from scipy.interpolate import CubicHermiteSpline

from breads.utils.splines import get_catmull_rom_model
from breads.jwst_tools.spectra import combine_spectrum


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


def _combine_spectrum_mask(wavelengths, fluxes, errors, bin_size):
    """Former combine_spectrum (a mask over the whole array for each bin), kept as the reference."""
    if not np.any(np.isfinite(wavelengths) & np.isfinite(fluxes)):
        finite_wavelengths = np.sort(wavelengths[np.isfinite(wavelengths)])
        if finite_wavelengths.size == 0:
            return np.array([]), np.array([]), np.array([])
        num_bins = int((finite_wavelengths[-1] - finite_wavelengths[0]) / bin_size) + 1
        new_wavelengths = finite_wavelengths[0] + (np.arange(num_bins) + 0.5) * bin_size
        return new_wavelengths, np.full(num_bins, np.nan), np.full(num_bins, np.nan)
    where_mask = np.where(~np.logical_or(np.isnan(wavelengths), np.isnan(fluxes)))
    wavelengths, fluxes, errors = wavelengths[where_mask], fluxes[where_mask], errors[where_mask]
    sort_indices = np.argsort(wavelengths)
    wavelengths, fluxes, errors = wavelengths[sort_indices], fluxes[sort_indices], errors[sort_indices]
    num_bins = int((wavelengths[-1] - wavelengths[0]) / bin_size) + 1
    combined_fluxes, combined_errors, new_wavelengths = np.zeros(num_bins), np.zeros(num_bins), np.zeros(num_bins)
    for i in range(num_bins):
        bin_start = wavelengths[0] + i * bin_size
        bin_end = bin_start + bin_size
        bin_mask = np.logical_and(wavelengths >= bin_start, wavelengths < bin_end)
        new_wavelengths[i] = bin_start + bin_size / 2.0
        if np.sum(bin_mask.astype(int)) == 0:
            combined_fluxes[i], combined_errors[i] = np.nan, np.nan
            continue
        bin_fluxes, bin_errors = fluxes[bin_mask], errors[bin_mask]
        tmp_snr = (bin_fluxes - np.nanmedian(bin_fluxes)) / bin_errors
        where_tmp_snr_finite = np.where(np.isfinite(tmp_snr))
        if np.size(where_tmp_snr_finite[0]) == 0:
            combined_fluxes[i], combined_errors[i] = np.nan, np.nan
            continue
        mask = np.full(tmp_snr.shape, False, dtype=bool)
        mask[where_tmp_snr_finite] = sigma_clip(tmp_snr[where_tmp_snr_finite], 3, masked=True).mask
        where_valid = np.where(~mask)
        bin_fluxes, bin_errors = bin_fluxes[where_valid], bin_errors[where_valid]
        weights = 1.0 / bin_errors ** 2
        if len(weights) > 0:
            combined_fluxes[i] = np.sum(weights * bin_fluxes) / np.sum(weights)
            combined_errors[i] = 1.0 / np.sqrt(np.sum(weights))
        else:
            combined_fluxes[i], combined_errors[i] = np.nan, np.nan
    return new_wavelengths, combined_fluxes, combined_errors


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


def test_combine_spectrum_identical_to_mask():
    rng = np.random.default_rng(2)
    n = 20000
    wavelengths = rng.uniform(2.87, 5.27, n)
    wavelengths[::7] = np.round(wavelengths[::7], 2)  # many pixels exactly on the bin edges
    fluxes = 1 + 0.1 * rng.standard_normal(n)
    fluxes[::13] += 5  # outliers for the sigma clipping
    errors = 0.1 * np.ones(n)
    fluxes[::31] = np.nan
    wavelengths[::37] = np.nan
    errors[::41] = np.nan
    errors[::43] = 0.0
    fluxes[(wavelengths > 3.5) & (wavelengths < 3.6)] = np.nan  # empty bins
    for dtype in [np.float64, np.float32, ">f4"]:
        w, f, e = wavelengths.astype(dtype), fluxes.astype(dtype), errors.astype(dtype)
        for bin_size in [0.01, 0.003, 0.0007, 1.0]:
            new = combine_spectrum(w, f, e, bin_size)
            old = _combine_spectrum_mask(w, f, e, bin_size)
            for a, b in zip(new, old):
                _assert_bit_identical(a, b)
    # no valid flux at all
    new = combine_spectrum(wavelengths, np.full(n, np.nan), errors, 0.01)
    old = _combine_spectrum_mask(wavelengths, np.full(n, np.nan), errors, 0.01)
    for a, b in zip(new, old):
        _assert_bit_identical(a, b)
