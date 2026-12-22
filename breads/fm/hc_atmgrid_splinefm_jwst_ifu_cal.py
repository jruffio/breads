import astropy.units as u
import numpy as np
from PyAstronomy import pyasl
from astropy import constants as const
from matplotlib import pyplot as plt
from scipy.interpolate import interp1d

import weakref
from collections import OrderedDict

from breads.utils import get_spline_model
from breads.jwst_tools.spline1d import Spline1D
from scipy import sparse



# pos: (x,y) or fiber, position of the companion
def _hc_atmgrid_splinefm_jwst_ifu_cal_dense(nonlin_paras, cubeobj,
             atm_grid=None, atm_grid_wvs=None, star_func=None,radius_as=0.2, nodes=20,
             badpixfraction=0.75, fix_parameters=None, Nrows_max=200, detec_KLs=None, wvs_KLs_f=None,
             regularization=None, reg_mean_map=None, reg_std_map=None,stellar_features0=None,use_stpsf=True,
             fix_fitting_region_around_xy = None):

    """
    Original dense version of hc_atmgrid_splinefm_jwst_ifu_cal, kept for MIRI data and detec_KLs (not supported by
    the sparse version). Same inputs and outputs as hc_atmgrid_splinefm_jwst_ifu_cal.
    """
    extra_outputs = {}
    if fix_parameters is not None:
        _nonlin_paras = np.array(fix_parameters)
        _nonlin_paras[np.where(np.array(fix_parameters)==None)] = nonlin_paras
    else:
        _nonlin_paras = nonlin_paras

    # if regularization is None:
    #     min_spline_ampl = 0.02
    # else:
    #     min_spline_ampl = 0.005
    # min_spline_ampl = 0.1

    Natmparas = len(atm_grid.values.shape)-1
    atm_paras = [p for p in _nonlin_paras[0:Natmparas]]
    other_nonlin_paras = _nonlin_paras[Natmparas::]

    ifu_name = cubeobj.ifu_name
    data = cubeobj.data
    ny, nx = data.shape
    noise = cubeobj.noise
    bad_pixels = cubeobj.bad_pixels
    ra_array = cubeobj.x
    dec_array = cubeobj.y
    wvs = cubeobj.wavelengths
    pixarea_steradians = cubeobj.area2d

    if ifu_name == 'miri':

        if cubeobj.channel_reduction == '1' or cubeobj.channel_reduction == '4':
             ra_array[500:] = np.nan
             dec_array[500:] = np.nan
             wvs[500:] = np.nan
        else:
             ra_array[:500] = np.nan
             dec_array[:500] = np.nan
             wvs[:500] = np.nan

    vsini, rv = other_nonlin_paras[0:2]

    if vsini < 0:
        raise ValueError("vsini must be >= 0")

    # Defining the position of companion
    comp_ddec_as,comp_dra_as  = other_nonlin_paras[2], other_nonlin_paras[3]
    # print(other_nonlin_paras)
    # exit()

    planet_model = atm_grid(atm_paras)[0]
    if cubeobj.breads_header["DATAUNIT"] != 'MJy/sr':
        raise TypeError("cubeobj.breads_header['DATAUNIT'] must be 'MJy/sr'")

    if np.all(planet_model == 0):
        raise ValueError("Something wrong in planet spectrum, all values are 0")
    elif np.size(atm_grid_wvs) != np.size(planet_model):
        raise ValueError(
            f"Something wrong in planet spectrum, the wavelength grid size is {np.size(atm_grid_wvs)} while the planet model size is {np.size(planet_model)} ")
    else:
        if vsini != 0:
            spinbroad_model = pyasl.fastRotBroad(atm_grid_wvs, planet_model, 0.1, vsini)
        else:
            spinbroad_model = planet_model

        planet_f = interp1d(atm_grid_wvs, spinbroad_model, bounds_error=False, fill_value=np.nan)

        comp_spec = planet_f(wvs * (1 - (rv - cubeobj.bary_RV) / const.c.to('km/s').value)) * (u.W / u.m ** 2 / u.um)
        comp_spec = comp_spec * (wvs * u.um) ** 2 / const.c  # from  Flambda to Fnu
        comp_spec = comp_spec.to(u.MJy).value

    if fix_fitting_region_around_xy is None:
        dist2comp_as = np.sqrt((ra_array - comp_dra_as) ** 2 + (dec_array - comp_ddec_as) ** 2)
    else:
        fix_x,fix_y = fix_fitting_region_around_xy
        dist2comp_as = np.sqrt((ra_array - fix_x) ** 2 + (dec_array - fix_y) ** 2)

    mask_comp = dist2comp_as < radius_as
    larger_mask_comp = dist2comp_as < 3 * radius_as
    mask_vec = np.nansum(mask_comp, axis=1) >= 50
    rows_ids = np.where(mask_vec)[0]

    new_mask = np.tile(mask_vec[:, None], (1, nx))

    finite_mask = (
        np.isfinite(data)
        & np.isfinite(noise)
        & np.isfinite(bad_pixels)
        & np.isfinite(comp_spec)
        & np.isfinite(star_func(wvs))
    )

    valid_mask = (
        finite_mask
        & new_mask
        & larger_mask_comp
        # & (noise >= ((1e-6)*np.nanmedian(noise[np.where(finite_mask)])))
        & (noise != 0)
    )

    where_trace_finite = np.where(valid_mask)
    Nrows = np.size(rows_ids)
    Nd = np.size(where_trace_finite[0])
    if Nrows > Nrows_max:
        raise Exception("Too many rows")

    d = data[where_trace_finite]
    s = noise[where_trace_finite]
    w = wvs[where_trace_finite]
    x = ra_array[where_trace_finite]
    y = dec_array[where_trace_finite]

    extra_outputs["wvs"] = w
    extra_outputs["ras"] = x
    extra_outputs["decs"] = y
    row_ids_im = np.tile(np.arange(ny)[:, None], (1, nx))
    extra_outputs["rows"] = row_ids_im[where_trace_finite]
    comp_spec = comp_spec[where_trace_finite]

    spline, N_nodes = _create_nodes(cubeobj, nodes) # N_nodes = number of linear spline parameters per row

    # Number of linear parameters
    N_linpara = 1

    if np.size(where_trace_finite[0]) <= (1 - badpixfraction) * np.sum(new_mask * larger_mask_comp):
        # don't bother to do a fit if there are too many bad pixels
        print(f"WARNING: Too many bad pixels in the tested window dra={comp_dra_as} arcsec, ddec={comp_ddec_as} arcsec")
        return np.array([]), np.array([]).reshape(0, N_linpara), np.array([]), extra_outputs

    M_speckles = np.zeros((Nd, Nrows, N_nodes))
    if regularization == "user":
        d_reg_speckles = np.full((Nrows, N_nodes), np.nan)
        s_reg_speckles = np.full((Nrows, N_nodes), np.nan)
        wvs_reg_speckles = np.full((Nrows, N_nodes), np.nan)
        rows_reg_speckles = np.tile(rows_ids[:, None],(1, N_nodes)) #Transform row vector into column vector and then duplicates N_nodes times the column to have a 2d matrix
    N_KL_tot = 0
    if wvs_KLs_f is not None:
        M_KLs = np.zeros((Nd, Nrows, len(wvs_KLs_f)))
        N_KL_tot += len(wvs_KLs_f)
    if detec_KLs is not None:
        M_KLs_detec = np.zeros((Nd, Nrows, detec_KLs.shape[1]))
        N_KL_tot += detec_KLs.shape[1]

    for _k in range(Nrows):
        where_finite_and_in_row = np.where(where_trace_finite[0] == rows_ids[_k])
        if np.size(where_finite_and_in_row[0]) == 0:
            continue
        M_spline = spline.get_spline_model(wvs[rows_ids[_k], :])
        selec_M_spline = M_spline[where_trace_finite[1][where_finite_and_in_row], :]
        # Remove the spline modes that should not be fitted (see Spline1D.prune_modes)
        # cardinal: redundant edge modes; bspline: modes truncated by the sampling.
        selec_M_spline, removed_modes = spline.prune_modes(selec_M_spline, return_mask=True)

        M_speckles[where_finite_and_in_row[0], _k, :] = selec_M_spline
        if regularization == "user" and reg_mean_map is not None and reg_std_map is not None:
            d_reg_speckles[_k, :] = reg_mean_map[rows_ids[_k], :]
            s_reg_speckles[_k, :] = reg_std_map[rows_ids[_k], :]
            wvs_reg_speckles[_k, :] = spline.param_positions # wavelength associated with each spline parameter
            d_reg_speckles[_k, removed_modes] = np.nan
            s_reg_speckles[_k, removed_modes] = np.nan
            wvs_reg_speckles[_k, removed_modes] = np.nan

    if wvs_KLs_f is not None:
        for _k in range(Nrows):
            where_finite_and_in_row = np.where(where_trace_finite[0] == rows_ids[_k])
            if np.size(where_finite_and_in_row[0]) <= N_KL_tot:
                continue
            for KLid, KL_f in enumerate(wvs_KLs_f):
                max_val_KL = np.nanmax(np.abs(KL_f(np.linspace(np.nanmin(w),np.nanmax(w),2000))))

                KL_vec = KL_f(wvs[rows_ids[_k], :])
                # plt.plot(KL_vec)
                selec_KL_vec = KL_vec[where_trace_finite[1][where_finite_and_in_row]]
                # plt.plot(selec_KL_vec)
                # plt.show()


                if (np.nanmax(np.abs(selec_KL_vec)) < 1e-2*max_val_KL) or (np.sum(selec_KL_vec > (1e-2*max_val_KL)) <= N_KL_tot):
                    M_KLs[where_finite_and_in_row[0], _k, KLid] = 0
                else:
                    M_KLs[where_finite_and_in_row[0], _k, KLid] = selec_KL_vec
                # M_KLs[where_finite_and_in_row[0], _k, KLid] = selec_KL_vec

            # _tmp = M_KLs[where_finite_and_in_row[0], _k, :]
            # dotprod_M = np.dot(_tmp.transpose(),_tmp)
            # dotprod_M_diag = np.sqrt(np.diag(dotprod_M))
            # dotprod_M = np.abs(dotprod_M/(dotprod_M_diag[np.newaxis,:]*dotprod_M_diag[:,np.newaxis]))
            # plt.figure()
            # plt.imshow(dotprod_M)
            # # plt.plot(_tmp[:,0])
            # # plt.plot(_tmp[:,1])
            # # plt.plot(_tmp[:,2])
            # # plt.plot(_tmp[:,3])
            # plt.show()

    if detec_KLs is not None:
        max_val_KL = np.nanmax(np.abs(detec_KLs[where_trace_finite[1][where_finite_and_in_row], :]))
        for _k in range(Nrows):
            where_finite_and_in_row = np.where(where_trace_finite[0] == rows_ids[_k])
            if np.size(where_finite_and_in_row[0]) <= N_KL_tot:
                continue
            selec_KL_vec = detec_KLs[where_trace_finite[1][where_finite_and_in_row], :]
            if (np.nanmax(np.abs(selec_KL_vec)) < 1e-2*max_val_KL) or (np.sum(selec_KL_vec > (1e-2*max_val_KL)) <= N_KL_tot):
                M_KLs_detec[where_finite_and_in_row[0], _k, :] = 0
            else:
                M_KLs_detec[where_finite_and_in_row[0], _k, :] = selec_KL_vec

    if stellar_features0 is None:
        stellar_features = star_func(w)[:, None]
    else:
        stellar_features = (stellar_features0[where_trace_finite] * star_func(w))[:, None]

    M_speckles = np.reshape(M_speckles, (Nd, Nrows * N_nodes))
    M_speckles = M_speckles * stellar_features

    if wvs_KLs_f is not None:
        M_KLs = np.reshape(M_KLs, (Nd, Nrows * len(wvs_KLs_f)))
    else:
        M_KLs = None

    if detec_KLs is not None:
        M_KLs_detec = np.reshape(M_KLs_detec, (Nd, Nrows * detec_KLs.shape[1]))
    else:
        M_KLs_detec = None

    comp_model = cubeobj.webbpsf_interp((x - comp_dra_as) * cubeobj.breads_header['WBPSFWV0'] / w,
                                        (y - comp_ddec_as) * cubeobj.breads_header['WBPSFWV0'] / w)
    if use_stpsf:
        # Get the median pixel area for the point source
        rescale_flux = np.nansum(pixarea_steradians[where_trace_finite]*comp_model)/np.nansum(comp_model)
        comp_model /= rescale_flux # to convert fitted fluxes from MJy/sr to MJy

    # multiply off axis PSF by the companion spectrum, and return companion flux in uJy instead of MJy
    comp_model = comp_model * comp_spec / 1e12

    # combine planet model with speckle model
    M = np.concatenate([comp_model[:, None], M_speckles], axis=1)
    # M = M_speckles

    if wvs_KLs_f is not None:
        M = np.concatenate([M, M_KLs], axis=1)
    if detec_KLs is not None:
        M = np.concatenate([M, M_KLs_detec], axis=1)

    if regularization == "user":
        #Vectorize the 2d arrays for regularization
        s_reg_speckles = np.ravel(s_reg_speckles)
        d_reg_speckles = np.ravel(d_reg_speckles)
        wvs_reg_speckles = np.ravel(wvs_reg_speckles)
        rows_reg_speckles = np.ravel(rows_reg_speckles)

        s_reg = np.array([np.nan])
        d_reg = np.array([np.nan])
        wvs_reg = np.array([np.nan])
        rows_reg = np.array([np.nan])
        s_reg = np.concatenate([s_reg, s_reg_speckles])
        d_reg = np.concatenate([d_reg, d_reg_speckles])  #
        wvs_reg = np.concatenate([wvs_reg, wvs_reg_speckles])  #
        rows_reg = np.concatenate([rows_reg, rows_reg_speckles])  #
        if wvs_KLs_f is not None:
            filler = np.nan + np.zeros(M_KLs.shape[1])
            s_reg = np.concatenate([s_reg, filler])
            d_reg = np.concatenate([d_reg, filler])
            wvs_reg = np.concatenate([wvs_reg, filler])
            rows_reg = np.concatenate([rows_reg, filler])  #
        if detec_KLs is not None:
            filler = np.nan + np.zeros(M_KLs_detec.shape[1])
            s_reg = np.concatenate([s_reg, filler])
            d_reg = np.concatenate([d_reg, filler])
            wvs_reg = np.concatenate([wvs_reg, filler])
            rows_reg = np.concatenate([rows_reg, filler])  #
        extra_outputs["regularization"] = (d_reg, s_reg)
        extra_outputs["regularization_wvs"] = wvs_reg
        extra_outputs["regularization_rows"] = rows_reg


    extra_outputs["where_trace_finite"] = where_trace_finite

    return d, M, s, extra_outputs


# ----------------------------------------------------------------------------------------------------------------------
# Cache of the quantities that do not depend on the position or the RV of the companion (2026-12-22)
#
# At every grid point of an S/N map, the forward model used to evaluate, for each detector row near the position, the
# spline basis of the starlight, the KL modes and the star spectrum on the whole row, and to compute the distance to the
# position for every pixel of the detector. None of this depends on the position or the RV, only on the data object and
# on the forward model parameters. It is now computed once per detector row (or once per data object for the sky index
# of the pixels) and kept in memory within the process, for the following grid points. The forward model outputs (d, M,
# s, priors) are identical to the last bit: the cached values come from the same function calls as before, on the same
# inputs. (Ideas from breads_fast, D. Mawet, 2026-12: compute the spline basis, the star spectrum and the KL modes once
# per pixel rather than once per grid point, and find the pixels with a coarse grid on the sky.)
#
# Keys, so that a cached value is never used for other inputs:
#   - the cache belongs to one data object (weak reference); another data object resets it;
#   - per-row values are stored with a copy of the wavelengths of the row, which is compared to the current row at each
#     use (exact comparison), and with the spline basis (type, basis, degree and nodes, by value), the KL interpolators
#     or the star interpolator (by identity; the cache holds a reference to them so that their ids are not reused);
#   - the sky index of the pixels is stored with a fingerprint of the coordinate arrays (exact integer sums of their bit
#     patterns along each axis), recomputed at each call, so that a change of the coordinates rebuilds it.
# The star spectrum is only cached for scipy interp1d interpolators, whose values at each wavelength do not depend on
# the other wavelengths of the call (any other star_func is called on the selected pixels, as before).
# The memory of the per-row values is bounded (least recently used rows are dropped): _ROW_CACHE_MAX_BYTES.

_ROW_CACHE_MAX_BYTES = 256 * 1024 ** 2


class _SkyIndex:
    """Pixels of the detector sorted by cells of a coarse grid on the sky (x, y coordinates of the data object), to find
    the pixels that can be within a given distance of a position without computing the distance for every pixel."""

    def __init__(self, x, y):
        self.ny, self.nx = x.shape
        finite = np.flatnonzero(np.isfinite(x) & np.isfinite(y))  # pixels with NaN coordinates are never selected
        xf, yf = x.ravel()[finite].astype(np.float64), y.ravel()[finite].astype(np.float64)
        self.empty = finite.size == 0
        if self.empty:
            return
        self.x0, self.y0 = np.min(xf), np.min(yf)
        extent = max(np.max(xf) - self.x0, np.max(yf) - self.y0)
        self.cell = extent / 128 if extent > 0 else 1.0
        self.ncx = int(np.floor((np.max(xf) - self.x0) / self.cell)) + 1
        self.ncy = int(np.floor((np.max(yf) - self.y0) / self.cell)) + 1
        ix = np.clip(np.floor((xf - self.x0) / self.cell).astype(np.int64), 0, self.ncx - 1)
        iy = np.clip(np.floor((yf - self.y0) / self.cell).astype(np.int64), 0, self.ncy - 1)
        cell_id = iy * self.ncx + ix
        order = np.argsort(cell_id, kind="stable")
        self.pixels = finite[order]
        self.starts = np.searchsorted(cell_id[order], np.arange(self.ncx * self.ncy + 1))

    def pixels_near(self, cx, cy, radius):
        """Flat indices (not sorted) of a superset of the pixels whose distance to (cx, cy) is below radius: all the
        pixels of the grid cells that overlap the square of half-side radius around the position, plus one cell of
        margin on each side (for the rounding errors)."""
        if self.empty or not (np.isfinite(cx) and np.isfinite(cy) and np.isfinite(radius)):
            return np.zeros(0, dtype=np.intp)
        ix_lo = int(np.floor((cx - radius - self.x0) / self.cell)) - 1
        ix_hi = int(np.floor((cx + radius - self.x0) / self.cell)) + 1
        iy_lo = int(np.floor((cy - radius - self.y0) / self.cell)) - 1
        iy_hi = int(np.floor((cy + radius - self.y0) / self.cell)) + 1
        ix_lo, ix_hi = max(ix_lo, 0), min(ix_hi, self.ncx - 1)
        iy_lo, iy_hi = max(iy_lo, 0), min(iy_hi, self.ncy - 1)
        if ix_lo > ix_hi or iy_lo > iy_hi:
            return np.zeros(0, dtype=np.intp)
        pieces = [self.pixels[self.starts[iy * self.ncx + ix_lo]:self.starts[iy * self.ncx + ix_hi + 1]]
                  for iy in range(iy_lo, iy_hi + 1)]
        return np.concatenate(pieces)


def _array_fingerprint(a):
    """Identity and content fingerprint of an array: exact integer sums (modulo 2**64) of its bit patterns along each
    axis. Any change of a value changes it, except changes that keep all the row and column sums of the bit patterns."""
    a = np.ascontiguousarray(a)
    bits = a.view(np.dtype(f"u{a.dtype.itemsize}")) if a.dtype.itemsize in (1, 2, 4, 8) else None
    if bits is None or a.ndim != 2:
        return (id(a), a.shape, a.dtype.str, a.tobytes())
    bits = bits.astype(np.uint64, copy=False)
    return (a.shape, a.dtype.str, bits.sum(axis=0).tobytes(), bits.sum(axis=1).tobytes())


class _FMCache:
    """Per-process cache of hc_atmgrid_splinefm_jwst_ifu_cal for one data object (see the comment above)."""

    def __init__(self):
        self.owner = None  # weak reference to the data object
        self.sky = None
        self.sky_fingerprint = None
        self.rows = OrderedDict()  # key -> (copy of the row wavelengths, finite column map, values, references)
        self.nbytes = 0

    def bind(self, cubeobj):
        """Use the cache for this data object (reset it if it was used for another one). False if not possible."""
        if self.owner is not None and self.owner() is cubeobj:
            return True
        self.__init__()
        try:
            self.owner = weakref.ref(cubeobj)
        except TypeError:
            return False
        return True

    def sky_index(self, x, y):
        fingerprint = (_array_fingerprint(x), _array_fingerprint(y))
        if self.sky is None or self.sky_fingerprint != fingerprint:
            self.sky = _SkyIndex(x, y)
            self.sky_fingerprint = fingerprint
        return self.sky

    def row_values(self, key, references, wvs, row, func):
        """func(wvs[row, :]) restricted to the columns with a finite wavelength, from the cache if possible.
        Returns (col_map, values): values[col_map[c]] is func(wvs[row, :])[c] for a column c with a finite wavelength
        (col_map[c] = -1 otherwise)."""
        wv_row = wvs[row, :]
        full_key = key + (row,)
        entry = self.rows.get(full_key)
        if entry is not None and np.array_equal(entry[0], wv_row, equal_nan=True):
            self.rows.move_to_end(full_key)
            return entry[1], entry[2]
        values_full = np.asarray(func(wv_row))
        finite_cols = np.flatnonzero(np.isfinite(wv_row))
        col_map = np.full(wv_row.shape[0], -1, dtype=np.int32)
        col_map[finite_cols] = np.arange(finite_cols.size)
        values = _compress_rows(np.ascontiguousarray(values_full[finite_cols]))
        if entry is not None:
            self.nbytes -= _entry_nbytes(entry)
            del self.rows[full_key]
        entry = (np.array(wv_row, copy=True), col_map, values, references)
        self.rows[full_key] = entry
        self.nbytes += _entry_nbytes(entry)
        while self.nbytes > _ROW_CACHE_MAX_BYTES and len(self.rows) > 1:
            _, old = self.rows.popitem(last=False)
            self.nbytes -= _entry_nbytes(old)
        return col_map, values


_FM_CACHE = _FMCache()


class _WindowRows:
    """A 2d array (pixels x columns) whose non-zero values are, for each pixel, within a window of W consecutive
    columns (e.g. a local spline basis: 4 non-zero columns per pixel for Catmull-Rom or cubic B-splines, instead of all
    the nodes): stores the first column of each window and the W values. Rebuilt exactly by expand()."""

    def __init__(self, first, window, n_cols):
        self.first, self.window, self.n_cols = first, window, n_cols
        self.nbytes = first.nbytes + window.nbytes

    def expand(self, positions):
        """Dense rows positions (a new array)."""
        out = np.zeros((positions.size, self.n_cols), dtype=self.window.dtype)
        width = self.window.shape[1]
        out[np.arange(positions.size)[:, None], self.first[positions][:, None] + np.arange(width)] = \
            self.window[positions]
        return out


def _compress_rows(values):
    """values (pixels x columns) as a _WindowRows if its non-zero values fit in windows of at most half the columns and
    if the dense array is rebuilt from it to the last bit (zeros included), otherwise values itself."""
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 4:
        return values
    n_pix, n_cols = values.shape
    nonzero = values != 0
    any_nonzero = np.any(nonzero, axis=1)
    first = np.where(any_nonzero, np.argmax(nonzero, axis=1), 0)
    last = np.where(any_nonzero, n_cols - 1 - np.argmax(nonzero[:, ::-1], axis=1), 0)
    width = int(np.max(last - first)) + 1
    if width > n_cols // 2:
        return values
    first = np.minimum(first, n_cols - width).astype(np.int32)
    window = values[np.arange(n_pix)[:, None], first[:, None] + np.arange(width)]
    compressed = _WindowRows(first, np.ascontiguousarray(window), n_cols)
    rebuilt = compressed.expand(np.arange(n_pix))
    if not np.array_equal(rebuilt.view(np.uint8), values.view(np.uint8)):  # bit for bit (e.g. a -0.0 would differ)
        return values
    return compressed


def _entry_nbytes(entry):
    """Memory of a cache entry (row wavelengths, column map, values)."""
    return entry[0].nbytes + entry[1].nbytes + entry[2].nbytes


def _spline_key(spline):
    """Key of a Spline1D for its model matrix (get_spline_model): type, basis, degree and nodes, by value."""
    nodes = tuple(np.asarray(n, dtype=float).tobytes() for n in spline.nodes_list)
    return ("spline", type(spline).__qualname__, spline.basis, spline.degree, spline.is_segmented, nodes)


def _gather_row_values(col_map, values, cols):
    """values of the columns cols of a row from _FMCache.row_values, or None if one of them is not cached (wavelength
    not finite: the caller then evaluates the row directly)."""
    positions = col_map[cols]
    if np.any(positions < 0):
        return None
    if isinstance(values, _WindowRows):
        return values.expand(positions)
    return values[positions]


def _assemble_csr(row_pieces, comp_model, Nd, N_cols, Nrows, N_nodes, N_KL):
    """CSR model matrix from the values of each detector row, built directly. The pixels are sorted by detector row and
    the columns of a pixel are already in increasing order (planet, spline of its row, KL modes of its row), so the CSR
    arrays are concatenations: the result is the canonical CSR matrix (sorted indices, explicit zeros kept until
    eliminate_zeros), identical to the one built from the (row, column, value) triplets by scipy, without its sort."""
    covered = sum(piece[0].size for piece in row_pieces)
    contiguous = all(np.array_equal(piece[0], np.arange(piece[0][0], piece[0][0] + piece[0].size))
                     for piece in row_pieces)
    ordered = all(a[0][-1] < b[0][0] for a, b in zip(row_pieces[:-1], row_pieces[1:]))
    if covered == Nd and contiguous and ordered and (len(row_pieces) == 0 or row_pieces[0][0][0] == 0):
        data_pieces, index_pieces, nnz_pieces = [], [], []
        for pixels, _k, values, KL_block in row_pieces:
            n_cols_row = 1 + N_nodes + (N_KL if KL_block is not None else 0)
            block = np.empty((pixels.size, n_cols_row), dtype=np.result_type(comp_model, values))
            block[:, 0] = comp_model[pixels]
            block[:, 1:1 + N_nodes] = values
            cols = [np.zeros(1, dtype=np.intp), 1 + _k * N_nodes + np.arange(N_nodes)]
            if KL_block is not None:
                block[:, 1 + N_nodes:] = KL_block
                cols.append(1 + Nrows * N_nodes + _k * N_KL + np.arange(N_KL))
            data_pieces.append(block.ravel())
            index_pieces.append(np.tile(np.concatenate(cols), pixels.size))
            nnz_pieces.append(np.full(pixels.size, n_cols_row, dtype=np.intp))
        if len(row_pieces) == 0:
            data, indices, nnz = np.zeros(0, dtype=comp_model.dtype), np.zeros(0, dtype=np.intp), np.zeros(0, np.intp)
        else:
            data, indices, nnz = np.concatenate(data_pieces), np.concatenate(index_pieces), np.concatenate(nnz_pieces)
        indptr = np.concatenate([[0], np.cumsum(nnz)])
        return sparse.csr_matrix((data, indices, indptr), shape=(Nd, N_cols))
    # general case (not expected): from the (row, column, value) triplets
    block_rows, block_cols, block_vals = [], [], []
    for pixels, _k, values, KL_block in row_pieces:
        block_rows.append(np.repeat(pixels, N_nodes))
        block_cols.append(np.tile(1 + _k * N_nodes + np.arange(N_nodes), pixels.size))
        block_vals.append(values.ravel())
        if KL_block is not None:
            block_rows.append(np.repeat(pixels, N_KL))
            block_cols.append(np.tile(1 + Nrows * N_nodes + _k * N_KL + np.arange(N_KL), pixels.size))
            block_vals.append(KL_block.ravel())
    block_rows.append(np.arange(Nd))
    block_cols.append(np.zeros(Nd, dtype=int))
    block_vals.append(comp_model)
    return sparse.csr_matrix((np.concatenate(block_vals), (np.concatenate(block_rows), np.concatenate(block_cols))),
                             shape=(Nd, N_cols))


def _create_nodes(cubeobj, nodes):
    """
    Manage all the different cases to define the spline (int, list of nodes, list of lists, or Spline1D).
    Returns the Spline1D object and its number of linear parameters (= number of nodes for the cardinal basis only).
    """
    if not isinstance(nodes, (Spline1D, int, np.integer, list, np.ndarray)):
        raise ValueError("Unknown format for nodes.")
    spline = Spline1D.coerce(nodes, wavelengths=cubeobj.wavelengths)
    return spline, spline.n_params


def hc_atmgrid_splinefm_jwst_ifu_cal(nonlin_paras, cubeobj,
             atm_grid=None, atm_grid_wvs=None, star_func=None, radius_as=0.2, nodes=20,
             badpixfraction=0.75, fix_parameters=None, Nrows_max=200, detec_KLs=None, wvs_KLs_f=None,
             regularization=None, reg_mean_map=None, reg_std_map=None, stellar_features0=None, use_stpsf=True,
             fix_fitting_region_around_xy=None, local_selection=True, sparse_output=True, use_cache=True):
    """
    The model matrix M is a scipy sparse matrix (CSR; fitfm supports it), built directly, and the planet and star
    spectra are evaluated only on the pixels near the position (within 3 x radius_as, in the selected detector rows):
    same results as the former dense version (up to round-off), several times faster, and it scales with the number of
    processes (the dense M, ~0.5% non-zero, made each fit allocate ~1 GB; user, 2026-12-22). MIRI data and detec_KLs
    use the dense version (_hc_atmgrid_splinefm_jwst_ifu_cal_dense). sparse_output=False returns M as a dense array;
    local_selection=False evaluates the spectra on the whole detector.
    use_cache=True (default, with local_selection=True): the quantities that do not depend on the position or the RV
    (spline basis, KL modes and star spectrum of each detector row, sky index of the pixels) are computed once and kept
    within the process for the following calls, see _FMCache. Same outputs to the last bit; use_cache=False computes
    everything at each call.
    For high-contrast companions (planet + speckles).
    Function to create the model matrix M ([Planet spectrum, Star spectrum * M_spline]), the input data 1d vector d and the noise 1d vector.
    Regularization matrix can be added to the model M with the reg_mean_map and reg_std_map parameters.
    PCA can be added as well with the detec_KLs and wvs_KLs_f parameters.
    Args:
        nonlin_paras: list
            Non-linear parameters of the model, which are first the parameters defining the atmopsheric grid
            (atm_grid). The following parameters are the spin (vsini), the radial velocity, and the position (if loc is
            not defined) of the planet in the FOV.
                [atm paras ....,vsini,rv,y,x] for 3d cubes (e.g. OSIRIS)
                [atm paras ....,vsini,rv,y] for 2d (e.g. KPIC, y being fiber)
                [atm paras ....,vsini,rv] for 1d spectra
        cubeobj: Must inherit breads.instruments.jwst_IFUs
            Calibrated data object.
        atm_grid: Planet atmospheric model grid as a scipy.interpolate.RegularGridInterpolator object.
            Make sure the wavelength coverage of the grid is just right and not too big as it will slow down the spin broadening.
        atm_grid_wvs: 1d array
            Wavelength sampling on which atm_grid is defined. Wavelength needs to be uniformly sampled.
        star_func: scipy.interpolate._interpolate.interp1d object (only tested with this interpolator object so far)
            Interpolator object to model the stellar spectrum by continuum normalization to fit the speckle noise in each trace of the detector.
        radius_as: float (default is 0.2 arcsec)
            Each pixel with coordinates that are within radius_as of the assumed companion location will be
            included in the fit. Must be expressed in arcsecond.
        nodes: int, list of int, list of list, or Spline1D
            If int, number of nodes equally distributed. If list, custom locations of nodes [x1,x2,..].
            A plain int/list/array defines a cardinal spline basis. Use a breads.jwst_tools.spline1d.Spline1D to
            choose the spline basis (e.g. B-splines), in which case the number of linear parameters per row is
            Spline1D.n_params (not the number of nodes).
            To model discontinous functions, use a list of list [[x1,...],[xn,...]] TODO not sure I get this.
            Expressed in pixel coordinates.
        badpixfraction: float
            Max fraction of bad pixels in data. if above the threshold it returns all empty numpy arrays for M, d and s matrix.
        fix_parameters: List.
            Use to fix the value of some non-linear parameters. The values equal to None are being fitted for,
            other elements will be fixed to the value specified.
        Nrows_max: int (default is 200)
            Maximum number of rows to modelize simultaneously. Basically, if radius_as is too large compare to lambda/D, too many traces would be fitted simultaneously.
            This parameters assures that the matrix dimensions won't be too large.
        detec_KLs: None
        wvs_KLs_f: None
        regularization: str "user" or None.
            If set to "user", the values in reg_mean_map and reg_std_map are used to regularized the model fitting incorporating the regularization in the matrices d,M and s.
        reg_mean_map: 2d array (Nrows, Ncolumns)
            regularization 2d map of the signal. It helps regularize the sub-splines around those mean values.
        reg_std_map: 2d array (Nrows, Ncolumns)
            regularization 2d map of the noise. It helps regularize the sub-splines in those standard deviation intervals.

    Returns:
        d: Data as a 1d vector with bad pixels removed (no nans)
        M: Linear model as a matrix of shape (Nd,Np) with bad pixels removed (no nans). Nd is the size of the data
            vector and Np is the number of linear parameters (1 + Nrows*N_spline_params + KLs).
        s: Noise vector (standard deviation) as a 1d vector matching d.
    """
    if detec_KLs is not None or cubeobj.ifu_name == 'miri':
        return _hc_atmgrid_splinefm_jwst_ifu_cal_dense(nonlin_paras, cubeobj, atm_grid=atm_grid,
                                                       atm_grid_wvs=atm_grid_wvs, star_func=star_func,
                                                       radius_as=radius_as, nodes=nodes, badpixfraction=badpixfraction,
                                                       fix_parameters=fix_parameters, Nrows_max=Nrows_max,
                                                       detec_KLs=detec_KLs, wvs_KLs_f=wvs_KLs_f,
                                                       regularization=regularization, reg_mean_map=reg_mean_map,
                                                       reg_std_map=reg_std_map, stellar_features0=stellar_features0,
                                                       use_stpsf=use_stpsf,
                                                       fix_fitting_region_around_xy=fix_fitting_region_around_xy)
    extra_outputs = {}
    if fix_parameters is not None:
        _nonlin_paras = np.array(fix_parameters)
        _nonlin_paras[np.where(np.array(fix_parameters) == None)] = nonlin_paras
    else:
        _nonlin_paras = nonlin_paras

    Natmparas = len(atm_grid.values.shape) - 1
    atm_paras = [p for p in _nonlin_paras[0:Natmparas]]
    other_nonlin_paras = _nonlin_paras[Natmparas::]

    data = cubeobj.data
    ny, nx = data.shape
    noise = cubeobj.noise
    bad_pixels = cubeobj.bad_pixels
    ra_array = cubeobj.x
    dec_array = cubeobj.y
    wvs = cubeobj.wavelengths
    pixarea_steradians = cubeobj.area2d

    vsini, rv = other_nonlin_paras[0:2]
    if vsini < 0:
        raise ValueError("vsini must be >= 0")
    comp_ddec_as, comp_dra_as = other_nonlin_paras[2], other_nonlin_paras[3]

    planet_model = atm_grid(atm_paras)[0]
    if cubeobj.breads_header["DATAUNIT"] != 'MJy/sr':
        raise TypeError("cubeobj.breads_header['DATAUNIT'] must be 'MJy/sr'")
    if np.all(planet_model == 0):
        raise ValueError("Something wrong in planet spectrum, all values are 0")
    if vsini != 0:
        spinbroad_model = pyasl.fastRotBroad(atm_grid_wvs, planet_model, 0.1, vsini)
    else:
        spinbroad_model = planet_model
    planet_f = interp1d(atm_grid_wvs, spinbroad_model, bounds_error=False, fill_value=np.nan)

    def get_comp_spec(wv):
        """Planet spectrum in MJy at the wavelengths wv (same computation as the original, on any subset)."""
        spec = planet_f(wv * (1 - (rv - cubeobj.bary_RV) / const.c.to('km/s').value)) * (u.W / u.m ** 2 / u.um)
        spec = spec * (wv * u.um) ** 2 / const.c
        return spec.to(u.MJy).value

    if fix_fitting_region_around_xy is None:
        center_x, center_y = comp_dra_as, comp_ddec_as
    else:
        center_x, center_y = fix_fitting_region_around_xy

    cache = _FM_CACHE if (use_cache and local_selection and _FM_CACHE.bind(cubeobj)) else None
    # The star spectrum is cached per detector row only for interp1d interpolators (values independent of the other
    # wavelengths of the call); the KL modes and the spline basis are always evaluated on whole rows, as before.
    cache_star = cache is not None and isinstance(star_func, interp1d)
    star_c = None
    if cache is not None:
        # Same selection as below, with the distance computed only for the pixels of the sky cells near the position
        # (a superset of the pixels within 3 x radius_as); the selected pixels and their order are the same.
        near = cache.sky_index(ra_array, dec_array).pixels_near(center_x, center_y, max(radius_as, 3 * radius_as))
        dist_near = np.sqrt((ra_array.ravel()[near] - center_x) ** 2 + (dec_array.ravel()[near] - center_y) ** 2)
        rows_near = near // nx
        mask_vec = np.bincount(rows_near[dist_near < radius_as], minlength=ny) >= 50
        rows_ids = np.where(mask_vec)[0]
        candidate_flat = np.sort(near[(dist_near < 3 * radius_as) & mask_vec[rows_near]])
        candidate = (candidate_flat // nx, candidate_flat % nx)
        N_candidates = candidate_flat.size
        if cache_star:
            # star spectrum of the candidate pixels from the per-row cache (rows are contiguous in candidate)
            row_bounds = np.searchsorted(candidate[0], np.concatenate([rows_ids, [ny]]))
            star_pieces = []
            for _k, row in enumerate(rows_ids):
                cols = candidate[1][row_bounds[_k]:row_bounds[_k + 1]]
                col_map, values = cache.row_values(("star", id(star_func)), star_func, wvs, row, star_func)
                gathered = _gather_row_values(col_map, values, cols)
                star_pieces.append(gathered if gathered is not None else star_func(wvs[row, cols]))
            if len(star_pieces) > 0:
                star_c = np.concatenate(star_pieces)
    else:
        dist2comp_as = np.sqrt((ra_array - center_x) ** 2 + (dec_array - center_y) ** 2)
        mask_comp = dist2comp_as < radius_as
        larger_mask_comp = dist2comp_as < 3 * radius_as
        mask_vec = np.nansum(mask_comp, axis=1) >= 50
        rows_ids = np.where(mask_vec)[0]
        new_mask = np.tile(mask_vec[:, None], (1, nx))
        N_candidates = int(np.sum(new_mask * larger_mask_comp))
        if local_selection:
            candidate = np.where(new_mask & larger_mask_comp)

    if local_selection:
        # Change 1: candidate pixels first (cheap geometric selection), then the finite checks and the spectra on them
        wv_c = wvs[candidate]
        comp_spec_c = get_comp_spec(wv_c)
        if star_c is None:
            star_c = star_func(wv_c)
        keep = (np.isfinite(data[candidate]) & np.isfinite(noise[candidate]) & np.isfinite(bad_pixels[candidate])
                & np.isfinite(comp_spec_c) & np.isfinite(star_c) & (noise[candidate] != 0))
        where_trace_finite = (candidate[0][keep], candidate[1][keep])
        comp_spec = comp_spec_c[keep]
        star_w = star_c[keep]
    else:
        comp_spec_full = get_comp_spec(wvs)
        finite_mask = (np.isfinite(data) & np.isfinite(noise) & np.isfinite(bad_pixels)
                       & np.isfinite(comp_spec_full) & np.isfinite(star_func(wvs)))
        where_trace_finite = np.where(finite_mask & new_mask & larger_mask_comp & (noise != 0))
        comp_spec = comp_spec_full[where_trace_finite]
        star_w = None

    Nrows = np.size(rows_ids)
    Nd = np.size(where_trace_finite[0])
    if Nrows > Nrows_max:
        raise Exception("Too many rows")

    d = data[where_trace_finite]
    s = noise[where_trace_finite]
    w = wvs[where_trace_finite]
    x = ra_array[where_trace_finite]
    y = dec_array[where_trace_finite]
    extra_outputs["wvs"] = w
    extra_outputs["ras"] = x
    extra_outputs["decs"] = y
    extra_outputs["rows"] = where_trace_finite[0]

    spline, N_nodes = _create_nodes(cubeobj, nodes)
    N_linpara = 1
    if np.size(where_trace_finite[0]) <= (1 - badpixfraction) * N_candidates:
        print(f"WARNING: Too many bad pixels in the tested window dra={comp_dra_as} arcsec, ddec={comp_ddec_as} arcsec")
        return np.array([]), np.array([]).reshape(0, N_linpara), np.array([]), extra_outputs

    if regularization == "user":
        d_reg_speckles = np.full((Nrows, N_nodes), np.nan)
        s_reg_speckles = np.full((Nrows, N_nodes), np.nan)
        wvs_reg_speckles = np.full((Nrows, N_nodes), np.nan)
        rows_reg_speckles = np.tile(rows_ids[:, None], (1, N_nodes))
    N_KL = len(wvs_KLs_f) if wvs_KLs_f is not None else 0
    N_KL_tot = N_KL

    # star_func(w) is star_c[keep] (same values: star_func was called on these wavelengths, or taken from the per-row
    # cache only for interp1d interpolators, whose values do not depend on the other wavelengths of the call)
    star_w_values = star_w if (cache_star and star_w is not None) else star_func(w)
    if stellar_features0 is None:
        stellar_features = star_w_values
    else:
        stellar_features = stellar_features0[where_trace_finite] * star_w_values

    # Change 2: blocks of values (one per detector row), assembled into a sparse matrix at the end.
    # Columns: 0 planet, 1 + k*N_nodes + j speckle spline of row k, 1 + Nrows*N_nodes + k*N_KL + l KL mode l of row k.
    # row_pieces: (data indices of the row's pixels, k, spline values, KL values or None)
    row_pieces = []
    if wvs_KLs_f is not None:
        max_val_KLs = [np.nanmax(np.abs(KL_f(np.linspace(np.nanmin(w), np.nanmax(w), 2000)))) for KL_f in wvs_KLs_f]
    if cache is not None:
        spline_key = _spline_key(spline)
        if wvs_KLs_f is not None:
            KL_key = ("KL",) + tuple(id(KL_f) for KL_f in wvs_KLs_f)
            KL_eval = lambda wv_row: np.stack([KL_f(wv_row) for KL_f in wvs_KLs_f], axis=1)
    for _k in range(Nrows):
        where_finite_and_in_row = np.where(where_trace_finite[0] == rows_ids[_k])[0]
        if np.size(where_finite_and_in_row) == 0:
            continue
        cols_in_row = where_trace_finite[1][where_finite_and_in_row]
        selec_M_spline = None
        if cache is not None:
            col_map, values = cache.row_values(spline_key, spline, wvs, rows_ids[_k], spline.get_spline_model)
            selec_M_spline = _gather_row_values(col_map, values, cols_in_row)  # a copy (fancy indexing)
        if selec_M_spline is None:
            M_spline = spline.get_spline_model(wvs[rows_ids[_k], :])
            selec_M_spline = M_spline[cols_in_row, :]
        selec_M_spline, removed_modes = spline.prune_modes(selec_M_spline, return_mask=True)
        values = selec_M_spline * stellar_features[where_finite_and_in_row, None]
        KL_block = None
        if regularization == "user" and reg_mean_map is not None and reg_std_map is not None:
            d_reg_speckles[_k, :] = reg_mean_map[rows_ids[_k], :]
            s_reg_speckles[_k, :] = reg_std_map[rows_ids[_k], :]
            wvs_reg_speckles[_k, :] = spline.param_positions
            d_reg_speckles[_k, removed_modes] = np.nan
            s_reg_speckles[_k, removed_modes] = np.nan
            wvs_reg_speckles[_k, removed_modes] = np.nan

        if wvs_KLs_f is not None and np.size(where_finite_and_in_row) > N_KL_tot:
            KL_block = np.zeros((where_finite_and_in_row.size, N_KL))
            KL_selec = None
            if cache is not None:
                # KL_f(wvs[row, :]) for all the KL modes, from the cache (same calls as below, stacked as columns)
                col_map, KL_values = cache.row_values(KL_key, tuple(wvs_KLs_f), wvs, rows_ids[_k], KL_eval)
                KL_selec = _gather_row_values(col_map, KL_values, cols_in_row)
            for KLid, KL_f in enumerate(wvs_KLs_f):
                max_val_KL = max_val_KLs[KLid]
                if KL_selec is not None:
                    selec_KL_vec = KL_selec[:, KLid]
                else:
                    selec_KL_vec = KL_f(wvs[rows_ids[_k], :])[cols_in_row]
                if not ((np.nanmax(np.abs(selec_KL_vec)) < 1e-2 * max_val_KL)
                        or (np.sum(selec_KL_vec > (1e-2 * max_val_KL)) <= N_KL_tot)):
                    KL_block[:, KLid] = selec_KL_vec
        row_pieces.append((where_finite_and_in_row, _k, values, KL_block))

    comp_model = cubeobj.webbpsf_interp((x - comp_dra_as) * cubeobj.breads_header['WBPSFWV0'] / w,
                                        (y - comp_ddec_as) * cubeobj.breads_header['WBPSFWV0'] / w)
    if use_stpsf:
        rescale_flux = np.nansum(pixarea_steradians[where_trace_finite] * comp_model) / np.nansum(comp_model)
        comp_model /= rescale_flux
    comp_model = comp_model * comp_spec / 1e12

    N_cols = 1 + Nrows * N_nodes + Nrows * N_KL
    M = _assemble_csr(row_pieces, comp_model, Nd, N_cols, Nrows, N_nodes, N_KL)
    M.eliminate_zeros()  # the dense original has exact zeros there too

    # Block structure of the linear parameters, for the block solver of breads.fit.fitfm (fit_arrow): the planet column
    # (-1) is non-zero on all the pixels, the spline and KL columns of the k-th selected detector row are non-zero only
    # on the pixels of that row (block k).
    column_blocks = np.full(N_cols, -1, dtype=np.intp)
    column_blocks[1:1 + Nrows * N_nodes] = np.repeat(np.arange(Nrows), N_nodes)
    column_blocks[1 + Nrows * N_nodes:] = np.repeat(np.arange(Nrows), N_KL)
    extra_outputs["column_blocks"] = column_blocks
    if not sparse_output:
        M = M.toarray()

    if regularization == "user":
        s_reg = np.concatenate([[np.nan], np.ravel(s_reg_speckles)])
        d_reg = np.concatenate([[np.nan], np.ravel(d_reg_speckles)])
        wvs_reg = np.concatenate([[np.nan], np.ravel(wvs_reg_speckles)])
        rows_reg = np.concatenate([[np.nan], np.ravel(rows_reg_speckles)])
        if wvs_KLs_f is not None:
            filler = np.full(Nrows * N_KL, np.nan)
            s_reg = np.concatenate([s_reg, filler])
            d_reg = np.concatenate([d_reg, filler])
            wvs_reg = np.concatenate([wvs_reg, filler])
            rows_reg = np.concatenate([rows_reg, filler])
        extra_outputs["regularization"] = (d_reg, s_reg)
        extra_outputs["regularization_wvs"] = wvs_reg
        extra_outputs["regularization_rows"] = rows_reg

    extra_outputs["where_trace_finite"] = where_trace_finite
    return d, M, s, extra_outputs
