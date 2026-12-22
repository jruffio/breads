from copy import copy
from warnings import warn

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import loggamma
from scipy.linalg import cho_factor, cho_solve, get_lapack_funcs
from scipy import sparse

__all__ =  ('fitfm', 'fit_arrow', 'fit_linear_sparse', 'log_prob', 'combined_log_prob', 'nlog_prob')


def fitfm(nonlin_paras, dataobj, fm_func, fm_paras, bounds=None, scale_noise=True, marginalize_noise_scaling=False,
          return_covariance=False, fast_unbounded_solve=True):
    """
    Fit a forward model (FM) to a data object (defined by an instrument class) returning probabilities and best fit linear parameters.

    Parameters
    ----------
        nonlin_paras : list
            [p1,p2,...] List of non-linear parameters such as rv, y, x. The meaning and number of non-linear parameters depends on the forward model defined.
        dataobj : Instrument
            A data object following the template of breads.instruments.instrument.Instrument to be analyzed.
        fm_func : function
            A forward model function. See breads.fm.template.template() for an example.
        fm_paras : dict
            Additional parameters for fm_func (other than non-linear parameters and dataobj)
        bounds : tuple of arrays, optional
            (Caution: the calculation of log prob is only theoretically accurate if no bounds are used.)
            Bounds on the linear parameters used in lsq_linear as a tuple of arrays (min_vals, maxvals).
            e.g. ([0,0,...], [np.inf,np.inf,...]). default no bounds.
            Each numpy array must have shape (N_linear_parameters,).
        scale_noise : bool, optional
            If true (default True), scale the noise by the reduced chi2 of the best fit. This is useful when the noise is not well estimated. Set to False if you want to use the original noise estimation.
        marginalize_noise_scaling : bool, optional
            If true (default False), marginalize the log probability with respect to the noise scaling factor with a Jeffreys prior. This is useful when the noise is not well estimated. Set to False if you want to use the original noise estimation.
            This only works when there is no regularization in the forward model.
            This also only affect the calculation of the log probability but not the best fit linear parameters and their uncertainties.
        return_covariance : bool, optional
            If true (default False), also return the full covariance matrix of the linear parameters (see below).
        fast_unbounded_solve : bool, optional
            If true (default True) and the linear parameters have no finite bounds, solve the least squares problem from
            the normal equations with a Cholesky factorization of M^T M (reused for the covariance and its log
            determinant) instead of lsq_linear, with or without regularization. This is mathematically equivalent and
            much faster for large model matrices; results differ at the round-off level. It falls back to lsq_linear
            if M^T M is not positive definite or is badly conditioned (see _cholesky_normal_equations). Bounded fits
            always use lsq_linear. The model matrix returned by fm_func can be a scipy sparse matrix (e.g. the 3D
            B-spline design matrices): it is then kept sparse in the fast path, and converted to a dense array if
            lsq_linear has to be used.
            Block solver: if the forward model returns extra_outputs["column_blocks"] (see fit_arrow), the fit has no
            finite bounds, marginalize_noise_scaling and return_covariance are False, the normal equations are solved
            by blocks with fit_arrow (same formulas, much faster for many small blocks). When fit_arrow cannot
            reproduce this function safely (a block not positive definite, marginal conditioning, unexpected
            structure, any error), the point is fitted by the code below as before. get_fit_arrow_stats() counts both.

    Returns
    -------
        log_prob : float
            Probability of the model marginalized over linear parameters.
            Caution: if the size of the data vector (N_data) varies for different non-linear parameters (e.g., different positions with different edges and bad pixels), the log probability values are not directly comparable and should only be used to compute delta log probabilities.
            To properly use log_prob, one should ensure that the data vector does not change when exploring the non-linear parameters. This is needed to compute RVs or astrometry for example.
        s2 : float
            This is the reduced chi2 of the best fit; i.e., the square of the noise scaling factor.
            The noise scaling factor being the standard deviation of the normalized residuals (normalized by the data noise standard deviation).
            While this value is always returned, it is only applied to the computation of linparas_err and/or log_prob if scale_noise is True.
        linparas : np.ndarray
            Best fit linear parameters
        linparas_err : np.ndarray
            Uncertainties of best fit linear parameters
        linparas_cov : np.ndarray (N_linear_parameters x N_linear_parameters)
            Only if return_covariance is True. Covariance matrix of the linear parameters, whose diagonal is
            linparas_err**2. Rows and columns of the invalid parameters (NaN in linparas) are NaN.
    """
    fm_out = fm_func(nonlin_paras, dataobj, **fm_paras)

    #Check the forward model matrices
    # "no_reg" stands for matrices and vector "without the regularization part" as the forward model can optionally include regularization vectors and matrices as well.
    if len(fm_out) == 3:
        d_no_reg, M_no_reg, s_no_reg = fm_out
    elif len(fm_out) == 4:
        d_no_reg, M_no_reg, s_no_reg, extra_outputs = fm_out
        # extra_outputs can include a regularization prescription for example.
    else:
        raise ValueError(f"Unrecognized number of matrices for forward model, the number of outputs for {fm_func.__name__} is expected to be 3 or 4 but {len(fm_out)} were given.")

    N_linpara = M_no_reg.shape[1]
    N_data = np.size(d_no_reg)
    is_sparse = sparse.issparse(M_no_reg)
    if is_sparse and not (fast_unbounded_solve and (bounds is None or _bounds_are_infinite(bounds))):
        M_no_reg, is_sparse = M_no_reg.toarray(), False

    if N_data == 0:
        # Nothing can be fitted
        return _invalid_outputs(N_linpara, return_covariance)

    # Block solver (fit_arrow) when the forward model describes the block structure of its linear parameters
    if (len(fm_out) == 4 and "column_blocks" in extra_outputs and fast_unbounded_solve and not return_covariance
            and not marginalize_noise_scaling and (bounds is None or _bounds_are_infinite(bounds))):
        d_reg_arrow, s_reg_arrow = extra_outputs.get("regularization", (None, None))
        try:
            out = fit_arrow(d_no_reg, M_no_reg, s_no_reg, extra_outputs["column_blocks"], d_reg=d_reg_arrow,
                            s_reg=s_reg_arrow, scale_noise=scale_noise)
            _FIT_ARROW_STATS["arrow"] += 1
            return out
        except ArrowFallback as e:
            reason = str(e)
        except Exception as e:  # any unexpected error: the point is fitted below, as before
            reason = f"error {type(e).__name__}: {e}"
        _FIT_ARROW_STATS["fallback"] += 1
        _FIT_ARROW_STATS["reasons"][reason] = _FIT_ARROW_STATS["reasons"].get(reason, 0) + 1

    # Initializing the boundaries for least-square fit
    if bounds is None:
        _bounds = ([-np.inf]*N_linpara, [np.inf]*N_linpara)
    else:
        _bounds = (copy(bounds[0]), copy(bounds[1]))
        if any(np.any(np.isfinite(arr)) for arr in _bounds): #check if there is finite boundaries
            warning_text = "The calculation of log prob is only theoretically accurate if no finite bounds are used..."
            warn(warning_text)

    # Will reject the column(s) full of 0 of the model matrix M (without regularization)
    if is_sparse:
        M_no_reg = sparse.csr_matrix(M_no_reg)
        abs_col_sums = np.asarray(abs(M_no_reg).T @ (1 / s_no_reg)).ravel()
    else:
        abs_col_sums = _abs_normalized_column_sums(M_no_reg, s_no_reg)
    validpara = np.where(~np.isclose(abs_col_sums, 0, atol=1e-10))

    # if len(fm_out) == 4 and "N_planet_linparas" in extra_outputs.keys():
    #     N_planet_paras = extra_outputs["N_planet_linparas"]
    # else:
    #     N_planet_paras = 1
    # if np.min(validpara[0]) >= N_planet_paras:
    #     # the first linear parameters are invalid which means that the companion cannot be fitted
    #     # Hence, we return nan for the best fit linear parameters and -inf for their probability
    #     warning_text = "Companion cannot be fitted, returning nan arrays"
    #     warn(warning_text)
    #     return _invalid_outputs(N_linpara, return_covariance)

    M_no_reg = M_no_reg[:, validpara[0]]  # Filtering the column(s) full of 0
    _bounds = (np.array(_bounds[0])[validpara[0]], np.array(_bounds[1])[validpara[0]]) #Selecting the bounds for the valid parameters

    d_no_reg = d_no_reg / s_no_reg #Normalizing the data by the data standard deviation
    # Normalizing the M_ij by the data standard deviation s_i. M_no_reg is a copy (fancy indexing above), so this is done
    # in place when the dtype allows it, to avoid another full-size copy of the model matrix.
    if is_sparse:
        M_no_reg = sparse.csr_matrix(M_no_reg, dtype=np.result_type(M_no_reg.dtype, s_no_reg.dtype))
        M_no_reg.data /= np.repeat(s_no_reg, np.diff(M_no_reg.indptr))  # each row divided by its noise
    elif np.result_type(M_no_reg.dtype, s_no_reg.dtype) == M_no_reg.dtype:
        M_no_reg /= s_no_reg[:, None]
    else:
        M_no_reg = M_no_reg / s_no_reg[:, None]

    # check if regularization is used in the forward model by checking the extra outputs of the forward model
    if len(fm_out) == 4 and "regularization" in extra_outputs.keys():
        d_reg, s_reg = extra_outputs["regularization"]
        if np.sum(~np.isnan(d_reg)) == 0 or np.sum(~np.isnan(s_reg)) == 0:
            # No regularization used in this case
            is_regularized = False
        else:
            is_regularized = True
            if marginalize_noise_scaling:
                raise Exception("The maths for the marginalization of the noise scaling factor is not compatible with the regularization. Set marginalize_noise_scaling = False")
    else:
        is_regularized = False

    # Rescaling of the linear parameters (purely numerical, the maths is unchanged).
    # The columns of the model matrix can have very different scales (different units for the planet flux, the
    # spline and the KL coefficients, or barely sampled basis functions), which makes the matrices below badly
    # conditioned. Each linear parameter phi_j is therefore replaced by phi'_j = c_j * phi_j, where c_j is the norm of
    # the j-th column of the full (whitened) least-squares matrix, i.e. data rows plus its regularization row if any:
    #     c_j^2 = ||M_j / s||^2 + 1 / s_reg_j^2
    # (c_j^-1 is the uncertainty of phi_j if it were fitted alone). The rescaled columns then all have unit norm.
    # Any positive c gives the same results; everything that depends on the linear parameters is transformed:
    #   - bounds and regularization priors (mean and width) on phi are multiplied by c,
    #   - the best fit values and uncertainties are divided by c at the end,
    #   - the log-determinants are corrected so that log_prob is the same as without rescaling:
    #     covphi' = C covphi C with C = diag(c), so log|covphi| = log|covphi'| - 2 sum(log c);
    #     and the regularization widths enter logdet_Sigma, so it is corrected by -2 sum(log c) over regularized paras.
    if is_sparse:
        _para_scale2 = np.asarray(M_no_reg.multiply(M_no_reg).sum(axis=0)).ravel()
    else:
        _para_scale2 = np.nansum(M_no_reg ** 2, axis=0)
    if is_regularized:
        _s_reg_valid = np.asarray(extra_outputs["regularization"][1], dtype=float)[validpara]
        _has_prior = np.isfinite(_s_reg_valid) & (_s_reg_valid != 0)
        _para_scale2[_has_prior] += 1.0 / _s_reg_valid[_has_prior] ** 2
    _para_scale = np.sqrt(_para_scale2)
    _para_scale[~(np.isfinite(_para_scale) & (_para_scale > 0))] = 1.0
    if is_sparse:
        M_no_reg.data /= _para_scale[M_no_reg.indices]
    elif np.result_type(M_no_reg.dtype, _para_scale.dtype) == M_no_reg.dtype:
        M_no_reg /= _para_scale[None, :]  # in place, M_no_reg is already a copy
    else:
        M_no_reg = M_no_reg / _para_scale[None, :]
    _bounds = (_bounds[0] * _para_scale, _bounds[1] * _para_scale)
    logdet_para_scale = 2 * np.sum(np.log(_para_scale))  # = log|C|^2, correction of the log-determinants
    N_fit_paras = M_no_reg.shape[1]  # number of fitted linear parameters (columns of M, with or without regularization)

    if not is_regularized: # No regularization used in this case
        M = M_no_reg
        d = d_no_reg
        s = s_no_reg

        logdet_Sigma = np.sum(2 * np.log(s))

        # Fast path: without bounds, the solution, its covariance and the log determinant all follow from a single
        # Cholesky factorization of MTM (None if MTM is not positive definite or badly conditioned).
        fast_fit = None
        if fast_unbounded_solve and _bounds_are_infinite(_bounds):
            MTM = _symmetric_gram(M)
            fast_fit = _cholesky_normal_equations(MTM, _matvec(M.T, d))
        if fast_fit is not None:
            c_and_lower, paras = fast_fit
            _, residuals, chi2, rchi2, noise_scaling = _residual_stats(M, d, paras, N_data=None)
            if not scale_noise:
                noise_scaling = 1.0
            covphi0 = cho_solve(c_and_lower, np.eye(MTM.shape[0]))
            # MTM = C^-1 MTM_orig C^-1, so log|MTM_orig| = log|MTM| + 2 sum(log c)
            logdet_icovphi0 = 2 * np.sum(np.log(np.diag(c_and_lower[0]))) + logdet_para_scale
        else:
            if is_sparse:
                M = M.toarray()
            paras, _, residuals, chi2, rchi2, noise_scaling = _get_lsq_fit(M, d, _bounds, N_data=None)
            if not scale_noise:
                noise_scaling = 1.0

            # Section to compute error bars of linear parameters
            MTM = np.dot(M.T, M)
            # error catching is because the matrix inversion can fail and we don't want this to crash the entire process when computing an SNR map for example.
            try:
                covphi0 = np.linalg.inv(MTM)
                slogdet_icovphi0 = np.linalg.slogdet(MTM)
                # MTM = C^-1 MTM_orig C^-1, so log|MTM_orig| = log|MTM| + 2 sum(log c)
                logdet_icovphi0 = slogdet_icovphi0[1] + logdet_para_scale
            except Exception as e:
                # only printing the error message, but will not stop because of it
                # Will simply return the outputs corresponding to invalid data.
                print("Exiting covariance section in fitfm() with error:")
                print(e)
                return _invalid_outputs(N_linpara, return_covariance)

        covphi = noise_scaling ** 2 * covphi0

    else: # Regularization used in this case
        # Prepares the vectors and matrics with the regularization part concatenated to the data vector, model matrix, and noise vector for the regularized fit.
        #Retrieve the regularization priors
        d_reg, s_reg = extra_outputs["regularization"]

        #Filtering the bad columns, and rescaling the priors to the rescaled parameters phi' = c * phi
        s_reg = s_reg[validpara] * _para_scale
        d_reg = d_reg[validpara] * _para_scale

        #Filtering the finite values to match with the M_no_reg matrix
        where_finite_reg = np.where(np.isfinite(s_reg))
        s_reg = s_reg[where_finite_reg]
        d_reg = d_reg[where_finite_reg]
        # The rescaled prior widths enter logdet_Sigma below: log(c * s_reg) = log(s_reg) + log(c)
        logdet_reg_scale = 2 * np.sum(np.log(_para_scale[where_finite_reg]))

        # when the data is regularized, the noise scaling is a bit tricky because it will impact the relative weighting of the data and the regularization in the fit.
        # We therefore do this interatively with a first fit to get the noise scaling factor and then apply it to the data and the model before doing the final fit and computing the log probability.
        # Fast path: the Gram matrix of the data is computed once and reused for both fits and for the covariance;
        # the diagonal regularization rows are added analytically, so the stacked matrix M is not built (None if the
        # normal matrix is not positive definite or badly conditioned, then lsq_linear is used as before).
        fast_fit = None
        if fast_unbounded_solve and _bounds_are_infinite(_bounds):
            fast_fit = _fit_regularized_normal_equations(M_no_reg, d_no_reg, d_reg, s_reg, where_finite_reg[0],
                                                         scale_noise)
        if fast_fit is not None:
            paras, chi2, rchi2, noise_scaling, MTM_no_reg_fast, MTM_fast, c_and_lower_fast = fast_fit
            # noise scaling sigma of the data rows in the second fit (1 without scale_noise), for the covariance below
            data_scaling = noise_scaling if scale_noise else 1.0
            if scale_noise:
                s = np.concatenate([s_no_reg * noise_scaling, s_reg])
                # noise scaling is done, set to unity for later as no more scaling is necessary
                noise_scaling = 1
            else:
                s = np.concatenate([s_no_reg, s_reg])
        else:
            if is_sparse:
                M_no_reg = M_no_reg.toarray()

            #Creating the matrix for regularization
            M_reg = np.zeros((np.size(where_finite_reg[0]), M_no_reg.shape[1]))

            #Setting the diagonal of the matrix
            M_reg[np.arange(np.size(where_finite_reg[0])), where_finite_reg[0]] = 1 / s_reg

            #Concatenate each matrix/vector
            M = np.concatenate([M_no_reg, M_reg], axis=0)
            d = np.concatenate([d_no_reg, d_reg / s_reg])
            s = np.concatenate([s_no_reg, s_reg])
            # M, d, and s now include their regularization parts.

            paras, _, residuals, chi2, rchi2, noise_scaling = _get_lsq_fit(M, d, _bounds, N_data=N_data)

            data_scaling = 1.0  # noise scaling sigma of the data rows in the final fit, for the covariance below
            if scale_noise:
                data_scaling = noise_scaling
                M = np.concatenate([M_no_reg/noise_scaling, M_reg], axis=0)
                d = np.concatenate([d_no_reg/noise_scaling, d_reg/s_reg])
                s = np.concatenate([s_no_reg*noise_scaling, s_reg])
                paras, _, residuals, chi2, _, _ = _get_lsq_fit(M, d, _bounds, N_data=None)

                # noise scaling is done, set to unity for later as no more scaling is necessary
                noise_scaling = 1

        logdet_Sigma = np.sum(2 * np.log(s)) - logdet_reg_scale  # same value as without the rescaling


        # Section to compute error bars of linear parameters
        if fast_fit is not None:
            # already computed by the fast path
            MTM, MTM_no_reg = MTM_fast, MTM_no_reg_fast
        else:
            MTM = np.dot(M.T, M)
            MTM = 0.5 * (MTM + MTM.T)
            MTM_no_reg = np.dot(M_no_reg.T, M_no_reg)
            MTM_no_reg = 0.5 * (MTM_no_reg + MTM_no_reg.T)
        # Covariance of the parameters: A^-1 (G / sigma^2) A^-1, with A = MTM = G / sigma^2 + priors the matrix of the
        # final fit, G = M_no_reg^T M_no_reg the data part and sigma the noise scaling of the data rows in that fit
        # (scale_noise; 1 otherwise). The data part in the middle must carry the same 1/sigma^2 as in A: without it the
        # errors were sigma = sqrt(rchi2) times too large (breads-fast NOTE_method.md section 4, D. Mawet; checked with
        # noise realizations in claude_test/20261222_fitfm_error_check; user, 2026-12-22). log|covphi| below uses the
        # same matrix.
        MTM_no_reg = MTM_no_reg / data_scaling ** 2
        try:
            # iMTM = np.linalg.inv(MTM)
            # covphi = np.dot(iMTM, np.dot(MTM_no_reg, iMTM.T))
            c_and_lower = c_and_lower_fast if fast_fit is not None else cho_factor(MTM)  # Cholesky of MTM (fails loudly if not PD)
            X = cho_solve(c_and_lower, MTM_no_reg)  # X = MTM^{-1} @ MTM_no_reg
            covphi = cho_solve(c_and_lower, X.T).T  # covphi = MTM^{-1} @ MTM_no_reg @ MTM^{-1}

            # The condition number is computed on covphi in the original units of the linear parameters
            # (C^-1 covphi' C^-1), so that this warning is triggered exactly as before the rescaling.
            eigvals = np.linalg.eigvalsh(covphi / np.outer(_para_scale, _para_scale))  # covphi should be symmetric PSD
            cond = np.abs(eigvals.max() / eigvals.min())
            # print("condition number:", cond, nonlin_paras)
            # print("min/max eigenvalue:", eigvals.min(), eigvals.max())
            if cond > 1e10:
                # Only print the nonlinear parameters when they are small. Some callers (e.g., the 3D spline fit)
                # pass whole data arrays as nonlin_paras, which would fill the logs.
                if isinstance(nonlin_paras, (list, tuple)):
                    nonlin_size = sum(np.size(p) for p in nonlin_paras)
                else:
                    nonlin_size = np.size(nonlin_paras)
                if nonlin_size <= 20:
                    nonlin_str = str(nonlin_paras)
                else:
                    nonlin_str = f"<{nonlin_size} values, not printed>"
                warning_text = f"conditioning number too high (>1e10): cond={cond} for nonlin={nonlin_str}"
                warn(warning_text)
                # raise Exception(warning_text)
            # The formula below assumes that we are using the determinant of the inverse covariance
            # That's why we are adding the minus sign
            # log|covphi| = log|MTM_no_reg| - 2 log|MTM| (covphi = MTM^-1 MTM_no_reg MTM^-1). It is computed this way
            # rather than with slogdet(covphi), because covphi itself can be very badly conditioned (parameters
            # constrained almost only by their prior have a tiny variance), while MTM is well conditioned after the
            # rescaling, and MTM_no_reg is well conditioned once normalized by its own diagonal.
            logdet_MTM = 2 * np.sum(np.log(np.diag(c_and_lower[0])))  # from the Cholesky factor
            _diag_no_reg = np.sqrt(np.diag(MTM_no_reg))
            slogdet_MTM_no_reg = np.linalg.slogdet(MTM_no_reg / np.outer(_diag_no_reg, _diag_no_reg))
            logdet_MTM_no_reg = slogdet_MTM_no_reg[1] + 2 * np.sum(np.log(_diag_no_reg))
            # covphi = C covphi_orig C, so -log|covphi_orig| = -log|covphi| + 2 sum(log c)
            logdet_icovphi0 = 2 * logdet_MTM - logdet_MTM_no_reg + logdet_para_scale
            # print(logdet_icovphi0)
            # logdet_icovphi0 = -np.sum(np.log(np.diag(covphi)))
            # print(logdet_icovphi0,"3")
        except Exception as e:
            # only printing the error message, but will not stop because of it
            # Will simply return the outputs corresponding to invalid data.
            print("Exiting covariance section in fitfm() with error:")
            print(e)
            return _invalid_outputs(N_linpara, return_covariance)

    diagcovphi = copy(np.diag(covphi))
    diagcovphi[np.where(diagcovphi < 0.0)] = np.nan  # uncertainties cannot be negative so replacing by nan here
    paras_err = np.sqrt(diagcovphi)  # get the uncertainties via the diagonal of the matrix

    # Caution: One need to be mindful of N_data:
    # N_data the size of d, but it can vary depending on the position  of the planet and the number of bad pixels for example, which can change the size of the data vector.
    # This means that the log_prob is not comparable between different planet positions.
    # To fix this issue, one needs to fix the data vector in the forward model function, such that it does not depend on the non-linear parameters.
    if marginalize_noise_scaling and not is_regularized:
        # Eq 41 in Ruffio+2019, https://ui.adsabs.harvard.edu/abs/2019AJ....158..200R/abstract
        log_prob = (N_fit_paras - N_data) / 2 * np.log(2 * np.pi) - 0.5 * logdet_Sigma - 0.5 * logdet_icovphi0 \
                   - ((N_data - N_fit_paras + 2 - 1) / 2) * np.log(chi2) + loggamma((N_data - N_fit_paras + 2 - 1) / 2)
    else:
        # log(Eq 36) in Ruffio+2019, https://ui.adsabs.harvard.edu/abs/2019AJ....158..200R/abstract
        log_prob = ((N_fit_paras - N_data) / 2) * np.log(2 * np.pi) - 0.5 * logdet_Sigma - 0.5 * logdet_icovphi0 \
                   - ((N_data - N_fit_paras) / 2) * np.log(noise_scaling ** 2) - 0.5 * chi2 / noise_scaling ** 2

    # Initialize the arrays of best-fit linear parameters and their uncertainties
    linparas = np.full(N_linpara, np.nan)
    linparas_err = np.full(N_linpara, np.nan)

    # Bookeeping the valid best fit linear parameters, back to their original units (phi = phi' / c)
    linparas[validpara] = paras / _para_scale
    linparas_err[validpara] = paras_err / _para_scale

    if return_covariance:
        linparas_cov = np.full((N_linpara, N_linpara), np.nan)
        linparas_cov[np.ix_(validpara[0], validpara[0])] = covphi / np.outer(_para_scale, _para_scale)
        return log_prob, rchi2, linparas, linparas_err, linparas_cov
    return log_prob, rchi2, linparas, linparas_err

def fit_linear_sparse(d, M, s, d_reg=None, s_reg=None, scale_noise=False, marginalize_noise_scaling=False,
                      return_covariance=False, warn_condition=False):
    """
    Fit a linear model d = M phi + n to the data, with optional independent Gaussian priors on the parameters, by
    least squares through the normal equations. Same maths and same outputs as fitfm without bounds (its default fast
    path, fast_unbounded_solve=True), for a model matrix given directly rather than through a forward model function,
    with less work on the matrices of the parameters, which dominates for large problems with a sparse M (e.g. the 3D
    spline fits, ~2000 parameters):

    - the uncertainties of the parameters only need the diagonal of their covariance; it is computed from the inverse
      of the Cholesky factor of the normal matrix (one LAPACK potri and one matrix product), instead of the full
      covariance from two solves with a dense right-hand side. The full covariance is only computed if
      return_covariance is True;
    - the log determinant of M^T M (regularized fits) is computed from its Cholesky factor (LU decomposition only if
      it is not positive definite);
    - the condition number of the covariance (an eigenvalue decomposition, only used to warn about badly conditioned
      fits) is only computed if warn_condition is True.

    Like fitfm, the columns of M that are zero are not fitted (NaN parameters), the parameters are rescaled to unit
    norm columns before solving (purely numerical), and if the normal matrix is not positive definite or badly
    conditioned, the fit falls back to fitfm itself (lsq_linear), so the results are always those of fitfm up to the
    rounding errors.

    Parameters
    ----------
    d : 1d array (N_data)
        Data, without NaNs.
    M : 2d array or scipy sparse matrix (N_data x N_linear_parameters)
        Model matrix.
    s : 1d array (N_data)
        Noise (standard deviation) of the data.
    d_reg, s_reg : 1d arrays (N_linear_parameters) or None
        Mean and width of independent Gaussian priors on the parameters (NaN width: no prior on that parameter), as
        the "regularization" output of a forward model in fitfm. None: no prior.
    scale_noise, marginalize_noise_scaling, return_covariance : bool
        Same as fitfm.
    warn_condition : bool
        Regularized fits only: warn if the condition number of the covariance is above 1e10, as fitfm does (costs an
        eigenvalue decomposition). Default False.

    Returns
    -------
    log_prob, rchi2, linparas, linparas_err[, linparas_cov]
        Same as fitfm.
    """
    d = np.asarray(d)
    s = np.asarray(s)
    N_linpara = M.shape[1]
    N_data = np.size(d)
    if N_data == 0:
        return _invalid_outputs(N_linpara, return_covariance)

    def _fitfm_fallback():
        fm_func = (lambda nonlin_paras, dataobj: (d, M, s, {"regularization": (d_reg, s_reg)})) \
            if (d_reg is not None and s_reg is not None) else (lambda nonlin_paras, dataobj: (d, M, s))
        return fitfm(nonlin_paras=[], dataobj=None, fm_func=fm_func, fm_paras={}, scale_noise=scale_noise,
                     marginalize_noise_scaling=marginalize_noise_scaling, return_covariance=return_covariance)

    # Columns full of 0 are not fitted (as in fitfm)
    is_sparse = sparse.issparse(M)
    if is_sparse:
        M_n = sparse.csr_matrix(M)
        abs_col_sums = np.asarray(abs(M_n).T @ (1 / s)).ravel()
    else:
        M_n = M
        abs_col_sums = _abs_normalized_column_sums(M, s)
    validpara = np.where(~np.isclose(abs_col_sums, 0, atol=1e-10))
    M_n = M_n[:, validpara[0]]

    # Normalization by the noise
    d_n = d / s
    if is_sparse:
        M_n = sparse.csr_matrix(M_n, dtype=np.result_type(M_n.dtype, s.dtype))
        M_n.data /= np.repeat(s, np.diff(M_n.indptr))
    elif np.result_type(M_n.dtype, s.dtype) == M_n.dtype:
        M_n /= s[:, None]
    else:
        M_n = M_n / s[:, None]

    is_regularized = False
    if d_reg is not None and s_reg is not None:
        is_regularized = not (np.sum(~np.isnan(d_reg)) == 0 or np.sum(~np.isnan(s_reg)) == 0)
        if is_regularized and marginalize_noise_scaling:
            raise Exception("The maths for the marginalization of the noise scaling factor is not compatible with the regularization. Set marginalize_noise_scaling = False")

    # Rescaling of the parameters to unit norm columns (see fitfm)
    if is_sparse:
        _para_scale2 = np.asarray(M_n.multiply(M_n).sum(axis=0)).ravel()
    else:
        _para_scale2 = np.nansum(M_n ** 2, axis=0)
    if is_regularized:
        _s_reg_valid = np.asarray(s_reg, dtype=float)[validpara]
        _has_prior = np.isfinite(_s_reg_valid) & (_s_reg_valid != 0)
        _para_scale2[_has_prior] += 1.0 / _s_reg_valid[_has_prior] ** 2
    _para_scale = np.sqrt(_para_scale2)
    _para_scale[~(np.isfinite(_para_scale) & (_para_scale > 0))] = 1.0
    if is_sparse:
        M_n.data /= _para_scale[M_n.indices]
    elif np.result_type(M_n.dtype, _para_scale.dtype) == M_n.dtype:
        M_n /= _para_scale[None, :]
    else:
        M_n = M_n / _para_scale[None, :]
    logdet_para_scale = 2 * np.sum(np.log(_para_scale))
    N_fit_paras = M_n.shape[1]

    covphi = None
    if not is_regularized:
        MTM = _symmetric_gram(M_n)
        fast_fit = _cholesky_normal_equations(MTM, _matvec(M_n.T, d_n))
        if fast_fit is None:
            return _fitfm_fallback()
        c_and_lower, paras = fast_fit
        _, _, chi2, rchi2, noise_scaling = _residual_stats(M_n, d_n, paras, N_data=None)
        if not scale_noise:
            noise_scaling = 1.0
        logdet_Sigma = np.sum(2 * np.log(s))
        MTM_inv = _cholesky_inverse(c_and_lower)
        diagcovphi = noise_scaling ** 2 * np.diag(MTM_inv)
        if return_covariance:
            covphi = noise_scaling ** 2 * MTM_inv
        logdet_icovphi0 = 2 * np.sum(np.log(np.diag(c_and_lower[0]))) + logdet_para_scale
    else:
        s_reg_v = np.asarray(s_reg)[validpara] * _para_scale
        d_reg_v = np.asarray(d_reg)[validpara] * _para_scale
        where_finite_reg = np.where(np.isfinite(s_reg_v))
        s_reg_v = s_reg_v[where_finite_reg]
        d_reg_v = d_reg_v[where_finite_reg]
        logdet_reg_scale = 2 * np.sum(np.log(_para_scale[where_finite_reg]))
        fast_fit = _fit_regularized_normal_equations(M_n, d_n, d_reg_v, s_reg_v, where_finite_reg[0], scale_noise)
        if fast_fit is None:
            return _fitfm_fallback()
        paras, chi2, rchi2, noise_scaling, MTM_no_reg, MTM, c_and_lower = fast_fit
        # covariance A^-1 (G / sigma^2) A^-1 as in fitfm: the data part carries the noise scaling of the final fit
        MTM_no_reg = MTM_no_reg / (noise_scaling ** 2 if scale_noise else 1.0)
        if scale_noise:
            s_all = np.concatenate([s * noise_scaling, s_reg_v])
            noise_scaling = 1
        else:
            s_all = np.concatenate([s, s_reg_v])
        logdet_Sigma = np.sum(2 * np.log(s_all)) - logdet_reg_scale

        # covphi = MTM^-1 MTM_no_reg MTM^-1: its diagonal is sum_j (MTM^-1 MTM_no_reg)_ij (MTM^-1)_ji
        MTM_inv = _cholesky_inverse(c_and_lower)
        Y = np.dot(MTM_inv, MTM_no_reg)
        diagcovphi = np.einsum("ij,ji->i", Y, MTM_inv)
        if return_covariance or warn_condition:
            covphi = np.dot(Y, MTM_inv)
            covphi = 0.5 * (covphi + covphi.T)
        del Y
        if warn_condition:
            eigvals = np.linalg.eigvalsh(covphi / np.outer(_para_scale, _para_scale))
            cond = np.abs(eigvals.max() / eigvals.min())
            if cond > 1e10:
                warn(f"conditioning number too high (>1e10): cond={cond} (fit_linear_sparse)")

        logdet_MTM = 2 * np.sum(np.log(np.diag(c_and_lower[0])))
        _diag_no_reg = np.sqrt(np.diag(MTM_no_reg))
        normalized_no_reg = MTM_no_reg / np.outer(_diag_no_reg, _diag_no_reg)
        try:
            logdet_normalized = 2 * np.sum(np.log(np.diag(cho_factor(normalized_no_reg, lower=True)[0])))
        except (np.linalg.LinAlgError, ValueError):
            logdet_normalized = np.linalg.slogdet(normalized_no_reg)[1]  # as fitfm
        logdet_MTM_no_reg = logdet_normalized + 2 * np.sum(np.log(_diag_no_reg))
        logdet_icovphi0 = 2 * logdet_MTM - logdet_MTM_no_reg + logdet_para_scale

    diagcovphi = np.array(diagcovphi, dtype=float)
    diagcovphi[np.where(diagcovphi < 0.0)] = np.nan
    paras_err = np.sqrt(diagcovphi)

    if marginalize_noise_scaling and not is_regularized:
        log_prob = (N_fit_paras - N_data) / 2 * np.log(2 * np.pi) - 0.5 * logdet_Sigma - 0.5 * logdet_icovphi0 \
                   - ((N_data - N_fit_paras + 2 - 1) / 2) * np.log(chi2) + loggamma((N_data - N_fit_paras + 2 - 1) / 2)
    else:
        log_prob = ((N_fit_paras - N_data) / 2) * np.log(2 * np.pi) - 0.5 * logdet_Sigma - 0.5 * logdet_icovphi0 \
                   - ((N_data - N_fit_paras) / 2) * np.log(noise_scaling ** 2) - 0.5 * chi2 / noise_scaling ** 2

    linparas = np.full(N_linpara, np.nan)
    linparas_err = np.full(N_linpara, np.nan)
    linparas[validpara] = paras / _para_scale
    linparas_err[validpara] = paras_err / _para_scale
    if return_covariance:
        linparas_cov = np.full((N_linpara, N_linpara), np.nan)
        linparas_cov[np.ix_(validpara[0], validpara[0])] = covphi / np.outer(_para_scale, _para_scale)
        return log_prob, rchi2, linparas, linparas_err, linparas_cov
    return log_prob, rchi2, linparas, linparas_err


# ----------------------------------------------------------------------------------------------------------------------
# Block ("arrow") solver of the normal equations of fitfm (2026-12-22)
#
# Idea and maths from breads_fast (fit.py and NOTE_method.md), written with Claude Code for Dimitri Mawet (BSD-3).
#
# For forward models such as hc_atmgrid_splinefm_jwst_ifu_cal, each linear parameter except the planet flux (the
# "shared" columns) belongs to one detector row (a "block"): its column of M is zero on the pixels of all the other
# rows. After the whitening and the column rescaling of fitfm, the normal matrix is then an "arrow":
#
#     A = [[A_ss, H^T], [H, blockdiag(A_1, ..., A_K)]],   A = omega G + Lambda,  G = M^T M,  Lambda = diag(1/s_reg^2)
#
# (omega: weight of the data, 1 or 1/noise_scaling^2 in the second fit with priors). The solution, the log-determinant,
# the diagonal of the covariance and the 1-norm condition number follow from one small Cholesky factorization per block
# and the Schur complement of the shared columns, S = A_ss - sum_k H_k^T A_k^-1 H_k (a scalar for one planet column):
#     Z_k = A_k^-1 H_k, Y_k = A_k^-1 b_k, x_s = S^-1 (b_s - sum_k H_k^T Y_k), x_k = Y_k - Z_k x_s,
#     log|A| = sum_k log|A_k| + log|S|,
#     A^-1 = [[S^-1, -S^-1 Z^T], [-Z S^-1, blockdiag(A_k^-1) + Z S^-1 Z^T]].
# Everything else is fitfm, step by step (same rescaling, same two passes for the noise scaling with priors, same
# chi2, same log-probability, same covariance A^-1 G A^-1 with priors, sigma^2 A^-1 without).

class ArrowFallback(Exception):
    """fit_arrow cannot reproduce fitfm safely for this point; fitfm then uses its usual path."""


# Thresholds (breads_fast, NOTE_method.md section 6):
_ARROW_RCOND_FIT = 1e-9  # 1-norm reciprocal condition number of A (fitfm leaves its Cholesky path below 1e-10)
_ARROW_RCOND_GRAM = 1e-7  # G normalized by its diagonal (log|G|, used with priors, is rounding noise below that)

_FIT_ARROW_STATS = {"arrow": 0, "fallback": 0, "reasons": {}}


def get_fit_arrow_stats(reset=False):
    """Numbers of fitfm calls (in this process) solved by fit_arrow and left to the usual path of fitfm, with the
    reasons. reset=True sets the counts back to zero (after returning them)."""
    stats = {"arrow": _FIT_ARROW_STATS["arrow"], "fallback": _FIT_ARROW_STATS["fallback"],
             "reasons": dict(_FIT_ARROW_STATS["reasons"])}
    if reset:
        _FIT_ARROW_STATS["arrow"], _FIT_ARROW_STATS["fallback"] = 0, 0
        _FIT_ARROW_STATS["reasons"].clear()
    return stats


def fit_arrow(d, M, s, column_blocks, d_reg=None, s_reg=None, scale_noise=True):
    """
    Unbounded fit of fitfm (fast_unbounded_solve path, without marginalize_noise_scaling) for a model matrix whose
    columns are organized in independent blocks plus a few shared columns, solved block by block.

    The output is that of fitfm up to the rounding errors. If that cannot be guaranteed, ArrowFallback is raised (and
    fitfm uses its usual path): a block or the Schur complement not positive definite, the normal matrix badly
    conditioned (1-norm reciprocal condition number below 1e-9; fitfm itself leaves its Cholesky path below 1e-10), with
    priors the matrix of the data (without priors) badly conditioned (below 1e-7 once normalized by its diagonal: its
    log-determinant, in log_prob, would then be rounding noise, in fitfm too), non-finite values, invalid priors, no
    shared column, or columns of different blocks sharing pixels.

    Parameters
    ----------
    d, s : 1d arrays (N_data)
        Data and noise, without NaNs (as returned by the forward model).
    M : scipy sparse matrix or 2d array (N_data x N_linpara)
        Model matrix.
    column_blocks : 1d integer array (N_linpara)
        Block of each column: a negative value for the shared columns (e.g. the planet flux, non-zero on all the
        pixels), k >= 0 for the columns of block k (e.g. the spline and KL parameters of the k-th detector row). The
        columns of different blocks must be non-zero on different pixels (checked).
    d_reg, s_reg : 1d arrays (N_linpara) or None
        Priors, as the "regularization" output of a forward model in fitfm (NaN: no prior).
    scale_noise : bool
        As in fitfm.

    Returns
    -------
    log_prob, rchi2, linparas, linparas_err
        As fitfm.
    """
    N_linpara = M.shape[1]
    N_data = np.size(d)
    if N_data == 0:
        return _invalid_outputs(N_linpara)
    column_blocks = np.asarray(column_blocks)
    if column_blocks.shape != (N_linpara,):
        raise ArrowFallback("column_blocks does not match the model matrix")

    # 1. Same column selection, whitening and rescaling as fitfm (same operations, so the same matrix)
    is_sparse = sparse.issparse(M)
    if is_sparse:
        M = sparse.csr_matrix(M)
        abs_col_sums = np.asarray(abs(M).T @ (1 / s)).ravel()
    else:
        abs_col_sums = _abs_normalized_column_sums(M, s)
    validpara = np.where(~np.isclose(abs_col_sums, 0, atol=1e-10))
    M = M[:, validpara[0]]
    d_w = d / s
    if is_sparse:
        M = sparse.csr_matrix(M, dtype=np.result_type(M.dtype, s.dtype))
        M.data /= np.repeat(s, np.diff(M.indptr))
    else:
        M = M / s[:, None]

    is_regularized = False
    if d_reg is not None and s_reg is not None:
        is_regularized = not (np.sum(~np.isnan(d_reg)) == 0 or np.sum(~np.isnan(s_reg)) == 0)

    if is_sparse:
        para_scale2 = np.asarray(M.multiply(M).sum(axis=0)).ravel()
    else:
        para_scale2 = np.nansum(M ** 2, axis=0)
    if is_regularized:
        s_reg_valid = np.asarray(s_reg, dtype=float)[validpara]
        has_prior = np.isfinite(s_reg_valid) & (s_reg_valid != 0)
        para_scale2[has_prior] += 1.0 / s_reg_valid[has_prior] ** 2
    para_scale = np.sqrt(para_scale2)
    para_scale[~(np.isfinite(para_scale) & (para_scale > 0))] = 1.0
    if is_sparse:
        M.data /= para_scale[M.indices]
    else:
        M = M / para_scale[None, :]
        M = sparse.csr_matrix(M)
    logdet_para_scale = 2 * np.sum(np.log(para_scale))
    N_fit_paras = M.shape[1]
    if not (np.all(np.isfinite(M.data)) and np.all(np.isfinite(d_w))):
        raise ArrowFallback("non-finite values")

    # priors of the rescaled parameters (fitfm: s_reg, d_reg multiplied by the scales, priors where s_reg is finite)
    prior_ids = np.zeros(0, dtype=int)
    d_prior = s_prior = np.zeros(0)
    if is_regularized:
        s_reg_v = np.asarray(s_reg, dtype=float)[validpara] * para_scale
        d_reg_v = np.asarray(d_reg, dtype=float)[validpara] * para_scale
        prior_ids = np.where(np.isfinite(s_reg_v))[0]
        s_prior, d_prior = s_reg_v[prior_ids], d_reg_v[prior_ids]
        if not (np.all(s_prior > 0) and np.all(np.isfinite(d_prior))):
            raise ArrowFallback("invalid priors")
        logdet_reg_scale = 2 * np.sum(np.log(para_scale[prior_ids]))
    prior_weight = np.zeros(N_fit_paras)  # 1/s_prior^2 on the diagonal of A
    prior_rhs = np.zeros(N_fit_paras)  # d_prior/s_prior^2 in the right-hand side
    prior_weight[prior_ids] = 1 / s_prior ** 2
    prior_rhs[prior_ids] = d_prior / s_prior ** 2

    # 2. Blocks: dense whitened and rescaled columns of each block on its pixels, and the shared columns
    system = _arrow_blocks(M, column_blocks[validpara[0]], d_w)

    # 3. First fit (data weight 1) and reduced chi2 on the data rows
    sol = _arrow_solve(system, 1.0, prior_weight, prior_rhs)
    residuals = _arrow_residuals(system, d_w, sol)
    chi2 = np.nansum(residuals ** 2)
    rchi2 = chi2 / N_data
    noise_scaling = np.sqrt(rchi2)
    if not (np.isfinite(noise_scaling) and noise_scaling > 0):
        raise ArrowFallback("noise scaling not positive")

    if not is_regularized:
        if not scale_noise:
            noise_scaling = 1.0
        logdet_Sigma = np.sum(2 * np.log(s))
        var_s, var_blocks = _arrow_variances(system, sol, with_priors=False)
        var_s = noise_scaling ** 2 * var_s
        var_blocks = [noise_scaling ** 2 * v for v in var_blocks]
        logdet_icovphi0 = sol["logdet"] + logdet_para_scale
    else:
        if scale_noise:
            # second fit with the data rows divided by the noise scaling, chi2 on the data and prior rows
            sol = _arrow_solve(system, 1 / noise_scaling ** 2, prior_weight, prior_rhs)
            res_data = _arrow_residuals(system, d_w, sol) / noise_scaling
            paras_prior = _arrow_paras(system, sol, N_fit_paras)[prior_ids]
            chi2 = np.nansum(res_data ** 2) + np.nansum(((d_prior - paras_prior) / s_prior) ** 2)
            s_all = np.concatenate([s * noise_scaling, s_prior])
            data_scaling = noise_scaling
            noise_scaling = 1
        else:
            s_all = np.concatenate([s, s_prior])
            data_scaling = 1.0
        logdet_Sigma = np.sum(2 * np.log(s_all)) - logdet_reg_scale
        # covariance A^-1 (G / sigma^2) A^-1, as fitfm (G: Gram matrix of the data without priors; sigma: noise scaling
        # of the data rows in the final fit, 1 without scale_noise)
        var_s, var_blocks = _arrow_variances(system, sol, with_priors=True)
        var_s = var_s / data_scaling ** 2
        var_blocks = [v / data_scaling ** 2 for v in var_blocks]
        n_gram = system["PP"].shape[0] + sum(block["G"].shape[0] for block in system["blocks"])  # size of G
        logdet_gram_scaled = _arrow_logdet_gram(system) - n_gram * np.log(data_scaling ** 2)
        logdet_icovphi0 = 2 * sol["logdet"] - logdet_gram_scaled + logdet_para_scale

    log_prob = ((N_fit_paras - N_data) / 2) * np.log(2 * np.pi) - 0.5 * logdet_Sigma - 0.5 * logdet_icovphi0 \
               - ((N_data - N_fit_paras) / 2) * np.log(noise_scaling ** 2) - 0.5 * chi2 / noise_scaling ** 2

    paras = _arrow_paras(system, sol, N_fit_paras)
    diagcovphi = np.zeros(N_fit_paras)
    diagcovphi[system["shared"]] = var_s
    for block, v in zip(system["blocks"], var_blocks):
        diagcovphi[block["cols"]] = v
    diagcovphi[np.where(diagcovphi < 0.0)] = np.nan
    paras_err = np.sqrt(diagcovphi)
    if not np.isfinite(log_prob):
        raise ArrowFallback("log_prob not finite")

    linparas = np.full(N_linpara, np.nan)
    linparas_err = np.full(N_linpara, np.nan)
    linparas[validpara] = paras / para_scale
    linparas_err[validpara] = paras_err / para_scale
    return log_prob, rchi2, linparas, linparas_err


def _arrow_blocks(M, column_blocks, d_w):
    """Split the whitened and rescaled CSR matrix M into its shared columns (dense, all the pixels) and its blocks
    (dense, on the pixels of the block), after checking that no pixel belongs to two blocks."""
    N_data, N_cols = M.shape
    shared = np.flatnonzero(column_blocks < 0)
    if shared.size == 0:
        raise ArrowFallback("no shared column")
    block_cols_all = np.flatnonzero(column_blocks >= 0)

    # block of each pixel, from the non-zero entries of the block columns
    entry_rows = np.repeat(np.arange(N_data), np.diff(M.indptr))
    entry_blocks = column_blocks[M.indices]
    in_block = (entry_blocks >= 0) & (M.data != 0)
    pixel_block = np.full(N_data, -1, dtype=np.int64)
    pixel_block[entry_rows[in_block]] = entry_blocks[in_block]
    if not np.array_equal(pixel_block[entry_rows[in_block]], entry_blocks[in_block]):
        raise ArrowFallback("not an arrow: a pixel is in two blocks")

    P = M[:, shared].toarray()
    pp_check = np.sum(np.abs(P), axis=0)
    if not np.all(pp_check > 0):
        raise ArrowFallback("shared column without data")

    # dense blocks by scattering the entries
    block_ids = np.unique(column_blocks[block_cols_all])
    blocks = []
    order = np.argsort(pixel_block, kind="stable")
    sorted_blocks = pixel_block[order]
    col_local = np.zeros(N_cols, dtype=np.int64)
    row_local = np.zeros(N_data, dtype=np.int64)
    sizes_q, sizes_n, pix_list, col_list = [], [], [], []
    for b in block_ids:
        cols = np.flatnonzero(column_blocks == b)
        lo, hi = np.searchsorted(sorted_blocks, [b, b + 1])
        pixels = np.sort(order[lo:hi])
        col_local[cols] = np.arange(cols.size)
        row_local[pixels] = np.arange(pixels.size)
        pix_list.append(pixels)
        col_list.append(cols)
        sizes_q.append(cols.size)
        sizes_n.append(pixels.size)
    offsets = np.concatenate([[0], np.cumsum(np.array(sizes_q) * np.array(sizes_n))]).astype(np.int64)
    buffer = np.zeros(offsets[-1])
    block_index = np.full(N_cols, -1, dtype=np.int64)  # position of the block of each column in block_ids
    block_index[block_cols_all] = np.searchsorted(block_ids, column_blocks[block_cols_all])
    is_block_entry = in_block  # non-zero entries of the block columns (explicit zeros contribute nothing)
    e_block = block_index[M.indices[is_block_entry]]
    e_row = entry_rows[is_block_entry]
    e_col = M.indices[is_block_entry]
    q = np.array(sizes_q, dtype=np.int64)
    flat = offsets[e_block] + row_local[e_row] * q[e_block] + col_local[e_col]
    buffer[flat] = M.data[is_block_entry]
    for i, b in enumerate(block_ids):
        V = buffer[offsets[i]:offsets[i + 1]].reshape(sizes_n[i], sizes_q[i])
        if V.shape[0] == 0:
            raise ArrowFallback("block without data")
        P_k = P[pix_list[i]]
        G = np.dot(V.T, V)
        blocks.append({"pixels": pix_list[i], "cols": col_list[i], "V": V, "G": 0.5 * (G + G.T),
                       "Vd": np.dot(V.T, d_w[pix_list[i]]), "H": np.dot(V.T, P_k)})
    PP = np.dot(P.T, P)
    return {"shared": shared, "P": P, "PP": 0.5 * (PP + PP.T), "Pd": np.dot(P.T, d_w), "blocks": blocks}


def _arrow_cholesky(A, what):
    """Lower Cholesky factor (cho_factor), or ArrowFallback if A is not positive definite."""
    try:
        c_and_lower = cho_factor(A, lower=True)
    except (np.linalg.LinAlgError, ValueError):
        raise ArrowFallback(f"{what} not positive definite")
    if not np.all(np.diag(c_and_lower[0]) > 0):
        raise ArrowFallback(f"{what} not positive definite")
    return c_and_lower


def _arrow_solve(system, omega, prior_weight, prior_rhs):
    """Solve (omega G + Lambda) x = omega M^T d + Lambda d_prior by blocks; also returns what the covariance, the
    log-determinant and the condition number need. ArrowFallback if not positive definite or badly conditioned."""
    shared = system["shared"]
    A_ss = omega * system["PP"]
    A_ss[np.diag_indices_from(A_ss)] += prior_weight[shared]
    b_s = omega * system["Pd"] + prior_rhs[shared]
    S = A_ss.copy()
    rhs_s = b_s.copy()
    logdet = 0.0
    per_block = []
    for block in system["blocks"]:
        cols = block["cols"]
        A_k = omega * block["G"]
        A_k[np.diag_indices_from(A_k)] += prior_weight[cols]
        b_k = omega * block["Vd"] + prior_rhs[cols]
        H_k = omega * block["H"]
        c_and_lower = _arrow_cholesky(A_k, "block")
        logdet += 2 * np.sum(np.log(np.diag(c_and_lower[0])))
        Y_k = cho_solve(c_and_lower, b_k)
        Z_k = cho_solve(c_and_lower, H_k)
        A_inv_k = _cholesky_inverse(c_and_lower)
        S -= np.dot(H_k.T, Z_k)
        rhs_s -= np.dot(H_k.T, Y_k)
        per_block.append({"A": A_k, "A_inv": A_inv_k, "H": H_k, "Y": Y_k, "Z": Z_k})
    S = 0.5 * (S + S.T)
    c_and_lower_S = _arrow_cholesky(S, "Schur complement")
    logdet += 2 * np.sum(np.log(np.diag(c_and_lower_S[0])))
    x_s = cho_solve(c_and_lower_S, rhs_s)
    S_inv = _cholesky_inverse(c_and_lower_S)
    for pb in per_block:
        pb["x"] = pb["Y"] - np.dot(pb["Z"], x_s)
        pb["W"] = np.dot(pb["Z"], S_inv)  # Z_k S^-1
    if not (np.all(np.isfinite(x_s)) and all(np.all(np.isfinite(pb["x"])) for pb in per_block)):
        raise ArrowFallback("solution not finite")

    # 1-norm reciprocal condition number of A, from its blocks and those of A^-1 (exact for one shared column, a lower
    # bound otherwise). Columns of A: (A_ss, H) and (H_k^T, A_k); of A^-1: (S^-1, -Z S^-1) and
    # (-S^-1 Z_k^T, A_k^-1 + Z_k S^-1 Z_k^T, -Z_j S^-1 Z_k^T for the other blocks j).
    abs_Z_colsum_total = np.zeros(shared.size)
    for pb in per_block:
        abs_Z_colsum_total += np.sum(np.abs(pb["Z"]), axis=0)
    norm_A = np.max(np.sum(np.abs(A_ss), axis=0) + sum(np.sum(np.abs(pb["H"]), axis=0) for pb in per_block))
    norm_A_inv = np.max(np.sum(np.abs(S_inv), axis=0) + sum(np.sum(np.abs(pb["W"]), axis=0) for pb in per_block))
    for pb in per_block:
        norm_A = max(norm_A, np.max(np.sum(np.abs(pb["A"]), axis=0) + np.sum(np.abs(pb["H"]), axis=1)))
        abs_W_T = np.abs(pb["W"]).T  # |S^-1 Z_k^T|
        same_block = np.sum(np.abs(pb["A_inv"] + np.dot(pb["W"], pb["Z"].T)), axis=0)
        other_blocks = np.dot(abs_Z_colsum_total - np.sum(np.abs(pb["Z"]), axis=0), abs_W_T)
        norm_A_inv = max(norm_A_inv, np.max(np.sum(abs_W_T, axis=0) + same_block + other_blocks))
    rcond = 1.0 / (norm_A * norm_A_inv)
    if not rcond > _ARROW_RCOND_FIT:
        raise ArrowFallback("normal matrix badly conditioned")
    return {"x_s": x_s, "S_inv": S_inv, "per_block": per_block, "logdet": logdet}


def _arrow_paras(system, sol, N_fit_paras):
    """Rescaled parameters in the column order of the (filtered) model matrix."""
    paras = np.zeros(N_fit_paras)
    paras[system["shared"]] = sol["x_s"]
    for block, pb in zip(system["blocks"], sol["per_block"]):
        paras[block["cols"]] = pb["x"]
    return paras


def _arrow_residuals(system, d_w, sol):
    """Whitened residuals d - M x."""
    residuals = d_w - np.dot(system["P"], sol["x_s"])
    for block, pb in zip(system["blocks"], sol["per_block"]):
        residuals[block["pixels"]] -= np.dot(block["V"], pb["x"])
    return residuals


def _arrow_variances(system, sol, with_priors):
    """Diagonal of the covariance of the rescaled parameters: A^-1 (without priors; the caller multiplies by the
    squared noise scaling), or A^-1 G A^-1 (with priors, as fitfm). With Q = P - sum_k V_k Z_k (the part of the shared
    columns that the blocks cannot reproduce) and W_k = Z_k S^-1, the columns of X A^-1 (X = [P, V]) are Q S^-1 for the
    shared parameters and V_k A_k^-1 - Q W_k^T for block k, whose squared norms are the diagonal of A^-1 G A^-1."""
    S_inv = sol["S_inv"]
    if not with_priors:
        var_s = np.diag(S_inv).copy()
        var_blocks = [np.diag(pb["A_inv"]) + np.sum(pb["W"] * pb["Z"], axis=1) for pb in sol["per_block"]]
        return var_s, var_blocks
    Q = system["P"].copy()
    for block, pb in zip(system["blocks"], sol["per_block"]):
        Q[block["pixels"]] -= np.dot(block["V"], pb["Z"])
    QQ = np.dot(Q.T, Q)
    var_s = np.sum(np.dot(S_inv, QQ) * S_inv, axis=1)  # diag(S^-1 QQ S^-1), S^-1 symmetric
    var_blocks = []
    for block, pb in zip(system["blocks"], sol["per_block"]):
        A_inv = pb["A_inv"]
        term1 = np.sum(np.dot(A_inv, block["G"]) * A_inv, axis=1)  # diag(A_k^-1 G_k A_k^-1)
        cross = np.dot(A_inv, np.dot(block["V"].T, Q[block["pixels"]]))  # A_k^-1 V_k^T Q
        term2 = np.sum(cross * pb["W"], axis=1)
        term3 = np.sum(np.dot(pb["W"], QQ) * pb["W"], axis=1)
        var_blocks.append(term1 - 2 * term2 + term3)
    return var_s, var_blocks


def _arrow_logdet_gram(system):
    """log|G| of the Gram matrix of the data (no priors, no noise scaling), by blocks, each block normalized by its
    diagonal as in fitfm. ArrowFallback if G is badly conditioned (log|G| would be dominated by rounding errors)."""
    logdet = 0.0
    projected = np.zeros_like(system["PP"])
    for block in system["blocks"]:
        diag = np.sqrt(np.diag(block["G"]))
        G_normalized = block["G"] / np.outer(diag, diag)
        c_and_lower = _arrow_cholesky(G_normalized, "matrix of the data without priors")
        pocon, = get_lapack_funcs(("pocon",), (c_and_lower[0],))
        rcond, info = pocon(c_and_lower[0], np.linalg.norm(G_normalized, 1), uplo="L")
        if info != 0 or not rcond > _ARROW_RCOND_GRAM:
            raise ArrowFallback("matrix of the data without priors badly conditioned")
        logdet += 2 * np.sum(np.log(np.diag(c_and_lower[0]))) + 2 * np.sum(np.log(diag))
        H_normalized = block["H"] / diag[:, None]
        projected += np.dot(H_normalized.T, cho_solve(c_and_lower, H_normalized))
    diag_P = np.sqrt(np.diag(system["PP"]))
    S_G = (system["PP"] - projected) / np.outer(diag_P, diag_P)
    S_G = 0.5 * (S_G + S_G.T)
    if not np.min(np.linalg.eigvalsh(S_G)) > _ARROW_RCOND_GRAM:
        raise ArrowFallback("matrix of the data without priors badly conditioned")
    logdet += np.linalg.slogdet(S_G)[1] + 2 * np.sum(np.log(diag_P))
    return logdet


def _cholesky_inverse(c_and_lower):
    """Inverse of a symmetric positive definite matrix from its Cholesky factor (output of cho_factor), with LAPACK
    potri (about a third of the work of cho_solve with the identity). Returns the full symmetric matrix."""
    c, lower = c_and_lower
    potri, = get_lapack_funcs(("potri",), (c,))
    inv, info = potri(c, lower=lower)
    if info != 0:
        return cho_solve(c_and_lower, np.eye(c.shape[0]))
    # potri only fills the triangle of the factor
    if lower:
        inv = np.tril(inv) + np.tril(inv, -1).T
    else:
        inv = np.triu(inv) + np.triu(inv, 1).T
    return inv


def log_prob(nonlin_paras, dataobj, fm_func, fm_paras, nonlin_lnprior_func=None, bounds=None, scale_noise=True, marginalize_noise_scaling=False):
    """
    Wrapper to fit_fm() but only returns the log probability marginalized over the linear parameters.
    """
    if nonlin_lnprior_func is not None:
        prior = nonlin_lnprior_func(nonlin_paras)
    else:
        prior = 0
    try:
        lnprob = fitfm(nonlin_paras, dataobj, fm_func, fm_paras,bounds=bounds,scale_noise=scale_noise, marginalize_noise_scaling=marginalize_noise_scaling)[0]+prior
    except:
        lnprob =  -np.inf
    return lnprob


def combined_log_prob(nonlin_paras, dataobjlist,fm_funclist, fm_paraslist, nonlin_lnprior_func=None, bounds=None):
    """
    For use when you have multiple data objects and want to combine the log-likelihoods for MCMC sampling

    Parameters
    ----------
    nonlin_paras : list of floats
        [p1,p2,...] List of non-linear parameters such as rv, y, x. The meaning and number of non-linear
        parameters depends on the forward model defined.
    dataobjlist: A list of data objects to combine
    fm_funclist: A list of fm_func for each data object
    fm_paraslist: A list of fm_paras to use as arguments for it's respective fm_func
    nonlin_lnprior_func: A function to compute priors, if None, defaults to zero priors

    Returns
    -------

    """
    combined_lnprob = 0
    for i, dataobj in enumerate(dataobjlist):
        lnprob=log_prob(nonlin_paras = nonlin_paras, dataobj=dataobj, fm_func=fm_funclist[i], fm_paras= fm_paraslist[i], nonlin_lnprior_func=nonlin_lnprior_func, bounds=None)
        combined_lnprob += lnprob
    return combined_lnprob

def nlog_prob(nonlin_paras, dataobj, fm_func, fm_paras,nonlin_lnprior_func=None,bounds=None,scale_noise=True):
    """ Returns the negative of the log_prob() for minimization routines.

    Args:
        nonlin_paras: [p1,p2,...] List of non-linear parameters such as rv, y, x. The meaning and number of non-linear
            parameters depends on the forward model defined.
        dataobj: A data object of type breads.instruments.instrument.Instrument to be analyzed.
        fm_func: A forward model function. See breads.fm.template.template() for an example.
        fm_paras: Additional parameters for fm_func (other than non-linear parameters and dataobj)
        bounds: (Caution: the calculation of log prob is only theoretically accurate if no bounds are used.)
            Bounds on the linear parameters used in lsq_linear as a tuple of arrays (min_vals, maxvals).
            e.g. ([0,0,...], [np.inf,np.inf,...]) default no bounds.
            Each numpy array must have shape (N_linear_parameters,).

    Returns:
        log_prob: Probability of the model marginalized over linear parameters.
    """
    nlogprob_val =  - log_prob(nonlin_paras, dataobj, fm_func, fm_paras,nonlin_lnprior_func,bounds,scale_noise)
    # print( nlogprob_val, nonlin_paras)
    return nlogprob_val

def _invalid_outputs(N_linear_parameters, return_covariance=False):
    """Helper to return invalid outputs"""
    linparas = np.full(N_linear_parameters, np.nan)
    linparas_err = np.full(N_linear_parameters, np.nan)
    log_prob = -np.inf
    s2 = np.inf

    if return_covariance:
        return log_prob, s2, linparas, linparas_err, np.full((N_linear_parameters, N_linear_parameters), np.nan)
    return log_prob, s2, linparas, linparas_err


def _abs_normalized_column_sums(M, s, target_block_bytes=32 * 1024 ** 2):
    """Compute ``np.nansum(np.abs(M / s[:, None]), axis=0)`` with less memory, identical bit for bit.

    The direct expression allocates a chain of full-size temporaries (division, absolute value, and the NaN-replaced copy
    and mask made by np.nansum). Here a single full-size buffer is filled by blocks of rows, NaNs are replaced block by
    block, and one full-width reduction is taken at the end (numpy's pairwise summation along axis 0 depends on the array
    shape, so summing partial sums over blocks would not reproduce it exactly).

    Parameters
    ----------
        M : np.ndarray
            2D model matrix of shape (N_data, N_linpara).
        s : np.ndarray
            1D noise standard deviation vector of shape (N_data,).
        target_block_bytes : int, optional
            Approximate size of each block of rows; it only affects memory traffic, not the result.

    Returns
    -------
        np.ndarray
            1D array of shape (N_linpara,): sum of the absolute noise-normalized values of each column.
    """
    n_rows, n_cols = M.shape
    dtype = np.result_type(M.dtype, s.dtype)
    if n_cols == 0 or n_rows == 0:
        return np.nansum(np.abs(M / s[:, None]), axis=0)
    block_rows = int(np.clip(target_block_bytes // max(1, n_cols * dtype.itemsize), 1, n_rows))
    buf = np.empty((n_rows, n_cols), dtype=dtype)
    for i0 in range(0, n_rows, block_rows):
        i1 = min(i0 + block_rows, n_rows)
        block = buf[i0:i1]
        np.abs(M[i0:i1] / s[i0:i1, None], out=block)
        block[np.isnan(block)] = 0  # what np.nansum does
    return buf.sum(axis=0)


def _residual_stats(M_normalized, d_normalized, paras, N_data=None):
    """Model, residuals, chi2, reduced chi2 and noise scaling for given linear parameters (shared by the lsq_linear and
    Cholesky paths, so that both derive them identically). Rows beyond N_data (regularization) are not in chi2."""
    d_estimated = _matvec(M_normalized, paras)
    residuals = d_normalized - d_estimated
    if N_data is not None:
        #Truncating to N_data because we don't care about the residuals on the regularization priors
        chi2 = np.nansum(residuals[:N_data] ** 2)
        rchi2 = chi2 / N_data
    else:
        N_data = np.size(residuals)
        chi2 = np.nansum(residuals ** 2)
        rchi2 = chi2 / N_data
    noise_scaling = np.sqrt(rchi2)

    return d_estimated, residuals, chi2, rchi2, noise_scaling


def _get_lsq_fit(M_normalized, d_normalized, _bounds, N_data=None):
    """Helper to get the least squares fit of the model on the data. Model matrix and input data have to be normalized by the noise."""
    paras = lsq_linear(M_normalized, d_normalized, bounds=_bounds).x
    d_estimated, residuals, chi2, rchi2, noise_scaling = _residual_stats(M_normalized, d_normalized, paras, N_data=N_data)
    return paras, d_estimated, residuals, chi2, rchi2, noise_scaling


def _bounds_are_infinite(_bounds):
    """True if none of the linear parameters has a finite bound."""
    return bool(np.all(np.isneginf(_bounds[0])) and np.all(np.isposinf(_bounds[1])))


def _matvec(M, v):
    """M v for a dense array or a scipy sparse matrix."""
    return M @ v if sparse.issparse(M) else np.dot(M, v)


def _symmetric_gram(M):
    """M^T M (dense), symmetrized to remove the rounding asymmetries. M can be a scipy sparse matrix."""
    MTM = _sparse_gram(M) if sparse.issparse(M) else np.dot(M.T, M)
    return 0.5 * (MTM + MTM.T)


def _sparse_gram(M):
    """Dense M^T M for a sparse matrix whose rows share a small number of sparsity patterns.

    The rows are grouped by their set of non-zero columns (for a tensor product of B-splines, the knot interval of the
    sample along each axis), and each group contributes a small dense product V^T V, which is much faster than the
    sparse matrix product.
    """
    M = sparse.csr_matrix(M)
    M.sort_indices()
    N_col = M.shape[1]
    MTM = np.zeros((N_col, N_col))
    nnz_per_row = np.diff(M.indptr)
    for nnz in np.unique(nnz_per_row):
        if nnz == 0:
            continue
        rows = np.flatnonzero(nnz_per_row == nnz)
        positions = M.indptr[rows][:, None] + np.arange(nnz)[None, :]
        indices, values = M.indices[positions], M.data[positions]
        # group the rows by their column indices: 1D hash (much faster than np.unique(..., axis=0)), then check that
        # all the rows of each group really have the same columns
        weights = np.random.default_rng(0).integers(1, 2 ** 62, size=nnz, dtype=np.int64)
        keys = indices.astype(np.int64) @ weights
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        group_bounds = np.concatenate(([0], np.flatnonzero(np.diff(sorted_keys)) + 1, [sorted_keys.size]))
        for start, end in zip(group_bounds[:-1], group_bounds[1:]):
            group = order[start:end]
            cols = indices[group[0]]
            if not np.array_equal(indices[group], np.broadcast_to(cols, (group.size, nnz))):
                # hash collision: exact grouping for these rows
                patterns, inverse = np.unique(indices[group], axis=0, return_inverse=True)
                for g, cols_g in enumerate(patterns):
                    V = values[group[inverse.ravel() == g]]
                    MTM[np.ix_(cols_g, cols_g)] += V.T @ V
                continue
            V = values[group]
            MTM[np.ix_(cols, cols)] += V.T @ V
    return MTM


def _cholesky_normal_equations(MTM, MTd, max_cond=1e10):
    """Solve the normal equations MTM x = MTd of an unbounded least squares problem by a Cholesky factorization.

    Returns (c_and_lower, x), with c_and_lower the output of scipy.linalg.cho_factor, or None if the problem is not
    suited to this approach, in which case the caller falls back to lsq_linear:
    - MTM is not positive definite (e.g. rank deficient model matrix), so cho_factor fails;
    - MTM is badly conditioned: forming the normal equations squares the condition number of the model matrix, and
      the relative error of the solution is about cond(MTM) * 1e-16 (instead of sqrt(cond(MTM)) * 1e-16 for
      lsq_linear). The 1-norm condition number of MTM is estimated by LAPACK (pocon) from the Cholesky factor and
      compared to max_cond (1e10: relative error below ~1e-6). In fitfm the columns are rescaled to unit norm
      beforehand, which keeps cond(MTM) small for well posed problems.
    """
    if MTM.shape[0] == 0:
        return None
    try:
        c_and_lower = cho_factor(MTM)
    except (np.linalg.LinAlgError, ValueError):
        # LinAlgError: not positive definite, ValueError: non-finite entries
        return None
    if not np.all(np.diag(c_and_lower[0]) > 0):
        return None
    pocon, = get_lapack_funcs(("pocon",), (c_and_lower[0],))
    rcond, info = pocon(c_and_lower[0], np.linalg.norm(MTM, 1), uplo="L" if c_and_lower[1] else "U")
    if info != 0 or not rcond > 1 / max_cond:
        return None
    x = cho_solve(c_and_lower, MTd)
    if not np.all(np.isfinite(x)):
        return None
    return c_and_lower, x


def _fit_regularized_normal_equations(M_no_reg, d_no_reg, d_reg, s_reg, reg_ids, scale_noise):
    """Regularized unbounded least squares fit of fitfm through the normal equations.

    Equivalent to stacking the data (M_no_reg, d_no_reg) with the diagonal regularization rows (1/s_reg on the columns
    reg_ids, d_reg/s_reg) and calling _get_lsq_fit, a second time with the data rows divided by the noise scaling if
    scale_noise (see fitfm). The Gram matrix of the data is computed once and reused for both fits and for the
    covariance. M_no_reg and d_no_reg have to be normalized by the noise (and the parameters rescaled as in fitfm).

    Returns (paras, chi2, rchi2, noise_scaling, MTM_no_reg, MTM, c_and_lower) with the same meaning as in fitfm (MTM
    and c_and_lower of the final fit), or None if a normal matrix is not suited to the Cholesky approach.
    """
    N_data = np.size(d_no_reg)
    MTM_no_reg = _symmetric_gram(M_no_reg)
    MTd_no_reg = _matvec(M_no_reg.T, d_no_reg)
    w_reg = 1 / s_reg ** 2  # diagonal of M_reg^T M_reg, on the columns reg_ids
    MTd_reg = d_reg / s_reg ** 2  # M_reg^T (d_reg / s_reg)

    def _solve(data_weight):
        # Normal equations of [M_no_reg / sqrt(data_weight)^-1; M_reg] x = [d_no_reg * sqrt(data_weight); d_reg/s_reg]
        MTM = MTM_no_reg * data_weight
        MTM[reg_ids, reg_ids] += w_reg
        MTd = MTd_no_reg * data_weight
        MTd[reg_ids] += MTd_reg
        out = _cholesky_normal_equations(MTM, MTd)
        return None if out is None else (MTM, out[0], out[1])

    # first fit, chi2 on the data rows only (_get_lsq_fit with N_data)
    first = _solve(1.0)
    if first is None:
        return None
    MTM, c_and_lower, paras = first
    _, _, chi2, rchi2, noise_scaling = _residual_stats(M_no_reg, d_no_reg, paras, N_data=N_data)
    if scale_noise:
        # second fit with the data rows divided by the noise scaling, chi2 on all the rows (_get_lsq_fit without N_data)
        if not (np.isfinite(noise_scaling) and noise_scaling > 0):
            return None
        second = _solve(1 / noise_scaling ** 2)
        if second is None:
            return None
        MTM, c_and_lower, paras = second
        res_data = (d_no_reg - _matvec(M_no_reg, paras)) / noise_scaling
        res_reg = (d_reg - paras[reg_ids]) / s_reg
        chi2 = np.nansum(res_data ** 2) + np.nansum(res_reg ** 2)
    return paras, chi2, rchi2, noise_scaling, MTM_no_reg, MTM, c_and_lower
