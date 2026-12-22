"""
fitfm with priors and scale_noise=True: the covariance of the parameters must be A^-1 (G / sigma^2) A^-1 (A = G/sigma^2
+ priors, sigma = noise scaling of the data rows), not A^-1 G A^-1, which made the errors sigma = sqrt(rchi2) times too
large (user, 2026-12-22). With very wide priors the errors must then match the fit without priors, for a noise that is
over- or under-estimated; the block solver (fit_arrow, used through column_blocks) must give the same errors as the
general path.
"""
import numpy as np

from breads.fit import fitfm
from breads.instruments.instrument import Instrument


def make_problem(noise_factor, seed=0):
    """Linear model: one flux column and 5 smooth background columns; the given noise is the true noise / factor."""
    rng = np.random.default_rng(seed)
    n_data = 2000
    x = np.linspace(0, 1, n_data)
    M = np.column_stack([np.exp(-0.5 * ((x - 0.5) / 0.05) ** 2)] + [x ** k for k in range(5)])
    phi = np.array([1.0, 2.0, -1.0, 0.5, 0.3, -0.2])
    d = M @ phi + rng.normal(0, 0.05, n_data)
    s = np.full(n_data, 0.05 / noise_factor)
    return d, M, s, phi


def run(d, M, s, phi, prior_width, column_blocks=None):
    def fm(nonlin_paras, dataobj, **kwargs):
        extra = {}
        if prior_width is not None:
            extra["regularization"] = (np.concatenate([[np.nan], phi[1:]]),
                                       np.concatenate([[np.nan], np.full(M.shape[1] - 1, prior_width)]))
        if column_blocks is not None:
            extra["column_blocks"] = column_blocks
        return d, M, s, extra
    return fitfm([0], Instrument(), fm, {}, scale_noise=True)


def test_wide_priors_match_no_priors():
    for noise_factor in [0.25, 1.0, 4.0]:
        d, M, s, phi = make_problem(noise_factor)
        no_prior = run(d, M, s, phi, None)
        wide_prior = run(d, M, s, phi, 1e6)
        assert np.allclose(wide_prior[3], no_prior[3], rtol=1e-6), (noise_factor, wide_prior[3], no_prior[3])
        assert np.allclose(wide_prior[2], no_prior[2], rtol=1e-6, atol=1e-9)


def test_block_solver_same_errors():
    # one "row block" with all the background columns, planet column shared (-1)
    column_blocks = np.array([-1, 0, 0, 0, 0, 0])
    for noise_factor in [0.25, 4.0]:
        d, M, s, phi = make_problem(noise_factor, seed=1)
        general = run(d, M, s, phi, 0.3)
        blocks = run(d, M, s, phi, 0.3, column_blocks=column_blocks)
        assert np.allclose(blocks[3], general[3], rtol=1e-8), (blocks[3], general[3])
        assert np.isclose(blocks[0], general[0], rtol=0, atol=1e-6)
