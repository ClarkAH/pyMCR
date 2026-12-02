"""
SVD + SIMPLISMA on simulated mixtures of Gaussian components.

Formerly an interactive script (it asked for the number of components with
input()); now pytest tests. The number of components is taken from the SVD
instead of being typed in, and no figures are drawn.
"""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pymcr.simplisma import svd, simplisma

N_PURE = 5        # number of spectral components
N_SVD = 15        # number of singular values to report
NOISE = 5         # SIMPLISMA allowed noise (%)
N_SPEC = 200      # number of mixture spectra


@pytest.fixture(scope='module')
def mixtures():
    """ D (n_points, n_spec): random normalised Gaussians mixed with random
    fractions that sum to 1 (as in the original script) """
    rng = np.random.default_rng(0)
    x0 = rng.uniform(-100, 100, N_PURE)
    width = rng.uniform(3, 25, N_PURE)
    x = np.linspace(-120, 120, 2000)
    gx = (np.exp(-(x[:, None] - x0)**2 / (2 * width**2))
          / np.sqrt(2 * np.pi * width**2))               # (n_points, N_PURE)

    C = np.zeros((N_SPEC, N_PURE))
    for i in range(N_SPEC):
        order = rng.permutation(N_PURE)
        frac = np.zeros(N_PURE)
        for j in range(N_PURE - 1):
            frac[j] = rng.uniform(0, 1 - frac.sum())
        frac[-1] = 1 - frac.sum()
        C[i, order] = frac
    D = gx @ C.T
    return D, C, gx


def _n_components_from_svd(D):
    """ Replaces the former input() prompt: count the significant singular
    values. D has one spectrum per column (spectra='columns'); svd.svd
    subtracts the mean spectrum, and closure (fractions sum to 1) makes the
    centred data one rank lower, so one component is added back. """
    eigens, ratio = svd.svd(D, N_SVD, plot=False, spectra='columns')
    return int(np.sum(ratio > 1e-10)) + 1, eigens, ratio


def test_svd_finds_number_of_components(mixtures):
    D, _, _ = mixtures
    n, eigens, ratio = _n_components_from_svd(D)
    assert eigens.shape == (N_SVD,) and ratio.shape == (N_SVD,)
    assert np.all(np.diff(eigens) <= 0)                   # sorted, descending
    assert np.all(ratio >= 0) and ratio.sum() <= 1 + 1e-12
    assert n == N_PURE


def test_simplisma_without_lcf(mixtures):
    D, _, _ = mixtures
    n, _, _ = _n_components_from_svd(D)
    S, C_u, C_c, LOF = simplisma.pure(D, n, NOISE, False, plot=False,
                                      verbose=False)
    assert S.shape == (D.shape[0], n)
    assert C_u.shape == (N_SPEC, n)
    assert C_c == 0 and LOF == 0
    # the selected spectra are columns of D, all different
    picked = [np.flatnonzero(np.all(np.isclose(D, s[:, None]), axis=0))
              for s in S.T]
    assert all(p.size >= 1 for p in picked)
    assert len({int(p[0]) for p in picked}) == n
    # noise-free data of rank n: the selected spectra reproduce every spectrum
    assert_allclose(C_u @ S.T, D.T, atol=1e-8 * np.abs(D).max())


def test_simplisma_with_constrained_lcf(mixtures):
    D, _, _ = mixtures
    n, _, _ = _n_components_from_svd(D)
    S, C_u, C_c, LOF = simplisma.pure(D, n, NOISE, True, plot=False,
                                      verbose=False)
    assert C_c.shape == (N_SPEC, n)
    assert LOF.shape == (N_SPEC,)
    assert np.all(C_c >= 0)
    assert_allclose(C_c.sum(axis=1), 1)                   # closure
    assert np.all(np.isfinite(LOF)) and np.all(LOF >= 0)
