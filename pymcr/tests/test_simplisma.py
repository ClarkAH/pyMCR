""" Tests for pymcr.simplisma (SIMPLISMA selection, NNLS LCF, SVD) """
import logging
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import pytest

from pymcr.simplisma import simplisma, svd
from pymcr.regressors import NNLS


def _pure_reference(D, nr, error):
    """ Original loop implementation of the selection (Windig's pure.m) """
    def wmat(c, imp, irank, jvar):
        dm = np.zeros((irank + 1, irank + 1))
        dm[0, 0] = c[jvar, jvar]
        for k in range(irank):
            kvar = int(imp[k])
            dm[0, k + 1] = c[jvar, kvar]
            dm[k + 1, 0] = c[kvar, jvar]
            for kk in range(irank):
                dm[k + 1, kk + 1] = c[kvar, int(imp[kk])]
        return dm

    nrow, ncol = D.shape
    imp = np.zeros(nr, dtype=int)
    w = np.zeros((nr, ncol))
    p = np.zeros((nr, ncol))
    error = np.max(np.mean(D, axis=0)) * error / 100
    mean = np.mean(D, axis=0)
    s0 = np.std(D, axis=0)
    w[0] = s0**2 + mean**2
    p[0] = s0 / (mean + error)
    imp[0] = np.argmax(p[0])
    l = np.sqrt(s0**2 + (mean + error)**2)
    dl = D / l
    c = dl.T @ dl / nrow
    w[0] = w[0] / l**2
    p[0] = w[0] * p[0]
    for i in range(nr - 1):
        for j in range(ncol):
            w[i + 1, j] = np.linalg.det(wmat(c, imp, i + 1, j))
            p[i + 1, j] = w[i + 1, j] * p[0, j]
        imp[i + 1] = np.argmax(p[i + 1])
    return D[:, imp]


def _gaussian_data(n_features, n_samples, k, noise, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n_features)
    St = np.array([np.exp(-(x - c)**2 / 0.003)
                   for c in rng.uniform(.1, .9, k)])
    C = rng.dirichlet(np.ones(k), n_samples)
    D = C @ St + noise * rng.standard_normal((n_samples, n_features))
    return D.T, C, St          # D as (n_features, n_samples) for pure()


def _xas_like_data(n_features, n_samples, k, noise, seed):
    """ Highly correlated edge-step spectra with small edge shifts """
    rng = np.random.default_rng(seed)
    E = np.linspace(-30, 70, n_features)
    St = np.array([1 / (1 + np.exp(-(E - e0) / 1.5))
                   + 0.6 * np.exp(-(E - e0 - 3)**2 / 8)
                   for e0 in np.arange(k) * 1.5])
    C = rng.dirichlet(np.ones(k), n_samples)
    return (C @ St + noise * rng.standard_normal((n_samples, n_features))).T


@pytest.fixture
def pure_data():
    """ 3 components; samples 0, 20 and 40 are pure """
    x = np.linspace(0, 1, 200)
    St = np.array([np.exp(-(x - c)**2 / 0.003) for c in (.3, .5, .7)])
    t = np.linspace(0, 1, 41)[:, None]
    C = np.hstack([np.clip(1 - 2 * t, 0, 1), 1 - np.abs(2 * t - 1),
                   np.clip(2 * t - 1, 0, 1)])
    C /= C.sum(axis=1, keepdims=True)
    return (C @ St).T, C, St


@pytest.fixture
def no_plots(monkeypatch):
    plt = pytest.importorskip('matplotlib.pyplot')
    plt.switch_backend('Agg')
    plt.close('all')

    def _fail(*args, **kwargs):
        raise AssertionError('plt.show() called')

    monkeypatch.setattr(plt, 'show', _fail)
    yield plt
    plt.close('all')


def _picked(D, S):
    return [int(np.flatnonzero((D == s[:, None]).all(axis=0))[0]) for s in S.T]


@pytest.mark.parametrize('D, k', [
    (_gaussian_data(150, 60, 3, 0, 0)[0], 3),
    (_gaussian_data(300, 500, 4, 1e-3, 1)[0], 4),
    (_gaussian_data(200, 300, 5, 5e-3, 2)[0], 5),
    (_xas_like_data(300, 400, 4, 2e-3, 3), 4),
    (_xas_like_data(300, 600, 6, 1e-3, 4), 6)])
def test_pure_matches_reference_selection(D, k):
    """ Vectorized selection is identical to the original loop version """
    with warnings.catch_warnings():
        warnings.simplefilter('error')     # realistic data: no warnings
        S, C_u, C_c, LOF = simplisma.pure(D, k, 5, False, plot=False,
                                          verbose=False)
    assert_array_equal(S, _pure_reference(D, k, 5))
    assert S.shape == (D.shape[0], k)
    assert C_u.shape == (D.shape[1], k)
    assert_allclose(C_u, D.T @ np.linalg.pinv(S.T))
    assert (C_c, LOF) == (0, 0)


def test_pure_selects_pure_samples(pure_data):
    D, _, _ = pure_data
    S, *_ = simplisma.pure(D, 3, 5, False, plot=False, verbose=False)
    assert sorted(_picked(D, S)) == [0, 20, 40]


def test_pure_never_reselects_and_warns_when_rank_deficient(pure_data):
    D, _, _ = pure_data                    # chemical rank 3
    with pytest.warns(UserWarning, match='linear combination'):
        S, *_ = simplisma.pure(D, 5, 5, False, plot=False, verbose=False)
    assert len(set(_picked(D, S))) == 5


def test_pure_warns_on_near_zero_mean_offset(pure_data):
    D, _, _ = pure_data
    D = D.copy()
    offset = 0.05 * D.mean(axis=0).max()
    rng = np.random.default_rng(1)
    D[:, 10] = 0.02 * rng.standard_normal(D.shape[0])
    D[:, 10] += -offset - D[:, 10].mean() + 1e-4
    with pytest.warns(UserWarning, match='close to or below zero'):
        simplisma.pure(D, 3, 5, False, plot=False, verbose=False)


@pytest.mark.parametrize('nr', [0, -1, 42, 2.0, True, '3'])
def test_pure_invalid_nr(pure_data, nr):
    D, _, _ = pure_data                    # 41 samples (columns)
    with pytest.raises(ValueError, match='nr must be'):
        simplisma.pure(D, nr, 5, False, plot=False, verbose=False)


def test_pure_invalid_shape():
    with pytest.raises(ValueError, match='2D'):
        simplisma.pure(np.ones(10), 1, 5, False, plot=False, verbose=False)


def test_pure_verbose_logs(pure_data, caplog):
    D, _, _ = pure_data
    with caplog.at_level(logging.INFO, logger='pymcr.simplisma'):
        simplisma.pure(D, 3, 5, False, plot=False, verbose=True)
    assert 'purest variable 1' in caplog.text
    assert 'purest variable 3' in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO, logger='pymcr.simplisma'):
        simplisma.pure(D, 3, 5, False, plot=False, verbose=False)
    assert caplog.text == ''


def test_pure_lcf_is_single_nnls_normalized(pure_data):
    """ lcf_flag: one NNLS regression, rows normalized to 1, no iteration """
    D, C_known, _ = pure_data
    S, C_u, C_c, LOF = simplisma.pure(D, 3, 5, True, plot=False,
                                      verbose=False)

    regr = NNLS()
    regr.fit(S, D)
    C_nnls = regr.coef_
    assert_allclose(C_c, C_nnls / C_nnls.sum(axis=1, keepdims=True))
    assert C_c.shape == (D.shape[1], 3)
    assert np.all(C_c >= 0)
    assert_allclose(C_c.sum(axis=1), 1)

    # Exact data, pure samples selected: recovers C and fits perfectly
    order = np.argsort(_picked(D, S))
    assert_allclose(C_c[:, order], C_known, atol=1e-10)
    assert LOF.shape == (D.shape[1],)
    assert np.all(LOF < 1e-8)


def test_pure_lcf_lof_formula():
    """ LOF = 100 * sqrt(sum(r**2) / sum(d**2)) per sample """
    rng = np.random.default_rng(0)
    D, _, _ = _gaussian_data(120, 30, 3, 2e-2, 5)
    D = np.abs(D) + rng.uniform(0, 1e-3, D.shape)
    S, _, C_c, LOF = simplisma.pure(D, 3, 5, True, plot=False, verbose=False)
    r = D - S @ C_c.T
    assert_allclose(LOF, 100 * np.sqrt((r**2).sum(0) / (D**2).sum(0)),
                    atol=1e-6)
    # the selected samples are columns of S and fit exactly; others do not
    sel = _picked(D, S)
    others = np.setdiff1d(np.arange(D.shape[1]), sel)
    assert np.all(LOF[sel] < 1e-6)
    assert np.all(LOF[others] > 0.1)


def test_pure_lcf_all_zero_weights_warns():
    D, _, _ = _gaussian_data(100, 20, 2, 0, 6)
    D = D.copy()
    D[:, 7] = 0
    with pytest.warns(UserWarning, match='all-zero NNLS weights'):
        _, _, C_c, _ = simplisma.pure(D, 2, 5, True, plot=False,
                                      verbose=False)
    assert_array_equal(C_c[7], 0)
    assert np.all(np.isfinite(C_c))


def test_pure_plot_flag(pure_data, no_plots):
    D, _, _ = pure_data
    simplisma.pure(D, 3, 5, True, plot=False, verbose=False)
    assert no_plots.get_fignums() == []

    no_plots.show = lambda *a, **k: None
    simplisma.pure(D, 3, 5, True, plot=True, verbose=False)
    assert len(no_plots.gcf().axes) == 4   # S, C_u, C_c, LOF panels


def test_svd_values(no_plots):
    D = _xas_like_data(300, 400, 4, 1e-3, 7).T      # (n_samples, n_features)
    eigens, ratio = svd.svd(D, 10, plot=False)
    s = np.linalg.svd(D - D.mean(0), compute_uv=False)
    assert_allclose(eigens, s[:10])
    assert_allclose(ratio, s[:10]**2 / (s**2).sum())
    assert ratio[:4].sum() > 0.999 and np.all(np.diff(eigens) <= 0)
    assert no_plots.get_fignums() == []


def test_svd_matches_exact_pca():
    PCA = pytest.importorskip('sklearn.decomposition').PCA
    D = _gaussian_data(150, 60, 3, 1e-3, 8)[0].T
    pca = PCA(n_components=10, svd_solver='full').fit(D)
    eigens, ratio = svd.svd(D, 10, plot=False)
    assert_allclose(eigens, pca.singular_values_)
    assert_allclose(ratio, pca.explained_variance_ratio_)


@pytest.mark.parametrize('nSVD', [0, 61, 2.5, True])
def test_svd_invalid_nsvd(nSVD):
    D = _gaussian_data(150, 60, 3, 1e-3, 9)[0].T    # min(D.shape) == 60
    with pytest.raises(ValueError, match='nSVD must be'):
        svd.svd(D, nSVD, plot=False)


def test_svd_spectra_columns_layout():
    D = _gaussian_data(150, 60, 3, 1e-3, 8)[0]       # (n_features, n_samples)
    rows = svd.svd(D.T, 10, plot=False)
    cols = svd.svd(D, 10, plot=False, spectra='columns')
    assert_allclose(cols[0], rows[0])
    assert_allclose(cols[1], rows[1])
    # the wrong layout gives different values (constant offsets removed
    # instead of the mean spectrum)
    assert not np.allclose(svd.svd(D, 10, plot=False)[0], rows[0])


@pytest.mark.parametrize('spectra', ['row', 'cols', 0, None])
def test_svd_invalid_spectra(spectra):
    D = _gaussian_data(150, 60, 3, 1e-3, 9)[0].T
    with pytest.raises(ValueError, match='spectra must be'):
        svd.svd(D, 5, plot=False, spectra=spectra)
