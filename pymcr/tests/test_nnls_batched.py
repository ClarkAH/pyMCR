""" Batched exact NNLS (pymcr.regressors.NNLS / _nnls_batched) against
scipy.optimize.nnls column by column """
import numpy as np
from numpy.testing import assert_allclose

import pytest
from scipy.optimize import nnls

from pymcr.regressors import (NNLS, OLS, _nnls_batched, _nnls_weighted_batched,
                              _MAX_BATCH_K)

E = np.linspace(-30, 70, 120)


def _xas(k, rng):
    """ Highly correlated edge-step spectra as columns """
    return np.array([1 / (1 + np.exp(-(E - 1.2 * i) / 1.5))
                     + rng.uniform(.1, 1) * np.exp(-(E - 1.2 * i - 3)**2 / 8)
                     for i in range(k)]).T


def _reference(A, B):
    return np.array([nnls(A, B[:, j])[0] for j in range(B.shape[1])]).T


def _problem(kind, k, rng):
    if kind == 'xas':
        A = _xas(k, rng)
    elif kind == 'rankdef':
        A = rng.random((50, k))
        A[:, -1] = A[:, 0] + A[:, 1]
    elif kind == 'wide':
        A = rng.random((max(k - 2, 1), k))
    else:
        A = rng.random((50, k))
    Xt = np.abs(rng.standard_normal((k, 80)))
    if kind == 'boundary':
        Xt[rng.random(Xt.shape) < 0.5] = 0
        B = A @ Xt                                     # exactly on boundary
    else:
        B = A @ Xt + 0.05 * rng.standard_normal((A.shape[0], 80))
    if kind == 'zero_neg_cols':
        B[:, ::7] = 0
        B[:, 1::7] = -np.abs(B[:, 1::7])
    return A, B


@pytest.mark.parametrize('kind', ['random', 'xas', 'boundary',
                                  'zero_neg_cols'])
@pytest.mark.parametrize('k', [1, 2, 3, 5, _MAX_BATCH_K, _MAX_BATCH_K + 2])
def test_batched_equals_scipy_unique(kind, k):
    """ Full-rank A: unique solution, identical to scipy """
    rng = np.random.default_rng(k * 10 + len(kind))
    A, B = _problem(kind, k, rng)
    X, r = _nnls_batched(A, B)
    ref = _reference(A, B)
    assert X.min() >= 0
    assert_allclose(X, ref, rtol=1e-8, atol=1e-10 * max(np.abs(ref).max(), 1))
    assert_allclose(r, np.linalg.norm(A @ ref - B, axis=0), rtol=1e-8,
                    atol=1e-12)


@pytest.mark.parametrize('kind', ['rankdef', 'wide'])
@pytest.mark.parametrize('k', [3, 5])
def test_batched_optimal_when_not_unique(kind, k):
    """ Rank-deficient / wide A: solutions may differ, objective may not """
    rng = np.random.default_rng(k + len(kind))
    A, B = _problem(kind, k, rng)
    X, r = _nnls_batched(A, B)
    ref_r = np.linalg.norm(A @ _reference(A, B) - B, axis=0)
    assert X.min() >= 0
    assert np.all(r <= ref_r + 1e-10 * np.linalg.norm(B, axis=0))


def test_nnls_class_uses_batched_and_matches_scipy():
    rng = np.random.default_rng(0)
    A = _xas(4, rng)
    B = A @ np.abs(rng.standard_normal((4, 500))) \
        + 0.01 * rng.standard_normal((A.shape[0], 500))
    r = NNLS()
    r.fit(A, B)
    assert_allclose(r.X_, _reference(A, B), rtol=1e-8, atol=1e-12)
    assert r.coef_.shape == (500, 4)
    assert r.residual_.shape == (500,)

    # 1D B and integer input still work as before
    r.fit(A.astype(int) + 1, B[:, 0])
    assert r.X_.shape == (4,)


def test_weighted_common_weights_use_batched_path():
    """ Separable weights: batched solver on scaled data, same as loop """
    rng = np.random.default_rng(1)
    A = _xas(3, rng)
    B = A @ np.abs(rng.standard_normal((3, 60)))
    W = np.outer(rng.uniform(0.5, 4, A.shape[0]), rng.uniform(1, 2, 60))
    r = NNLS()
    r.fit(A, B, weights=W)
    for j in range(60):
        sw = np.sqrt(W[:, j])
        assert_allclose(r.X_[:, j], nnls(A * sw[:, None], B[:, j] * sw)[0],
                        rtol=1e-8, atol=1e-12)


# ------------------------------------------------ per-element weights
def _weighted_reference(A, B, W):
    return np.array([nnls(A * np.sqrt(W[:, j])[:, None],
                          B[:, j] * np.sqrt(W[:, j]))[0]
                     for j in range(B.shape[1])]).T


def _wobj(A, B, W, X):
    return (W * (A @ X - B)**2).sum(axis=0)


def _weighted_problem(kind, k, rng):
    A, B = _problem('xas' if kind == 'contrast' else
                    ('wide' if kind == 'wide' else 'random'), k, rng)
    if kind == 'boundary':
        Xt = np.abs(rng.standard_normal((k, B.shape[1])))
        Xt[rng.random(Xt.shape) < 0.5] = 0
        B = A @ Xt
    sig = rng.uniform(0.5, 2, B.shape)
    if kind == 'contrast':
        sig = np.exp(rng.uniform(-3, 3, B.shape))     # ~400x range
    W = 1 / sig**2
    if kind == 'zero_w':
        W[rng.random(W.shape) < 0.7] = 0
        W[:, ::11] = 0                                # all-zero columns
    B[:, ::9] = -np.abs(B[:, ::9])
    return A, B, W


@pytest.mark.parametrize('kind', ['random', 'contrast', 'boundary',
                                  'zero_w', 'wide'])
@pytest.mark.parametrize('k', [1, 3, 5, _MAX_BATCH_K, _MAX_BATCH_K + 2])
def test_weighted_batched_optimal(kind, k):
    """ Per-element weights: never worse than scipy column by column, and
    the same solution where it is unique """
    rng = np.random.default_rng(100 + k * 10 + len(kind))
    A, B, W = _weighted_problem(kind, k, rng)
    X = _nnls_weighted_batched(A, B, W)
    ref = _weighted_reference(A, B, W)
    assert X.min() >= 0
    scale = np.maximum((W * B**2).sum(axis=0), 1e-300)
    assert np.all((_wobj(A, B, W, X) - _wobj(A, B, W, ref)) / scale < 1e-12)
    if kind not in ('wide', 'zero_w'):
        assert_allclose(X, ref, rtol=1e-6,
                        atol=1e-7 * max(np.abs(ref).max(), 1))


def test_nnls_full_weights_use_weighted_batched():
    rng = np.random.default_rng(5)
    A, B, W = _weighted_problem('contrast', 4, rng)
    r = NNLS()
    r.fit(A, B, weights=W)
    ref = _weighted_reference(A, B, W)
    assert_allclose(r.X_, ref, rtol=1e-6, atol=1e-8)
    assert_allclose(r.residual_, np.sqrt(_wobj(A, B, W, r.X_)), rtol=1e-12)


@pytest.mark.parametrize('regr', [NNLS, OLS])
def test_separable_weights_tuple(regr):
    """ (w_rows, w_cols) == the full outer-product weights """
    rng = np.random.default_rng(6)
    A = _xas(3, rng)
    B = A @ np.abs(rng.standard_normal((3, 50)))         + 0.01 * rng.standard_normal((A.shape[0], 50))
    wr, wc = rng.uniform(0.2, 5, A.shape[0]), rng.uniform(0.5, 3, 50)
    r1, r2 = regr(), regr()
    r1.fit(A, B, weights=(wr, wc))
    r2.fit(A, B, weights=np.outer(wr, wc))
    assert_allclose(r1.X_, r2.X_, rtol=1e-10, atol=1e-12)
    assert_allclose(r1.residual_, r2.residual_, rtol=1e-10)
    # 1D B
    r1.fit(A, B[:, 0], weights=(wr, wc[:1]))
    assert r1.X_.shape == (3,)
    assert_allclose(r1.X_, r2.X_[:, 0], rtol=1e-10, atol=1e-12)


def test_separable_weights_tuple_validation():
    A, B = np.ones((4, 2)), np.ones((4, 3))
    with pytest.raises(ValueError):
        NNLS().fit(A, B, weights=(np.ones(4), np.ones(2)))
    with pytest.raises(ValueError):
        NNLS().fit(A, B, weights=(np.ones(4), -np.ones(3)))
    with pytest.raises(ValueError):
        NNLS().fit(A, B, weights=(np.ones(4),))


def test_ols_full_weights_batched_matches_lstsq():
    rng = np.random.default_rng(7)
    A, B, W = _weighted_problem('contrast', 4, rng)
    W[:, 3] = 0                                       # singular column
    r = OLS()
    r.fit(A, B, weights=W)
    for j in range(B.shape[1]):
        sw = np.sqrt(W[:, j])
        ref = np.linalg.lstsq(A * sw[:, None], B[:, j] * sw, rcond=None)[0]
        assert_allclose(r.X_[:, j], ref, rtol=1e-6, atol=1e-8)


def test_fallback_non_optimal_scipy_result_is_corrected(monkeypatch):
    """ Some SciPy versions return non-optimal NNLS solutions on the reduced
    (square, ill-conditioned) problem; those columns must be detected by
    their KKT conditions and re-solved on the full problem """
    import pymcr.regressors as reg
    k = _MAX_BATCH_K + 2                  # forces the scipy fallback
    rng = np.random.default_rng(7)
    A, B = _problem('xas', k, rng)
    real_nnls = reg._nnls
    bad = {3, 11}

    def flaky_nnls(M, b, *args, **kwargs):
        x, r = real_nnls(M, b, *args, **kwargs)
        if M.shape[0] == k and flaky_nnls.col in bad:   # reduced problem
            x = x.copy()
            x[np.argmax(x)] *= 0.5                       # clearly not optimal
        if M.shape[0] == k:
            flaky_nnls.col += 1
        return x, r
    flaky_nnls.col = 0
    monkeypatch.setattr(reg, '_nnls', flaky_nnls)
    X, r = _nnls_batched(A, B)
    ref = _reference(A, B)
    assert_allclose(X, ref, rtol=1e-8, atol=1e-10 * max(np.abs(ref).max(), 1))
    assert_allclose(r, np.linalg.norm(A @ ref - B, axis=0), rtol=1e-8)
