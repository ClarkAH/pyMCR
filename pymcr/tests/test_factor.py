""" Tests for pymcr.factor (rank statistics, target transformation, EFA)
and pymcr.spa """
import numpy as np
from numpy.testing import assert_allclose

import pytest

from pymcr.factor import rank_statistics, target_transform, efa
from pymcr.spa import spa
from pymcr.kinetics import FirstOrderKinetics

E = np.linspace(-30, 70, 200)


def _spec(e0, wl):
    return 1 / (1 + np.exp(-(E - e0) / 1.5)) + wl * np.exp(-(E - e0 - 3)**2 / 8)


ST_TRUE = np.array([_spec(0, .6), _spec(2, 1.0), _spec(4, .3)])


@pytest.fixture
def kinetic_data():
    """ A -> B -> C, 150 ordered spectra, noise sigma = 0.005 """
    t = np.linspace(0, 10, 150)
    C = FirstOrderKinetics(t, [(0, 1), (1, 2)])([0.8, 0.3])
    rng = np.random.default_rng(0)
    D = C @ ST_TRUE + 0.005 * rng.standard_normal((150, E.size))
    return D, C, t


def test_rank_statistics_finds_three(kinetic_data):
    D, _, _ = kinetic_data
    rs = rank_statistics(D)
    assert rs['n_ind'] == 3
    assert rs['n_f'] == 3
    assert_allclose(rs['re'][2], 0.005, rtol=0.05)     # RE(3) ~ noise
    s = min(D.shape)
    assert rs['n'].tolist() == list(range(1, s))
    assert rs['eigenvalues'].shape == (s,)
    assert np.all(rs['significance'][:3] < 0.05)
    assert rs['significance'][3] > 0.05


def test_rank_statistics_formulas():
    """ RE and IND against Malinowski's definitions, r >= c and r < c """
    rng = np.random.default_rng(1)
    for shape in [(30, 12), (12, 30)]:
        D = rng.random(shape)
        rs = rank_statistics(D)
        lam = np.linalg.svd(D, compute_uv=False)**2
        r, c = max(shape), min(shape)
        for n in (1, 4, 10):
            re = np.sqrt(lam[n:].sum() / (r * (c - n)))
            assert_allclose(rs['re'][n - 1], re)
            assert_allclose(rs['ind'][n - 1], re / (c - n)**2)


def test_rank_statistics_errors():
    with pytest.raises(ValueError, match='2D'):
        rank_statistics(np.ones(5))
    with pytest.raises(ValueError, match='at least 2'):
        rank_statistics(np.ones((1, 5)))


def test_target_transform(kinetic_data):
    D, _, _ = kinetic_data
    foreign = _spec(1, 2.5) + 0.1 * np.sin(E / 3)
    tt = target_transform(D, 3, np.vstack([ST_TRUE, foreign]))
    assert np.all(tt['spoil'][:3] < 3)          # acceptable
    assert tt['spoil'][3] > 6                   # unacceptable
    assert tt['predicted'].shape == (4, E.size)
    assert np.all(tt['r_factor'][:3] < 1e-4)

    # scale invariance and single-target input
    one = target_transform(D, 3, 2.5 * ST_TRUE[1])
    assert_allclose(one['spoil'], tt['spoil'][1], rtol=1e-8)
    assert one['predicted'].shape == (E.size,)

    # too few factors: true spectra no longer fit
    assert np.all(target_transform(D, 2, ST_TRUE)['spoil'] > 6)


def test_target_transform_errors(kinetic_data):
    D, _, _ = kinetic_data
    with pytest.raises(ValueError, match='n_features'):
        target_transform(D, 3, np.ones(E.size + 1))
    with pytest.raises(ValueError, match='n_components'):
        target_transform(D, 0, ST_TRUE)
    with pytest.raises(ValueError, match='n_components'):
        target_transform(D, min(D.shape), ST_TRUE)


def test_efa_windows_and_initial_c(kinetic_data):
    D, C, t = kinetic_data
    res = efa(D, 3)
    assert res['C'].shape == (150, 3)
    assert res['forward'].shape == res['backward'].shape == (150, 4)
    assert np.array_equal(res['absent'], ~res['present'])
    # forward singular values grow, backward shrink
    assert np.all(np.diff(res['forward'][:, 0]) >= -1e-9)
    assert np.all(np.diff(res['backward'][:, 0]) <= 1e-9)
    # A first, C last; each window contiguous
    first = [np.flatnonzero(res['present'][:, j])[0] for j in range(3)]
    last = [np.flatnonzero(res['present'][:, j])[-1] for j in range(3)]
    assert first == sorted(first) and last == sorted(last)
    assert first[0] == 0 and last[2] == 149
    for j in range(3):
        assert np.corrcoef(res['C'][:, j], C[:, j])[0, 1] > 0.85
    assert np.all(res['C'][res['absent']] == 0)


def test_efa_matches_full_svd(kinetic_data):
    """ Signal singular values equal a direct SVD of each block; noise-level
    ones are lower (subspace computation) but below the threshold """
    D, _, _ = kinetic_data
    res = efa(D, 3)
    for i in (0, 10, 75, 149):
        fwd = np.linalg.svd(D[:i + 1], compute_uv=False)
        bwd = np.linalg.svd(D[i:], compute_uv=False)
        assert_allclose(res['forward'][i, 0], fwd[0], rtol=1e-3)
        assert_allclose(res['backward'][i, 0], bwd[0], rtol=1e-3)
        n = min(4, i + 1)
        assert np.all(res['forward'][i, :n] <= fwd[:n] * (1 + 1e-3))
        n = min(4, 150 - i)
        assert np.all(res['backward'][i, :n] <= bwd[:n] * (1 + 1e-3))
    # complete data lie in the retained subspace: exact for all k + 1 values
    full = np.linalg.svd(D, compute_uv=False)[:4]
    assert_allclose(res['forward'][-1], full, rtol=1e-8)
    assert_allclose(res['backward'][0], full, rtol=1e-8)
    # threshold = 4th singular value of D, which forward[-1, 3] also equals
    # (computed differently: equal up to rounding, depending on the BLAS)
    assert res['threshold'] >= res['forward'][:, 3].max() * (1 - 1e-12)


def test_efa_threshold_and_errors(kinetic_data):
    D, _, _ = kinetic_data
    assert efa(D, 3, threshold=1e9)['present'].sum() == 0
    with pytest.raises(ValueError, match='n_components'):
        efa(D, min(D.shape))
    with pytest.raises(ValueError, match='threshold'):
        efa(D, 3, threshold=-1)


def _separable(seed, noise, weak=False):
    rng = np.random.default_rng(seed)
    C = rng.dirichlet(np.ones(3) * 0.7, 120)
    pure = rng.choice(120, 3, replace=False)
    C[pure] = np.eye(3)
    scale = np.ones((120, 1))
    if weak:
        scale[np.setdiff1d(np.arange(120), pure)[:3]] = 0.05
    D = scale * (C @ ST_TRUE) + noise * rng.standard_normal((120, E.size))
    return D, set(pure.tolist())


def test_spa_finds_pure_samples():
    for seed in range(5):
        D, pure = _separable(seed, 0)
        assert set(spa(D, 3)) == pure
        assert set(spa(D, 3, precondition=False)) == pure


def test_spa_robust_to_weak_noisy_spectra():
    """ Preconditioned SPA (default) ignores weak, noisy spectra """
    errs = []
    for seed in range(5):
        D, pure = _separable(seed, 0.01, weak=True)
        sel = D[spa(D, 3)]
        errs.append(min(np.linalg.norm(sel[:, None] - ST_TRUE[None], axis=2)
                        .min(axis=0).max() / np.linalg.norm(ST_TRUE[0]), 1))
    assert np.median(errs) < 0.1


def test_spa_errors_and_no_repeats():
    D, _ = _separable(0, 0)
    assert len(set(spa(D, 10))) == 10
    for bad in (0, min(D.shape) + 1, 2.0, True):
        with pytest.raises(ValueError, match='n_components'):
            spa(D, bad)
    with pytest.raises(ValueError, match='2D'):
        spa(np.ones(5), 1)
