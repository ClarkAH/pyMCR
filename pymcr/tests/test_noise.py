""" pymcr.noise and McrAR with per-element / separable sigma """
import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.optimize import nnls

from pymcr.noise import separable_sigma, floor_sigma
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg


def _sep(rng, n=40, m=60):
    a = rng.uniform(0.5, 3, n)
    b = rng.uniform(0.2, 2, m)
    return a, b, np.outer(a, b)


def test_separable_sigma_exact():
    rng = np.random.default_rng(0)
    a, b, sig = _sep(rng)
    sig_sep, info = separable_sigma(sig)
    assert_allclose(sig_sep, sig, rtol=1e-12)
    assert_allclose(np.outer(info['a'], info['b']), sig, rtol=1e-12)
    assert_allclose(np.exp(np.log(info['b']).mean()), 1.0, rtol=1e-12)
    assert info['r2_log'] == pytest.approx(1.0)
    assert info['rms_log_ratio'] == pytest.approx(0.0, abs=1e-12)
    assert info['frac_within_10pct'] == 1.0
    assert info['weight_efficiency'] == pytest.approx(1.0)
    assert info['ratio_percentiles'][50] == pytest.approx(1.0)


def test_separable_sigma_misfit_reported():
    rng = np.random.default_rng(1)
    _, _, sig = _sep(rng)
    noisy = sig * np.exp(0.3 * rng.standard_normal(sig.shape))
    sig_sep, info = separable_sigma(noisy)
    assert 0 < info['r2_log'] < 1
    assert info['rms_log_ratio'] == pytest.approx(0.3, rel=0.1)
    assert 0 < info['weight_efficiency'] < 1
    assert info['frac_within_10pct'] < info['frac_within_25pct'] < 1
    # the separable part is recovered from the noisy estimate
    assert np.sqrt(np.mean(np.log(sig_sep / sig)**2)) < 0.1


def test_separable_sigma_mask_excludes_outliers():
    rng = np.random.default_rng(2)
    _, _, sig = _sep(rng)
    bad = sig.copy()
    mask = np.ones(sig.shape, dtype=bool)
    bad[3:6, 10:20] *= 1e3                          # glitch region
    mask[3:6, 10:20] = False
    sig_sep, info = separable_sigma(bad, mask=mask)
    assert_allclose(sig_sep, sig, rtol=1e-8)
    assert info['frac_within_10pct'] < 1           # report covers all


@pytest.mark.parametrize('sig', [np.ones(5), -np.ones((3, 3)),
                                 np.full((3, 3), np.nan)])
def test_separable_sigma_validation(sig):
    with pytest.raises(ValueError):
        separable_sigma(sig)


def test_separable_sigma_mask_validation():
    with pytest.raises(ValueError):
        separable_sigma(np.ones((3, 3)), mask=np.ones((2, 3), dtype=bool))
    mask = np.ones((3, 3), dtype=bool)
    mask[:, 1] = False
    with pytest.raises(ValueError):
        separable_sigma(np.ones((3, 3)), mask=mask)


def test_floor_sigma():
    s = np.array([[0.0, 3.0], [4.0, 1.0]])
    assert_allclose(floor_sigma(s, floor=4.0),
                    np.sqrt(s**2 + 16))
    med = np.median(s)
    assert_allclose(floor_sigma(s, rel_floor=0.5),
                    np.sqrt(s**2 + (0.5 * med)**2))
    assert_allclose(floor_sigma(s, floor=1.0, rel_floor=0.5),
                    np.sqrt(s**2 + 1 + (0.5 * med)**2))
    with pytest.raises(ValueError):
        floor_sigma(s)                              # zero, no floor
    with pytest.raises(ValueError):
        floor_sigma(-s)


# ------------------------------------------------------- McrAR integration
def _data(rng, n=60, m=50, k=3):
    E = np.linspace(0, 1, m)
    ST = np.array([np.exp(-(E - c)**2 / 0.02) for c in (0.3, 0.5, 0.7)])
    C = rng.random((n, k))
    return C, ST, C @ ST


def _manual_wals(D, sig, ST, n_iter):
    """ Reference weighted ALS (nonneg) with scipy, column by column """
    W = 1 / sig**2
    for _ in range(n_iter):
        C = np.array([nnls(ST.T * np.sqrt(W[i])[:, None],
                           D[i] * np.sqrt(W[i]))[0] for i in range(len(D))])
        ST = np.array([nnls(C * np.sqrt(W[:, j])[:, None],
                            D[:, j] * np.sqrt(W[:, j]))[0]
                       for j in range(D.shape[1])]).T
    return C, ST


@pytest.mark.parametrize('separable', [True, False])
def test_mcr_sigma_matches_reference_wals(separable):
    rng = np.random.default_rng(3)
    C, ST, D0 = _data(rng)
    a, b, sig = _sep(rng, *D0.shape)
    sig *= 0.01
    if not separable:
        sig = sig * np.exp(0.5 * rng.standard_normal(sig.shape))
    D = D0 + sig * rng.standard_normal(D0.shape)
    ST0 = np.abs(ST + 0.1 * rng.standard_normal(ST.shape))
    mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=4,
                tol_increase=None, tol_n_increase=None,
                tol_n_above_min=None, tol_err_change=None,
                c_constraints=[ConstraintNonneg()],
                st_constraints=[ConstraintNonneg()])
    mcr.fit(D, ST=ST0, sigma=sig)
    assert (mcr._w_sep is not None) == separable
    Cr, STr = _manual_wals(D, sig, ST0, 4)
    assert_allclose(mcr.C_, Cr, rtol=1e-6, atol=1e-9)
    assert_allclose(mcr.ST_, STr, rtol=1e-6, atol=1e-9)


def test_mcr_sigma_separable_from_helper_is_detected():
    rng = np.random.default_rng(4)
    C, ST, D = _data(rng)
    sig = 0.01 * np.exp(0.3 * rng.standard_normal(D.shape))
    sig_sep, _ = separable_sigma(sig)
    mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=3)
    mcr.fit(D, ST=ST, sigma=sig_sep)
    assert mcr._w_sep is not None
    # per-energy-only sigma (1D, broadcast) is separable too
    mcr.fit(D, ST=ST, sigma=0.01 * np.linspace(1, 2, D.shape[1]))
    assert mcr._w_sep is not None
