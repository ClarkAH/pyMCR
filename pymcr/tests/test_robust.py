""" Tests for McrAR.fit(..., robust=...), ConstraintKinetic(row_weights=...)
and fit_report(..., outliers=...) """
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import (ConstraintNonneg, ConstraintNorm,
                               ConstraintKinetic)
from pymcr.kinetics import FirstOrderKinetics
from pymcr.metrics import fit_report, mse, reduced_chi_square
from pymcr.outliers import neighbour_outliers, residual_outliers

NOISE = 1e-3
K1, K2 = 0.3, 0.1


def _data(n=300, m=200, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 10, n)
    A = np.exp(-K1 * t)
    B = K1 / (K2 - K1) * (np.exp(-K1 * t) - np.exp(-K2 * t))
    C = np.stack([A, B, 1 - A - B], axis=1)
    x = np.arange(m)
    ST = np.stack([np.exp(-0.5 * ((x - c) / 15.0)**2) + 0.2
                   for c in (60, 100, 140)])
    D = C @ ST + NOISE * rng.standard_normal((n, m))
    return D, C, ST, t


def _contaminate(D, seed=1):
    rng = np.random.default_rng(seed)
    Dc = D.copy()
    m = D.shape[1]
    bad = [8, 50, 120, 121, 230]
    Dc[8] *= 0.85
    Dc[50] += 0.05 * np.sin(np.arange(m) / 4)
    Dc[120] *= 0.95
    Dc[121, m // 2:] += 0.02
    Dc[230] += 10 * NOISE * rng.standard_normal(m)
    glitches = [30, 31, 170]
    Dc[:, glitches] += 12 * NOISE * rng.standard_normal((D.shape[0], 3))
    return Dc, bad, glitches


def _mcr(extra_c=(), max_iter=100):
    return McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=max_iter,
                 tol_increase=None, tol_n_increase=None,
                 tol_n_above_min=None, tol_err_change=None,
                 c_constraints=[ConstraintNonneg(), ConstraintNorm(),
                                *extra_c],
                 st_constraints=[ConstraintNonneg()])


def _quiet(fcn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return fcn(*args, **kwargs)


# ------------------------------------------------------------ McrAR robust
@pytest.mark.parametrize('sigma', [None, NOISE])
@pytest.mark.parametrize('method', ['huber', 'hard'])
def test_robust_clean_identical(sigma, method):
    """ Nothing flagged: exactly the ordinary fit """
    D, *_ = _data()
    plain, rob = _mcr(), _mcr()
    plain.fit(D, init='spa', n_components=3, sigma=sigma)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        rob.fit(D, init='spa', n_components=3, sigma=sigma, robust=method)
    assert_array_equal(plain.C_opt_, rob.C_opt_)
    assert_array_equal(plain.ST_opt_, rob.ST_opt_)
    assert plain.init_idx_ == rob.init_idx_
    assert rob.outliers_['spectra'].size == 0
    assert rob.outliers_['energies'].size == 0
    assert rob.robust_sigma_ is sigma
    assert [h['detector'] for h in rob.robust_history_] == ['neighbour',
                                                            'residual']


def test_robust_recovers_clean_solution():
    D, *_ = _data()
    Dc, bad, glitches = _contaminate(D)
    clean, plain, rob = _mcr(), _mcr(), _mcr()
    clean.fit(D, init='spa', n_components=3)
    plain.fit(Dc, init='spa', n_components=3)
    rob.fit(Dc, init='spa', n_components=3, robust='huber')
    assert_array_equal(rob.outliers_['spectra'], bad)
    assert_array_equal(rob.outliers_['energies'], glitches)
    assert not set(rob.init_idx_) & set(bad)
    assert rob.robust_sigma_.shape == D.shape
    ok = np.setdiff1d(np.arange(D.shape[0]), bad)

    def err(m):
        return np.sqrt(np.mean((m.C_opt_[ok] - clean.C_opt_[ok])**2))
    assert err(rob) < 0.2 * err(plain)
    assert err(rob) < 0.01


def test_robust_residual_only():
    """ neighbours=False: found from the residuals alone """
    D, *_ = _data()
    Dc, bad, glitches = _contaminate(D)
    rob = _mcr()
    rob.fit(Dc, init='spa', n_components=3, robust='huber',
            robust_kwargs={'neighbours': False})
    assert rob.robust_history_[0]['detector'] == 'none'
    assert rob.robust_history_[0]['spectra'].size == 0
    assert set(bad) <= set(rob.outliers_['spectra'])
    assert set(glitches) <= set(rob.outliers_['energies'])
    assert len(rob.robust_history_) >= 3          # at least one refit
    # the refits must undo the distortion of the first (ordinary) fit: they
    # restart from init without the flagged spectra, not from the
    # distorted solution
    clean, plain = _mcr(), _mcr()
    clean.fit(D, init='spa', n_components=3)
    plain.fit(Dc, init='spa', n_components=3)
    ok = np.setdiff1d(np.arange(D.shape[0]), bad)

    def err(m):
        return np.sqrt(np.mean((m.C_opt_[ok] - clean.C_opt_[ok])**2))
    assert err(rob) < 0.2 * err(plain)
    assert not set(rob.init_idx_) & set(bad)
    # same result as Phase 1 with the same flags and weights
    ph1 = _mcr()
    ph1.fit(Dc, init='spa', n_components=3, sigma=rob.robust_sigma_,
            init_exclude=rob.outliers_['spectra'])
    assert_allclose(ph1.C_opt_, rob.C_opt_, atol=1e-10)


def test_robust_neighbour_test_decides_spectra():
    """ An unconverged fit leaves its largest misfit at the most extreme
    spectrum; the residual check alone flags it, but the neighbour test
    found it normal, so the robust fit does not down-weight it """
    D, *_ = _data()
    Dc, bad, glitches = _contaminate(D)
    nb = neighbour_outliers(Dc, sigma=NOISE)
    from pymcr.outliers import outlier_sigma
    short = _mcr(max_iter=50)
    short.fit(Dc, init='spa', n_components=3,
              sigma=outlier_sigma(nb, NOISE), init_exclude=nb['spectra'])
    extra = set(_quiet(residual_outliers, Dc, short.D_opt_,
                       sigma=NOISE)['spectra']) - set(bad)
    assert extra                                   # residual check alone
    rob = _mcr(max_iter=50)
    _quiet(rob.fit, Dc, init='spa', n_components=3, sigma=NOISE,
           robust='huber')
    assert_array_equal(rob.outliers_['spectra'], bad)
    assert_array_equal(rob.outliers_['energies'], glitches)


def test_robust_iter_zero_and_start_from_C():
    D, C, *_ = _data()
    Dc, bad, _ = _contaminate(D)
    rob = _mcr()
    rob.fit(Dc, init='spa', n_components=3, robust='huber', robust_iter=0)
    assert len(rob.robust_history_) == 1
    assert_array_equal(rob.outliers_['spectra'], bad)
    # start from C (no init), residual-only detection with refits
    rob2 = _mcr()
    rob2.fit(Dc, C=C + 0.05, robust='inflate',
             robust_kwargs={'neighbours': False})
    assert set(bad) <= set(rob2.outliers_['spectra'])
    rob3 = _mcr()
    rob3.fit(Dc, init='efa', n_components=3, robust='huber')
    assert_array_equal(rob3.outliers_['spectra'], bad)


def test_robust_resets_and_suspect_warning():
    D, *_ = _data()
    mcr = _mcr(max_iter=20)
    Dc = D.copy()
    rng = np.random.default_rng(5)
    Dc[150:156] += 5 * NOISE * rng.standard_normal((6, D.shape[1]))
    with pytest.warns(UserWarning, match='deviating spectra'):
        mcr.fit(Dc, init='spa', n_components=3, robust='huber')
    assert mcr.outliers_['suspect_spectra']
    assert not np.any((mcr.outliers_['spectra'] >= 150) &
                      (mcr.outliers_['spectra'] < 156))
    mcr.fit(Dc, init='spa', n_components=3)        # ordinary fit again
    assert mcr.outliers_ is None and mcr.robust_sigma_ is None
    assert mcr.robust_history_ is None


def test_robust_validation():
    D, *_ = _data()
    mcr = _mcr(max_iter=2)
    with pytest.raises(ValueError, match='robust must be'):
        mcr.fit(D, init='spa', n_components=3, robust='tukey')
    with pytest.raises(ValueError, match='robust_iter'):
        mcr.fit(D, init='spa', n_components=3, robust='huber',
                robust_iter=-1)
    with pytest.raises(TypeError, match='unknown robust_kwargs'):
        mcr.fit(D, init='spa', n_components=3, robust='huber',
                robust_kwargs={'treshold': 5})
    with pytest.raises(TypeError, match='only used with robust'):
        mcr.fit(D, init='spa', n_components=3, robust_kwargs={})
    Dc, *_ = _contaminate(D)
    with pytest.raises(ValueError, match='max_fraction'):
        mcr.fit(Dc, init='spa', n_components=3, robust='huber',
                robust_kwargs={'max_fraction': 0.001})


def test_robust_kwargs_passed():
    D, *_ = _data()
    Dc, bad, _ = _contaminate(D)
    mcr = _mcr(max_iter=20)
    mcr.fit(Dc, init='spa', n_components=3, robust='huber',
            robust_kwargs={'min_ratio': 1e6, 'neighbours': True})
    assert mcr.outliers_['spectra'].size == 0       # nothing passes 1e6
    assert mcr.robust_sigma_ is None


# ------------------------------------------- ConstraintKinetic row_weights
def test_kinetic_row_weights_ignore_bad_rows():
    _, C, _, t = _data()
    model = FirstOrderKinetics(t, [(0, 1), (1, 2)])
    target = C.copy()
    target[[5, 10, 20]] = [[0, 0, 1], [0, 1, 0], [1, 0, 0]]   # wrong rows
    plain = ConstraintKinetic(model, [0.2, 0.2], copy=True)
    plain.transform(target)
    w = np.ones(len(t))
    w[[5, 10, 20]] = 0
    weighted = ConstraintKinetic(model, [0.2, 0.2], row_weights=w, copy=True)
    weighted.transform(target)
    assert_allclose(weighted.params_, [K1, K2], rtol=1e-6)
    assert np.max(np.abs(plain.params_ - [K1, K2])) > 1e-3
    # weights of ones: same as no weights
    ones = ConstraintKinetic(model, [0.2, 0.2], row_weights=np.ones(len(t)),
                             copy=True)
    ones.transform(target)
    assert_allclose(ones.params_, plain.params_, rtol=1e-8)


def test_kinetic_row_weights_validation():
    _, C, _, t = _data()
    model = FirstOrderKinetics(t, [(0, 1), (1, 2)])
    for w in (np.ones(3), -np.ones(len(t)), np.full(len(t), np.nan)):
        with pytest.raises(ValueError):
            ConstraintKinetic(model, [0.2, 0.2], row_weights=w,
                              copy=True).transform(C)


def test_robust_kinetic_weights_set_and_restored():
    D, C, ST, t = _data()
    Dc, bad, _ = _contaminate(D)
    user_w = np.ones(len(t))
    user_w[0] = 0.5
    kin = ConstraintKinetic(FirstOrderKinetics(t, [(0, 1), (1, 2)]),
                            [0.2, 0.2], row_weights=user_w)
    seen = []

    def spy(C_, ST_, D_, D_calc):
        seen.append(np.array(kin.row_weights, dtype=float))
    mcr = _mcr(extra_c=[kin], max_iter=30)
    _quiet(mcr.fit, Dc, ST=ST + 0.05, robust='huber', post_iter_fcn=spy)
    assert kin.row_weights is user_w                  # restored
    w = seen[-1]
    assert np.all(w[bad] < user_w[bad])               # down-weighted
    ok = np.setdiff1d(np.arange(len(t)), bad)
    assert_allclose(w[ok], user_w[ok])                # others untouched
    assert_allclose(kin.params_, [K1, K2], rtol=0.1)


# ---------------------------------------------------- fit_report outliers
def test_fit_report_outliers():
    D, *_ = _data()
    Dc, bad, glitches = _contaminate(D)
    mcr = _mcr(max_iter=50)
    mcr.fit(Dc, init='spa', n_components=3, sigma=NOISE, robust='huber')
    res = mcr.outliers_
    rep_all = fit_report(mcr.C_opt_, mcr.ST_opt_, Dc, sigma=NOISE)
    rep = fit_report(mcr.C_opt_, mcr.ST_opt_, Dc, sigma=NOISE, outliers=res)
    assert 'excluded_samples' not in rep_all
    assert_array_equal(rep['excluded_samples'], bad)
    assert_array_equal(rep['excluded_features'], glitches)
    rows = np.setdiff1d(np.arange(Dc.shape[0]), bad)
    cols = np.setdiff1d(np.arange(Dc.shape[1]), glitches)
    sub = (mcr.C_opt_[rows], mcr.ST_opt_[:, cols], Dc[np.ix_(rows, cols)],
           mcr.D_opt_[np.ix_(rows, cols)])
    assert_allclose(rep['mse'], mse(*sub))
    assert_allclose(rep['reduced_chi_square'],
                    reduced_chi_square(*sub, sigma=NOISE))
    assert rep['reduced_chi_square'] < 0.2 * rep_all['reduced_chi_square']
    assert rep['r_factor_per_sample'].shape == (Dc.shape[0],)
    assert rep['r_factor_per_sample'][bad].min() > \
        np.median(rep['r_factor_per_sample'])
    # array sigma is sliced the same way
    rep_arr = fit_report(mcr.C_opt_, mcr.ST_opt_, Dc,
                         sigma=np.full(Dc.shape, NOISE), outliers=res)
    assert_allclose(rep_arr['reduced_chi_square'], rep['reduced_chi_square'])
    # a neighbour_outliers result works too
    rep_nb = fit_report(mcr.C_opt_, mcr.ST_opt_, Dc,
                        outliers=neighbour_outliers(Dc))
    assert_array_equal(rep_nb['excluded_samples'], bad)


def test_fit_report_outliers_validation():
    D, C, ST, _ = _data()
    with pytest.raises(TypeError):
        fit_report(C, ST, D, outliers={'spectra': []})
    with pytest.raises(ValueError):
        fit_report(C, ST, D, outliers={'spectra': np.arange(D.shape[0]),
                                       'energies': []})
