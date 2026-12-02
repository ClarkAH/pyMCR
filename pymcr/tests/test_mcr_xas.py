""" McrAR: bug fixes, spa/efa initialization, weighted ALS (sigma), MVR,
and MCR-BANDS """
import logging
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import pytest

from pymcr.mcr import McrAR
from pymcr.regressors import OLS, NNLS
from pymcr.constraints import (ConstraintNonneg, ConstraintNorm,
                               ConstraintEqual, ConstraintUnimodal)
from pymcr.metrics import reduced_chi_square
from pymcr.ambiguity import mcr_bands
from pymcr.kinetics import FirstOrderKinetics

E = np.linspace(-30, 70, 150)


def _spec(e0, wl):
    return 1 / (1 + np.exp(-(E - e0) / 1.5)) + wl * np.exp(-(E - e0 - 3)**2 / 8)


ST_TRUE = np.array([_spec(0, .6), _spec(2, 1.0), _spec(4, .3)])


def _mcr(**kw):
    base = dict(c_regr=NNLS(), st_regr=NNLS(), max_iter=100, tol_increase=1.0,
                c_constraints=[ConstraintNonneg(), ConstraintNorm()],
                st_constraints=[ConstraintNonneg()])
    base.update(kw)
    return McrAR(**base)


def _match_err(ST_fit, ST):
    order = [int(np.argmax([np.corrcoef(s, t)[0, 1] for s in ST_fit]))
             for t in ST]
    return np.mean([np.linalg.norm(ST_fit[o] - t) / np.linalg.norm(t)
                    for o, t in zip(order, ST)]), order


@pytest.fixture
def separable():
    rng = np.random.default_rng(0)
    C = rng.dirichlet(np.ones(3), 80)
    C[:3] = np.eye(3)
    D = C @ ST_TRUE + 0.002 * rng.standard_normal((80, E.size))
    return D, C


@pytest.fixture
def kinetic():
    t = np.linspace(0, 10, 100)
    C = FirstOrderKinetics(t, [(0, 1), (1, 2)])([0.8, 0.3])
    rng = np.random.default_rng(1)
    D = C @ ST_TRUE + 0.003 * rng.standard_normal((100, E.size))
    return D, C


# ------------------------------------------------------------------ fixes
def test_default_objects_not_shared():
    a, b = McrAR(), McrAR()
    assert a.c_regressor is not b.c_regressor
    assert a.st_regressor is not b.st_regressor
    assert a.c_constraints is not b.c_constraints
    assert a.fit_kwargs is not b.fit_kwargs
    assert isinstance(a.c_regressor, OLS)
    assert isinstance(a.c_constraints[0], ConstraintNonneg)
    assert McrAR(c_constraints=[]).c_constraints == []


def test_post_half_fcn_precedence():
    D, ST = np.random.RandomState(0).rand(10, 8), np.random.RandomState(1).rand(2, 8)
    who = []
    m = McrAR(max_iter=1,
              fit_kwargs={'post_half_fcn': lambda *x: who.append('kwargs')})
    m.fit(D, ST=ST, post_half_fcn=lambda *x: who.append('explicit'))
    assert set(who) == {'explicit'}

    who.clear()
    m.fit(D, ST=ST, post_iter_fcn=lambda *x: None)
    assert set(who) == {'kwargs'}


def test_fit_does_not_change_logger_level():
    lg = logging.getLogger('pymcr.mcr')
    before = lg.level
    D, ST = np.random.RandomState(0).rand(10, 8), np.random.RandomState(1).rand(2, 8)
    McrAR(max_iter=2).fit(D, ST=ST, verbose=True)
    McrAR(max_iter=2).fit(D, ST=ST, verbose=False)
    assert lg.level == before


def test_verbose_logs_iterations(caplog):
    D, ST = np.random.RandomState(0).rand(10, 8), np.random.RandomState(1).rand(2, 8)
    with caplog.at_level(logging.INFO, logger='pymcr.mcr'):
        McrAR(max_iter=2).fit(D, ST=ST, verbose=True)
    assert 'Iter: 1' in caplog.text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='pymcr.mcr'):
        McrAR(max_iter=2).fit(D, ST=ST, verbose=False)
    assert 'Iter:' not in caplog.text


# ------------------------------------------------------- spa / efa init
def test_spa_init(separable):
    D, _ = separable
    m = _mcr()
    m.fit(D, init='spa', n_components=3)
    assert sorted(m.init_idx_) == [0, 1, 2]
    assert _match_err(m.ST_opt_, ST_TRUE)[0] < 0.02
    m.fit(D, ST=ST_TRUE)
    assert m.init_idx_ is None


def test_simplisma_init_records_idx(separable):
    D, _ = separable
    m = _mcr(max_iter=5)
    m.fit(D, init='simplisma', n_components=3)
    assert len(m.init_idx_) == 3
    assert_array_equal(D[m.init_idx_].shape, (3, E.size))


def test_efa_init(kinetic):
    D, C = kinetic
    m = _mcr()
    m.fit(D, init='efa', n_components=3)
    assert m.init_idx_ is None
    err, order = _match_err(m.ST_opt_, ST_TRUE)
    assert err < 0.05
    for j, o in enumerate(order):
        assert np.corrcoef(m.C_opt_[:, o], C[:, j])[0, 1] > 0.95


def test_init_validation(kinetic):
    D, _ = kinetic
    with pytest.raises(ValueError, match='init must be'):
        McrAR().fit(D, init='nmf', n_components=3)
    with pytest.raises(ValueError, match=r'min\(n_samples, n_features\) - 1'):
        McrAR().fit(D, init='efa', n_components=min(D.shape))
    with pytest.raises(TypeError, match='cannot be combined'):
        McrAR().fit(D, init='spa', n_components=3, C=np.ones((100, 3)))
    bad = D.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        McrAR().fit(bad, init='spa', n_components=3)


# --------------------------------------------- constraints inside McrAR
def test_equal_and_unimodal_in_mcr(kinetic):
    """ Constraints are applied in list order; the last ones hold exactly,
    earlier ones (here closure) approximately """
    D, C = kinetic
    known = np.full(C.shape, np.nan)
    known[0] = [1, 0, 0]                       # t=0: pure A
    m = _mcr(c_constraints=[ConstraintNonneg(), ConstraintNorm(),
                            ConstraintUnimodal(), ConstraintEqual(known)])
    m.fit(D, init='efa', n_components=3)
    assert_array_equal(m.C_opt_[0], [1, 0, 0])
    for j in range(3):
        f = m.C_opt_[:, j]
        p = int(np.argmax(f))
        assert np.all(np.diff(f[:p]) >= -1e-12)
        assert np.all(np.diff(f[p:]) <= 1e-12)
    assert_allclose(m.C_opt_.sum(axis=1), 1, atol=0.02)
    err, order = _match_err(m.ST_opt_, ST_TRUE)
    assert err < 0.05


# ------------------------------------------------------- weighted ALS
@pytest.fixture
def hetero():
    rng = np.random.default_rng(3)
    C = rng.dirichlet(np.ones(3), 100)
    C[:3] = np.eye(3)
    sigma = rng.uniform(1, 5, (100, 1)) * (0.002 + 0.04 * (E > 40))
    D = C @ ST_TRUE + sigma * rng.standard_normal((100, E.size))
    return D, C, sigma


def test_weighted_als_improves_recovery(hetero):
    D, C, sigma = hetero
    plain, weighted = _mcr(max_iter=150), _mcr(max_iter=150)
    plain.fit(D, ST=D[:3])
    weighted.fit(D, ST=D[:3], sigma=sigma)
    err_p = np.abs(plain.C_opt_ - C).mean()
    err_w = np.abs(weighted.C_opt_ - C).mean()
    assert err_w < 0.5 * err_p
    rchi = reduced_chi_square(weighted.C_opt_, weighted.ST_opt_, D,
                              weighted.D_opt_, sigma=sigma)
    assert 0.9 < rchi < 1.1


def test_weighted_als_err_is_on_scaled_data(hetero):
    D, _, sigma = hetero
    m = _mcr(max_iter=3)
    m.fit(D, ST=D[:3], sigma=sigma)
    r = (D - m.D_opt_) / sigma
    assert_allclose(min(m.err), (r**2).mean(), rtol=1e-8)


def test_weighted_als_scalar_sigma_equals_unweighted(separable):
    D, _ = separable
    a, b = _mcr(max_iter=20), _mcr(max_iter=20)
    a.fit(D, ST=D[:3])
    b.fit(D, ST=D[:3], sigma=0.01)
    assert_allclose(a.C_opt_, b.C_opt_, atol=1e-8)
    assert_allclose(a.ST_opt_, b.ST_opt_, atol=1e-8)


def test_weighted_als_errors(separable):
    D, _ = separable
    with pytest.raises(ValueError, match='broadcast'):
        _mcr().fit(D, ST=D[:3], sigma=np.ones(7))
    with pytest.raises(ValueError, match='> 0'):
        _mcr().fit(D, ST=D[:3], sigma=0)

    class Ext:
        def fit(self, A, B):
            pass
    with pytest.raises(TypeError, match='OLS or NNLS'):
        McrAR(c_regr=Ext()).fit(D, ST=D[:3], sigma=1.0)


# ------------------------------------------------------------------ MVR
@pytest.fixture
def mixed():
    """ No pure samples: max fraction < 0.85 """
    rng = np.random.default_rng(5)
    C = rng.dirichlet(np.ones(3), 200)
    C = C[C.max(axis=1) < 0.85][:80]
    D = C @ ST_TRUE + 0.002 * rng.standard_normal((len(C), E.size))
    return D, C


def test_mvr_objective_and_attributes(mixed):
    D, _ = mixed
    m = _mcr(mvr=0.2, max_iter=30)
    m.fit(D, init='spa', n_components=3)
    assert m.mvr_lambda_ > 0 and m.mvr_delta_ > 0
    # err holds the regularized objective
    vol = m._volume(m.ST_opt_, m.mvr_delta_)
    obj = ((D - m.D_opt_)**2).sum() + m.mvr_lambda_ * vol
    assert_allclose(min(m.err), obj, rtol=1e-8)


def test_mvr_shrinks_volume_keeps_fit(mixed):
    """ From over-pure (wide) initial spectra, MVR gives a smaller-volume
    solution with essentially the same fit """
    D, _ = mixed
    a = -0.0
    M = 1.5 * np.eye(3) - 0.5 / 3 * np.ones((3, 3))
    ST0 = np.clip(M @ ST_TRUE, 0, None)
    plain, reg = _mcr(max_iter=200), _mcr(mvr=0.5, max_iter=200)
    plain.fit(D, ST=ST0)
    reg.fit(D, ST=ST0)
    delta = reg.mvr_delta_
    assert reg._volume(reg.ST_opt_, delta) < plain._volume(plain.ST_opt_, delta)
    rf = lambda m: ((D - m.D_opt_)**2).sum() / (D**2).sum()
    assert rf(reg) < 2 * rf(plain) + 1e-5


def test_mvr_warns_without_closure(mixed):
    D, _ = mixed
    with pytest.warns(UserWarning, match='closure'):
        McrAR(mvr=0.1, max_iter=2).fit(D, ST=D[:3])


def test_mvr_validation():
    with pytest.raises(ValueError, match='mvr'):
        McrAR(mvr=-1)
    with pytest.raises(ValueError, match='mvr_delta'):
        McrAR(mvr=0.1, mvr_delta=0)


def test_mvr_with_c_only_start(mixed):
    D, C = mixed
    m = _mcr(mvr=0.1, max_iter=10)
    m.fit(D, C=C + 0.05)
    assert m.ST_opt_.shape == (3, E.size)
    assert np.isfinite(m.err).all()


# ------------------------------------------------------------- MCR-BANDS
def test_bands_unique_when_pure_samples_and_variables():
    """ Pure samples and selective spectral regions: no ambiguity """
    x = np.linspace(0, 1, 60)
    ST = np.vstack([np.exp(-(x - c)**2 / 0.002) for c in (.2, .5, .8)])
    rng = np.random.default_rng(6)
    C = rng.dirichlet(np.ones(3), 40)
    C[:3] = np.eye(3)
    res = mcr_bands(C, ST, closure=True)
    assert_allclose(res['scf_min'], res['scf'], atol=1e-3)
    assert_allclose(res['scf_max'], res['scf'], atol=1e-3)


def test_bands_ambiguous_and_feasible(mixed):
    D, C = mixed
    res = mcr_bands(C, ST_TRUE, closure=True)
    assert np.all(res['scf_max'] - res['scf_min'] > 1e-3)  # ambiguity exists
    assert np.all(res['scf_min'] <= res['scf'] + 1e-9)
    assert np.all(res['scf'] <= res['scf_max'] + 1e-9)
    for sol in res['solutions']:
        for key in ('min', 'max'):
            Cn, Sn = sol['C_' + key], sol['ST_' + key]
            assert_allclose(Cn @ Sn, C @ ST_TRUE, atol=1e-8)   # same fit
            assert Cn.min() > -1e-5 and Sn.min() > -1e-5
            assert_allclose(Cn.sum(axis=1), C.sum(axis=1), atol=1e-6)
    assert np.all(res['C_lo'] <= C + 1e-12) and np.all(C <= res['C_hi'] + 1e-12)


def test_bands_input_validation():
    C, ST = np.ones((5, 2)) / 2, np.ones((2, 4))
    with pytest.raises(ValueError, match='shapes'):
        mcr_bands(C, np.ones((3, 4)))
    with pytest.raises(ValueError, match='negative'):
        mcr_bands(-C, ST)
    with pytest.raises(ValueError, match='closure'):
        mcr_bands(C * 3, ST, closure=True)


# ------------------------------------- constraints on initial estimates
def _recorder():
    """ post_half_fcn that keeps every (C, S^T) pair the loop works with """
    seen = []
    return seen, lambda C, ST, D, D_calc: seen.append((C.copy(), ST.copy()))


def _check_c(Cm):
    assert Cm.min() >= 0
    assert_allclose(Cm.sum(axis=1), 1, atol=1e-12)


@pytest.mark.parametrize('max_iter', [1, 50])
def test_initial_c_estimate_is_constrained(kinetic, max_iter):
    """ A C start that violates closure/non-negativity is constrained, so
    every pair the loop uses, and the recorded optimum, obey the
    constraints """
    D, C = kinetic
    C0 = 2 * C + 0.05                                  # rows sum to ~2.15
    C0[5, 1] = -0.3                                    # a negative entry
    C0_copy = C0.copy()
    seen, rec = _recorder()
    m = _mcr(max_iter=max_iter)
    m.fit(D, C=C0, post_half_fcn=rec)
    for Cm, Sm in seen + [(m.C_, m.ST_), (m.C_opt_, m.ST_opt_)]:
        _check_c(Cm)
        assert Sm.min() >= 0
    assert_array_equal(C0, C0_copy)                    # caller's array intact


@pytest.mark.parametrize('max_iter', [1, 50])
def test_initial_st_estimate_is_constrained(kinetic, max_iter):
    D, _ = kinetic
    ST0 = ST_TRUE + 0.05 * np.random.default_rng(7).standard_normal(
        ST_TRUE.shape)                                 # noisy: has negatives
    assert ST0.min() < 0
    ST0_copy = ST0.copy()
    seen, rec = _recorder()
    m = _mcr(max_iter=max_iter)
    m.fit(D, ST=ST0, post_half_fcn=rec)
    assert len(seen) == 2 * max_iter or m.n_iter < max_iter
    for Cm, Sm in seen + [(m.C_, m.ST_), (m.C_opt_, m.ST_opt_)]:
        _check_c(Cm)
        assert Sm.min() >= 0
    assert_array_equal(ST0, ST0_copy)


def test_initial_estimates_with_fixed_components(kinetic):
    """ c_fix / st_fix keep their given values; the rest is constrained """
    D, C = kinetic
    C0 = 2 * C
    ST0 = ST_TRUE.copy()
    ST0[2, :5] = -0.1                                  # violates nonneg
    m = McrAR(max_iter=1, c_regr=NNLS(), st_regr=NNLS(),
              c_constraints=[ConstraintNonneg()],
              st_constraints=[ConstraintNonneg()])
    m.fit(D, C=C0, ST=ST0, c_fix=[0], st_fix=[2], c_first=True)
    assert_array_equal(m.ST_[2], ST0[2])               # fixed: kept as given
    assert_array_equal(m.C_[:, 0], C0[:, 0])


def test_no_constraints_leaves_initial_estimate(kinetic):
    D, _ = kinetic
    ST0 = -np.abs(ST_TRUE)
    seen, rec = _recorder()
    m = McrAR(max_iter=1, c_constraints=[], st_constraints=[])
    m.fit(D, ST=ST0, post_half_fcn=rec)
    assert_array_equal(seen[0][1], ST0)                # used as given
