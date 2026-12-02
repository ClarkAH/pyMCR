""" Tests for ConstraintEqual, ConstraintUnimodal, ConstraintKinetic,
ConstraintNorm zero rows, kinetics models and weighted regressors """
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import pytest
from scipy.linalg import expm

from pymcr.constraints import (ConstraintEqual, ConstraintUnimodal,
                               ConstraintKinetic, ConstraintNorm,
                               _unimodal_fit, _isotonic_fit)
from pymcr.kinetics import FirstOrderKinetics
from pymcr.regressors import OLS, NNLS


# ----------------------------------------------------------- ConstraintNorm
@pytest.mark.parametrize('copy', [True, False])
@pytest.mark.parametrize('axis', [0, -1])
def test_norm_zero_rows_stay_zero(copy, axis):
    A = np.array([[1., 3.], [0., 0.]])
    if axis == 0:
        A = A.T.copy()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        out = ConstraintNorm(axis=axis, copy=copy).transform(A)
    expected = np.array([[0.25, 0.75], [0., 0.]])
    assert_allclose(out, expected if axis == -1 else expected.T)


# ---------------------------------------------------------- ConstraintEqual
def test_equal_sets_known_values_only():
    values = np.full((4, 3), np.nan)
    values[0] = [1, 0, 0]
    values[2:, 2] = 0
    A = np.arange(12, dtype=float).reshape(4, 3)
    out = ConstraintEqual(values, copy=True).transform(A)
    assert_array_equal(out[0], [1, 0, 0])
    assert_array_equal(out[2:, 2], 0)
    assert_array_equal(out[1], A[1])
    assert_array_equal(out[2:, :2], A[2:, :2])
    assert A[0, 1] == 1                       # copy=True leaves input alone

    ConstraintEqual(values).transform(A)      # in place
    assert_array_equal(A, out)


def test_equal_shape_mismatch():
    with pytest.raises(ValueError, match='shape'):
        ConstraintEqual(np.zeros((2, 2))).transform(np.zeros((3, 2)))


# ------------------------------------------------------- ConstraintUnimodal
def _brute_unimodal(y):
    best = None
    for m in range(len(y) + 1):
        parts = []
        if m:
            parts.append(_isotonic_fit(y[:m]))
        if m < len(y):
            parts.append(_isotonic_fit(y[m:][::-1])[::-1])
        f = np.concatenate(parts)
        e = ((f - y)**2).sum()
        if best is None or e < best[0]:
            best = (e, f)
    return best


def test_unimodal_fit_optimal_and_unimodal():
    rng = np.random.default_rng(0)
    for trial in range(100):
        n = int(rng.integers(1, 30))
        y = rng.standard_normal(n) + 3 * np.sin(np.linspace(0, 3, n))
        f = _unimodal_fit(y)
        d = np.diff(f)
        peak = int(np.argmax(f))
        assert np.all(d[:peak] >= -1e-12) and np.all(d[peak:] <= 1e-12)
        assert_allclose(((f - y)**2).sum(), _brute_unimodal(y)[0],
                        atol=1e-10)


def test_unimodal_leaves_unimodal_unchanged():
    y = np.array([0., 1, 3, 3, 2, 0.5])
    assert_allclose(_unimodal_fit(y), y)
    assert_allclose(_unimodal_fit(y[::-1]), y[::-1])


def test_unimodal_constraint_axis_components():
    rng = np.random.default_rng(1)
    C = np.abs(rng.standard_normal((20, 3)))
    out = ConstraintUnimodal(components=[1], copy=True).transform(C)
    assert_array_equal(out[:, [0, 2]], C[:, [0, 2]])
    assert_allclose(out[:, 1], _unimodal_fit(C[:, 1]))
    outT = ConstraintUnimodal(axis=1, copy=True).transform(C.T)
    assert_allclose(outT, ConstraintUnimodal(copy=True).transform(C).T)
    with pytest.raises(ValueError, match='axis'):
        ConstraintUnimodal(axis=2)


# ------------------------------------------------------------- kinetics
@pytest.mark.parametrize('rates', [[0.8, 0.3], [0.5, 0.5]])
def test_first_order_matches_expm(rates):
    t = np.linspace(0, 10, 40)
    m = FirstOrderKinetics(t, [(0, 1), (1, 2)])
    ref = np.array([expm(m.rate_matrix(rates) * ti) @ m.c0 for ti in t])
    assert_allclose(m(rates), ref, atol=1e-12)
    assert_allclose(m(rates).sum(axis=1), 1)        # mass balance


def test_first_order_analytic_and_reversible():
    t = np.linspace(0, 10, 40)
    k1, k2 = 0.8, 0.3
    A = np.exp(-k1 * t)
    B = k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    assert_allclose(FirstOrderKinetics(t, [(0, 1), (1, 2)])([k1, k2]),
                    np.c_[A, B, 1 - A - B], atol=1e-12)
    eq = FirstOrderKinetics(np.array([50.]), [(0, 1), (1, 0)])([2., 1.])
    assert_allclose(eq[0], [1 / 3, 2 / 3])          # K = k1/k2 = 2


def test_first_order_errors():
    t = np.linspace(0, 1, 5)
    with pytest.raises(ValueError, match='reactions'):
        FirstOrderKinetics(t, [(0, 0)])
    with pytest.raises(ValueError, match='c0'):
        FirstOrderKinetics(t, [(0, 1)], c0=[1, 0, 0])
    with pytest.raises(ValueError, match='rate constants'):
        FirstOrderKinetics(t, [(0, 1)])([1., 2.])


def test_kinetic_constraint_recovers_rates():
    t = np.linspace(0, 10, 80)
    model = FirstOrderKinetics(t, [(0, 1), (1, 2)])
    rng = np.random.default_rng(2)
    C_noisy = model([0.8, 0.3]) + 0.01 * rng.standard_normal((80, 3))
    kin = ConstraintKinetic(model, [0.2, 0.05], copy=True)
    out = kin.transform(C_noisy)
    assert_allclose(kin.params_, [0.8, 0.3], rtol=0.05)
    assert_allclose(out, model(kin.params_))
    assert_allclose(kin.scales_, 1)


def test_kinetic_constraint_scale_and_components():
    t = np.linspace(0, 10, 60)
    model = FirstOrderKinetics(t, [(0, 1)])
    C = np.c_[model([0.5]) * [2.0, 3.0], np.ones(60)]
    kin = ConstraintKinetic(model, [0.1], components=[0, 1], scale=True,
                            copy=True)
    out = kin.transform(C)
    assert_allclose(kin.params_, [0.5], rtol=1e-6)
    assert_allclose(kin.scales_, [2.0, 3.0], rtol=1e-6)
    assert_array_equal(out[:, 2], 1)                # untouched column

    bad = ConstraintKinetic(model, [0.1], copy=True)  # 2 cols vs 3
    with pytest.raises(ValueError, match='model returned shape'):
        bad.transform(C)


# --------------------------------------------------- weighted regressors
@pytest.mark.parametrize('Regr', [OLS, NNLS])
def test_weighted_regression_matches_scaled_problem(Regr):
    rng = np.random.default_rng(3)
    A = rng.random((40, 3))
    B = rng.random((40, 6))
    for W in (rng.uniform(0.1, 5, (40, 6)),                       # general
              np.outer(rng.uniform(0.1, 5, 40), rng.uniform(1, 2, 6))):  # sep.
        r = Regr()
        r.fit(A, B, weights=W)
        for j in range(6):
            sw = np.sqrt(W[:, j])
            ref = Regr()
            ref.fit(A * sw[:, None], B[:, j] * sw)
            assert_allclose(r.X_[:, j], ref.X_, rtol=1e-8, atol=1e-10)
        sse = (W * (A @ r.X_ - B)**2).sum(axis=0)
        # OLS: squared (lstsq convention); NNLS: 2-norm (scipy nnls)
        assert_allclose(r.residual_, sse if Regr is OLS else np.sqrt(sse))


@pytest.mark.parametrize('Regr', [OLS, NNLS])
def test_weighted_regression_uniform_equals_unweighted(Regr):
    rng = np.random.default_rng(4)
    A, B = rng.random((30, 3)), rng.random((30, 5))
    r1, r2 = Regr(), Regr()
    r1.fit(A, B)
    r2.fit(A, B, weights=np.full(B.shape, 7.0))
    assert_allclose(r1.X_, r2.X_, atol=1e-10)


def test_weighted_regression_errors():
    A, B = np.ones((5, 2)), np.ones((5, 3))
    with pytest.raises(ValueError, match='shape'):
        OLS().fit(A, B, weights=np.ones((5, 2)))
    with pytest.raises(ValueError, match='finite'):
        NNLS().fit(A, B, weights=-np.ones((5, 3)))
