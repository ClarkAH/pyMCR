"""
Testing pymcr.metrics

"""

import numpy as np

from numpy.testing import (assert_equal, assert_array_equal,
                           assert_allclose)

import pytest

from pymcr.mcr import McrAR
from pymcr.metrics import (mse, r_factor, lof, variance_explained,
                           chi_square, reduced_chi_square, fit_report)


@pytest.fixture
def small():
    """ 2 samples x 3 features with hand-checkable residuals """
    D = np.array([[1., 2., 2.],
                  [0., 3., 4.]])
    D_calc = np.array([[1., 2., 1.],
                       [0., 3., 2.]])
    # r = [[0, 0, 1], [0, 0, 2]];  sum r^2 = 5;  sum D^2 = 9 + 25 = 34
    C = np.ones((2, 1))
    ST = np.ones((1, 3))
    return C, ST, D, D_calc


def test_mse():
    A = np.ones((3,3))
    B = np.eye(3)
    assert_allclose(mse(None, None, A, B), 6 / 9)


def test_mse_axis(small):
    C, ST, D, D_calc = small
    assert_allclose(mse(C, ST, D, D_calc, axis=1), [1 / 3, 4 / 3])
    assert_allclose(mse(C, ST, D, D_calc, axis=0), [0, 0, 2.5])


def test_r_factor_lof_variance_explained(small):
    C, ST, D, D_calc = small
    assert_allclose(r_factor(C, ST, D, D_calc), 5 / 34)
    assert_allclose(lof(C, ST, D, D_calc), 100 * np.sqrt(5 / 34))
    assert_allclose(variance_explained(C, ST, D, D_calc), 100 * (1 - 5 / 34))

    assert_allclose(r_factor(C, ST, D, D_calc, axis=1), [1 / 9, 4 / 25])
    assert_allclose(lof(C, ST, D, D_calc, axis=1),
                    [100 / 3, 100 * 2 / 5])
    assert_allclose(variance_explained(C, ST, D, D_calc, axis=1),
                    [100 * 8 / 9, 100 * 21 / 25])
    assert_allclose(r_factor(C, ST, D, D_calc, axis=0), [0, 0, 5 / 20])


def test_perfect_fit():
    D = np.random.RandomState(0).rand(4, 6)
    assert r_factor(None, None, D, D) == 0
    assert lof(None, None, D, D) == 0
    assert variance_explained(None, None, D, D) == 100


def test_chi_square(small):
    C, ST, D, D_calc = small
    assert_allclose(chi_square(C, ST, D, D_calc), 5)
    assert_allclose(chi_square(C, ST, D, D_calc, sigma=0.5), 20)
    assert_allclose(chi_square(C, ST, D, D_calc, axis=1), [1, 4])

    # per-sample sigma, broadcast as (n_samples, 1)
    sigma = np.array([[1.], [2.]])
    assert_allclose(chi_square(C, ST, D, D_calc, sigma=sigma, axis=1), [1, 1])

    for bad in (0, -1, np.nan):
        with pytest.raises(ValueError, match='sigma'):
            chi_square(C, ST, D, D_calc, sigma=bad)


def test_reduced_chi_square_degrees_of_freedom():
    rng = np.random.RandomState(0)
    n_samples, n_features, k = 20, 50, 3
    D = rng.rand(n_samples, n_features)
    D_calc = D + 0.1
    C = np.ones((n_samples, k))
    ST = np.ones((k, n_features))
    chi2 = 0.01 * n_samples * n_features

    nu = n_samples * n_features - k * (n_samples + n_features - k)
    assert_allclose(reduced_chi_square(C, ST, D, D_calc), chi2 / nu)
    # k may come from ST alone
    assert_allclose(reduced_chi_square(None, ST, D, D_calc), chi2 / nu)
    assert_allclose(reduced_chi_square(C, ST, D, D_calc, axis=1),
                    np.full(n_samples, 0.01 * n_features / (n_features - k)))
    assert_allclose(reduced_chi_square(C, ST, D, D_calc, axis=0),
                    np.full(n_features, 0.01 * n_samples / (n_samples - k)))


def test_reduced_chi_square_noise_level():
    """ With sigma = true noise and the true model, value is ~1 """
    rng = np.random.RandomState(1)
    x = np.linspace(0, 1, 300)
    ST = np.vstack([np.exp(-(x - c)**2 / 0.01) for c in (.3, .6)])
    C = rng.rand(200, 2)
    sigma = 0.01
    D = C @ ST + sigma * rng.randn(200, 300)
    mcrar = McrAR(max_iter=100, tol_increase=1e3, tol_err_change=1e-12)
    mcrar.fit(D, ST=ST)
    val = reduced_chi_square(mcrar.C_opt_, mcrar.ST_opt_, D, mcrar.D_opt_,
                             sigma=sigma)
    assert 0.95 < val < 1.05


def test_reduced_chi_square_errors(small):
    C, ST, D, D_calc = small
    with pytest.raises(ValueError, match='C or ST'):
        reduced_chi_square(None, None, D, D_calc)
    with pytest.raises(ValueError, match='degrees of freedom'):
        reduced_chi_square(np.ones((2, 3)), None, D, D_calc, axis=1)


def test_shape_and_axis_validation(small):
    C, ST, D, D_calc = small
    with pytest.raises(ValueError, match='same shape'):
        r_factor(C, ST, D, D_calc[:, :2])
    with pytest.raises(ValueError, match='axis'):
        lof(C, ST, D, D_calc, axis=2)


def test_fit_report(small):
    C, ST, D, D_calc = small
    rep = fit_report(C, ST, D, D_calc)
    assert_allclose(rep['r_factor'], 5 / 34)
    assert_allclose(rep['lof'], 100 * np.sqrt(5 / 34))
    assert_allclose(rep['chi_square'], 5)
    assert_allclose(rep['lof_per_sample'], [100 / 3, 40])
    assert rep['r_factor_per_sample'].shape == (2,)
    assert rep['reduced_chi_square_per_sample'].shape == (2,)
    assert set(rep) == {
        'mse', 'r_factor', 'lof', 'variance_explained', 'chi_square',
        'reduced_chi_square', 'r_factor_per_sample', 'lof_per_sample',
        'chi_square_per_sample', 'reduced_chi_square_per_sample'}

    # D_calculated defaults to C @ ST
    rep2 = fit_report(C, ST, D)
    assert_allclose(rep2['r_factor'], r_factor(C, ST, D, C @ ST))


@pytest.mark.parametrize('err_fcn', [r_factor, lof, chi_square,
                                     reduced_chi_square])
def test_err_fcn_gives_same_solution_as_mse(err_fcn):
    """ Monotonic in the residual sum of squares -> same McrAR solution """
    rng = np.random.RandomState(2)
    x = np.linspace(0, 1, 120)
    ST = np.vstack([np.exp(-(x - c)**2 / 0.01) for c in (.3, .5, .7)])
    C = rng.dirichlet(np.ones(3), 60)
    D = C @ ST + 1e-3 * rng.randn(60, 120)
    ST_guess = ST + 0.2 * rng.rand(*ST.shape)

    ref = McrAR(max_iter=30)
    ref.fit(D, ST=ST_guess)
    alt = McrAR(max_iter=30, err_fcn=err_fcn)
    alt.fit(D, ST=ST_guess)

    assert_equal(alt.n_iter_opt, ref.n_iter_opt)
    assert_allclose(alt.C_opt_, ref.C_opt_)
    assert_allclose(alt.ST_opt_, ref.ST_opt_)
    assert_allclose(err_fcn(alt.C_opt_, alt.ST_opt_, D, alt.D_opt_),
                    min(alt.err))
