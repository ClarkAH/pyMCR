""" Tests for the opt-in SIMPLISMA initialization of McrAR.fit """
import numpy as np
from numpy.testing import assert_array_equal

import pytest

from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg


@pytest.fixture(scope="function")
def dataset():
    """ Deterministic 3-component dataset; D is (n_samples, n_features) """
    n_samples, n_features = 61, 150
    x = np.linspace(0, 1, n_features)
    centers, widths = (0.25, 0.5, 0.75), (0.05, 0.06, 0.05)
    St_known = np.array([np.exp(-(x - c)**2 / (2 * w**2))
                         for c, w in zip(centers, widths)])

    # Smooth concentration profiles; samples 0, 30 and 60 are the purest.
    # An odd number of samples puts sample 30 exactly in the middle (pure):
    # with an even number, the two middle samples would be exactly equally
    # pure, and rounding (BLAS, CPU) would decide between them.
    t = np.linspace(0, 1, n_samples)
    C_known = np.vstack([np.clip(1 - 2 * t, 0, 1),
                         1 - np.abs(2 * t - 1),
                         np.clip(2 * t - 1, 0, 1)]).T
    C_known /= C_known.sum(axis=1, keepdims=True)

    D_known = C_known @ St_known
    yield C_known, D_known, St_known


@pytest.fixture
def no_plots(monkeypatch):
    """ Fail if anything tries to show a figure; report figures created """
    plt = pytest.importorskip('matplotlib.pyplot')
    plt.switch_backend('Agg')
    plt.close('all')

    def _fail(*args, **kwargs):
        raise AssertionError('plt.show() called during McrAR.fit')

    monkeypatch.setattr(plt, 'show', _fail)
    yield plt
    plt.close('all')


def test_simplisma_init_fit(dataset, no_plots, capsys):
    """ SIMPLISMA init: correct ST shape, good fit, no plots or prints """
    C_known, D_known, St_known = dataset
    n_components = St_known.shape[0]

    mcrar = McrAR(c_regr=NNLS(), st_regr=NNLS(),
                  c_constraints=[ConstraintNonneg()],
                  st_constraints=[ConstraintNonneg()], max_iter=200)
    mcrar.fit(D_known, init='simplisma', n_components=n_components)

    assert mcrar.ST_.shape == (n_components, D_known.shape[1])
    assert mcrar.C_.shape == (D_known.shape[0], n_components)
    assert mcrar.ST_opt_.shape == (n_components, D_known.shape[1])
    rel_err = (np.linalg.norm(mcrar.D_opt_ - D_known) /
               np.linalg.norm(D_known))
    assert rel_err < 1e-3

    assert no_plots.get_fignums() == []
    assert 'purest variable' not in capsys.readouterr().out


def test_simplisma_init_st_is_purest_rows(dataset):
    """ The ST estimate is the set of purest sample spectra (rows of D) """
    from pymcr.mcr import _simplisma_init_st
    _, D_known, St_known = dataset

    ST = _simplisma_init_st(D_known, 3)
    assert ST.shape == (3, D_known.shape[1])
    picked = []
    for row in ST:
        match = np.flatnonzero(np.all(np.isclose(D_known, row, rtol=0,
                                                 atol=1e-12), axis=1))
        assert match.size >= 1
        picked.append(int(match[0]))

    # Purest samples: the pure-component end points and the middle
    assert sorted(picked) == [0, 30, 60]

    # Noise parameter is passed through and changes nothing about shape
    assert _simplisma_init_st(D_known, 2, noise=0.5).shape == (2, D_known.shape[1])


def test_simplisma_init_fit_transform(dataset):
    """ fit_transform forwards the init kwargs """
    _, D_known, _ = dataset
    C = McrAR(max_iter=5).fit_transform(D_known, init='simplisma',
                                         n_components=2)
    assert C.shape == (D_known.shape[0], 2)


@pytest.mark.parametrize('n_components, exc', [
    (0, ValueError), (-1, ValueError), (62, ValueError),  # n_samples = 61
    (2.0, TypeError), ('3', TypeError), (True, TypeError), (None, TypeError)])
def test_simplisma_init_invalid_n_components(dataset, n_components, exc):
    _, D_known, _ = dataset
    with pytest.raises(exc, match='n_components'):
        McrAR().fit(D_known, init='simplisma', n_components=n_components)


def test_simplisma_init_n_components_upper_bound_features():
    """ n_components is also bounded by n_features """
    D = np.abs(np.random.RandomState(0).randn(10, 4)) + 0.1
    with pytest.raises(ValueError, match='min\\(n_samples, n_features\\) = 4'):
        McrAR().fit(D, init='simplisma', n_components=5)
    McrAR(max_iter=2).fit(D, init='simplisma', n_components=4)


def test_simplisma_init_invalid_inputs(dataset):
    C_known, D_known, St_known = dataset

    with pytest.raises(ValueError, match='init must be'):
        McrAR().fit(D_known, init='nmf', n_components=3)

    with pytest.raises(ValueError, match='2D'):
        McrAR().fit(D_known.ravel(), init='simplisma', n_components=3)

    with pytest.raises(ValueError, match='2D'):
        McrAR().fit(D_known[None], init='simplisma', n_components=3)

    for noise in (-1, np.nan, np.inf, 'five'):
        with pytest.raises(ValueError, match='simplisma_noise'):
            McrAR().fit(D_known, init='simplisma', n_components=3,
                        simplisma_noise=noise)

    # n_components without init is a mistake, not silently ignored
    with pytest.raises(TypeError, match='n_components'):
        McrAR().fit(D_known, ST=St_known, n_components=3)


def test_simplisma_init_never_replaces_given_estimates(dataset):
    """ init combined with C/ST (directly or via fit_kwargs) raises """
    C_known, D_known, St_known = dataset

    with pytest.raises(TypeError, match='cannot be combined'):
        McrAR().fit(D_known, ST=St_known, init='simplisma', n_components=3)

    with pytest.raises(TypeError, match='cannot be combined'):
        McrAR().fit(D_known, C=C_known, init='simplisma', n_components=3)

    with pytest.raises(TypeError, match='cannot be combined'):
        McrAR(fit_kwargs={'ST': St_known}).fit(D_known, init='simplisma',
                                               n_components=3)


def test_existing_c_st_initialization_unchanged(dataset):
    """ C/ST initialization gives identical results with the new defaults """
    C_known, D_known, St_known = dataset
    rng = np.random.RandomState(0)
    ST_guess = St_known + 0.1 * rng.rand(*St_known.shape)
    C_guess = C_known + 0.1 * rng.rand(*C_known.shape)

    for kwargs in ({'ST': ST_guess}, {'C': C_guess}):
        a = McrAR(max_iter=20, tol_increase=1e6)
        a.fit(D_known, **kwargs)
        b = McrAR(max_iter=20, tol_increase=1e6)
        b.fit(D_known, init=None, n_components=None, simplisma_noise=5.0,
              **kwargs)
        assert_array_equal(a.C_opt_, b.C_opt_)
        assert_array_equal(a.ST_opt_, b.ST_opt_)
        assert a.err == b.err

    # Missing estimate still raises the original TypeError
    with pytest.raises(TypeError, match='C or ST estimate must be provided'):
        McrAR().fit(D_known)


def test_direct_simplisma_pure_quiet_and_default(dataset, no_plots, caplog):
    """ simplisma.pure keeps its 4-arg call; plot/verbose are opt-out """
    import logging
    from pymcr.simplisma import simplisma
    _, D_known, _ = dataset

    with caplog.at_level(logging.INFO, logger='pymcr.simplisma'):
        S, C_u, C_c, LOF = simplisma.pure(D_known.T, 3, 5, False,
                                          plot=False, verbose=False)
    assert S.shape == (D_known.shape[1], 3)
    assert C_u.shape == (D_known.shape[0], 3)
    assert (C_c, LOF) == (0, 0)
    assert caplog.text == ''
    assert no_plots.get_fignums() == []

    # Default (positional-only) call still reports progress and plots
    no_plots.show = lambda *a, **k: None
    with caplog.at_level(logging.INFO, logger='pymcr.simplisma'):
        S2, _, _, _ = simplisma.pure(D_known.T, 3, 5, False)
    assert_array_equal(S, S2)
    assert 'purest variable 1' in caplog.text
    assert no_plots.get_fignums() != []
