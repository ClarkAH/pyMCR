""" Tests for pymcr.outliers and the init_exclude option """
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymcr.outliers import (neighbour_outliers, residual_outliers,
                            outlier_sigma)
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS, OLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm
from pymcr.spa import spa

NOISE = 1e-3


def _data(n=300, m=200, seed=0, runs=1):
    """ A -> B -> C time series, Gaussian spectra, white noise """
    rng = np.random.default_rng(seed)
    t = np.tile(np.linspace(0, 10, n // runs), runs)
    k1, k2 = 0.3, 0.1
    A = np.exp(-k1 * t)
    B = k1 / (k2 - k1) * (np.exp(-k1 * t) - np.exp(-k2 * t))
    C = np.stack([A, B, 1 - A - B], axis=1)
    x = np.arange(m)
    ST = np.stack([np.exp(-0.5 * ((x - c) / 15.0)**2) + 0.2
                   for c in (60, 100, 140)])
    D_clean = C @ ST
    D = D_clean + NOISE * rng.standard_normal(D_clean.shape)
    run_id = np.repeat(np.arange(runs), n // runs)
    return D, D_clean, C, ST, run_id


def _contaminate(D, seed=1):
    rng = np.random.default_rng(seed)
    Dc = D.copy()
    m = D.shape[1]
    Dc[50] += 0.02 * np.sin(np.arange(m) / 5)        # wavy artefact
    Dc[120] *= 0.95                                    # normalization error
    Dc[121, m // 2:] += 0.02                           # step, adjacent to 120
    Dc[230] += 10 * NOISE * rng.standard_normal(m)     # very noisy spectrum
    glitches = [30, 31, 170]
    Dc[:, glitches] += 12 * NOISE * rng.standard_normal((D.shape[0], 3))
    return Dc, [50, 120, 121, 230], glitches


def _no_warnings(fcn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        return fcn(*args, **kwargs)


# ------------------------------------------------------ neighbour_outliers
@pytest.mark.parametrize('use_sigma', [False, True])
@pytest.mark.parametrize('runs', [1, 3])
def test_neighbour_clean_data_nothing_flagged(use_sigma, runs):
    D, _, _, _, run_id = _data(runs=runs)
    sigma = NOISE if use_sigma else None
    res = _no_warnings(neighbour_outliers, D, runs=run_id, sigma=sigma)
    assert res['spectra'].size == 0
    assert res['energies'].size == 0
    assert res['suspect_spectra'] == [] and res['suspect_energies'] == []
    assert np.nanmax(res['spectrum_ratio']) < 1.5
    assert res['shape'] == D.shape
    assert outlier_sigma(res) is None


def test_neighbour_finds_spectra_and_glitches():
    D, *_ = _data()
    Dc, bad, glitches = _contaminate(D)
    res = _no_warnings(neighbour_outliers, Dc)
    assert_array_equal(res['spectra'], bad)
    assert_array_equal(res['energies'], glitches)
    assert np.all(res['spectrum_ratio'][bad] > 1.5)


def test_neighbour_run_edges():
    D, _, _, _, run_id = _data(runs=3)
    for h in (1, 2):
        res = _no_warnings(neighbour_outliers, D, runs=run_id, half_window=h)
        assert np.all(np.isfinite(res['spectrum_ratio']))   # all scored
        assert res['spectra'].size == 0
        # edges (extrapolated) on the same scale as the interior
        edges = [0, 99, 100, 199, 200, 299]
        assert np.all(res['spectrum_ratio'][edges] < 1.5)
    # bad spectra at a run edge and inside a run are both found, without
    # making their neighbours look bad
    Dc = D.copy()
    Dc[[100, 150, 299]] += 0.05
    res = _no_warnings(neighbour_outliers, Dc, runs=run_id)
    assert_array_equal(res['spectra'], [100, 150, 299])


def test_neighbour_block_is_suspect_not_flagged():
    D, *_ = _data()
    Dc = D.copy()
    rng = np.random.default_rng(5)          # 6 consecutive noisy spectra
    Dc[150:156] += 5 * NOISE * rng.standard_normal((6, D.shape[1]))
    with pytest.warns(UserWarning, match='deviating spectra'):
        res = neighbour_outliers(Dc)
    assert not np.any((res['spectra'] >= 150) & (res['spectra'] < 156))
    assert len(res['suspect_spectra']) == 1
    a, b = res['suspect_spectra'][0]
    assert a <= 150 and b >= 156 and b - a <= 10


def test_neighbour_short_block_flagged():
    D, *_ = _data()
    Dc = D.copy()
    rng = np.random.default_rng(5)          # 3 = max_block_spectra
    Dc[150:153] += 5 * NOISE * rng.standard_normal((3, D.shape[1]))
    res = _no_warnings(neighbour_outliers, Dc)
    assert_array_equal(res['spectra'], [150, 151, 152])
    with pytest.warns(UserWarning):
        res = neighbour_outliers(Dc, max_block_spectra=2)
    assert res['spectra'].size == 0


def test_neighbour_conservative_thresholds():
    D, *_ = _data()
    Dc = D.copy()
    Dc[100] += 1.6 * NOISE * np.random.default_rng(3).standard_normal(
        D.shape[1])                         # ratio ~ 1.65, clear but mild
    assert 100 in neighbour_outliers(Dc)['spectra']
    assert 100 not in neighbour_outliers(Dc, min_ratio=2.0)['spectra']
    assert 100 not in neighbour_outliers(Dc, threshold=1e3)['spectra']


@pytest.mark.parametrize('kwargs, err', [
    (dict(half_window=0), ValueError), (dict(half_window=1.5), ValueError),
    (dict(threshold=0), ValueError), (dict(min_ratio=0.5), ValueError),
    (dict(spectrum_window=2), ValueError), (dict(energy_window=True),
                                            ValueError),
    (dict(max_block_spectra=0), ValueError),
    (dict(runs=np.zeros(5)), ValueError),
    (dict(sigma=np.ones(7)), ValueError), (dict(sigma=0.0), ValueError)])
def test_neighbour_validation(kwargs, err):
    D, *_ = _data()
    with pytest.raises(err):
        neighbour_outliers(D, **kwargs)


def test_neighbour_bad_data():
    with pytest.raises(ValueError):
        neighbour_outliers(np.ones(10))
    D, *_ = _data()
    D[3, 3] = np.nan
    with pytest.raises(ValueError):
        neighbour_outliers(D)
    with pytest.raises(ValueError, match='too few spectra'):
        neighbour_outliers(np.ones((2, 20)))


# ------------------------------------------------------- residual_outliers
def test_residual_clean_and_contaminated():
    D, D_clean, *_ = _data()
    res = _no_warnings(residual_outliers, D, D_clean, sigma=NOISE)
    assert res['spectra'].size == 0 and res['energies'].size == 0
    Dc, bad, glitches = _contaminate(D)
    res = _no_warnings(residual_outliers, Dc, D_clean)
    assert_array_equal(res['spectra'], bad)
    assert_array_equal(res['energies'], glitches)
    assert res['method'] == 'residual_outliers'


def test_residual_missing_component_not_flagged():
    """ Too few components: structured misfit is reported, not flagged """
    D, *_ = _data()
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    D2 = (U[:, :2] * s[:2]) @ Vt[:2]        # best rank-2 fit
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # suspects may be reported
        res = residual_outliers(D, D2)
    assert res['spectra'].size == 0
    assert res['energies'].size == 0


def test_residual_structured_energy_is_suspect():
    D, D_clean, C, *_ = _data()
    D_fit = D_clean.copy()
    D_fit[:, 100] += 0.01 * C[:, 1]         # misfit following a concentration
    with pytest.warns(UserWarning, match='smoothly in time'):
        res = residual_outliers(D, D_fit)
    assert 100 not in res['energies']
    assert (100, 101) in res['suspect_energies']


def test_residual_validation():
    D, D_clean, *_ = _data()
    with pytest.raises(ValueError):
        residual_outliers(D, D_clean[:-1])
    with pytest.raises(ValueError):
        residual_outliers(D, D_clean, sigma=-1.0)
    assert residual_outliers(D, D_clean, spectrum_window=None)[
        'spectra'].size == 0


# ----------------------------------------------------------- outlier_sigma
def test_outlier_sigma_nothing_flagged_returns_input():
    D, *_ = _data()
    res = neighbour_outliers(D)
    assert outlier_sigma(res) is None
    sig = np.full(D.shape, NOISE)
    assert outlier_sigma(res, sig) is sig


@pytest.mark.parametrize('method', ['huber', 'inflate', 'hard'])
def test_outlier_sigma_factors(method):
    D, *_ = _data()
    Dc, bad, glitches = _contaminate(D)
    res = neighbour_outliers(Dc)
    s = outlier_sigma(res, NOISE, method=method)
    rho_s = res['spectrum_ratio'][bad]
    rho_e = res['energy_ratio'][glitches]
    f = {'huber': np.sqrt, 'inflate': lambda r: r,
         'hard': lambda r: np.full_like(r, 1e3)}[method]
    clean_rows = np.setdiff1d(np.arange(D.shape[0]), bad)
    clean_cols = np.setdiff1d(np.arange(D.shape[1]), glitches)
    assert_allclose(s[np.ix_(clean_rows, clean_cols)], NOISE)
    assert_allclose(s[bad][:, clean_cols], NOISE * f(rho_s)[:, None]
                    * np.ones(clean_cols.size))
    assert_allclose(s[clean_rows][:, glitches], NOISE * f(rho_e)[None, :]
                    * np.ones((clean_rows.size, 1)))
    # separable: McrAR keeps the fast solver path
    mcr = McrAR(c_regr=NNLS(), st_regr=NNLS())
    mcr._setup_sigma(Dc, s)
    assert mcr._w_sep is not None


def test_outlier_sigma_validation():
    D, *_ = _data()
    Dc, *_ = _contaminate(D)
    res = neighbour_outliers(Dc)
    with pytest.raises(ValueError, match='max_fraction'):
        outlier_sigma(res, max_fraction=0.005)
    with pytest.raises(ValueError):
        outlier_sigma(res, method='tukey')
    with pytest.raises(ValueError):
        outlier_sigma(res, sigma=np.ones(3))
    with pytest.raises(ValueError):
        outlier_sigma(res, sigma=0.0)
    with pytest.raises(ValueError):
        outlier_sigma(res, hard_factor=1.0)
    with pytest.raises(TypeError):
        outlier_sigma({'spectra': []})


# --------------------------------------------------------- MCR integration
def _fit(D, sigma=None, exclude=None):
    mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=200,
                c_constraints=[ConstraintNonneg(), ConstraintNorm()],
                st_constraints=[ConstraintNonneg()])
    mcr.fit(D, init='spa', n_components=3, sigma=sigma,
            init_exclude=exclude)
    return mcr


def test_mcr_recovers_clean_solution():
    D, *_ = _data()
    Dc, bad, _ = _contaminate(D)
    Dc[200] = 0.6 * Dc[200] + 0.5           # extreme spectrum, picked by SPA
    bad = sorted(bad + [200])
    clean = _fit(D)
    plain = _fit(Dc)
    res = neighbour_outliers(Dc)
    assert_array_equal(res['spectra'], bad)
    robust = _fit(Dc, sigma=outlier_sigma(res), exclude=res['spectra'])
    assert not set(robust.init_idx_) & set(bad)
    ok = np.setdiff1d(np.arange(D.shape[0]), bad)

    def err(m):
        return np.sqrt(np.mean((m.C_opt_[ok] - clean.C_opt_[ok])**2))
    assert err(robust) < 0.2 * err(plain)
    assert err(robust) < 0.01


def test_init_exclude_default_unchanged():
    D, *_ = _data()
    a, b = _fit(D), _fit(D, exclude=None)
    assert_array_equal(a.C_opt_, b.C_opt_)
    assert a.init_idx_ == b.init_idx_


@pytest.mark.parametrize('init', ['spa', 'simplisma'])
def test_init_exclude(init):
    D, *_ = _data()
    mcr = McrAR(c_regr=OLS(), st_regr=OLS(), max_iter=1)
    mcr.fit(D, init=init, n_components=3)
    first = list(mcr.init_idx_)
    mcr.fit(D, init=init, n_components=3, init_exclude=first[:1])
    assert first[0] not in mcr.init_idx_
    mask = np.zeros(D.shape[0], dtype=bool)
    mask[first] = True
    mcr.fit(D, init=init, n_components=3, init_exclude=mask)
    assert not set(mcr.init_idx_) & set(first)


def test_init_exclude_errors():
    D, *_ = _data()
    mcr = McrAR(max_iter=1)
    with pytest.raises(TypeError, match='efa'):
        mcr.fit(D, init='efa', n_components=3, init_exclude=[0])
    with pytest.raises(TypeError, match='only used with init'):
        mcr.fit(D, ST=D[:3], init_exclude=[0])
    with pytest.raises(ValueError):
        mcr.fit(D, init='spa', n_components=3, init_exclude=[D.shape[0]])
    with pytest.raises(ValueError):
        mcr.fit(D, init='spa', n_components=3,
                init_exclude=np.zeros(5, dtype=bool))
    with pytest.raises(ValueError):            # too few rows left
        mcr.fit(D[:4], init='spa', n_components=3, init_exclude=[0, 1])


def test_spa_exclude():
    D, *_ = _data()
    idx = spa(D, 3)
    idx2 = spa(D, 3, exclude=idx[:1])
    assert idx[0] not in idx2
    assert spa(D, 3, exclude=[]) == idx
    assert spa(D, 3, exclude=np.zeros(D.shape[0], dtype=bool)) == idx
