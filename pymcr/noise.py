"""
Noise models for weighted MCR (``McrAR.fit(..., sigma=...)``).

A per-element uncertainty matrix sigma (e.g. from the acquisition system)
can be passed to ``McrAR.fit`` directly. When sigma is separable,
sigma_ij = a_i * b_j (one factor per spectrum, one per energy), every
regression step shares one factorization and uses the fastest solver;
:func:`separable_sigma` finds the best separable approximation of a measured
sigma and reports how much it misses, to decide which to use.
"""
import numpy as _np

__all__ = ['separable_sigma', 'floor_sigma']


def separable_sigma(sigma, mask=None):
    """
    Best separable approximation sigma_ij ~ a_i * b_j of an uncertainty
    matrix, with a report of the misfit.

    Least squares on log(sigma): log a_i + log b_j is a two-way additive
    model, whose least-squares fit is given by the row and column means of
    log(sigma), i.e. a and b are geometric means. Working on the log scale
    makes the fit symmetric in relative error (a factor 2 too high counts
    as much as a factor 2 too low).

    Parameters
    ----------
    sigma : ndarray (n_samples, n_features)
        Uncertainties (finite, > 0), same layout as D (spectra as rows).
    mask : ndarray of bool, optional
        Elements to use for the fit (e.g. excluding glitches); all by
        default. The approximation and the report cover all elements.

    Returns
    -------
    sigma_sep : ndarray (n_samples, n_features)
        a[:, None] * b[None, :]
    info : dict
        'a' (n_samples,) per-spectrum factor; 'b' (n_features,) per-energy
        factor (geometric mean 1 over the fitted elements, so a carries the
        overall scale); and the misfit of ratio = sigma / sigma_sep:
        'r2_log' fraction of the variance of log(sigma) explained (1 =
        exactly separable), 'rms_log_ratio' (RMS of log(ratio); 0.1 is
        about 10 % typical deviation), 'ratio_percentiles' (1, 5, 50, 95,
        99 %), 'frac_within_10pct' and 'frac_within_25pct' (fraction of
        elements with ratio in [1/1.1, 1.1] and [1/1.25, 1.25]),
        'weight_efficiency' (relative efficiency of fitting with the
        approximate weights, see Notes).

    Notes
    -----
    'weight_efficiency' is, for a single location parameter, the variance
    with optimal weights 1/sigma**2 divided by the variance with the
    approximate weights 1/sigma_sep**2, averaged over spectra and over
    energies; 1 means no loss, 0.9 about 10 % larger variance. It is a rule
    of thumb for how much precision the approximation costs, not an exact
    figure for MCR.

    A noisy estimate of sigma is itself a source of error: weighting by
    1/sigma_hat**2 over-weights the elements whose uncertainty happens to
    be underestimated. A smooth (e.g. separable) model can therefore be the
    better choice even when the measured values are available.
    """
    sigma = _np.asarray(sigma, dtype=float)
    if sigma.ndim != 2:
        raise ValueError('sigma must be 2D (n_samples, n_features)')
    if not _np.all(_np.isfinite(sigma)) or _np.any(sigma <= 0):
        raise ValueError('sigma must be finite and > 0')
    if mask is None:
        mask = _np.ones(sigma.shape, dtype=bool)
    else:
        mask = _np.asarray(mask, dtype=bool)
        if mask.shape != sigma.shape:
            raise ValueError('mask must have the shape of sigma')
        if not (mask.any(axis=0).all() and mask.any(axis=1).all()):
            raise ValueError('mask must keep at least one element in every '
                             'row and column')

    L = _np.log(sigma)
    if mask.all():
        row = L.mean(axis=1)
        col = L.mean(axis=0) - row.mean()
    else:
        # additive two-way model with missing cells: alternating means
        Lm = _np.where(mask, L, 0.0)
        nr, nc = mask.sum(axis=1), mask.sum(axis=0)
        col = _np.zeros(sigma.shape[1])
        for _ in range(200):
            row = (Lm - mask * col).sum(axis=1) / nr
            col_new = (Lm - mask * row[:, None]).sum(axis=0) / nc
            if _np.max(_np.abs(col_new - col)) < 1e-12:
                col = col_new
                break
            col = col_new
        shift = (col[None, :] * mask).sum() / mask.sum()
        col = col - shift
        row = row + shift

    logfit = row[:, None] + col[None, :]
    sigma_sep = _np.exp(logfit)
    lr = L - logfit
    ratio = _np.exp(lr)
    var_L = L[mask].var()
    r2 = 1.0 - (lr[mask]**2).mean() / var_L if var_L > 0 else 1.0

    w, w0 = 1.0 / sigma**2, 1.0 / sigma_sep**2

    def _eff(axis):
        # var(optimal) / var(approx) of a weighted mean along axis
        opt = 1.0 / w.sum(axis=axis)
        approx = (w0**2 / w).sum(axis=axis) / w0.sum(axis=axis)**2
        return (opt / approx).mean()

    info = dict(
        a=_np.exp(row), b=_np.exp(col),
        r2_log=float(r2),
        rms_log_ratio=float(_np.sqrt((lr**2).mean())),
        ratio_percentiles=dict(zip((1, 5, 50, 95, 99),
                                   _np.percentile(ratio,
                                                  [1, 5, 50, 95, 99]))),
        frac_within_10pct=float(_np.mean(_np.abs(lr) <= _np.log(1.1))),
        frac_within_25pct=float(_np.mean(_np.abs(lr) <= _np.log(1.25))),
        weight_efficiency=float(0.5 * (_eff(0) + _eff(1))))
    return sigma_sep, info


def floor_sigma(sigma, floor=None, rel_floor=None):
    """
    sqrt(sigma**2 + floor**2): bound the weights 1/sigma**2 so that
    elements with (near-)zero reported uncertainty cannot dominate, and
    account for an uncertainty not in sigma (e.g. model error).

    Parameters
    ----------
    sigma : ndarray
    floor : float or ndarray, optional
        Absolute floor (broadcast against sigma).
    rel_floor : float, optional
        Floor as a fraction of the median of sigma. Combined in quadrature
        with floor when both are given.
    """
    sigma = _np.asarray(sigma, dtype=float)
    if not _np.all(_np.isfinite(sigma)) or _np.any(sigma < 0):
        raise ValueError('sigma must be finite and >= 0')
    f2 = 0.0
    if floor is not None:
        f2 = f2 + _np.asarray(floor, dtype=float)**2
    if rel_floor is not None:
        if rel_floor < 0:
            raise ValueError('rel_floor must be >= 0')
        f2 = f2 + (rel_floor * _np.median(sigma))**2
    out = _np.sqrt(sigma**2 + f2)
    if _np.any(out <= 0):
        raise ValueError('sigma is 0 somewhere and no positive floor was '
                         'given')
    return out
