"""
Metrics used in pyMCR

All functions take C, ST, D_actual, D_calculated (in that order), so the
lower-is-better ones (mse, r_factor, lof, chi_square, reduced_chi_square) can
be passed to McrAR as err_fcn. variance_explained is higher-is-better and is
for reporting only.

Conventions
-----------
D is shaped (n_samples, n_features), e.g. (n_spectra, n_energies), and the
residual is r = D_actual - D_calculated.

-   axis=None (default): one value for the whole data set
-   axis=1: one value per sample (spectrum), summed over features
-   axis=0: one value per feature (e.g. energy point), summed over samples

To evaluate a fit over a restricted range (e.g. an XANES energy window), pass
sliced arrays, e.g. ``r_factor(C, ST[:, m], D[:, m], D_calc[:, m])``.

Choosing err_fcn
----------------
mse, r_factor, lof, chi_square and reduced_chi_square (with a fixed sigma) are
all monotonic functions of the residual sum of squares, so McrAR reaches the
same solution with any of them. What changes is the meaning of the err
attribute and of the stopping tolerances: tol_err_change is absolute, in units
of the metric, and tol_increase is relative (e.g. a relative increase in lof
is about half that in r_factor).

References
----------
-   R-factor: as reported by Athena/Larch linear-combination fitting,
    sum(r**2) / sum(d**2).
-   LOF and variance explained: as reported by MCR-ALS (Jaumot et al.,
    Chemometr. Intell. Lab. Syst. 76, 101 (2005)).
"""

import numpy as np

__all__ = ['mse', 'r_factor', 'lof', 'variance_explained', 'chi_square',
           'reduced_chi_square', 'fit_report']


def _residual(D_actual, D_calculated):
    D_actual = np.asanyarray(D_actual)
    D_calculated = np.asanyarray(D_calculated)
    if D_actual.shape != D_calculated.shape:
        raise ValueError('D_actual and D_calculated must have the same shape; '
                         'got {} and {}'.format(D_actual.shape,
                                                D_calculated.shape))
    return D_actual, D_actual - D_calculated


def _check_axis(axis):
    if axis not in (None, 0, 1):
        raise ValueError('axis must be None, 0 or 1; got {!r}'.format(axis))


def mse(C, ST, D_actual, D_calculated, axis=None):
    """ Mean square error: mean(r**2) """
    _check_axis(axis)
    _, r = _residual(D_actual, D_calculated)
    return (r**2).mean(axis=axis)


def r_factor(C, ST, D_actual, D_calculated, axis=None):
    """
    R-factor, as used in XAS linear-combination fitting (Athena/Larch):
    sum(r**2) / sum(D_actual**2). 0 is a perfect fit.
    """
    _check_axis(axis)
    D_actual, r = _residual(D_actual, D_calculated)
    return (r**2).sum(axis=axis) / (D_actual**2).sum(axis=axis)


def lof(C, ST, D_actual, D_calculated, axis=None):
    """
    Lack of fit (%), as used in MCR-ALS:
    100 * sqrt(sum(r**2) / sum(D_actual**2)) = 100 * sqrt(r_factor).
    """
    return 100 * np.sqrt(r_factor(C, ST, D_actual, D_calculated, axis=axis))


def variance_explained(C, ST, D_actual, D_calculated, axis=None):
    """
    Variance explained (%), as reported by MCR-ALS ("R^2"):
    100 * (1 - sum(r**2) / sum(D_actual**2)) = 100 * (1 - r_factor).

    This is uncentered (relative to zero, not the mean), unlike the
    coefficient of determination in e.g. scikit-learn. Higher is better, so
    do not use it as McrAR's err_fcn.
    """
    return 100 * (1 - r_factor(C, ST, D_actual, D_calculated, axis=axis))


def chi_square(C, ST, D_actual, D_calculated, sigma=1.0, axis=None):
    """
    Chi-square: sum((r / sigma)**2).

    sigma is the measurement uncertainty (noise standard deviation): a scalar
    or an array broadcastable to D, e.g. shape (n_samples, 1) for one value
    per spectrum. With the default sigma=1 this is the unweighted residual
    sum of squares that Athena reports as chi-square for linear-combination
    fits.
    """
    _check_axis(axis)
    _, r = _residual(D_actual, D_calculated)
    sigma = np.asanyarray(sigma, dtype=float)
    if np.any(~(sigma > 0)):
        raise ValueError('sigma must be > 0')
    return ((r / sigma)**2).sum(axis=axis)


def _n_components(C, ST):
    if C is not None:
        return np.shape(C)[-1]
    if ST is not None:
        return np.shape(ST)[0]
    raise ValueError('C or ST is required to count the fitted parameters')


def reduced_chi_square(C, ST, D_actual, D_calculated, sigma=1.0, axis=None):
    """
    Reduced chi-square: chi_square / nu, where nu = N - n_params.

    For k components (from C or ST):

    -   axis=None: N = n_samples * n_features and
        n_params = k * (n_samples + n_features - k), the number of free
        parameters of a rank-k bilinear model (C S^T up to rotation).
    -   axis=1 (per sample): nu = n_features - k, as in XAS linear-combination
        fitting of each spectrum with k weights and fixed component spectra.
    -   axis=0 (per feature): nu = n_samples - k.

    With sigma equal to the true noise level, values near 1 indicate a fit
    to within the noise; with the default sigma=1, only relative comparisons
    (e.g. between numbers of components) are meaningful, as in Athena.
    """
    _check_axis(axis)
    chi2 = chi_square(C, ST, D_actual, D_calculated, sigma=sigma, axis=axis)
    n_samples, n_features = np.shape(D_actual)
    k = _n_components(C, ST)
    if axis is None:
        nu = n_samples * n_features - k * (n_samples + n_features - k)
    elif axis == 1:
        nu = n_features - k
    else:
        nu = n_samples - k
    if nu <= 0:
        raise ValueError('No degrees of freedom left (nu = {}) for {} '
                         'components'.format(nu, k))
    return chi2 / nu


def fit_report(C, ST, D_actual, D_calculated=None, sigma=1.0):
    """
    All fit-quality metrics for a fitted model, overall and per sample.

    Parameters
    ----------
    C : ndarray
        Concentrations, shape (n_samples, n_components), e.g. McrAR.C_opt_
    ST : ndarray
        Spectra, shape (n_components, n_features), e.g. McrAR.ST_opt_
    D_actual : ndarray
        Data, shape (n_samples, n_features)
    D_calculated : ndarray, optional
        Model; defaults to C @ ST
    sigma : float or ndarray
        Noise standard deviation for chi-square (see chi_square)

    Returns
    -------
    dict
        Scalars 'mse', 'r_factor', 'lof', 'variance_explained', 'chi_square',
        'reduced_chi_square', and per-sample arrays (shape (n_samples,))
        'r_factor_per_sample', 'lof_per_sample', 'chi_square_per_sample',
        'reduced_chi_square_per_sample'.
    """
    if D_calculated is None:
        D_calculated = np.asanyarray(C) @ np.asanyarray(ST)
    args = (C, ST, D_actual, D_calculated)
    report = {
        'mse': mse(*args),
        'r_factor': r_factor(*args),
        'lof': lof(*args),
        'variance_explained': variance_explained(*args),
        'chi_square': chi_square(*args, sigma=sigma),
        'reduced_chi_square': reduced_chi_square(*args, sigma=sigma),
        'r_factor_per_sample': r_factor(*args, axis=1),
        'lof_per_sample': lof(*args, axis=1),
        'chi_square_per_sample': chi_square(*args, sigma=sigma, axis=1),
        'reduced_chi_square_per_sample': reduced_chi_square(
            *args, sigma=sigma, axis=1),
    }
    return report
