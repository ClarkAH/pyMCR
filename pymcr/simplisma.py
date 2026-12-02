"""
SIMPLISMA (SIMPLe-to-use Interactive Self-modeling Mixture Analysis) and SVD
helpers for choosing the number of components and initial MCR estimates.

SIMPLISMA follows W. Windig and J. Guilment, Anal. Chem. 63, 1425 (1991).

matplotlib is imported only when plotting, so importing pymcr does not
require it and non-plotting calls (e.g. McrAR SIMPLISMA initialization) stay
headless.
"""
import logging as _logging
import warnings as _warnings

import numpy as _np

from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNorm
from pymcr.metrics import lof
from pymcr._verbose import with_verbose_output as _with_verbose_output

__all__ = ['simplisma', 'svd']

_logger = _logging.getLogger(__name__)

# A selected variable is numerically a linear combination of those already
# selected when the fraction of its (length-scaled) intensity they cannot
# explain, 1 - R**2 = det(c[sel + j]) / (det(c[sel]) * c[j, j]), is below this.
# Highly correlated but independent spectra (e.g. XAS) give >~1e-5; exactly
# dependent ones give ~1e-13 or less. Noise-level components are NOT detected.
_DEPENDENT_TOL = 1e-10


def _purest_variables(D, nr, error, verbose=False):
    """
    Indices of the nr purest columns of D.

    Parameters
    ----------
    D : ndarray
        Data, shape (nrow, ncol). Columns are the candidate variables.
    nr : int
        Number of variables to select (1 <= nr <= ncol).
    error : float
        Allowed noise offset, in percent of the maximum column mean.
    verbose : bool
        Log each selected variable (1-based index) and its purity at INFO.

    Returns
    -------
    imp : list of int
        Selected column indices, in order of selection.
    """
    nrow, ncol = D.shape
    mean = D.mean(axis=0)
    std = D.std(axis=0)
    offset = mean.max() * error / 100
    denom = mean + offset

    n_low = int(_np.count_nonzero(denom <= 0.5 * abs(offset)))
    if n_low:
        _warnings.warn(
            '{} column(s) of D have mean + noise offset close to or below zero '
            '(e.g. negative or baseline-subtracted data). Their purity is '
            'inflated and they may be selected spuriously. SIMPLISMA assumes '
            'non-negative data; consider a larger noise value.'.format(n_low),
            UserWarning, stacklevel=3)

    with _np.errstate(divide='ignore', invalid='ignore'):
        p0 = std / denom                        # purity
        lsq = std**2 + denom**2                 # length**2
        dl = D / _np.sqrt(lsq)                  # length-scaled data
        w0 = (std**2 + mean**2) / lsq           # first weight
    pw = w0 * p0                                # weighted purity
    cjj = _np.einsum('ij,ij->j', dl, dl) / nrow  # diag(dl.T @ dl) / nrow

    imp = [int(_np.argmax(p0))]
    if verbose:
        _logger.info('purest variable 1: %d %s', imp[0] + 1, p0[imp[0]])

    for i in range(1, nr):
        # Only the rows of c = dl.T @ dl / nrow for the selected variables are
        # needed, so the full (ncol, ncol) matrix is never formed.
        B = dl[:, imp].T @ dl / nrow            # c[imp, :], shape (i, ncol)

        # Weight of each candidate j: det of c restricted to [j] + imp,
        # evaluated for all candidates in one batched call.
        dm = _np.empty((ncol, i + 1, i + 1))
        dm[:, 0, 0] = cjj
        dm[:, 0, 1:] = B.T
        dm[:, 1:, 0] = B.T
        dm[:, 1:, 1:] = B[:, imp]
        w = _np.linalg.det(dm)

        p = pw * w
        p[imp] = -_np.inf                       # never re-select a variable
        j = int(_np.argmax(p))

        with _np.errstate(divide='ignore', invalid='ignore'):
            unexplained = w[j] / (_np.linalg.det(dm[j, 1:, 1:]) * cjj[j])
        if not unexplained > _DEPENDENT_TOL:
            _warnings.warn(
                'SIMPLISMA component {} of {} is numerically a linear '
                'combination of those already selected (1 - R^2 = {:.1e}); '
                'the data contain fewer than {} independent components, so '
                'the remaining selections are arbitrary.'.format(
                    i + 1, nr, unexplained, nr),
                UserWarning, stacklevel=3)

        imp.append(j)
        if verbose:
            _logger.info('purest variable %d: %d %s', i + 1, j + 1, p[j])

    return imp


def _nnls_sum_to_one(D, S):
    """
    Non-negative, sum-to-one concentrations: a single NNLS regression of each
    column of D onto S, then each row of C normalized to sum to 1 (pymcr
    NNLS + ConstraintNorm). No MCR iteration is performed.

    Parameters
    ----------
    D : ndarray
        Data, shape (n_features, n_samples)
    S : ndarray
        Spectra, shape (n_features, n_components)

    Returns
    -------
    C_c : ndarray
        Shape (n_samples, n_components). Rows whose NNLS weights are all zero
        cannot be normalized and are returned as zeros.
    LOF : ndarray
        Lack of fit per sample (%): 100 * sqrt(sum(r**2) / sum(d**2)), where
        r = d - S @ c.
    """
    regr = NNLS()
    regr.fit(S, D)
    C = regr.coef_                              # (n_samples, n_components)

    C_c = _np.zeros_like(C)
    ok = C.sum(axis=1) > 0
    C_c[ok] = ConstraintNorm(axis=-1, copy=True).transform(C[ok])
    if not ok.all():
        _warnings.warn(
            '{} sample(s) have all-zero NNLS weights and cannot be normalized; '
            'their constrained concentrations are set to 0.'.format(
                int((~ok).sum())), UserWarning, stacklevel=3)

    # D is (n_features, n_samples) here, so per sample is axis=0
    with _np.errstate(divide='ignore', invalid='ignore'):
        LOF = lof(C_c, S.T, D, S @ C_c.T, axis=0)
    return C_c, LOF


class simplisma:
    """ Namespace for SIMPLISMA. Use simplisma.pure(...) """

    def __init__(self, D, nPure, noise, lcf_flag):
        """Perform SIMPLISMA

        D = data matrix

        nPure = number of pure components

        noise = allowed noise percentage

        lcf = flag to perform constrained lcf
        """
        _logger.info('Performing Simplisma')

    @staticmethod
    @_with_verbose_output('pymcr.simplisma')
    def pure(D, nr, error, lcf_flag, *, plot=True, verbose=True):
        """
        SIMPLISMA purest-variable selection.

        Parameters
        ----------
        D : ndarray
            Data, shape (n_features, n_samples): the transpose of the McrAR D.
            The purest samples (columns) are selected. Note that ``svd.svd``
            expects one spectrum per row by default (use
            ``svd.svd(D, n, spectra='columns')`` for this layout).
        nr : int
            Number of pure components, 1 <= nr <= n_samples.
        error : float
            Allowed noise offset, in percent of the maximum mean.
        lcf_flag : bool
            Also compute non-negative, sum-to-one concentrations C_c (one NNLS
            regression onto S, then each row normalized to sum to 1; no MCR
            iteration) and the lack of fit per sample.
        plot : bool, keyword-only
            If False, no figures are drawn and plt.show() is not called.
            Default True.
        verbose : bool, keyword-only
            Print the selected variables (INFO messages on the
            'pymcr.simplisma' logger, shown on stdout unless logging has
            been configured, which is then used instead). Default True.

        Returns
        -------
        S : ndarray
            Selected (purest) columns of D, shape (n_features, nr).
        C_u : ndarray
            Unconstrained least-squares concentrations, shape (n_samples, nr).
        C_c : ndarray or 0
            Constrained concentrations, shape (n_samples, nr); 0 if lcf_flag
            is False.
        LOF : ndarray or 0
            Lack of fit per sample (%), shape (n_samples,); 0 if lcf_flag is
            False.

        Warns
        -----
        UserWarning
            If columns with mean + noise offset near or below zero may be
            selected spuriously, or if nr exceeds the number of numerically
            independent components.
        """
        D = _np.asarray(D, dtype=float)
        if D.ndim != 2:
            raise ValueError('D must be a 2D array; got shape '
                             '{}'.format(D.shape))
        ncol = D.shape[1]
        if (isinstance(nr, (bool, _np.bool_)) or
                not isinstance(nr, (int, _np.integer)) or
                not 1 <= nr <= ncol):
            raise ValueError('nr must be an integer with 1 <= nr <= number of '
                             'columns of D ({}); got {!r}'.format(ncol, nr))

        imp = _purest_variables(D, int(nr), error, verbose=verbose)
        S = D[:, imp]
        C_u = D.T @ _np.linalg.pinv(S.T)

        if lcf_flag:
            C_c, LOF = _nnls_sum_to_one(D, S)
        else:
            C_c, LOF = 0, 0

        if plot:
            import matplotlib.pyplot as plt
            xplt = 5 if lcf_flag else 3

            plt.subplot(xplt, 1, 2)
            plt.plot(S)

            plt.subplot(xplt, 1, 3)
            for i in range(nr):
                plt.plot(C_u[:, i])
            plt.ylabel('Unconstrained')

            if lcf_flag:
                plt.subplot(xplt, 1, 4)
                for i in range(nr):
                    plt.plot(C_c[:, i])
                plt.ylabel('Constrained')

                plt.subplot(xplt, 1, 5)
                plt.plot(LOF)
                plt.ylabel('LOF (%)')
            plt.show()

        return S, C_u, C_c, LOF


class svd:
    """ Namespace for the SVD scree helper. Use svd.svd(...) """

    def __init__(self, D, nSVD):
        """Perform SVD

        D = data matrix

        nSVD = maximum number of SVD components
        """
        _logger.info('Performing SVD')

    @staticmethod
    def svd(D, nSVD, *, plot=True, spectra='rows'):
        """
        Singular values and explained-variance ratios of mean-centred D, to
        help choose the number of components.

        The mean spectrum is subtracted before the SVD, so this needs to know
        which axis holds the spectra (samples): passing D the wrong way round
        subtracts a constant from each spectrum instead, and typically
        reports one component too many. Note that ``simplisma.pure`` uses
        the opposite default layout (one spectrum per column).

        Parameters
        ----------
        D : ndarray
            Data, shape (n_samples, n_features) with the default
            ``spectra='rows'`` (the McrAR layout: one spectrum per row), or
            (n_features, n_samples) with ``spectra='columns'``.
        nSVD : int
            Number of components to report, 1 <= nSVD <= min(D.shape).
        plot : bool, keyword-only
            If False, no figures are drawn and plt.show() is not called.
            Default True.
        spectra : {'rows', 'columns'}, keyword-only
            Whether each spectrum is a row (default) or a column of D.
            Stating it explicitly makes the layout visible in the calling
            code.

        Returns
        -------
        eigens : ndarray
            The nSVD largest singular values of the mean-centred D.
        explained_variance_ratio : ndarray
            Fraction of the total variance explained by each of them.
        """
        D = _np.asarray(D, dtype=float)
        if D.ndim != 2:
            raise ValueError('D must be a 2D array; got shape '
                             '{}'.format(D.shape))
        if spectra not in ('rows', 'columns'):
            raise ValueError("spectra must be 'rows' or 'columns'; got "
                             "{!r}".format(spectra))
        if spectra == 'columns':
            D = D.T
        max_svd = min(D.shape)
        if (isinstance(nSVD, (bool, _np.bool_)) or
                not isinstance(nSVD, (int, _np.integer)) or
                not 1 <= nSVD <= max_svd):
            raise ValueError('nSVD must be an integer with 1 <= nSVD <= '
                             'min(D.shape) ({}); got {!r}'.format(max_svd, nSVD))

        s = _np.linalg.svd(D - D.mean(axis=0), compute_uv=False)
        eigens = s[:nSVD]
        with _np.errstate(divide='ignore', invalid='ignore'):
            explained_variance_ratio = s[:nSVD]**2 / (s**2).sum()

        if plot:
            import matplotlib.pyplot as plt
            comps = _np.arange(1, nSVD + 1)

            plt.subplot(1, 2, 1)
            plt.plot(comps, eigens, 'o-')
            plt.ylabel('Eigenvalues')
            plt.xlabel('Principle Component')
            plt.xticks(_np.arange(0, nSVD + 1, 2))

            plt.subplot(1, 2, 2)
            plt.plot(comps, _np.cumsum(explained_variance_ratio), 'o-')
            plt.ylabel('Explained Variance')
            plt.xlabel('Principle Component')
            plt.xticks(_np.arange(0, nSVD + 1, 2))

            plt.show()

        return eigens, explained_variance_ratio
