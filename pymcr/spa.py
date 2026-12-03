"""
Successive projection algorithm (SPA) for selecting pure samples.

Under the separability assumption (each component has at least one
(nearly) pure sample), SPA picks those samples as the initial S^T. It is a
noise-robust alternative to SIMPLISMA with no noise-offset parameter.

References
----------
-   M. C. U. Araujo et al., Chemom. Intell. Lab. Syst. 57, 65 (2001).
-   N. Gillis and S. A. Vavasis, IEEE Trans. Pattern Anal. Mach. Intell. 36,
    698 (2014): robustness of SPA for separable NMF.
-   N. Gillis and W.-K. Ma, SIAM J. Imaging Sci. 8, 1749 (2015): SVD-based
    preconditioning (prewhitening) of SPA.
"""
import numpy as _np

__all__ = ['spa']


def _keep_indices(n, exclude):
    """ Row indices not in exclude (indices or a boolean mask of length n) """
    keep = _np.ones(n, dtype=bool)
    if exclude is not None:
        ex = _np.asarray(exclude)
        if ex.dtype == bool:
            if ex.shape != (n,):
                raise ValueError('a boolean exclude must have one entry per '
                                 'sample ({}); got shape {}'.format(n, ex.shape))
            keep = ~ex
        elif ex.size:
            if (not _np.issubdtype(ex.dtype, _np.integer) or ex.min() < -n or
                    ex.max() >= n):
                raise ValueError('exclude must hold sample indices in '
                                 '[0, {}) or be a boolean mask'.format(n))
            keep[ex.ravel()] = False
    return _np.flatnonzero(keep)


def spa(D, n_components, normalize=False, precondition=True, exclude=None):
    """
    Indices of the n_components purest samples (rows) of D.

    Parameters
    ----------
    D : ndarray
        Data, shape (n_samples, n_features)
    n_components : int
        Number of samples to select, 1 <= n_components <= min(D.shape)
    normalize : bool
        Scale each sample to unit l1 norm first, so intensity differences
        (e.g. sample thickness) do not affect the selection. Requires
        non-negative intensity data. Default False: it also amplifies the
        noise of weak spectra, which can then be selected (in tests, 3 weak
        spectra among 150 raised the error of the selected spectra from ~1%
        to ~10-16%). Use only for clean data with intensity variations.
    precondition : bool
        Project onto the first n_components principal directions and
        prewhiten before selecting (Gillis and Ma 2015). Default True: in
        tests it was the only variant robust to noise, weak spectra and a
        spurious baseline-subtracted sample (<= 1.6% error in all cases).
    exclude : array-like of int or bool, optional
        Samples never to select, e.g. outliers
        (``pymcr.outliers.neighbour_outliers(D)['spectra']``). They are
        left out of the selection entirely (also of the preconditioning).

    Returns
    -------
    idx : list of int
        Selected sample indices, in selection order. ``D[idx]`` is an
        initial S^T estimate.
    """
    D = _np.asarray(D, dtype=float)
    if D.ndim != 2:
        raise ValueError('D must be a 2D array (n_samples, n_features); got '
                         'shape {}'.format(D.shape))
    if exclude is not None:
        keep = _keep_indices(D.shape[0], exclude)
        idx = spa(D[keep], n_components, normalize=normalize,
                  precondition=precondition)
        return [int(keep[i]) for i in idx]
    k_max = min(D.shape)
    if (isinstance(n_components, (bool, _np.bool_)) or
            not isinstance(n_components, (int, _np.integer)) or
            not 1 <= n_components <= k_max):
        raise ValueError('n_components must be an integer with 1 <= '
                         'n_components <= min(D.shape) = {}; got {!r}'.format(
                             k_max, n_components))

    X = D
    if normalize:
        norms = _np.abs(D).sum(axis=1, keepdims=True)
        X = D / _np.where(norms == 0, 1, norms)
    if precondition:
        U, _, _ = _np.linalg.svd(X, full_matrices=False)
        X = U[:, :n_components]               # whitened principal scores

    R = X.copy()
    idx = []
    for _ in range(n_components):
        norms = _np.einsum('ij,ij->i', R, R)
        norms[idx] = -1                        # never re-select
        j = int(_np.argmax(norms))
        idx.append(j)
        u = R[j] / _np.sqrt(norms[j]) if norms[j] > 0 else R[j]
        R = R - _np.outer(R @ u, u)
    return idx
