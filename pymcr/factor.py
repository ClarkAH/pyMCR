"""
Factor-analysis tools for choosing MCR models: number of components,
target transformation of candidate reference spectra, and evolving factor
analysis (EFA).

D is shaped (n_samples, n_features), e.g. (n_spectra, n_energies), and is NOT
mean-centred (factor analysis about the origin, as in Malinowski and XAS PCA
practice), so pure-component spectra lie in the span of the factors.

References
----------
-   E. R. Malinowski, Factor Analysis in Chemistry, 3rd ed., Wiley (2002):
    real error (RE), indicator function (IND), target testing, SPOIL.
-   E. R. Malinowski, J. Chemometrics 3, 49 (1988): F-test on reduced
    eigenvalues.
-   M. Maeder, Anal. Chem. 59, 527 (1987); M. Maeder and A. Zilian,
    Chemom. Intell. Lab. Syst. 3, 205 (1988): evolving factor analysis.
"""
import numpy as _np
from scipy.stats import f as _f_dist

__all__ = ['rank_statistics', 'target_transform', 'efa']


def _as_2d(D):
    D = _np.asarray(D, dtype=float)
    if D.ndim != 2:
        raise ValueError('D must be a 2D array (n_samples, n_features); got '
                         'shape {}'.format(D.shape))
    return D


def _check_k(name, k, lo, hi):
    if (isinstance(k, (bool, _np.bool_)) or
            not isinstance(k, (int, _np.integer)) or not lo <= k <= hi):
        raise ValueError('{} must be an integer with {} <= {} <= {}; got '
                         '{!r}'.format(name, lo, name, hi, k))


def _real_error(eig, n_rows, n_cols, n):
    """ Malinowski RE for n factors; eig sorted descending (s values) """
    s = min(n_rows, n_cols)
    r = max(n_rows, n_cols)
    return _np.sqrt(eig[n:s].sum() / (r * (s - n)))


def rank_statistics(D, alpha=0.05):
    """
    Malinowski's statistics for the number of components.

    Parameters
    ----------
    D : ndarray
        Data, shape (n_samples, n_features)
    alpha : float
        Significance level for the F-test (default 0.05)

    Returns
    -------
    dict
        'eigenvalues' : all eigenvalues of D^T D (squared singular values),
            descending
        'n' : candidate numbers of components, 1 .. s-1 (s = min(D.shape))
        're' : real error (estimated noise per data element) for each n
        'ind' : indicator function RE / (s - n)**2; its minimum suggests n
        'f' : F statistic, F(1, s - n), for the n-th eigenvalue against the
            pool of smaller ones
        'significance' : P(F >= f); the n-th component is significant when
            below alpha
        'n_ind' : n at the minimum of IND
        'n_f' : number of leading components significant at alpha

    Notes
    -----
    Both statistics assume the same noise level for every data element. IND
    is sensitive to this: with energy-dependent noise it can grossly
    overestimate n (in tests, 93 instead of 3), while the F-test was robust.
    Scale the data by its noise first, ``rank_statistics(D / sigma)``, which
    restored IND to the correct value.
    """
    D = _as_2d(D)
    n_rows, n_cols = D.shape
    s = min(n_rows, n_cols)
    if s < 2:
        raise ValueError('D must have at least 2 rows and 2 columns')
    eig = _np.linalg.svd(D, compute_uv=False)**2

    n = _np.arange(1, s)
    re = _np.array([_real_error(eig, n_rows, n_cols, k) for k in n])
    ind = re / (s - n)**2

    # Reduced-eigenvalue F-test (Malinowski 1988)
    j = _np.arange(1, s + 1)
    w = (n_rows - j + 1) * (n_cols - j + 1)        # weights for eigenvalue j
    f_stat = _np.empty(s - 1)
    for i, k in enumerate(n):
        pool = eig[k:s].sum()
        f_stat[i] = (w[k:s].sum() * eig[k - 1]) / (w[k - 1] * pool) \
            if pool > 0 else _np.inf
    significance = _f_dist.sf(f_stat, 1, s - n)

    not_sig = _np.flatnonzero(significance >= alpha)
    n_f = int(not_sig[0]) if not_sig.size else s - 1

    return {'eigenvalues': eig, 'n': n, 're': re, 'ind': ind, 'f': f_stat,
            'significance': significance, 'n_ind': int(n[_np.argmin(ind)]),
            'n_f': n_f}


def target_transform(D, n_components, targets):
    """
    Target transformation (target testing) of candidate spectra.

    Tests whether each target (e.g. a measured reference spectrum, on the
    same energy grid as D) lies in the space spanned by the first
    n_components factors of D, i.e. whether it could be one of the
    components.

    Parameters
    ----------
    D : ndarray
        Data, shape (n_samples, n_features), not mean-centred
    n_components : int
        Number of factors, 1 <= n_components < min(D.shape)
    targets : ndarray
        Candidate spectra, shape (n_features,) or (n_targets, n_features)

    Returns
    -------
    dict (arrays have one entry/row per target)
        'predicted' : projection of each target onto the factor space
        'r_factor' : sum((t - t_pred)**2) / sum(t**2)
        'aet' : apparent error in target, rms(t - t_pred)
        'rep' : real error in the predicted target, RE * ||S^-1 V^T t||;
            the data noise propagated into t_pred
        'ret' : real error in target, sqrt(max(AET**2 - REP**2, 0))
        'spoil' : RET / REP. Malinowski's guide: < 3 acceptable, 3-6
            moderately acceptable, > 6 unacceptable
        're' : real error of D for n_components (scalar)

    Notes
    -----
    t_pred = V V^T t, where V are the first n_components right singular
    vectors of D. Writing t_pred as a combination w of the reproduced data
    rows gives w = U S^-1 V^T t, so independent noise of size RE in D gives
    each element of t_pred an uncertainty RE * ||S^-1 V^T t|| (REP).
    SPOIL compares the target's misfit with that propagated noise; it does
    not depend on the target's scale.
    """
    D = _as_2d(D)
    n_rows, n_cols = D.shape
    s = min(n_rows, n_cols)
    _check_k('n_components', n_components, 1, s - 1)
    T = _np.asarray(targets, dtype=float)
    single = T.ndim == 1
    T = _np.atleast_2d(T)
    if T.ndim != 2 or T.shape[1] != n_cols:
        raise ValueError('targets must have shape (n_features,) or '
                         '(n_targets, n_features) with n_features = {}; got '
                         '{}'.format(n_cols, _np.shape(targets)))

    _, sv, Vt = _np.linalg.svd(D, full_matrices=False)
    Vn = Vt[:n_components]                     # (k, n_features)
    re = _real_error(sv**2, n_rows, n_cols, n_components)

    coef = T @ Vn.T                            # (n_targets, k)
    pred = coef @ Vn
    resid = T - pred
    with _np.errstate(divide='ignore', invalid='ignore'):
        r_factor = (resid**2).sum(axis=1) / (T**2).sum(axis=1)
        aet = _np.sqrt((resid**2).mean(axis=1))
        rep = re * _np.linalg.norm(coef / sv[:n_components], axis=1)
        ret = _np.sqrt(_np.maximum(aet**2 - rep**2, 0))
        spoil = ret / rep

    out = {'predicted': pred, 'r_factor': r_factor, 'aet': aet, 'rep': rep,
           'ret': ret, 'spoil': spoil, 're': re}
    if single:
        out = {k: (v[0] if k != 're' else v) for k, v in out.items()}
    return out


def efa(D, n_components, threshold=None):
    """
    Evolving factor analysis for ordered data (e.g. a time or temperature
    series of spectra).

    Parameters
    ----------
    D : ndarray
        Data, shape (n_samples, n_features), samples in experimental order
    n_components : int
        Number of components, 1 <= n_components < min(D.shape) (or
        <= min(D.shape) if threshold is given)
    threshold : float, optional
        Singular-value level separating signal from noise. Default: the
        (n_components + 1)-th singular value of D, a conservative upper bound
        on the noise singular values of any block of samples.

    Returns
    -------
    dict
        'forward' : (n_samples, n_components + 1) singular values of D[:i+1]
        'backward' : (n_samples, n_components + 1) singular values of D[i:]
        'C' : (n_samples, n_components) initial concentration estimate,
            min(forward_j, backward_{k-1-j}), set to 0 where absent
        'present' : boolean (n_samples, n_components), component above
            threshold; 'absent' is its complement
        'threshold' : the threshold used

    Notes
    -----
    Assumes components appear and disappear in the same order (first in,
    first out), as in Maeder's EFA. Singular values are computed in the
    principal subspace of the first n_components + 1 factors of D, which keeps
    the cost linear in n_samples (a full SVD per block is quadratic). The
    signal singular values match a full SVD of each block; noise-level ones
    are underestimated (only k + 1 noise directions are kept), so EFA plots
    show a lower noise floor than a full computation. The default threshold
    (from the full D) is above both, so windows are unaffected.

    The absent windows can be imposed with ConstraintEqual, e.g.
    ``ConstraintEqual(np.where(res['absent'], 0, np.nan))``.
    """
    D = _as_2d(D)
    n_samples, n_features = D.shape
    s = min(n_samples, n_features)
    if threshold is None:
        _check_k('n_components', n_components, 1, s - 1)
    else:
        _check_k('n_components', n_components, 1, s)
        if not _np.isfinite(threshold) or threshold < 0:
            raise ValueError('threshold must be a finite number >= 0')

    k = n_components
    K = min(k + 1, s)
    U, sv, Vt = _np.linalg.svd(D, full_matrices=False)
    Z = U[:, :K] * sv[:K]                      # scores, (n_samples, K)
    if threshold is None:
        threshold = sv[k]

    # Gram matrices of growing / shrinking blocks via running sums
    outer = _np.einsum('ij,ik->ijk', Z, Z)
    fwd_gram = _np.cumsum(outer, axis=0)
    bwd_gram = _np.cumsum(outer[::-1], axis=0)[::-1]
    fwd = _np.sqrt(_np.clip(_np.linalg.eigvalsh(fwd_gram)[:, ::-1], 0, None))
    bwd = _np.sqrt(_np.clip(_np.linalg.eigvalsh(bwd_gram)[:, ::-1], 0, None))
    if K < k + 1:                               # pad when threshold given
        pad = _np.zeros((n_samples, k + 1 - K))
        fwd, bwd = _np.hstack([fwd, pad]), _np.hstack([bwd, pad])

    C = _np.minimum(fwd[:, :k], bwd[:, k - 1::-1])
    present = C > threshold
    C = _np.where(present, C, 0.0)

    return {'forward': fwd, 'backward': bwd, 'C': C, 'present': present,
            'absent': ~present, 'threshold': float(threshold)}
