"""
Built-in least squares / regression methods.

All models will follow the formalism, AX = B, solve for X.

NOTE: coef_ will be X.T, which is the formalism that scikit-learn follows

"""

from abc import (ABC as _ABC, abstractmethod as _abstractmethod)

import numpy as _np

from itertools import combinations as _combinations

from scipy.linalg import lstsq as _lstsq, qr as _qr
from scipy.optimize import nnls as _nnls

# Largest number of components for which all 2**k - 1 passive sets are
# enumerated in the batched NNLS; larger k uses a per-column loop on the
# QR-reduced problem.
_MAX_BATCH_K = 8

def _check_weights(weights, B):
    """ Validate weights (shape of B, finite, >= 0) """
    W = _np.asarray(weights, dtype=float)
    if W.shape != _np.shape(B):
        raise ValueError('weights must have the shape of B {}; got '
                         '{}'.format(_np.shape(B), W.shape))
    if W.size:
        lo, hi = W.min(), W.max()           # NaN propagates, inf in hi
        if not (_np.isfinite(lo) and _np.isfinite(hi)) or lo < 0:
            raise ValueError('weights must be finite and >= 0')
    return W


def _parse_weights(weights, B2):
    """
    Validate weights for the 2D right-hand side B2 (n, m).

    weights is either an array of the shape of B2 (full weights), or a
    tuple (w_rows, w_cols) of 1D arrays of length n and m, meaning separable
    weights W_ij = w_rows[i] * w_cols[j] (W itself is never formed).

    Returns (W2, w_rows, w_cols): W2 is None for separable weights, w_rows /
    w_cols are None for full weights.
    """
    if isinstance(weights, tuple):
        if len(weights) != 2:
            raise ValueError('separable weights must be a tuple '
                             '(w_rows, w_cols)')
        wr = _np.asarray(weights[0], dtype=float).ravel()
        wc = _np.asarray(weights[1], dtype=float).ravel()
        if wr.size != B2.shape[0] or wc.size != B2.shape[1]:
            raise ValueError('separable weights (w_rows, w_cols) must have '
                             'lengths {}; got {}'.format(
                                 B2.shape, (wr.size, wc.size)))
        for w in (wr, wc):
            if not _np.all(_np.isfinite(w)) or _np.any(w < 0):
                raise ValueError('weights must be finite and >= 0')
        return None, wr, wc
    W = _np.asarray(weights, dtype=float)
    W2 = W if W.ndim == 2 else W[:, None]
    _check_weights(W2, B2)
    return W2, None, None


def _common_column_weights(W):
    """
    If every column of W is proportional to the first, return that column
    (scaled), else None. Proportional weights give the same weighted
    least-squares solution, so all columns can be solved together. This
    covers separable noise sigma_ij = a_i * b_j (e.g. per-energy or
    per-spectrum noise).
    """
    if W.ndim == 1:
        return W
    # cheap rejection on a few columns before the full check
    m = W.shape[1]
    probe = W[:, _np.unique(_np.linspace(0, m - 1, min(m, 8)).astype(int))]
    pscale = probe.max(axis=0)
    if _np.any(pscale == 0):
        return None
    pn = probe / pscale
    if not _np.allclose(pn, pn[:, :1], rtol=1e-10, atol=0):
        return None
    scale = W.max(axis=0)
    if _np.any(scale == 0):
        return None
    Wn = W / scale
    if _np.allclose(Wn, Wn[:, :1], rtol=1e-10, atol=0):
        return Wn[:, 0]
    return None


def _verify_fallback(A, B, R, Cr, X, cols, kkt_tol=1e-7):
    """
    Check the KKT conditions of NNLS solutions X[:, cols] obtained with
    scipy.optimize.nnls on the reduced problem min ||R x - c||, and re-solve
    the columns that violate them on the full problem min ||A x - b||,
    keeping the better solution. Some SciPy versions (e.g. 1.15) return
    non-optimal solutions for ill-conditioned square R. Works in place.
    """
    x = X[:, cols]
    c = Cr[:, cols]
    g = R.T @ (R @ x - c)                     # gradient of 0.5 ||R x - c||^2
    scale = _np.linalg.norm(R, 2) * _np.linalg.norm(c, axis=0)
    scale[scale == 0] = 1.0
    viol = _np.where(x > 0, _np.abs(g), _np.maximum(-g, 0)).max(axis=0)
    for i in _np.flatnonzero(viol > kkt_tol * scale):
        j = cols[i]
        x_full = _nnls(A, B[:, j])[0]
        if (_np.linalg.norm(A @ x_full - B[:, j])
                < _np.linalg.norm(A @ X[:, j] - B[:, j])):
            X[:, j] = x_full


def _nnls_batched(A, B, tol=1e-9):
    """
    Exact NNLS for every column of B (shared A): min ||A x - b||, x >= 0.

    1.  One thin QR, A = Q R, reduces each column to the k x k problem
        min ||R x - c||, c = Q^T b (||A x - b||^2 = ||R x - c||^2 + const),
        without squaring the condition number of A.
    2.  The NNLS solution is the least-squares solution on its passive set P
        (x_P > 0) with a non-negative gradient on the zero set Z,
        g_Z = R_Z^T (R_P x_P - c) >= 0 (KKT conditions). For small k, every
        passive set is tried (largest first) for all unsolved columns at
        once, and each column takes the set satisfying both conditions.
    3.  Columns not resolved that way (degenerate or numerically borderline),
        rank-deficient A, or k > _MAX_BATCH_K are solved with
        scipy.optimize.nnls on the reduced problem; their KKT conditions are
        checked, and violators are re-solved on the full problem.

    Returns X (k, m) and the residual norms ||A x - b|| (m,).
    """
    A = _np.asarray(A, dtype=float)
    B = _np.asarray(B, dtype=float)
    n, k = A.shape
    m = B.shape[1]
    Q, R = _qr(A, mode='economic')            # R: (min(n, k), k)
    Cr = Q.T @ B                              # (min(n, k), m)
    X = _np.zeros((k, m))

    diag = _np.abs(_np.diag(R))
    full_rank = (R.shape[0] == k and
                 diag.min() > k * _np.finfo(float).eps * diag.max())

    todo = _np.ones(m, dtype=bool)
    if full_rank and k <= _MAX_BATCH_K:
        # gradient scale per column, for a relative KKT tolerance
        gscale = _np.linalg.norm(R, 2) * _np.linalg.norm(Cr, axis=0)
        gscale[gscale == 0] = 1.0
        for size in range(k, 0, -1):
            for Pset in _combinations(range(k), size):
                cols = _np.flatnonzero(todo)
                if not cols.size:
                    break
                P = list(Pset)
                c = Cr[:, cols]
                xp = _np.linalg.lstsq(R[:, P], c, rcond=None)[0]
                ok = _np.all(xp > 0, axis=0)
                if size < k:
                    Z = [i for i in range(k) if i not in Pset]
                    g = R[:, Z].T @ (R[:, P] @ xp - c)
                    ok &= _np.all(g >= -tol * gscale[cols], axis=0)
                sel = cols[ok]
                X[_np.ix_(P, sel)] = xp[:, ok]
                todo[sel] = False
        # x = 0 is optimal iff the gradient -R^T c >= 0
        cols = _np.flatnonzero(todo)
        if cols.size:
            zero_ok = _np.all(-(R.T @ Cr[:, cols])
                              >= -tol * gscale[cols], axis=0)
            todo[cols[zero_ok]] = False

    fb = _np.flatnonzero(todo)
    for j in fb:
        X[:, j] = _nnls(R, Cr[:, j])[0]
    if fb.size:
        _verify_fallback(A, B, R, Cr, X, fb)

    # Direct residual: the shortcut ||R x - c||^2 + ||b||^2 - ||c||^2 loses
    # ~sqrt(eps) * ||b|| to cancellation when the fit is very good. Work in
    # B's memory layout (McrAR passes D.T, a Fortran-ordered view).
    if B.flags.f_contiguous and not B.flags.c_contiguous:
        Res = X.T @ A.T
        Res -= B.T
        return X, _np.sqrt(_np.einsum('ij,ij->i', Res, Res))
    Res = A @ X
    Res -= B
    return X, _np.sqrt(_np.einsum('ij,ij->j', Res, Res))


def _weighted_sse(A, X, B, W):
    """ sum_i W_ij (A X - B)_ij**2 per column, in B's memory layout; W is
    (n, m), or (n, 1) for weights common to all columns """
    if B.flags.f_contiguous and not B.flags.c_contiguous:
        R = X.T @ A.T
        R -= B.T
        R *= R
        return R @ W[:, 0] if W.shape[1] == 1 else             _np.einsum('ij,ij->i', W.T, R)
    R = A @ X
    R -= B
    R *= R
    return W[:, 0] @ R if W.shape[1] == 1 else _np.einsum('ij,ij->j', W, R)


def _weighted_normal_equations(A, B, W):
    """
    Per-column weighted normal equations, Jacobi-equilibrated.

    For column j with weights w_j: G_j = A^T diag(w_j) A, h_j = A^T (w_j b_j).
    With d_j = diag(G_j)^(-1/2) (1 where the diagonal is 0), returns the
    scaled G~_j = D_j G_j D_j (unit diagonal), h~_j = D_j h_j and d (so that
    x = d * x~; the scaling preserves x >= 0). Shapes: (m, k, k), (m, k),
    (m, k). Cost: one (k*k, n) x (n, m) product.
    """
    n, k = A.shape
    m = B.shape[1]
    AA = (A[:, :, None] * A[:, None, :]).reshape(n, k * k)
    G = (AA.T @ W).T.reshape(m, k, k)
    h = (A.T @ (W * B)).T
    diag = _np.einsum('mii->mi', G)
    d = _np.ones_like(diag)
    pos = diag > 0
    d[pos] = 1.0 / _np.sqrt(diag[pos])
    G *= d[:, :, None]
    G *= d[:, None, :]
    h *= d
    return G, h, d


def _nnls_weighted_batched(A, B, W, tol=1e-9):
    """
    Exact weighted NNLS for every column of B with its own weights:
    min sum_i W_ij (A x_j - b_j)_i**2, x_j >= 0, for all j.

    Every column has its own k x k weighted Gram matrix, so a shared QR (as
    in _nnls_batched) is not possible; instead the small normal equations
    are stacked: for each candidate passive set P (all 2**k - 1 for
    k <= _MAX_BATCH_K, largest first) the systems G~_j[P, P] x = h~_j[P]
    of all unresolved columns are solved in one batched call, and a column
    takes the set whose solution is positive with a non-negative gradient
    g_Z = G~_j[Z, P] x_P - h~_j[Z] on the zero set (KKT conditions).

    Normal equations square the condition number of W^(1/2) A; Jacobi
    equilibration removes the column-scaling part of it. Columns whose
    scaled Gram matrix is (numerically) singular, columns not resolved by
    the enumeration, and k > _MAX_BATCH_K are solved with
    scipy.optimize.nnls on the weighted problem.

    Returns X (k, m).
    """
    A = _np.asarray(A, dtype=float)
    B = _np.asarray(B, dtype=float)
    W = _np.asarray(W, dtype=float)
    n, k = A.shape
    m = B.shape[1]
    X = _np.zeros((k, m))
    todo = _np.ones(m, dtype=bool)

    if k <= _MAX_BATCH_K:
        G, h, d = _weighted_normal_equations(A, B, W)
        # positive definite (well enough conditioned) columns only; then all
        # principal submatrices are positive definite too
        ev = _np.linalg.eigvalsh(G)
        good = ev[:, 0] > 1e3 * k * _np.finfo(float).eps * ev[:, -1]
        good &= ev[:, -1] > 0
        # gradient scale: ||W^1/2 A D|| ||W^1/2 b||, with ||W^1/2 A D||^2
        # <= trace(G~) = k
        gscale = _np.sqrt(k * _np.einsum('ij,ij->j', W * B, B))
        gscale[gscale == 0] = 1.0
        for size in range(k, 0, -1):
            for Pset in _combinations(range(k), size):
                cols = _np.flatnonzero(todo & good)
                if not cols.size:
                    break
                P = list(Pset)
                Gc = G[cols]
                xp = _np.linalg.solve(Gc[:, P][:, :, P],
                                      h[cols][:, P, None])[:, :, 0]
                ok = _np.all(xp > 0, axis=1)
                if size < k:
                    Z = [i for i in range(k) if i not in Pset]
                    g = _np.einsum('mzp,mp->mz', Gc[:, Z][:, :, P], xp) \
                        - h[cols][:, Z]
                    ok &= _np.all(g >= -tol * gscale[cols, None], axis=1)
                sel = cols[ok]
                X[_np.ix_(P, sel)] = (xp[ok] * d[sel][:, P]).T
                todo[sel] = False
        # x = 0 is optimal iff the gradient -h~ >= 0
        cols = _np.flatnonzero(todo & good)
        if cols.size:
            zero_ok = _np.all(h[cols] <= tol * gscale[cols, None], axis=1)
            todo[cols[zero_ok]] = False

    for j in _np.flatnonzero(todo):
        sw = _np.sqrt(W[:, j])
        X[:, j] = _nnls(A * sw[:, None], B[:, j] * sw)[0]
    return X


def _ols_weighted_batched(A, B, W):
    """ Weighted least squares per column (own weights), batched via the
    stacked equilibrated normal equations; singular or ill-conditioned
    columns use lstsq on the weighted problem. Returns X (k, m). """
    A = _np.asarray(A, dtype=float)
    B = _np.asarray(B, dtype=float)
    k = A.shape[1]
    G, h, d = _weighted_normal_equations(A, B, W)
    ev = _np.linalg.eigvalsh(G)
    good = (ev[:, -1] > 0) & \
        (ev[:, 0] > 1e3 * k * _np.finfo(float).eps * ev[:, -1])
    X = _np.zeros((k, B.shape[1]))
    if good.any():
        X[:, good] = (_np.linalg.solve(G[good], h[good][:, :, None])[:, :, 0]
                      * d[good]).T
    for j in _np.flatnonzero(~good):
        sw = _np.sqrt(W[:, j])
        X[:, j] = _lstsq(A * sw[:, None], B[:, j] * sw)[0]
    return X


class LinearRegression(_ABC):
    """ Abstract class for linear regression methods """
    def __init__(self):
        self.X_ = None
        self.residual_ = None

    @property
    def coef_(self):
        """ The transposed form of X. This is the formalism of scikit-learn """
        if self.X_ is None:
            return None
        else:
            return self.X_.T

    @_abstractmethod
    def fit(self, A, B):
        """ AX = B, solve for X """

class OLS(LinearRegression):
    """
    Ordinary least squares regression

    AX = B, solve for X (coefficients.T)

    Attributes
    ----------
    coef_ : ndarray
        Regression coefficients (X.T)

    residual_ : ndarray
        Residual (sum-of-squares)

    rank_ : int
        Effective rank of matrix A

    svs_ : ndarray
        Singular values of matrix A

    Notes
    -----
    This is simply a wrapped version of Ordinary Least Squares
    (scipy.linalg.lstsq).

    coef_ is X.T, which is the formalism of scikit-learn

    """
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.rank_ = None
        self.svs_ = None

    def fit(self, A, B, weights=None):
        """
        Solve for X: AX = B

        weights : ndarray or tuple, optional
            Shape of B, >= 0: minimize sum(weights * (AX - B)**2), i.e. a
            separate weighted least squares for each column of B. A tuple
            (w_rows, w_cols) gives separable weights w_rows[i] * w_cols[j]
            without forming the full array.
        """
        if weights is None:
            self.X_, self.residual_, self.rank_, self.svs_ = _lstsq(A, B)
            return

        B2 = B if B.ndim == 2 else B[:, None]
        W2, wr, wc = _parse_weights(weights, B2)
        common = wr if W2 is None else _common_column_weights(W2)
        if common is not None:
            sw = _np.sqrt(common)[:, None]
            X, _, self.rank_, self.svs_ = _lstsq(A * sw, B2 * sw)
        else:
            X = _ols_weighted_batched(A, B2, W2)
            self.rank_, self.svs_ = None, None
        if W2 is None:
            self.residual_ = wc * _weighted_sse(A, X, B2, wr[:, None])
        else:
            self.residual_ = _weighted_sse(A, X, B2, W2)
        self.X_ = X if B.ndim == 2 else X[:, 0]

class NNLS(LinearRegression):
    """
    Non-negative constrained least squares regression

    AX = B, solve for X (coeffients.T)

    Attributes
    ----------
    coef_ : ndarray
        Regression coefficients

    residual_ : ndarray
        Residual 2-norm ||AX - B|| per column (weighted residual with
        weights), as returned by scipy.optimize.nnls

    Notes
    -----
    Exact non-negative least squares. For 2D B, all columns share A, so A
    is factorized once (QR) and the columns are solved together by testing
    the KKT conditions on each candidate passive set (exact; for k <= 8
    components, otherwise a loop on the QR-reduced problem); see
    _nnls_batched. With per-element weights (no shared factorization), the
    per-column weighted normal equations are stacked and solved together
    in the same way; see _nnls_weighted_batched. This gives the same solution as scipy.optimize.nnls per
    column, much faster for many columns (e.g. tens of thousands of
    spectra). Related approach: M. H. Van Benthem and M. R. Keenan,
    J. Chemometrics 18, 441 (2004).

    coef_ is X.T, which is the formalism of scikit-learn
    """
    def __init__(self, *args, **kwargs):
        super().__init__()

    def fit(self, A, B, weights=None):
        """
        Solve for X: AX = B

        weights : ndarray or tuple, optional
            Shape of B, >= 0: minimize sum(weights * (AX - B)**2) subject to
            X >= 0, i.e. a separate weighted NNLS for each column of B. A
            tuple (w_rows, w_cols) gives separable weights
            w_rows[i] * w_cols[j] without forming the full array (fastest:
            one shared factorization).
        """
        if weights is not None:
            B2 = B if B.ndim == 2 else B[:, None]
            W2, wr, wc = _parse_weights(weights, B2)
            if W2 is None:
                sw = _np.sqrt(wr)[:, None]
                X, r = _nnls_batched(A * sw, B2 * sw)
                res = r * _np.sqrt(wc)
            else:
                common = _common_column_weights(W2)
                if common is not None:
                    sw = _np.sqrt(common)[:, None]
                    X = _nnls_batched(A * sw, B2 * sw)[0]
                else:
                    X = _nnls_weighted_batched(A, B2, W2)
                res = _np.sqrt(_weighted_sse(A, X, B2, W2))
            self.residual_ = res if B.ndim == 2 else res[0]
            self.X_ = X if B.ndim == 2 else X[:, 0]
            return

        if B.ndim == 2:
            N = B.shape[-1]
        else:
            N = 0

        self.X_ = _np.zeros((A.shape[-1], N))
        self.residual_ = _np.zeros((N))

        # nnls is Ax = b; thus, need to iterate along
        # columns of B
        if N == 0:
            self.X_, self.residual_ = _nnls(A, B)
        elif N > 0:
            self.X_, self.residual_ = _nnls_batched(A, B)
