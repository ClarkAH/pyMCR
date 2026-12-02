"""
Rotational ambiguity of an MCR solution (MCR-BANDS).

For a solution D ~ C S^T, every invertible T gives an equally good fit,
C T and T^-1 S^T. MCR-BANDS finds, for each component, the feasible
solutions (satisfying the constraints) that maximize and minimize that
component's signal contribution function

    SCF_i = ||c_i s_i^T||_F / ||C S^T||_F.

A large SCF range means the component is poorly determined by the data and
constraints.

Reference: J. Jaumot and R. Tauler, Chemom. Intell. Lab. Syst. 103, 96
(2010), "MCR-BANDS: A user friendly MATLAB program for the evaluation of
rotation ambiguities in Multivariate Curve Resolution".
"""
import numpy as _np
from scipy.optimize import minimize as _minimize

__all__ = ['mcr_bands']


def mcr_bands(C, ST, nonneg_c=True, nonneg_st=True, closure=False,
              tol=1e-6, maxiter=500):
    """
    Feasible range of each component under rotational ambiguity.

    Parameters
    ----------
    C : ndarray
        Concentrations, shape (n_samples, k), e.g. McrAR.C_opt_
    ST : ndarray
        Spectra, shape (k, n_features), e.g. McrAR.ST_opt_
    nonneg_c, nonneg_st : bool
        Require C T >= 0 and T^-1 S^T >= 0 (default True)
    closure : bool
        Keep the row sums of C (closure), via T 1 = 1, which also fixes the
        scale. The rows of C should sum to ~1 (within 0.05; constraints
        applied after closure in the fit may leave small deviations, which
        are preserved). Without closure, the scale is fixed by keeping each
        column norm of C T equal to that of C.
    tol : float
        Allowed constraint violation, relative to max |C| and max |S^T|
    maxiter : int
        Maximum optimizer iterations per extreme solution

    Returns
    -------
    dict
        'scf' : (k,) SCF of the given solution
        'scf_min', 'scf_max' : (k,) extreme SCF values per component
        'solutions' : list of k dicts with keys 'C_min', 'ST_min', 'C_max',
            'ST_max' (the extreme feasible solutions for that component)
        'C_lo', 'C_hi' : (n_samples, k) envelope of every profile over the
            given and all 2k extreme solutions; 'ST_lo', 'ST_hi' likewise
        'success' : (k, 2) whether each optimization converged

    Notes
    -----
    Only the constraints listed here are enforced. If the MCR fit used more
    (e.g. unimodality, equality, kinetic or minimum-volume), the true
    feasible range is narrower than reported. The envelope is a lower bound
    on the feasible band (it contains only solutions that were found).
    """
    C = _np.asarray(C, dtype=float)
    ST = _np.asarray(ST, dtype=float)
    if C.ndim != 2 or ST.ndim != 2 or C.shape[1] != ST.shape[0]:
        raise ValueError('C (n_samples, k) and ST (k, n_features) shapes do '
                         'not match: {} and {}'.format(C.shape, ST.shape))
    k = C.shape[1]
    tol_c = tol * max(_np.abs(C).max(), 1e-300)
    tol_s = tol * max(_np.abs(ST).max(), 1e-300)
    if nonneg_c and C.min() < -tol_c:
        raise ValueError('C has negative values; it does not satisfy '
                         'nonneg_c')
    if nonneg_st and ST.min() < -tol_s:
        raise ValueError('ST has negative values; it does not satisfy '
                         'nonneg_st')
    if closure and not _np.allclose(C.sum(axis=1), 1, atol=0.05):
        raise ValueError('closure=True but the rows of C do not sum to ~1')

    norm_D = _np.linalg.norm(C @ ST)
    c_norms = _np.linalg.norm(C, axis=0)
    s_norms = _np.linalg.norm(ST, axis=1)

    def parts(x):
        T = x.reshape(k, k)
        return C @ T, _np.linalg.solve(T, ST)

    def scf_of(Cn, Sn, i):
        return _np.linalg.norm(Cn[:, i]) * _np.linalg.norm(Sn[i]) / norm_D

    cons = []
    if nonneg_c:
        cons.append({'type': 'ineq',
                     'fun': lambda x: (C @ x.reshape(k, k)).ravel() + tol_c})
    if nonneg_st:
        cons.append({'type': 'ineq',
                     'fun': lambda x: parts(x)[1].ravel() + tol_s})
    if closure:
        cons.append({'type': 'eq',
                     'fun': lambda x: x.reshape(k, k).sum(axis=1) - 1})
    else:
        cons.append({'type': 'eq', 'fun': lambda x: _np.linalg.norm(
            C @ x.reshape(k, k), axis=0) / c_norms - 1})

    x0 = _np.eye(k).ravel()
    scf0 = _np.array([c_norms[i] * s_norms[i] / norm_D for i in range(k)])
    scf_min, scf_max = scf0.copy(), scf0.copy()
    success = _np.zeros((k, 2), dtype=bool)
    solutions = []
    all_C, all_S = [C], [ST]

    for i in range(k):
        sol = {}
        for col, (name, sign) in enumerate((('min', 1), ('max', -1))):
            def obj(x, i=i, sign=sign):
                try:
                    Cn, Sn = parts(x)
                except _np.linalg.LinAlgError:
                    return 1e6
                return sign * scf_of(Cn, Sn, i)

            res = _minimize(obj, x0, method='SLSQP', constraints=cons,
                            options={'maxiter': maxiter, 'ftol': 1e-10})
            Cn, Sn = parts(res.x)
            feasible = all(_np.all(c['fun'](res.x) >= -1e-8)
                           if c['type'] == 'ineq'
                           else _np.allclose(c['fun'](res.x), 0, atol=1e-6)
                           for c in cons)
            success[i, col] = bool(res.success and feasible)
            if not feasible:                   # keep the given solution
                Cn, Sn = C, ST
            value = scf_of(Cn, Sn, i)
            if name == 'min':
                scf_min[i] = min(scf_min[i], value)
            else:
                scf_max[i] = max(scf_max[i], value)
            sol['C_' + name], sol['ST_' + name] = Cn, Sn
            all_C.append(Cn)
            all_S.append(Sn)
        solutions.append(sol)

    all_C, all_S = _np.array(all_C), _np.array(all_S)
    return {'scf': scf0, 'scf_min': scf_min, 'scf_max': scf_max,
            'solutions': solutions,
            'C_lo': all_C.min(axis=0), 'C_hi': all_C.max(axis=0),
            'ST_lo': all_S.min(axis=0), 'ST_hi': all_S.max(axis=0),
            'success': success}
