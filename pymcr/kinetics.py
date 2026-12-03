"""
Kinetic models for hard-soft MCR (see pymcr.constraints.ConstraintKinetic).

A model is any callable ``model(params) -> C_model`` returning concentration
profiles of shape (n_samples, n_species) at the experiment's sample times.

Models provided
---------------
FirstOrderKinetics
    Networks of first-order reactions at constant temperature (rate
    constants as parameters; matrix-exponential solution).
MassActionKinetics
    Any reaction network written as equations ("A + B -> 2 B"), with
    mass-action or user-given reaction orders (autocatalysis, second-order,
    fractional orders), solved numerically.
FinkeWatzky
    Nucleation and autocatalytic growth (A -> B, A + B -> 2 B), optionally
    with agglomeration (four-step mechanism).
SolidStateKinetics
    Conversion models d(alpha)/dt = k f(alpha) of solid-state kinetics:
    Avrami-Erofeev (JMAK) nucleation and growth, Prout-Tompkins, reaction
    order, contracting geometry, diffusion (D1-D4), Sestak-Berggren.
Gualtieri
    Crystallisation with separate nucleation and growth terms.

Common options of the new models
--------------------------------
Parameters are passed as one flat array, in the order of
``model.param_names``; ``model.bounds`` gives default (lower, upper) bounds
(used by ConstraintKinetic when no bounds are given) and
``model.as_dict(params)`` names the values.

Rate constants are parameterized as ``log10_k`` (k in 1/time unit of ``t``;
positive by construction, and well scaled when rates span decades).

temperature : None, float or array (kelvin)
    None: no temperature dependence (one rate constant per step).
    Otherwise each rate constant follows the Arrhenius law written relative
    to a reference temperature, k(T) = k_ref exp(-Ea/R (1/T - 1/T_ref)),
    with parameters ``log10_k`` (at T_ref) and ``Ea`` (kJ/mol). This form
    is much less correlated than the pre-exponential factor and Ea. A
    temperature per sample describes temperature programs (ramps) and runs
    at different temperatures; any shape (curved ramps, ramp and hold,
    cooling) works. Pass a *smooth* temperature: noise or rounding in a
    measured temperature makes the numerical integration (MassActionKinetics,
    FinkeWatzky with a temperature program) several times slower without
    changing the result. ``smooth_temperature`` removes it (smoothing
    spline, per run, optionally split at the corners of the program).
runs : array_like, optional
    Run label of every sample, for several experiments fitted together
    (e.g. isothermal runs at several temperatures, stacked row-wise in D).
    Time restarts at every run, each run starts from c0.
per_run : list of str, optional
    Parameter names that get one value per run (named ``'name[label]'``);
    the others are shared by all runs.
fixed : dict, optional
    Parameter values to hold fixed, e.g. ``{'n': 3}``; removed from
    ``param_names``.
combine : list, optional
    Output columns as sums of species, e.g. ``[['A'], ['B', 'C']]`` when B
    and C have the same spectrum (as nuclei and crystallites of one phase
    do in XAS). A dict gives weights, e.g. ``{'B': 1, 'C': 2}`` when one C
    contains two units of B.

References
----------
A. de Juan, M. Maeder, M. Martinez, R. Tauler, Chemom. Intell. Lab. Syst.
54, 123 (2000): hard-soft MCR.
A. Khawam, D. R. Flanagan, J. Phys. Chem. B 110, 17315 (2006): solid-state
kinetic models.
S. Vyazovkin et al., Thermochim. Acta 520, 1 (2011): ICTAC kinetics
recommendations.
M. A. Watzky, R. G. Finke, J. Am. Chem. Soc. 119, 10382 (1997); C. Besson,
E. E. Finney, R. G. Finke, J. Am. Chem. Soc. 127, 8179 (2005): Finke-Watzky
mechanisms.
A. F. Gualtieri, Phys. Chem. Miner. 28, 719 (2001): nucleation-growth model
for crystallisation.
"""
import math as _math
import re as _re
import warnings as _warnings
from bisect import bisect_right as _bisect_right

import numpy as _np
from scipy.integrate import odeint as _odeint
from scipy.linalg import expm as _expm

__all__ = ['FirstOrderKinetics', 'KineticModel', 'MassActionKinetics',
           'FinkeWatzky', 'SolidStateKinetics', 'Gualtieri', 'R_GAS',
           'SOLID_STATE_MODELS', 'smooth_temperature']

R_GAS = 8.314462618          # J / (mol K)


class FirstOrderKinetics:
    """
    Network of first-order reactions, dc/dt = K c, c(t) = expm(K t) c0.

    Parameters
    ----------
    t : array_like
        Sample times, shape (n_samples,), measured from the start of the
        reaction (t = 0 is when c = c0).
    reactions : list of (int, int)
        (from_species, to_species) pairs, one rate constant each, e.g.
        [(0, 1), (1, 2)] for A -> B -> C. Reversible steps are two pairs.
    c0 : array_like, optional
        Initial concentrations, shape (n_species,). Default: species 0 = 1,
        others 0.
    n_species : int, optional
        Default: 1 + the largest species index in reactions.

    Calling the model with rate constants (one per reaction, in order)
    returns C, shape (n_samples, n_species).

    Example
    -------
    >>> model = FirstOrderKinetics(t, [(0, 1), (1, 2)])   # A -> B -> C
    >>> C = model([0.8, 0.3])
    """

    def __init__(self, t, reactions, c0=None, n_species=None):
        self.t = _np.asarray(t, dtype=float).ravel()
        self.reactions = [tuple(int(i) for i in r) for r in reactions]
        if not self.reactions or any(len(r) != 2 or r[0] == r[1] or min(r) < 0
                                     for r in self.reactions):
            raise ValueError('reactions must be a non-empty list of '
                             '(from, to) pairs of distinct species indices')
        n_max = 1 + max(max(r) for r in self.reactions)
        self.n_species = n_max if n_species is None else int(n_species)
        if self.n_species < n_max:
            raise ValueError('n_species is smaller than the species indices '
                             'used in reactions')
        if c0 is None:
            c0 = _np.zeros(self.n_species)
            c0[0] = 1.0
        self.c0 = _np.asarray(c0, dtype=float)
        if self.c0.shape != (self.n_species,):
            raise ValueError('c0 must have shape ({},)'.format(self.n_species))

    @property
    def n_params(self):
        return len(self.reactions)

    def rate_matrix(self, rates):
        rates = _np.asarray(rates, dtype=float)
        if rates.shape != (self.n_params,):
            raise ValueError('expected {} rate constants; got shape '
                             '{}'.format(self.n_params, rates.shape))
        K = _np.zeros((self.n_species, self.n_species))
        for (i, j), k in zip(self.reactions, rates):
            K[i, i] -= k
            K[j, i] += k
        return K

    def __call__(self, rates):
        K = self.rate_matrix(rates)
        lam, V = _np.linalg.eig(K)
        if _np.linalg.cond(V) < 1e8:
            # c(t) = V exp(lam t) V^-1 c0, for all t at once
            b = _np.linalg.solve(V, self.c0)
            C = (_np.exp(_np.outer(self.t, lam)) * b) @ V.T
            return _np.real(C)
        # Defective / near-defective K (e.g. equal rate constants)
        return _np.array([_expm(K * ti) @ self.c0 for ti in self.t])


# ------------------------------------------------------ temperature helper
def _smooth_segment(t, T, lam):
    """ Smoothing spline through one segment (values at t) """
    order = _np.argsort(t, kind='stable')
    tu, inv = _np.unique(t[order], return_inverse=True)
    Tu = _np.bincount(inv, T[order]) / _np.bincount(inv)
    out = _np.empty_like(T, dtype=float)
    if tu.size >= 5:
        from scipy.interpolate import make_smoothing_spline
        out[order] = make_smoothing_spline(tu, Tu, lam=lam)(t[order])
    elif tu.size >= 2:                 # too short for a spline: straight line
        out[order] = _np.polyval(_np.polyfit(tu, Tu, 1), t[order])
    else:
        out[:] = Tu.mean()
    return out


def smooth_temperature(t, T, runs=None, breaks=None, timescale=None,
                       lam=None):
    """
    Smooth a measured temperature log for the kinetic models.

    Readout noise and rounding in a measured temperature do not change the
    fitted kinetics, but they make the numerical integration of the rate
    equations much slower (every wiggle forces the solver into small
    steps). This fits a cubic smoothing spline through the readings that
    removes variations faster than ``timescale``. Choose it short compared
    with the kinetics (the default, 1 % of the duration of each run, is
    usually suitable); temperature variations that fast hardly affect the
    concentrations.

    Parameters
    ----------
    t : array_like
        Times of the readings (e.g. of the spectra), restarting at every run
        if ``runs`` is given.
    T : array_like
        Measured temperatures, same shape as t.
    runs : array_like, optional
        Run label of every reading; each run is smoothed separately.
    breaks : sequence of float, optional
        Times where the temperature program changes abruptly (start or end
        of a ramp, a hold, a step), in the time of each run. The segments
        between them are smoothed separately, so these corners stay sharp
        instead of being rounded.
    timescale : float, optional
        Variations faster than this (in the time unit of t) are smoothed
        out. Default: 1 % of the duration of each run. Internally
        lam = timescale**4 / (median reading interval).
    lam : float, optional
        Smoothing parameter of scipy.interpolate.make_smoothing_spline,
        used instead of timescale. ``'gcv'``: chosen by generalized
        cross-validation, which follows the data as closely as the noise
        allows (statistically optimal, but it leaves small wiggles that
        still slow down the solver).

    Returns
    -------
    T_smooth : ndarray
        Smoothed temperatures at t.

    Examples
    --------
    >>> T_s = smooth_temperature(t, T_measured)                 # smooth curve
    >>> T_s = smooth_temperature(t, T_measured, breaks=[1800])  # ramp, hold
    """
    t = _np.asarray(t, dtype=float).ravel()
    T = _np.asarray(T, dtype=float).ravel()
    if t.shape != T.shape:
        raise ValueError('t and T must have the same length')
    if not (_np.all(_np.isfinite(t)) and _np.all(_np.isfinite(T))):
        raise ValueError('t and T must be finite')
    if runs is None:
        groups = [_np.arange(t.size)]
    else:
        r = _np.asarray(runs).ravel()
        if r.shape != t.shape:
            raise ValueError('runs must have one label per reading')
        groups = [_np.flatnonzero(r == lab) for lab in _np.unique(r)]
    edges = _np.sort(_np.asarray([] if breaks is None else breaks, float))
    out = _np.empty_like(T)
    for idx in groups:
        if lam is not None:
            lam_run = None if lam == 'gcv' else float(lam)
        else:
            tr = _np.unique(t[idx])
            dt = float(_np.median(_np.diff(tr))) if tr.size > 1 else 1.0
            tau = 0.01 * (tr[-1] - tr[0]) if timescale is None                 else float(timescale)
            lam_run = tau ** 4 / dt if tau > 0 and dt > 0 else None
        seg = _np.searchsorted(edges, t[idx], side='right')
        for s_ in _np.unique(seg):
            sel = idx[seg == s_]
            out[sel] = _smooth_segment(t[sel], T[sel], lam_run)
    return out


# ---------------------------------------------------------------- base class
class KineticModel:
    """
    Base class of the parameterized kinetic models (see the module
    docstring for the common options).

    Subclasses define ``species`` (names), ``_base_names()`` (parameter
    names of one run), ``_default_bound(name)`` and
    ``_profiles(p, t, T)``, which returns the species profiles of one run
    for the parameter dict ``p`` at sorted times ``t`` (temperatures ``T``
    in K, or None).
    """

    def _setup(self, t, temperature=None, t_ref=None, runs=None,
               per_run=None, fixed=None, combine=None):
        self.t = _np.asarray(t, dtype=float).ravel()
        n = self.t.size
        if n == 0:
            raise ValueError('t is empty')
        if not _np.all(_np.isfinite(self.t)) or self.t.min() < 0:
            raise ValueError('t must be finite and >= 0 (time from the start '
                             'of each run)')

        # temperature (K)
        if temperature is None:
            self.temperature = None
            self.t_ref = None
        else:
            T = _np.asarray(temperature, dtype=float)
            T = _np.full(n, float(T)) if T.ndim == 0 else T.ravel()
            if T.shape != (n,):
                raise ValueError('temperature must be a scalar or have one '
                                 'value per sample')
            if not _np.all(_np.isfinite(T)) or T.min() <= 0:
                raise ValueError('temperature must be finite and > 0 K')
            if T.min() < 150:
                _warnings.warn('temperature is in kelvin; values below 150 K '
                               'look like degrees Celsius')
            self.temperature = T
            self.t_ref = float(_np.round(_np.median(T))) if t_ref is None \
                else float(t_ref)

        # runs
        if runs is None:
            self.runs = None
            self.run_labels = [None]
            self._run_idx = [_np.arange(n)]
        else:
            r = _np.asarray(runs).ravel()
            if r.shape != (n,):
                raise ValueError('runs must have one label per sample')
            labels, first = _np.unique(r, return_index=True)
            labels = labels[_np.argsort(first)]          # order of appearance
            self.runs = r
            self.run_labels = [lab.item() if hasattr(lab, 'item') else lab
                               for lab in labels]
            self._run_idx = [_np.flatnonzero(r == lab) for lab in labels]

        # parameters
        base = list(self._base_names())
        self.per_run = list(per_run or [])
        self.fixed = dict(fixed or {})
        for nm in list(self.per_run) + list(self.fixed):
            if nm not in base:
                raise ValueError('unknown parameter {!r}; parameters are '
                                 '{}'.format(nm, base))
        if self.per_run and self.runs is None:
            raise ValueError('per_run needs runs')
        names = []
        for nm in base:
            if nm in self.fixed:
                continue
            if nm in self.per_run:
                names += ['{}[{}]'.format(nm, lab) for lab in self.run_labels]
            else:
                names.append(nm)
        self._base = base
        self.param_names = names

        # output combination
        ns = len(self.species)
        if combine is None:
            self.combine = None
            self.output_names = list(self.species)
        else:
            M = _np.zeros((ns, len(combine)))
            out = []
            for j, group in enumerate(combine):
                if isinstance(group, (str, int)):
                    group = [group]
                if not isinstance(group, dict):
                    group = {s: 1.0 for s in group}
                for s, w in group.items():
                    i = self.species.index(s) if isinstance(s, str) else int(s)
                    M[i, j] = float(w)
                out.append('+'.join(
                    ('' if M[i, j] == 1 else '{:g} '.format(M[i, j]))
                    + self.species[i] for i in _np.flatnonzero(M[:, j])))
            self.combine = M
            self.output_names = out

    @property
    def n_params(self):
        return len(self.param_names)

    @property
    def bounds(self):
        """ Default (lower, upper) bounds of the free parameters """
        lo, hi = [], []
        for nm in self.param_names:
            a, b = self._default_bound(nm.split('[')[0])
            lo.append(a)
            hi.append(b)
        return _np.array(lo, dtype=float), _np.array(hi, dtype=float)

    def as_dict(self, params):
        """ {name: value} of the free parameters """
        params = _np.asarray(params, dtype=float).ravel()
        return {k: float(v) for k, v in zip(self.param_names, params)}

    def pack(self, values):
        """
        Parameter vector (in ``param_names`` order) from a dict. A per-run
        parameter can be given once by its base name (same value for every
        run) or per run as ``'name[label]'``.

        >>> p0 = model.pack({'log10_kg': -2.5, 'n': 3, 'a': 600, 'b': 100})
        """
        out = []
        for nm in self.param_names:
            base = nm.split('[')[0]
            if nm in values:
                out.append(values[nm])
            elif base in values:
                out.append(values[base])
            else:
                raise KeyError('no value for parameter {!r}'.format(nm))
        unknown = set(values) - set(self.param_names) - set(self._base)
        if unknown:
            raise KeyError('unknown parameters {}'.format(sorted(unknown)))
        return _np.array(out, dtype=float)

    def _default_bound(self, name):
        if name.startswith('log10_k'):
            return -12.0, 6.0
        if name.startswith('Ea'):
            return 0.0, 400.0
        return -_np.inf, _np.inf

    def _run_params(self, params, r):
        """ dict of all base parameters for run number r """
        p = dict(self.fixed)
        vals = dict(zip(self.param_names, params))
        lab = self.run_labels[r]
        for nm in self._base:
            if nm in p:
                continue
            p[nm] = vals['{}[{}]'.format(nm, lab)] if nm in self.per_run \
                else vals[nm]
        return p

    def _k(self, p, name, T):
        """ Rate constant `name` (e.g. 'k1') at temperature(s) T """
        k = 10.0 ** p['log10_' + name]
        if T is None:
            return k
        Ea = p['Ea' + name[1:]] * 1e3
        return k * _np.exp(-Ea / R_GAS * (1.0 / T - 1.0 / self.t_ref))

    def __call__(self, params):
        params = _np.asarray(params, dtype=float).ravel()
        if params.size != self.n_params:
            raise ValueError('expected {} parameters {}; got {}'.format(
                self.n_params, self.param_names, params.size))
        out = _np.empty((self.t.size, len(self.species)))
        for r, idx in enumerate(self._run_idx):
            p = self._run_params(params, r)
            t = self.t[idx]
            order = _np.argsort(t, kind='stable')
            T = None if self.temperature is None \
                else self.temperature[idx][order]
            prof = self._profiles(p, t[order], T)
            res = _np.empty_like(prof)
            res[order] = prof
            out[idx] = res
        return out if self.combine is None else out @ self.combine


def _integrated_rate(k, t, T):
    """ K(t) = integral_0^t k(T(t')) dt' at sorted times t (trapezoid; k is
    the vector of rate constants at the sample times, or a scalar) """
    if _np.ndim(k) == 0:
        return k * t
    tt = _np.concatenate([[0.0], t]) if t[0] > 0 else t
    kk = _np.concatenate([[k[0]], k]) if t[0] > 0 else k
    K = _np.concatenate([[0.0], _np.cumsum(0.5 * (kk[1:] + kk[:-1])
                                           * _np.diff(tt))])
    return K[-t.size:]


# ------------------------------------------------------------- mass action
_TERM = _re.compile(r'^\s*(\d+(?:\.\d*)?|\.\d+)?\s*(\S+)\s*$')


def _parse_side(side, eq):
    out = {}
    for term in side.split(' + '):
        m = _TERM.match(term)
        if not m:
            raise ValueError('cannot parse {!r} in reaction {!r}; write '
                             'terms as "2 B", separated by " + "'.format(
                                 term, eq))
        coef = float(m.group(1)) if m.group(1) else 1.0
        out[m.group(2)] = out.get(m.group(2), 0.0) + coef
    return out


class MassActionKinetics(KineticModel):
    """
    Reaction network with mass-action (or user-given) rate laws, solved
    numerically (LSODA).

    Each reaction j has the rate r_j = k_j prod_s c_s^order_sj, by default
    with the reactant coefficients as orders, and dc/dt = N r with the net
    stoichiometry N.

    Parameters
    ----------
    t : array_like
        Sample times (from the start of each run; c = c0 at t = 0).
    reactions : list
        Reaction equations, e.g. ``['P -> I', 'I -> Z', 'I + Z -> 2 Z']``
        (terms separated by " + ", optional coefficients). Write a
        reversible step as two reactions. An entry can also be
        ``(equation, orders)`` with a dict of reaction orders that replace
        the default ones, e.g. ``('I + Z -> 2 Z', {'Z': 2/3})``.
    c0 : dict or array_like, optional
        Initial concentrations by species name or in ``species`` order.
        Default: the first species = 1, the others 0.
    species : list of str, optional
        Species order of the output columns. Default: order of first
        appearance in reactions.
    rate_names : list of str, optional
        Names of the rate constants, giving parameters ``log10_k<name>``
        (and ``Ea<name>``). Default '1', '2', ...: log10_k1, Ea1, ...
    temperature, t_ref, runs, per_run, fixed, combine
        See the module docstring.
    temperature_interp : {'pchip', 'linear'}
        Interpolation of the temperature between the sample times (only
        with a temperature program). 'pchip' (default): a smooth,
        shape-preserving cubic that does not overshoot, fast for curved
        programs and exact for linear ramps. 'linear': straight lines
        between samples, which puts a small kink at every sample and is
        slower (up to ~10x) for curved programs.
    rtol, atol : float
        Integration tolerances.

    Parameters of the model (``param_names``): ``log10_k<name>`` for every
    reaction (k at t_ref with a temperature), then ``Ea<name>`` (kJ/mol)
    for every reaction if a temperature is given.

    Example
    -------
    Precursor -> intermediate, then nucleation and autocatalytic growth:

    >>> m = MassActionKinetics(t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'],
    ...                        rate_names=['1', 'n', 'g'])
    >>> m.param_names
    ['log10_k1', 'log10_kn', 'log10_kg']
    >>> C = m([-1.7, -5.3, -2.3])
    """

    def __init__(self, t, reactions, c0=None, species=None, rate_names=None,
                 temperature=None, t_ref=None, runs=None, per_run=None,
                 fixed=None, combine=None, temperature_interp='pchip',
                 rtol=1e-8, atol=1e-11):
        if temperature_interp not in ('pchip', 'linear'):
            raise ValueError("temperature_interp must be 'pchip' or 'linear'; "
                             "got {!r}".format(temperature_interp))
        self.temperature_interp = temperature_interp
        if not reactions:
            raise ValueError('no reactions given')
        parsed = []
        order_species = []
        for rx in reactions:
            eq, orders = (rx, {}) if isinstance(rx, str) else rx
            if eq.count('->') != 1:
                raise ValueError('reaction {!r} must contain one "->"'.format(
                    eq))
            lhs, rhs = eq.split('->')
            reac, prod = _parse_side(lhs, eq), _parse_side(rhs, eq)
            # species only in `orders` act as catalysts (in the rate only)
            for s in list(reac) + list(prod) + list(orders):
                if s not in order_species:
                    order_species.append(s)
            parsed.append((eq, reac, prod, dict(orders)))
        if species is None:
            species = order_species
        species = list(species)
        missing = [s for s in order_species if s not in species]
        if missing:
            raise ValueError('species {} are not in species'.format(missing))
        self.species = species
        idx = {s: i for i, s in enumerate(species)}

        self.equations = [p[0] for p in parsed]
        self._reactants = []          # per reaction: [(species index, order)]
        self._net = []                # per reaction: [(species index, coef)]
        for eq, reac, prod, orders in parsed:
            o = {s: v for s, v in reac.items()}
            o.update(orders)
            self._reactants.append([(idx[s], float(v)) for s, v in o.items()
                                    if v != 0])
            net = {}
            for s, v in reac.items():
                net[idx[s]] = net.get(idx[s], 0.0) - v
            for s, v in prod.items():
                net[idx[s]] = net.get(idx[s], 0.0) + v
            self._net.append([(i, v) for i, v in net.items() if v != 0])

        nr = len(parsed)
        if rate_names is None:
            rate_names = [str(j + 1) for j in range(nr)]
        if len(rate_names) != nr or len(set(rate_names)) != nr:
            raise ValueError('rate_names needs {} distinct names'.format(nr))
        self.rate_names = ['k' + str(n) for n in rate_names]

        if c0 is None:
            c0 = _np.zeros(len(species))
            c0[0] = 1.0
        elif isinstance(c0, dict):
            v = _np.zeros(len(species))
            for s, c in c0.items():
                v[idx[s]] = c
            c0 = v
        self.c0 = _np.asarray(c0, dtype=float).ravel()
        if self.c0.shape != (len(species),):
            raise ValueError('c0 must have one value per species')
        self.rtol, self.atol = rtol, atol
        self._has_T = temperature is not None
        self._setup(t, temperature, t_ref, runs, per_run, fixed, combine)

    def _base_names(self):
        names = ['log10_' + k for k in self.rate_names]
        if self._has_T:
            names += ['Ea' + k[1:] for k in self.rate_names]
        return names

    def _rhs_factory(self, ks, ramp=None):
        """
        Right-hand side dc/dt for odeint. ``ks``: constant rate constants,
        or, with a temperature program, ``ramp = (k_ref, Ea/R, t_grid,
        T_grid)``: the temperature is interpolated between the sample times
        (``temperature_interp``) and the Arrhenius law is evaluated exactly
        at every solver step. A smooth (PCHIP) interpolation has no kink at
        the samples, which would force the solver into many small steps.
        """
        reactants, net, ns = self._reactants, self._net, len(self.species)
        nr = len(reactants)
        if ramp is None:
            kc = [float(k) for k in ks]

            def rates_k(tt):
                return kc
        else:
            k_ref, ea_r, tg, Tg = ramp
            # unique, increasing times (repeated times: mean temperature)
            tu, inv = _np.unique(tg, return_inverse=True)
            Tu = Tg if tu.size == tg.size else \
                _np.bincount(inv, Tg) / _np.bincount(inv)
            xl = tu.tolist()
            last = len(xl) - 2
            t_lo, t_hi = xl[0], xl[-1]
            inv_ref = 1.0 / self.t_ref
            _exp, _bisect = _math.exp, _bisect_right
            if self.temperature_interp == 'pchip' and tu.size >= 3:
                from scipy.interpolate import PchipInterpolator
                coef = PchipInterpolator(tu, Tu).c.T.tolist()   # per interval

                def temp(tt):
                    # constant outside the samples: the solver may step past
                    # the last sample, where a cubic would diverge
                    tt = t_lo if tt < t_lo else (t_hi if tt > t_hi else tt)
                    i = _bisect(xl, tt) - 1
                    i = 0 if i < 0 else (last if i > last else i)
                    a = coef[i]
                    d = tt - xl[i]
                    return ((a[0] * d + a[1]) * d + a[2]) * d + a[3]
            elif tu.size >= 2:
                Tl = Tu.tolist()

                def temp(tt):
                    tt = t_lo if tt < t_lo else (t_hi if tt > t_hi else tt)
                    i = _bisect(xl, tt) - 1
                    i = 0 if i < 0 else (last if i > last else i)
                    return Tl[i] + (Tl[i + 1] - Tl[i]) * (tt - xl[i]) \
                        / (xl[i + 1] - xl[i])
            else:
                T0 = float(Tu[0])

                def temp(tt):
                    return T0

            def rates_k(tt):
                f = 1.0 / temp(tt) - inv_ref
                return [k_ref[j] * _exp(-ea_r[j] * f) for j in range(nr)]

        def rhs(c, tt):
            k = rates_k(tt)
            dc = [0.0] * ns
            for j in range(nr):
                v = k[j]
                for i, o in reactants[j]:
                    ci = c[i]
                    if ci <= 0.0:
                        v = 0.0
                        break
                    v *= ci if o == 1.0 else ci ** o
                if v:
                    for i, nu in net[j]:
                        dc[i] += nu * v
            return dc
        return rhs

    def _profiles(self, p, t, T):
        tg = _np.concatenate([[0.0], t]) if t[0] > 0 else t
        if T is None or _np.ptp(T) == 0:
            TT = None if T is None else T[0]
            rhs = self._rhs_factory([self._k(p, k, TT)
                                     for k in self.rate_names])
        else:
            Tg = _np.concatenate([[T[0]], T]) if t[0] > 0 else T
            k_ref = [10.0 ** p['log10_' + k] for k in self.rate_names]
            ea_r = [p['Ea' + k[1:]] * 1e3 / R_GAS for k in self.rate_names]
            rhs = self._rhs_factory(None, (k_ref, ea_r, tg, Tg))
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore')
            y = _odeint(rhs, self.c0, tg, rtol=self.rtol, atol=self.atol,
                        mxstep=100000)
        return _np.clip(y[-t.size:], 0.0, None)


class FinkeWatzky(MassActionKinetics):
    """
    Finke-Watzky nucleation and autocatalytic growth (fractions of A0 = 1).

    steps=2:  A -> B (k1, nucleation);  A + B -> 2 B (k2, growth)
    steps=4:  also B + B -> C (k3, agglomeration of particles) and
              B + C -> 1.5 C (k4, autocatalytic agglomeration)

    A is the precursor and B (and C) the particles. One C contains two
    units of B, so the conserved total is A + B + 2 C. In a spectroscopy
    experiment B and C usually have the same spectrum: use
    ``combine=[['A'], {'B': 1, 'C': 2}]`` for steps=4 to get the fractions
    of A and of particles (summing to 1). The two-step model at
    constant temperature uses the analytical solution

        A(t) = (k1/k2 + 1) / (1 + (k1/k2) exp((k1 + k2) t)).

    Parameters as for MassActionKinetics (log10_k1, log10_k2, ...; Ea1, ...
    with a temperature). k2 is per unit fraction of A0.

    References: Watzky & Finke, JACS 119, 10382 (1997); Besson, Finney &
    Finke, JACS 127, 8179 (2005).
    """

    def __init__(self, t, steps=2, c0=None, temperature=None, t_ref=None,
                 runs=None, per_run=None, fixed=None, combine=None,
                 temperature_interp='pchip', rtol=1e-8, atol=1e-11):
        if steps == 2:
            rx = ['A -> B', 'A + B -> 2 B']
        elif steps == 4:
            rx = ['A -> B', 'A + B -> 2 B', 'B + B -> C', 'B + C -> 1.5 C']
        else:
            raise ValueError('steps must be 2 or 4')
        self.steps = steps
        super().__init__(t, rx, c0=c0, temperature=temperature, t_ref=t_ref,
                         runs=runs, per_run=per_run, fixed=fixed,
                         combine=combine,
                         temperature_interp=temperature_interp,
                         rtol=rtol, atol=atol)

    def _profiles(self, p, t, T):
        closed = (self.steps == 2 and (T is None or _np.ptp(T) == 0)
                  and _np.allclose(self.c0, [1.0, 0.0]))
        if not closed:
            return super()._profiles(p, t, T)
        TT = None if T is None else T[0]
        k1, k2 = self._k(p, 'k1', TT), self._k(p, 'k2', TT)
        r = k1 / k2
        with _np.errstate(over='ignore'):
            A = (r + 1.0) / (1.0 + r * _np.exp((k1 + k2) * t))
        A = _np.clip(A, 0.0, 1.0)
        return _np.column_stack([A, 1.0 - A])


# ------------------------------------------------------------- solid state
def _invert_g(g, K, g_max):
    """ alpha with g(alpha) = K for a monotonic g on [0, 1] """
    a = 1.0 - _np.logspace(0, -12, 4000)          # dense near 1
    a = _np.unique(_np.concatenate([_np.linspace(0, 1, 4001)[:-1],
                                    a[a > 0.99]]))
    ga = g(a)
    out = _np.interp(K, ga, a)
    return _np.where(K >= g_max, 1.0, out)


def _d2(a):
    return (1 - a) * _np.log1p(-a) + a


def _d4(a):
    return 1 - 2 * a / 3 - (1 - a) ** (2.0 / 3)


#: Solid-state conversion models: name -> (description, extra parameters)
SOLID_STATE_MODELS = {
    'avrami': ('Avrami-Erofeev / JMAK nucleation and growth, '
               'alpha = 1 - exp(-(kt)^n)', ['n']),
    'prout_tompkins': ('Prout-Tompkins autocatalytic (branching) '
                       'nucleation, f = alpha (1 - alpha)', ['log10_alpha0']),
    'F1': ('first order, f = 1 - alpha', []),
    'Fn': ('reaction order n, f = (1 - alpha)^n', ['n']),
    'R2': ('contracting area (2D phase boundary), f = (1-alpha)^(1/2)', []),
    'R3': ('contracting volume (3D phase boundary), f = (1-alpha)^(2/3)', []),
    'D1': ('1D diffusion, g = alpha^2', []),
    'D2': ('2D diffusion (Valensi), g = (1-alpha) ln(1-alpha) + alpha', []),
    'D3': ('3D diffusion (Jander), g = (1 - (1-alpha)^(1/3))^2', []),
    'D4': ('3D diffusion (Ginstling-Brounshtein), '
           'g = 1 - 2 alpha/3 - (1-alpha)^(2/3)', []),
    'sestak_berggren': ('Sestak-Berggren, f = alpha^m (1 - alpha)^n',
                        ['m', 'n', 'log10_alpha0']),
}


class SolidStateKinetics(KineticModel):
    """
    Conversion alpha of a single transformation, d(alpha)/dt = k(T)
    f(alpha), for the classical solid-state models (SOLID_STATE_MODELS).

    Returns two columns, (1 - alpha, alpha): the untransformed and the
    transformed fraction (species names ``species``). With a temperature
    program the solution uses the integrated rate K(t) = int_0^t k(T) dt
    (trapezoid on the sample times), alpha = g^-1(K).

    Parameters
    ----------
    t : array_like
        Sample times (from the start of each run).
    model : str
        One of SOLID_STATE_MODELS: 'avrami', 'prout_tompkins', 'F1', 'Fn',
        'R2', 'R3', 'D1', 'D2', 'D3', 'D4', 'sestak_berggren'.
    induction : bool
        Add an induction time ``t0``: nothing happens before t0 (K counts
        from t0). Common with Avrami fits of crystallisation.
    species : (str, str)
        Names of the two columns. Default ('untransformed', 'transformed').
    temperature, t_ref, runs, per_run, fixed, combine
        See the module docstring.

    Parameters of the model: ``log10_k`` [, ``Ea``] [, ``t0``], then the
    model's own (``n``; ``log10_alpha0``; ``m``, ``n``, ``log10_alpha0``).
    For 'avrami', k is defined by alpha = 1 - exp(-(k t)^n) (not k t^n),
    so k is a rate in 1/time whatever n is. ``alpha0`` (Prout-Tompkins,
    Sestak-Berggren) is the conversion at t = 0 needed to start an
    autocatalytic law.

    Example
    -------
    >>> m = SolidStateKinetics(t, 'avrami', fixed={'n': 3})
    >>> alpha = m([-2.5])[:, 1]
    """

    def __init__(self, t, model='avrami', induction=False,
                 species=('untransformed', 'transformed'), temperature=None,
                 t_ref=None, runs=None, per_run=None, fixed=None,
                 combine=None):
        if model not in SOLID_STATE_MODELS:
            raise ValueError('model must be one of {}'.format(
                list(SOLID_STATE_MODELS)))
        self.model = model
        self.induction = bool(induction)
        self.species = list(species)
        if len(self.species) != 2:
            raise ValueError('species needs two names')
        self._has_T = temperature is not None
        self._tmax = float(_np.max(t)) if _np.size(t) else 1.0
        self._setup(t, temperature, t_ref, runs, per_run, fixed, combine)

    def _base_names(self):
        names = ['log10_k'] + (['Ea'] if self._has_T else [])
        if self.induction:
            names.append('t0')
        return names + SOLID_STATE_MODELS[self.model][1]

    def _default_bound(self, name):
        if name == 'n':
            return (0.3, 6.0) if self.model == 'avrami' else (0.0, 5.0)
        if name == 'm':
            return 0.0, 3.0
        if name == 'log10_alpha0':
            return -12.0, -0.5
        if name == 't0':
            return 0.0, self._tmax
        return super()._default_bound(name)

    def alpha(self, K, p):
        """ Conversion for integrated rate K (array, >= 0) """
        K = _np.maximum(K, 0.0)
        m = self.model
        if m == 'avrami':
            return 1.0 - _np.exp(-K ** p['n'])
        if m == 'F1':
            return 1.0 - _np.exp(-K)
        if m == 'Fn':
            n = p['n']
            if abs(n - 1.0) < 1e-9:
                return 1.0 - _np.exp(-K)
            base = _np.maximum(1.0 + (n - 1.0) * K, 0.0)
            with _np.errstate(divide='ignore'):
                return 1.0 - base ** (1.0 / (1.0 - n))
        if m == 'R2':
            return 1.0 - (1.0 - _np.minimum(K, 1.0)) ** 2
        if m == 'R3':
            return 1.0 - (1.0 - _np.minimum(K, 1.0)) ** 3
        if m == 'D1':
            return _np.sqrt(_np.minimum(K, 1.0))
        if m == 'D3':
            return 1.0 - (1.0 - _np.sqrt(_np.minimum(K, 1.0))) ** 3
        if m == 'D2':
            return _invert_g(_d2, K, 1.0)
        if m == 'D4':
            return _invert_g(_d4, K, 1.0 / 3)
        a0 = 10.0 ** p['log10_alpha0']
        if m == 'prout_tompkins':
            return 1.0 / (1.0 + (1.0 / a0 - 1.0) * _np.exp(-K))
        # Sestak-Berggren: integrate d(alpha)/dK = alpha^m (1 - alpha)^n
        mm, nn = p['m'], p['n']

        def f(a, _):
            a = min(max(a[0], 0.0), 1.0)
            return [a ** mm * (1.0 - a) ** nn]
        Ks = _np.unique(K)
        grid = _np.concatenate([[0.0], Ks]) if Ks[0] > 0 else Ks
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore')
            y = _odeint(f, [a0], grid, rtol=1e-9, atol=1e-12, mxstep=100000)
        return _np.clip(_np.interp(K, grid, y[:, 0]), 0.0, 1.0)

    def _profiles(self, p, t, T):
        k = self._k(p, 'k', T)
        K = _integrated_rate(k, t, T)
        if self.induction:
            K0 = _np.interp(p['t0'], _np.concatenate([[0.0], t]),
                            _np.concatenate([[0.0], K]))
            K = _np.where(t > p['t0'], K - K0, 0.0)
        a = _np.clip(self.alpha(K, p), 0.0, 1.0)
        return _np.column_stack([1.0 - a, a])


class Gualtieri(KineticModel):
    """
    Gualtieri crystallisation model with separate nucleation and growth
    (isothermal):

        alpha(t) = [1 - exp(-(k_g t)^n)] / [1 + exp(-(t - a) / b)]

    The second factor is the probability that nucleation has occurred: a
    is the time of the maximum nucleation rate and b the width of the
    nucleation period. k_g is the growth rate constant, n the
    dimensionality of growth (1 needles, 2 plates, 3 isotropic; often
    fixed). Returns (1 - alpha, alpha).

    Parameters of the model: ``log10_kg``, ``n``, ``a``, ``b`` (a and b in
    the time unit of t). No temperature argument: fit runs at different
    temperatures with ``runs`` and ``per_run`` (e.g. all four parameters
    per run), then analyse k_g and 1/a against temperature.

    Reference: A. F. Gualtieri, Phys. Chem. Miner. 28, 719 (2001).
    """

    def __init__(self, t, species=('untransformed', 'transformed'),
                 runs=None, per_run=None, fixed=None, combine=None):
        self.species = list(species)
        if len(self.species) != 2:
            raise ValueError('species needs two names')
        self._tmax = float(_np.max(t)) if _np.size(t) else 1.0
        self._setup(t, None, None, runs, per_run, fixed, combine)

    def _base_names(self):
        return ['log10_kg', 'n', 'a', 'b']

    def _default_bound(self, name):
        if name == 'n':
            return 0.5, 4.0
        if name == 'a':
            return 0.0, 2.0 * self._tmax
        if name == 'b':
            return 1e-4 * self._tmax, self._tmax
        return super()._default_bound(name)

    def _profiles(self, p, t, T):
        kg = 10.0 ** p['log10_kg']
        with _np.errstate(over='ignore'):
            nuc = 1.0 / (1.0 + _np.exp(-(t - p['a']) / p['b']))
        a = (1.0 - _np.exp(-(kg * t) ** p['n'])) * nuc
        a = _np.clip(a, 0.0, 1.0)
        return _np.column_stack([1.0 - a, a])
