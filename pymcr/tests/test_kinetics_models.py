"""Tests for the parameterized kinetic models in pymcr.kinetics."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pymcr.kinetics import (FirstOrderKinetics, MassActionKinetics,
                            FinkeWatzky, SolidStateKinetics, Gualtieri,
                            SOLID_STATE_MODELS, R_GAS, _d2, _d4)
from pymcr.constraints import ConstraintKinetic

T_GRID = np.linspace(0, 3000, 301)


def _arrh(lk, ea, T, t_ref):
    """ log10 k(T) for log10 k(t_ref) = lk and Ea in kJ/mol """
    return lk - ea * 1e3 / R_GAS * (1 / T - 1 / t_ref) / np.log(10)


# ---------------------------------------------------------- mass action
def test_mass_action_first_order_matches_first_order_kinetics():
    m = MassActionKinetics(T_GRID, ['A -> B', 'B -> C'])
    ref = FirstOrderKinetics(T_GRID, [(0, 1), (1, 2)])
    assert m.param_names == ['log10_k1', 'log10_k2']
    assert_allclose(m([-2.5, -3.0]), ref([10**-2.5, 10**-3.0]), atol=1e-7)


def test_mass_action_parsing_and_species():
    m = MassActionKinetics(T_GRID, ['2 A -> B', ('B + C -> 2 C', {'C': 0.5})],
                           c0={'A': 1, 'C': 0.01}, rate_names=['d', 'g'])
    assert m.species == ['A', 'B', 'C']
    assert m.param_names == ['log10_kd', 'log10_kg']
    assert_allclose(m.c0, [1, 0, 0.01])
    assert m._reactants[0] == [(0, 2.0)]                 # order = coefficient
    assert sorted(m._reactants[1]) == [(1, 1.0), (2, 0.5)]
    assert sorted(m._net[0]) == [(0, -2.0), (1, 1.0)]
    assert sorted(m._net[1]) == [(1, -1.0), (2, 1.0)]


def test_mass_action_second_order_analytical():
    # 2 A -> B, rate k A^2: dA/dt = -2 k A^2, A = 1 / (1 + 2 k t)
    m = MassActionKinetics(T_GRID, ['2 A -> B'])
    k = 10**-3.0
    C = m([-3.0])
    A = 1 / (1 + 2 * k * T_GRID)
    assert_allclose(C[:, 0], A, rtol=1e-6)
    assert_allclose(C[:, 1], (1 - A) / 2, atol=1e-7)


def test_mass_action_catalyst_only_in_orders():
    # A -> B catalysed by X (constant 0.5): first order with k * 0.5
    m = MassActionKinetics(T_GRID, [('A -> B', {'X': 1})],
                           c0={'A': 1, 'X': 0.5})
    assert m.species == ['A', 'B', 'X']
    C = m([-2.5])
    assert_allclose(C[:, 0], np.exp(-0.5 * 10**-2.5 * T_GRID), rtol=1e-6)
    assert_allclose(C[:, 2], 0.5)


def test_mass_action_unsorted_times():
    m = MassActionKinetics(T_GRID, ['A -> B', 'A + B -> 2 B'])
    perm = np.random.default_rng(0).permutation(T_GRID.size)
    m2 = MassActionKinetics(T_GRID[perm], ['A -> B', 'A + B -> 2 B'])
    assert_allclose(m2([-4, -2])[np.argsort(perm)], m([-4, -2]), atol=1e-10)


def test_mass_action_bad_input():
    with pytest.raises(ValueError):
        MassActionKinetics(T_GRID, ['A = B'])
    with pytest.raises(ValueError):
        MassActionKinetics(T_GRID, ['A -> B'], rate_names=['1', '2'])
    with pytest.raises(ValueError):
        MassActionKinetics(-T_GRID - 1, ['A -> B'])
    m = MassActionKinetics(T_GRID, ['A -> B'])
    with pytest.raises(ValueError):
        m([1.0, 2.0])


# ------------------------------------------------- temperature and runs
def test_arrhenius_runs_match_isothermal_models():
    t1, t2 = np.linspace(0, 3000, 200), np.linspace(0, 800, 150)
    T = np.r_[np.full(200, 298.15), np.full(150, 328.15)]
    runs = np.r_[np.full(200, 25), np.full(150, 55)]
    rx = ['P -> I', 'I -> Z', 'I + Z -> 2 Z']
    m = MassActionKinetics(np.r_[t1, t2], rx, rate_names=['1', 'n', 'g'],
                           temperature=T, runs=runs, t_ref=310.0)
    assert m.param_names == ['log10_k1', 'log10_kn', 'log10_kg',
                             'Ea1', 'Ean', 'Eag']
    p = [-1.7, -5.3, -2.3, 30, 75, 45]
    C = m(p)
    for idx, tt, Tk in [(slice(0, 200), t1, 298.15),
                        (slice(200, None), t2, 328.15)]:
        iso = MassActionKinetics(tt, rx)
        lk = [_arrh(p[i], p[i + 3], Tk, 310.0) for i in range(3)]
        assert_allclose(C[idx], iso(lk), atol=1e-7)


def test_temperature_program_constant_equals_isothermal():
    m = MassActionKinetics(T_GRID, ['A -> B', 'A + B -> 2 B'],
                           temperature=np.full(T_GRID.size, 300.0))
    iso = MassActionKinetics(T_GRID, ['A -> B', 'A + B -> 2 B'])
    assert m.t_ref == 300.0
    assert_allclose(m([-4, -2, 50, 50]), iso([-4, -2]), atol=1e-10)


def test_temperature_ramp_first_order_analytical():
    # first order with linear ramp: A = exp(-int k dt), integral by quadrature
    t = np.linspace(0, 2000, 2001)
    T = 300 + 0.05 * t
    m = MassActionKinetics(t, ['A -> B'], temperature=T, t_ref=330.0)
    lk, ea = -2.8, 60.0
    k = 10**_arrh(lk, ea, T, 330.0)
    K = np.r_[0, np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(t))]
    assert_allclose(m([lk, ea])[:, 0], np.exp(-K), rtol=1e-5, atol=1e-8)


def test_celsius_warning_and_bad_temperature():
    with pytest.warns(UserWarning):
        MassActionKinetics(T_GRID, ['A -> B'], temperature=25.0)
    with pytest.raises(ValueError):
        MassActionKinetics(T_GRID, ['A -> B'], temperature=-5.0)


def test_per_run_fixed_and_as_dict():
    t = np.r_[T_GRID, T_GRID]
    runs = np.r_[np.zeros(301, int), np.ones(301, int)]
    m = MassActionKinetics(t, ['A -> B', 'A + B -> 2 B'], runs=runs,
                           per_run=['log10_k1'], fixed={'log10_k2': -2.0})
    assert m.param_names == ['log10_k1[0]', 'log10_k1[1]']
    C = m([-4, -5])
    iso = MassActionKinetics(T_GRID, ['A -> B', 'A + B -> 2 B'])
    assert_allclose(C[:301], iso([-4, -2]), atol=1e-10)
    assert_allclose(C[301:], iso([-5, -2]), atol=1e-10)
    assert m.as_dict([-4, -5]) == {'log10_k1[0]': -4.0, 'log10_k1[1]': -5.0}
    with pytest.raises(ValueError):
        MassActionKinetics(t, ['A -> B'], runs=runs, per_run=['nope'])
    with pytest.raises(ValueError):
        MassActionKinetics(T_GRID, ['A -> B'], per_run=['log10_k1'])


def test_combine_columns():
    full = FinkeWatzky(T_GRID, steps=4)
    p = [-4, -2, -2.5, -3]
    Cf = full(p)
    fw = FinkeWatzky(T_GRID, steps=4, combine=[['A'], ['B', 'C']])
    assert fw.output_names == ['A', 'B+C']
    assert_allclose(fw(p), np.c_[Cf[:, 0], Cf[:, 1] + Cf[:, 2]])
    # one C contains two B: A + B + 2 C is conserved; weighted combine
    assert_allclose(Cf[:, 0] + Cf[:, 1] + 2 * Cf[:, 2], 1, atol=1e-7)
    fw2 = FinkeWatzky(T_GRID, steps=4, combine=[['A'], {'B': 1, 'C': 2}])
    assert fw2.output_names == ['A', 'B+2 C']
    assert_allclose(fw2(p).sum(axis=1), 1, atol=1e-7)
    assert Cf[:, 2].max() > 0.05                     # agglomeration happens


# ------------------------------------------------------- Finke-Watzky
def test_finke_watzky_closed_form_matches_ode():
    fw = FinkeWatzky(T_GRID)
    ode = MassActionKinetics(T_GRID, ['A -> B', 'A + B -> 2 B'])
    for p in ([-5.3, -2.3], [-3, -2.5], [-6, -1.5]):
        assert_allclose(fw(p), ode(p), atol=1e-7)
    # also with temperature (closed form at constant T, ODE for a ramp)
    fwT = FinkeWatzky(T_GRID, temperature=320.0)
    assert_allclose(fwT([-4, -2, 60, 40]), ode([-4, -2]), atol=1e-7)
    ramp = 300 + 0.02 * T_GRID
    fwR = FinkeWatzky(T_GRID, temperature=ramp)
    odeR = MassActionKinetics(T_GRID, ['A -> B', 'A + B -> 2 B'],
                              temperature=ramp, t_ref=fwR.t_ref)
    assert_allclose(fwR([-4, -2, 60, 40]), odeR([-4, -2, 60, 40]), atol=1e-9)


def test_finke_watzky_bad_steps():
    with pytest.raises(ValueError):
        FinkeWatzky(T_GRID, steps=3)


# -------------------------------------------------------- solid state
@pytest.mark.parametrize('model', list(SOLID_STATE_MODELS))
def test_solid_state_models_monotonic_and_bounded(model):
    s = SolidStateKinetics(T_GRID, model)
    p = {'avrami': [-2.8, 3], 'prout_tompkins': [-2.5, -3],
         'Fn': [-2.8, 1.5], 'sestak_berggren': [-2.5, 0.5, 1, -3]}
    C = s(p.get(model, [-3.2]))
    assert C.shape == (T_GRID.size, 2)
    assert_allclose(C.sum(axis=1), 1)
    a = C[:, 1]
    assert np.all(np.diff(a) >= -1e-12) and a.min() >= 0 and a.max() <= 1


def test_solid_state_integral_forms():
    k = 10**-3.2
    K = k * T_GRID
    a = {m: SolidStateKinetics(T_GRID, m)([-3.2])[:, 1]
         for m in ['F1', 'R2', 'R3', 'D1', 'D2', 'D3', 'D4']}
    g = {'F1': lambda x: -np.log1p(-x),
         'R2': lambda x: 1 - (1 - x)**0.5,
         'R3': lambda x: 1 - (1 - x)**(1 / 3),
         'D1': lambda x: x**2, 'D2': _d2,
         'D3': lambda x: (1 - (1 - x)**(1 / 3))**2, 'D4': _d4}
    for m, al in a.items():
        ok = al < 0.999
        assert_allclose(g[m](al[ok]), K[ok], atol=2e-6, err_msg=m)
    av = SolidStateKinetics(T_GRID, 'avrami')([-3.2, 2.5])[:, 1]
    assert_allclose(av, 1 - np.exp(-K**2.5))
    fn = SolidStateKinetics(T_GRID, 'Fn')([-3.2, 2.0])[:, 1]
    assert_allclose(fn, 1 - 1 / (1 + K))
    assert_allclose(SolidStateKinetics(T_GRID, 'Fn')([-3.2, 1.0])[:, 1],
                    a['F1'])


def test_prout_tompkins_and_sestak_berggren():
    k, a0 = 10**-2.5, 1e-3
    pt = SolidStateKinetics(T_GRID, 'prout_tompkins')([-2.5, -3])[:, 1]
    assert_allclose(np.log(pt / (1 - pt)), k * T_GRID + np.log(a0 / (1 - a0)),
                    atol=1e-8)
    # SB with m = n = 1 is Prout-Tompkins
    sb = SolidStateKinetics(T_GRID, 'sestak_berggren',
                            fixed={'m': 1, 'n': 1})([-2.5, -3])[:, 1]
    assert_allclose(sb, pt, atol=1e-6)


def test_solid_state_induction_and_temperature():
    s = SolidStateKinetics(T_GRID, 'avrami', induction=True, fixed={'n': 2})
    assert s.param_names == ['log10_k', 't0']
    a = s([-3, 500])[:, 1]
    assert np.all(a[T_GRID <= 500] == 0)
    later = T_GRID > 500
    assert_allclose(a[later], 1 - np.exp(-(1e-3 * (T_GRID[later] - 500))**2))
    # temperature program: alpha = g^-1(int k dt) (F1 checked against exp)
    T = 300 + 0.05 * T_GRID
    sT = SolidStateKinetics(T_GRID, 'F1', temperature=T, t_ref=350.0)
    k = 10**_arrh(-3, 80, T, 350.0)
    K = np.r_[0, np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(T_GRID))]
    assert_allclose(sT([-3, 80])[:, 1], 1 - np.exp(-K))


def test_solid_state_bad_model():
    with pytest.raises(ValueError):
        SolidStateKinetics(T_GRID, 'Z9')


# ---------------------------------------------------------- Gualtieri
def test_gualtieri_formula_and_runs():
    g = Gualtieri(T_GRID)
    assert g.param_names == ['log10_kg', 'n', 'a', 'b']
    kg, n, a, b = 10**-2.7, 3.0, 800.0, 100.0
    ref = (1 - np.exp(-(kg * T_GRID)**n)) / (1 + np.exp(-(T_GRID - a) / b))
    assert_allclose(g([-2.7, n, a, b])[:, 1], ref)
    t = np.r_[T_GRID, T_GRID]
    runs = np.repeat(['cold', 'hot'], 301)
    g2 = Gualtieri(t, runs=runs, per_run=['log10_kg', 'a'],
                   fixed={'n': 3, 'b': 100.0})
    assert g2.param_names == ['log10_kg[cold]', 'log10_kg[hot]',
                              'a[cold]', 'a[hot]']
    C = g2([-2.7, -2.2, 800, 300])
    assert_allclose(C[:301, 1], ref)
    lo, hi = g2.bounds
    assert np.all(lo < hi) and lo.size == 4


# ------------------------------------------------ ConstraintKinetic use
def test_constraint_kinetic_uses_model_bounds_and_recovers_params():
    t = np.linspace(0, 2400, 241)
    m = MassActionKinetics(t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'],
                           rate_names=['1', 'n', 'g'])
    true = np.array([-1.7, -5.3, -2.3])
    rng = np.random.default_rng(1)
    C_noisy = m(true) + 0.005 * rng.standard_normal((t.size, 3))
    con = ConstraintKinetic(m, params=[-2, -5, -2.5])
    assert_allclose(con.bounds[0], m.bounds[0])
    out = con.transform(C_noisy.copy())
    assert_allclose(con.params_, true, atol=0.05)
    assert_allclose(out, m(con.params_))
    assert con.params_std_.shape == (3,)
    assert np.all(con.params_std_ > 0) and np.all(con.params_std_ < 0.05)
    assert_allclose(np.diag(con.params_corr_), 1)
    # the error bars are consistent with the actual deviation
    assert np.all(np.abs(con.params_ - true) < 5 * con.params_std_)


def test_constraint_kinetic_default_bounds_without_model_bounds():
    m = FirstOrderKinetics(T_GRID, [(0, 1)])
    con = ConstraintKinetic(m, params=[0.01])
    assert con.bounds == (0, np.inf)


def test_pack_by_base_and_full_names():
    t = np.r_[T_GRID, T_GRID]
    runs = np.repeat([0, 1], 301)
    g = Gualtieri(t, runs=runs, per_run=['log10_kg', 'a'], fixed={'n': 3})
    p = g.pack({'log10_kg': -2.5, 'a[0]': 600, 'a[1]': 300, 'b': 100})
    assert_allclose(p, [-2.5, -2.5, 600, 300, 100])
    assert list(g.as_dict(p)) == g.param_names
    with pytest.raises(KeyError):
        g.pack({'log10_kg': -2.5, 'a': 600})            # b missing
    with pytest.raises(KeyError):
        g.pack({'log10_kg': -2.5, 'a': 600, 'b': 1, 'zz': 0})


# ------------------------------------------------ Jacobian reuse (speed)
def _noisy_target(seed=3):
    t = np.linspace(0, 2400, 241)
    m = MassActionKinetics(t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'],
                           rate_names=['1', 'n', 'g'])
    C = m([-1.7, -5.3, -2.3])
    rng = np.random.default_rng(seed)
    return m, C, rng


def test_jacobian_reuse_same_result_fewer_calls():
    m, C, rng = _noisy_target()
    fresh = ConstraintKinetic(m, [-2, -5, -2.5], jac_reuse_tol=None)
    reuse = ConstraintKinetic(m, [-2, -5, -2.5])
    assert reuse.jac_reuse_tol == 1e-3
    calls = []
    for _ in range(6):            # like MCR iterations: target changes a little
        target = C + 0.004 * rng.standard_normal(C.shape)
        n0, n1 = fresh.n_model_calls_, reuse.n_model_calls_
        fresh.transform(target.copy())
        reuse.transform(target.copy())
        calls.append((fresh.n_model_calls_ - n0, reuse.n_model_calls_ - n1))
        assert np.all(np.abs(fresh.params_ - reuse.params_)
                      < 0.05 * fresh.params_std_)
    # after the first fit, most Jacobians are reused
    assert sum(c[1] for c in calls[1:]) * 2 < sum(c[0] for c in calls[1:])


def test_jacobian_reuse_recomputed_when_params_move():
    m, C, _ = _noisy_target()
    con = ConstraintKinetic(m, [-2, -5, -2.5])
    con.transform(C.copy())
    x0 = con._jac[0].copy()
    m2 = MassActionKinetics(m.t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'],
                            rate_names=['1', 'n', 'g'])
    con.transform(m2([-1.5, -5.0, -2.0]))    # a clearly different optimum
    assert_allclose(con.params_, [-1.5, -5.0, -2.0], atol=1e-4)
    assert not np.allclose(con._jac[0], x0)


def test_jacobian_reuse_with_scale_and_bounds():
    m, C, _ = _noisy_target()
    con = ConstraintKinetic(m, [-2, -5, -2.5], scale=True,
                            bounds=([-3, -6, -3], [-1.7, -4, -1]))
    con.transform(1.5 * C)                   # true log10_k1 = -1.7 is at the bound
    assert_allclose(con.scales_, 1.5, rtol=1e-3)
    assert con.params_[0] <= -1.7 + 1e-12
    assert_allclose(con.params_, [-1.7, -5.3, -2.3], atol=1e-3)


def test_quick_step_when_converged():
    m, C, rng = _noisy_target()
    target = C + 0.004 * rng.standard_normal(C.shape)
    con = ConstraintKinetic(m, [-2, -5, -2.5])
    con.transform(target.copy())
    p1 = con.params_.copy()
    for _ in range(3):                      # converged MCR: same target
        n0 = con.n_model_calls_
        con.transform(target.copy())
        assert con.n_model_calls_ - n0 <= 2
    assert con.n_quick_steps_ >= 3
    assert_allclose(con.params_, p1, atol=1e-6)
    assert con.lsq_kwargs['x_scale'] == 'jac'


def test_jacobian_accurate_for_ode_model():
    # A -> B with a ramp: dA/dlog10k by finite differences vs a tight solve
    t = np.linspace(0, 2000, 201)
    T = 300 + 0.05 * t
    m = MassActionKinetics(t, ['A -> B', 'A + B -> 2 B'], temperature=T)
    tight = MassActionKinetics(t, ['A -> B', 'A + B -> 2 B'], temperature=T,
                               rtol=1e-13, atol=1e-15)
    p = np.array([-4.0, -2.5, 60.0, 40.0])
    con = ConstraintKinetic(m, p)
    target = m(p)
    con.transform(target.copy())
    J = con._jac[1]
    h = 1e-5 * np.maximum(1, np.abs(con.params_))
    Jref = np.column_stack([(tight(con.params_ + e) - tight(con.params_ - e)).ravel()
                            / (2 * e[i]) for i, e in enumerate(np.diag(h))])
    err = np.linalg.norm(J - Jref, axis=0) / np.linalg.norm(Jref, axis=0)
    assert np.all(err < 1e-2)
    assert_allclose(con.params_, p, atol=1e-4)


# ------------------------------------- temperature interpolation, smoothing
from pymcr.kinetics import smooth_temperature  # noqa: E402

RX2 = ['A -> B', 'A + B -> 2 B']
P2 = [-2.2, -2.1, 85, 105]


def _fine_reference(f, t):
    tf = np.arange(0, t.max() + 1e-9, 0.1)
    C = MassActionKinetics(tf, RX2, temperature=f(tf), t_ref=523.15,
                           rtol=1e-11, atol=1e-13)(P2)
    return C[np.searchsorted(tf, t - 1e-9)]


def test_pchip_equals_linear_for_linear_ramp():
    t = np.arange(0, 4440, 5.0)
    T = 303.15 + t / 12
    a = MassActionKinetics(t, RX2, temperature=T, t_ref=523.15)(P2)
    b = MassActionKinetics(t, RX2, temperature=T, t_ref=523.15,
                           temperature_interp='linear')(P2)
    assert_allclose(a, b, atol=1e-7)


def test_pchip_more_accurate_for_curved_program():
    t = np.arange(0, 4440, 5.0)

    def f(s):
        return 303.15 + 400 * (1 - np.exp(-s / 1500))
    ref = _fine_reference(f, t)
    e_p = np.abs(MassActionKinetics(t, RX2, temperature=f(t),
                                    t_ref=523.15)(P2) - ref).max()
    e_l = np.abs(MassActionKinetics(t, RX2, temperature=f(t), t_ref=523.15,
                                    temperature_interp='linear')(P2)
                 - ref).max()
    assert e_p < 1e-7 and e_p < 0.1 * e_l


def test_temperature_interp_option():
    t = np.arange(0, 100, 5.0)
    with pytest.raises(ValueError, match='temperature_interp'):
        MassActionKinetics(t, RX2, temperature=300 + t, temperature_interp='x')
    fw = FinkeWatzky(t, temperature=300 + t, temperature_interp='linear')
    assert fw.temperature_interp == 'linear'
    # repeated sample times are allowed
    tt = np.repeat(np.arange(0, 100, 5.0), 2)
    m = MassActionKinetics(tt, RX2, temperature=300 + tt)
    C = m([-2, -2, 50, 50])
    assert_allclose(C[::2], C[1::2])


def test_smooth_temperature_noise_runs_and_breaks():
    rng = np.random.default_rng(0)
    t = np.arange(0, 4440, 5.0)

    def f(s):
        return 303.15 + 400 * (1 - np.exp(-s / 1500))
    Tm = f(t) + 0.2 * rng.standard_normal(t.size)
    Ts = smooth_temperature(t, Tm)
    assert np.sqrt(((Ts - f(t))**2).mean()) < 0.06       # noise was 0.2 K
    # two runs (time restarts) are smoothed separately
    T2 = np.r_[Tm, Tm + 50]
    S2 = smooth_temperature(np.r_[t, t], T2, runs=np.repeat([0, 1], t.size))
    assert_allclose(S2[:t.size], Ts)
    assert_allclose(S2[t.size:], Ts + 50, atol=1e-8)
    # ramp and hold: a break keeps the corner sharp
    g = np.minimum(303.15 + t / 12, 523.15)
    Tg = g + 0.05 * rng.standard_normal(t.size)
    corner = np.abs(t - 2640) <= 60
    e_plain = np.abs(smooth_temperature(t, Tg) - g)[corner].max()
    e_break = np.abs(smooth_temperature(t, Tg, breaks=[2640]) - g)[corner].max()
    assert e_break < 0.5 * e_plain
    # options and edge cases
    assert np.sqrt(((smooth_temperature(t, Tm, lam='gcv') - f(t))**2).mean()) \
        < 0.2
    assert_allclose(smooth_temperature([0, 1, 2], [1.0, 2.0, 3.0]), [1, 2, 3])
    assert_allclose(smooth_temperature([5.0], [300.0]), [300.0])
    with pytest.raises(ValueError):
        smooth_temperature(t, Tm[:-1])


def test_temperature_held_constant_beyond_samples():
    # the solver may step past the last sample; the temperature must not be
    # extrapolated there (a cubic piece diverges)
    t = np.arange(0, 4440, 5.0)
    T = 303.15 + 400 * (1 - np.exp(-t / 1500))
    for interp in ('pchip', 'linear'):
        m = MassActionKinetics(t, RX2, temperature=T, t_ref=523.15,
                               temperature_interp=interp)
        rhs = m._rhs_factory(None, ([1e-2, 1e-2], [1e4, 1e4], t, T))
        assert np.all(np.isfinite(rhs([0.5, 0.5], t[-1] + 1e4)))
        assert_allclose(rhs([0.5, 0.5], t[-1] + 1e4), rhs([0.5, 0.5], t[-1]))
        assert_allclose(rhs([0.5, 0.5], -50.0), rhs([0.5, 0.5], 0.0))
