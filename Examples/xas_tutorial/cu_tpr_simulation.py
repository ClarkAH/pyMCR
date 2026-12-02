"""
Simulated in-situ Cu K-edge XAS dataset: temperature-programmed reduction
(TPR) of CuO in H2, CuO -> Cu2O -> Cu.

Synthetic data for the pyMCR tutorial notebooks. The spectra, kinetics and
noise are modelled on published behaviour, but the numbers are illustrative,
not fitted to any experiment.

Model summary
-------------
Experiment
    Linear ramp from 30 to 400 C at 5 C/min in 1 bar H2 (74 min), one
    spectrum every ``dt`` seconds (QEXAFS, averaged), transmission.
Kinetics
    Two consecutive steps on a Cu-atom basis, Arrhenius rate constants and
    autocatalysis by the reduced phases (H2 dissociates on metallic Cu,
    giving the induction period seen for CuO reduction):

        CuO  -> Cu2O   r1 = k1(T) x_CuO  (eps1 + x_Cu2O + x_Cu)
        Cu2O -> Cu     r2 = k2(T) x_Cu2O (eps2 + x_Cu)
        k_i = A_i exp(-Ea_i / (R T)) * p_H2

    Ea1 = 85 kJ/mol, Ea2 = 105 kJ/mol, eps = 0.35: reduction between
    ~200 and ~280 C, Cu2O accumulates transiently (max ~40 % near 245 C).
Spectra (normalized mu(E), Cu K edge, 8829-9580 eV)
    XANES: arctan edge + Gaussian features at the literature energies (Cu
    shoulder 8981 eV; Cu2O 1s->4p peak 8981.5 eV; CuO 1s->3d pre-edge
    8977 eV, 1s->4p shoulder ~8986 eV, white line ~8997.5 eV).
    EXAFS: single-scattering EXAFS equation with the crystallographic
    shells of Cu (fcc), Cu2O (cuprite) and CuO (tenorite), smooth model
    backscattering amplitudes and phases, Einstein-model Debye-Waller
    factors and linear thermal expansion, so every spectrum depends on
    temperature (as in a real in-situ experiment).
    Broadening: Cu 1s core hole (Lorentzian, 1.55 eV FWHM) and a Si(111)
    monochromator (Gaussian, 1.3 eV FWHM).
Measurement
    Transmission, edge jump 1.0, pre-/post-edge background; counting
    statistics sigma_mu = sqrt(1/N0 + 1/N1) per point, an energy-dependent
    I0 with a monochromator glitch near 9346 eV (low flux and a small
    systematic artefact), and a sigma *estimate* from 12 oversampled
    readings per point (chi-distributed, ~20 % scatter), as supplied by a
    data-acquisition system.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import voigt_profile

E0 = 8979.0                  # Cu K edge (Cu foil first inflection), eV
R_GAS = 8.314462618          # J / (mol K)
SPECIES = ('CuO', 'Cu2O', 'Cu')
_ETOK = 0.2624682917         # k^2 = _ETOK * (E - E0), k in 1/A, E in eV
_HBAR2_KB = 24.254           # hbar^2 / (2 kB amu A^2), K: sigma^2 prefactor

# ------------------------------------------------------------------ XANES
# edge: (center, width); features: (energy, amplitude, gaussian sigma)
_XANES = {
    'Cu': dict(edge=(8986.5, 1.6), features=[
        (8980.6, 0.65, 0.9), (8992.8, 0.30, 3.0),
        (9003.5, 0.30, 4.0), (9015.0, -0.10, 5.0)]),
    'Cu2O': dict(edge=(8984.2, 1.8), features=[
        (8981.6, 0.60, 1.0), (8994.8, 0.30, 3.5),
        (9002.0, 0.10, 3.0), (9013.0, -0.08, 5.0)]),
    'CuO': dict(edge=(8986.8, 2.2), features=[
        (8977.3, 0.04, 0.9), (8985.6, 0.25, 1.4),
        (8997.6, 0.50, 3.0), (9011.0, -0.10, 5.0)]),
}

# ------------------------------------------------------------------ EXAFS
# shells: (neighbour, N, R at 300 K [A], Einstein T [K], static sigma^2)
_SHELLS = {
    'Cu': [('Cu', 12, 2.556, 232, 0.0), ('Cu', 6, 3.615, 232, 0.0005),
           ('Cu', 24, 4.427, 232, 0.0010), ('Cu', 12, 5.112, 232, 0.0010)],
    'Cu2O': [('O', 2, 1.849, 560, 0.0), ('Cu', 12, 3.019, 160, 0.002),
             ('O', 6, 3.540, 400, 0.004), ('Cu', 6, 4.270, 180, 0.004)],
    'CuO': [('O', 4, 1.956, 550, 0.0005), ('O', 2, 2.780, 400, 0.004),
            ('Cu', 4, 2.900, 250, 0.003), ('Cu', 4, 3.080, 250, 0.003)],
}
_MASS = {'Cu': 63.546, 'O': 15.999}
_ALPHA = {'Cu': 17e-6, 'Cu2O': 2e-6, 'CuO': 5e-6}   # linear expansion, 1/K
_S02 = 0.90


def _amplitude(el, k):
    """ Smooth model backscattering amplitude |f(k)| (A) """
    if el == 'O':
        return 0.50 * np.exp(-((k - 3.0) / 4.0)**2) + 0.05
    return 1.00 * np.exp(-((k - 7.0) / 5.5)**2) + 0.10


def _phase(el, k):
    """ Model total phase shift 2 delta_c + phi_b (rad) """
    if el == 'O':
        return 1.9 - 0.80 * k + 0.010 * k**2
    return 2.6 - 0.62 * k + 0.008 * k**2


def _mean_free_path(k):
    return 3.5 + 0.6 * k


def chi_k(species, k, temperature_c=25.0):
    """
    EXAFS chi(k) of a species at temperature(s) (C).

    Returns shape (len(temperature), len(k)) for array temperatures, else
    (len(k),).
    """
    k = np.asarray(k, dtype=float)
    T = np.atleast_1d(np.asarray(temperature_c, dtype=float)) + 273.15
    chi = np.zeros((T.size, k.size))
    kk = np.maximum(k, 1e-3)
    for el, N, R300, thE, s2_static in _SHELLS[species]:
        mu = _MASS['Cu'] * _MASS[el] / (_MASS['Cu'] + _MASS[el])
        s2 = (_HBAR2_KB / (mu * thE) / np.tanh(thE / (2 * T))
              + s2_static)[:, None]
        R = (R300 * (1 + _ALPHA[species] * (T - 300.0)))[:, None]
        chi += (_S02 * N * _amplitude(el, kk) / (kk * R**2)
                * np.exp(-2 * kk**2 * s2) * np.exp(-2 * R / _mean_free_path(kk))
                * np.sin(2 * kk * R + _phase(el, kk)))
    return chi if np.ndim(temperature_c) else chi[0]


def _intrinsic_mu(species, E, temperature_c):
    """ Unbroadened normalized mu(E) on grid E, for temperatures (n_T, n_E) """
    p = _XANES[species]
    ec, w = p['edge']
    step = 0.5 + np.arctan((E - ec) / w) / np.pi
    feat = sum(a * np.exp(-0.5 * ((E - e) / s)**2) for e, a, s in p['features'])
    k = np.sqrt(np.maximum(E - E0, 0) * _ETOK)
    onset = 0.5 * (1 + np.tanh((k - 2.6) / 0.45))     # EXAFS from ~25 eV
    chi = chi_k(species, k, np.atleast_1d(temperature_c)) * onset
    return step * (1 + chi) + feat


def _broaden(E_fine, mu, lorentz_fwhm=1.55, gauss_fwhm=1.3):
    """ Voigt convolution (core hole + monochromator), along the last axis """
    dE = E_fine[1] - E_fine[0]
    x = np.arange(-60, 60 + dE / 2, dE)
    kern = voigt_profile(x, gauss_fwhm / 2.3548, lorentz_fwhm / 2)
    kern /= kern.sum()
    pad = x.size // 2
    mup = np.concatenate([np.repeat(mu[..., :1], pad, axis=-1), mu,
                          np.repeat(mu[..., -1:], pad, axis=-1)], axis=-1)
    n = mup.shape[-1] + kern.size - 1
    out = np.fft.irfft(np.fft.rfft(mup, n) * np.fft.rfft(kern, n), n)
    return out[..., 2 * pad:2 * pad + mu.shape[-1]]


def energy_grid(pre=150.0, post=600.0):
    """
    Typical rebinned QEXAFS grid: 5 eV steps in the pre-edge, 0.5 eV across
    the edge (E0-20 to E0+40 eV), uniform 0.05 1/A steps in k beyond.
    """
    e1 = np.arange(E0 - pre, E0 - 20, 5.0)
    e2 = np.arange(E0 - 20, E0 + 40, 0.5)
    k = np.arange(np.sqrt(40 * _ETOK), np.sqrt(post * _ETOK) + 1e-9, 0.05)
    return np.concatenate([e1, e2, E0 + k**2 / _ETOK])


def reference_spectra(energy, temperature_c=25.0):
    """ Normalized mu(E) of (CuO, Cu2O, Cu) at temperature(s), broadened.
    Returns (3, n_E) for a scalar temperature, else (n_T, 3, n_E). """
    E_fine = np.arange(energy.min() - 70, energy.max() + 70, 0.1)
    Ts = np.atleast_1d(np.asarray(temperature_c, dtype=float))
    out = np.empty((Ts.size, 3, energy.size))
    for i, sp in enumerate(SPECIES):
        mu = _broaden(E_fine, _intrinsic_mu(sp, E_fine, Ts))
        for j in range(Ts.size):
            out[j, i] = np.interp(energy, E_fine, mu[j])
    return out if np.ndim(temperature_c) else out[0]


# --------------------------------------------------------------- kinetics
KINETICS = dict(A1=1.8e6, Ea1=85e3, eps1=0.35,        # CuO -> Cu2O
                A2=2.5e8, Ea2=105e3, eps2=0.35,       # Cu2O -> Cu
                p_h2=1.0)


def concentrations(time_s, temperature_c, params=None):
    """ Cu-atom fractions (CuO, Cu2O, Cu) along a temperature program """
    p = dict(KINETICS, **(params or {}))
    t = np.asarray(time_s, dtype=float)
    Tk = np.asarray(temperature_c, dtype=float) + 273.15

    def rhs(tt, x):
        T = np.interp(tt, t, Tk)
        k1 = p['A1'] * np.exp(-p['Ea1'] / (R_GAS * T)) * p['p_h2']
        k2 = p['A2'] * np.exp(-p['Ea2'] / (R_GAS * T)) * p['p_h2']
        r1 = k1 * x[0] * (p['eps1'] + x[1] + x[2])
        r2 = k2 * x[1] * (p['eps2'] + x[2])
        return [-r1, r1 - r2, r2]

    sol = solve_ivp(rhs, (t[0], t[-1]), [1.0, 0.0, 0.0], t_eval=t,
                    method='LSODA', rtol=1e-9, atol=1e-12, max_step=100.0)
    C = np.clip(sol.y.T, 0, None)
    return C / C.sum(axis=1, keepdims=True)


# ------------------------------------------------------------ measurement
def _i0_counts(energy, n0, glitch=True):
    """ Photons per point: smooth flux curve and an optional glitch """
    f = n0 * (1.0 - 0.25 * ((energy - 9200.0) / 450.0)**2)
    if glitch:
        f = f * (1 - 0.75 * np.exp(-0.5 * ((energy - 9346.0) / 1.2)**2))
    return f


class Dataset(dict):
    """ dict with attribute access """
    __getattr__ = dict.__getitem__


def simulate(dt=5.0, t_start_c=30.0, t_end_c=400.0, ramp_c_per_min=5.0,
             n0=1.0e7, temperature_effects=True, glitch=True,
             n_oversample=12, seed=0, energy=None):
    """
    Simulate the CuO -> Cu2O -> Cu TPR dataset.

    Parameters
    ----------
    dt : float
        Time per (averaged) spectrum, s. 5 s gives 888 spectra; 0.25 s gives
        ~17,800 (raw QEXAFS rate).
    n0 : float
        Incident photons per energy point per spectrum (sets the noise;
        1e7 gives ~1e-3 noise in normalized units).
    temperature_effects : bool
        Temperature-dependent EXAFS (Debye-Waller, expansion). False gives
        an exactly bilinear dataset D = C S^T (useful for first examples).
    glitch : bool
        Monochromator glitch near 9346 eV.
    n_oversample : int
        Readings per point from which the sigma estimate is computed.
    energy : ndarray, optional
        Energy grid; default energy_grid().

    Returns
    -------
    Dataset (dict with attribute access):
        energy (n_E,), time (n,) s, temperature (n,) C,
        D (n, n_E) normalized mu(E), sigma (n, n_E) estimated uncertainty
        (what an acquisition system reports), sigma_true (n, n_E),
        D_clean (n, n_E) noise-free data, C_true (n, 3) Cu fractions,
        references (3, n_E) spectra at 25 C (e.g. measured reference
        compounds), species, kinetics (parameters), E0.
    """
    rng = np.random.default_rng(seed)
    energy = energy_grid() if energy is None else np.asarray(energy, float)
    ramp = ramp_c_per_min / 60.0
    time = np.arange(0.0, (t_end_c - t_start_c) / ramp + 1e-9, dt)
    temp = t_start_c + ramp * time
    C = concentrations(time, temp)

    if temperature_effects:
        # spectra on a 2 C grid, linearly interpolated in temperature
        tg = np.arange(t_start_c, t_end_c + 2.0, 2.0)
        Sg = reference_spectra(energy, tg)                  # (n_T, 3, n_E)
        pos = np.interp(temp, tg, np.arange(tg.size))
        i0 = np.minimum(pos.astype(int), tg.size - 2)
        w = (pos - i0)[:, None, None]
        S_t = (1 - w) * Sg[i0] + w * Sg[i0 + 1]             # (n, 3, n_E)
        D_clean = np.einsum('ns,nse->ne', C, S_t)
    else:
        S = reference_spectra(energy, 25.0)
        D_clean = C @ S

    # absolute transmission: mu t = background + jump * normalized mu
    jump = 1.0
    bg = 0.9 * (energy / E0)**-2.8                     # matrix + Cu below edge
    mut = bg + jump * D_clean
    N0 = _i0_counts(energy, n0, glitch)[None, :]
    sig_mut = np.sqrt(1.0 / N0 + np.exp(mut) / N0)     # 1/N0 + 1/N1
    noise = sig_mut * rng.standard_normal(mut.shape)
    artefact = 0.0
    if glitch:    # imperfect I0 normalization at the glitch
        artefact = 0.006 * np.exp(-0.5 * ((energy - 9346.0) / 0.8)**2) \
            * (1 + 0.3 * rng.standard_normal((time.size, 1)))
    D = (mut + noise + artefact - bg) / jump
    sigma_true = sig_mut / jump
    # DAQ estimate from n_oversample readings: chi-distributed scatter
    nu = n_oversample - 1
    sigma = sigma_true * np.sqrt(rng.chisquare(nu, sigma_true.shape) / nu)

    return Dataset(energy=energy, time=time, temperature=temp, D=D,
                   sigma=sigma, sigma_true=sigma_true, D_clean=D_clean,
                   C_true=C, references=reference_spectra(energy, 25.0),
                   species=SPECIES, kinetics=dict(KINETICS), E0=E0)


def tpr_model(time_s, temperature_c, t_ref_c=250.0):
    """
    Hard kinetic model for pymcr.constraints.ConstraintKinetic:
    returns model(params) -> C (n, 3), with params = (log10 k1(T_ref),
    Ea1 [kJ/mol], log10 k2(T_ref), Ea2 [kJ/mol]) for the same autocatalytic
    consecutive scheme used in the simulation (eps fixed at 0.35).
    Reparameterized at T_ref (rate at T_ref and Ea) to decorrelate the
    Arrhenius parameters.
    """
    t = np.asarray(time_s, dtype=float)
    temp = np.asarray(temperature_c, dtype=float)
    Tr = t_ref_c + 273.15

    def model(params):
        lk1, ea1, lk2, ea2 = params
        ea1, ea2 = ea1 * 1e3, ea2 * 1e3
        A1 = 10**lk1 * np.exp(ea1 / (R_GAS * Tr))
        A2 = 10**lk2 * np.exp(ea2 / (R_GAS * Tr))
        return concentrations(t, temp, dict(A1=A1, Ea1=ea1, A2=A2, Ea2=ea2))

    return model


# ------------------------------------------------------- tutorial helpers
def order_like(ST, references):
    """
    Order of MCR components that best matches the reference species
    (Hungarian assignment on spectral correlation): ST[order] lines up with
    references, C[:, order] with C_true. Component order in MCR is
    arbitrary (e.g. with init='spa'), so this is needed to compare.
    """
    from scipy.optimize import linear_sum_assignment
    ST = np.asarray(ST)
    references = np.asarray(references)
    cc = np.array([[np.corrcoef(s, r)[0, 1] for s in ST] for r in references])
    return list(linear_sum_assignment(-cc)[1])


COLORS = {'CuO': '#1f77b4', 'Cu2O': '#d62728', 'Cu': '#2ca02c'}


def plot_vs_truth(ds, C, ST, title='', energy=None, axes=None):
    """ MCR concentrations and spectra (matched to the species) against
    the simulation truth. Returns the max |C error| per species. """
    import matplotlib.pyplot as plt
    energy = ds.energy if energy is None else energy
    refs = ds.references if energy is ds.energy else np.array(
        [np.interp(energy, ds.energy, r) for r in ds.references])
    order = order_like(ST, refs)
    C, ST = np.asarray(C)[:, order], np.asarray(ST)[order]
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for j, sp in enumerate(SPECIES):
        c = COLORS[sp]
        axes[0].plot(ds.temperature, ds.C_true[:, j], color=c, lw=4,
                     alpha=0.3)
        axes[0].plot(ds.temperature, C[:, j], color=c, label=sp)
        axes[1].plot(energy, refs[j], color=c, lw=4, alpha=0.3)
        axes[1].plot(energy, ST[j], color=c, label=sp)
    axes[0].set(xlabel='Temperature (°C)', ylabel='Fraction',
                title=(title + ': ' if title else '') + 'concentrations')
    axes[1].set(xlabel='Energy (eV)', ylabel='Normalized μ(E)',
                xlim=(8960, 9060), title='spectra (XANES region)')
    axes[0].legend(title='thick: truth', fontsize=8)
    plt.tight_layout()
    return np.abs(C - ds.C_true).max(axis=0)
