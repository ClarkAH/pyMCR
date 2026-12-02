"""
Simulated in-situ Zn K-edge XAS dataset: room-temperature to 55 C synthesis
of ZIF-8 from zinc nitrate and 2-methylimidazole (Hmim) in methanol.

Synthetic data for the pyMCR tutorial notebook 09. The chemistry, spectra
and noise are modelled on published behaviour, but all numbers are
illustrative, not fitted to any experiment.

Model summary
-------------
Experiment
    Four isothermal runs (25, 35, 45, 55 C). Zn(NO3)2 solution and an
    excess of Hmim (Zn:Hmim 1:8) are mixed at t = 0 in a stirred cell;
    the first spectrum is taken after a 10 s dead time, then one spectrum
    every ``dt`` seconds (QEXAFS, averaged), transmission. The runs are
    stacked row-wise into one data matrix.
Chemistry and kinetics (fractions of Zn; Arrhenius rate constants)
    P  precursor: solvated Zn2+, octahedral [Zn(MeOH)6]2+ (Zn-O 2.08 A)
    I  intermediate: tetrahedral Zn-methylimidazolate complexes and
       pre-nucleation clusters (Zn-N 2.00 A, disordered, no long-range
       order)
    Z  ZIF-8 (sodalite framework, ZnN4 tetrahedra, Zn-N 1.99 A, Zn...Zn
       6.0 A)

        P -> I        k1  ligand exchange (pseudo-first order, Hmim excess)
        I -> Z        kn  nucleation
        I + Z -> 2 Z  kg  autocatalytic growth (Finke-Watzky)

    k(25 C) = 0.02, 5e-6, 5e-3 1/s; Ea = 30, 75, 45 kJ/mol. At 25 C: fast
    ligand exchange (t1/2 ~ 35 s), an induction period of ~20 min, then
    crystallisation over ~10 min. At 55 C everything is ~5-15x faster.
Spectra (normalized mu(E), Zn K edge, 9509-10259 eV)
    XANES: arctan edge + Gaussian features (octahedral: one intense white
    line at ~9668 eV; tetrahedral ZnN4: weaker, split edge features at
    ~9663 and ~9669 eV and imidazole multiple-scattering features).
    EXAFS: single-scattering EXAFS equation with the shells listed in
    _SHELLS and smooth model amplitudes and phases. The spectra do not
    depend on the run temperature (25-55 C changes the Debye-Waller
    factors only slightly).
    Broadening: Zn 1s core hole (Lorentzian 1.67 eV FWHM) and a Si(111)
    monochromator (Gaussian 1.4 eV FWHM).
Measurement
    Transmission through ~25 mM Zn in methanol: edge jump 0.3 on a large
    background absorption; counting statistics; incident flux differing by
    a few % between runs; and a sigma *estimate* from 12 oversampled
    readings per point (chi-distributed, ~20 % scatter).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import voigt_profile

E0 = 9659.0                  # Zn K edge, eV
R_GAS = 8.314462618          # J / (mol K)
SPECIES = ('precursor', 'intermediate', 'ZIF-8')
RUN_TEMPERATURES = (25.0, 35.0, 45.0, 55.0)       # C
RUN_DURATIONS = (45.0, 30.0, 20.0, 15.0)          # min
_ETOK = 0.2624682917

# ------------------------------------------------------------------ XANES
# edge: (center, width); features: (energy, amplitude, gaussian sigma)
_XANES = {
    'precursor': dict(edge=(9662.5, 1.6), features=[
        (9667.6, 0.80, 2.2), (9674.0, 0.15, 3.0),
        (9690.0, -0.12, 6.0), (9716.0, 0.07, 8.0)]),
    'intermediate': dict(edge=(9661.2, 1.8), features=[
        (9663.6, 0.32, 1.5), (9669.2, 0.42, 2.6),
        (9681.0, 0.06, 4.0), (9700.0, -0.06, 6.0)]),
    'ZIF-8': dict(edge=(9661.0, 1.6), features=[
        (9663.2, 0.45, 1.2), (9668.8, 0.30, 2.0), (9676.0, 0.18, 2.5),
        (9688.0, 0.10, 4.0), (9705.0, -0.07, 6.0)]),
}

# ------------------------------------------------------------------ EXAFS
# shells: (neighbour, N, R [A], sigma^2 [A^2])
_SHELLS = {
    'precursor': [('O', 6, 2.08, 0.0095), ('C', 6, 3.05, 0.020)],
    'intermediate': [('N', 4, 2.00, 0.0065), ('C', 8, 3.02, 0.014),
                     ('C', 4, 3.47, 0.018), ('N', 4, 4.22, 0.025)],
    'ZIF-8': [('N', 4, 1.99, 0.0050), ('C', 8, 2.99, 0.0070),
              ('C', 4, 3.45, 0.0100), ('N', 4, 4.21, 0.0100),
              ('Zn', 4, 5.99, 0.0120)],
}
_S02 = 0.95
_LIGHT = {'C': 0.70, 'N': 0.85, 'O': 1.00}        # amplitude scale


def _amplitude(el, k):
    if el in _LIGHT:
        return _LIGHT[el] * (0.50 * np.exp(-((k - 3.0) / 4.0)**2) + 0.05)
    return 1.00 * np.exp(-((k - 7.5) / 5.5)**2) + 0.10


def _phase(el, k):
    if el in _LIGHT:
        return 1.9 - 0.80 * k + 0.010 * k**2
    return 2.7 - 0.60 * k + 0.008 * k**2


def chi_k(species, k):
    """ EXAFS chi(k) of a species """
    kk = np.maximum(np.asarray(k, dtype=float), 1e-3)
    chi = np.zeros_like(kk)
    for el, N, R, s2 in _SHELLS[species]:
        chi += (_S02 * N * _amplitude(el, kk) / (kk * R**2)
                * np.exp(-2 * kk**2 * s2) * np.exp(-2 * R / (3.5 + 0.6 * kk))
                * np.sin(2 * kk * R + _phase(el, kk)))
    return chi


def _intrinsic_mu(species, E):
    p = _XANES[species]
    ec, w = p['edge']
    step = 0.5 + np.arctan((E - ec) / w) / np.pi
    feat = sum(a * np.exp(-0.5 * ((E - e) / s)**2) for e, a, s in p['features'])
    k = np.sqrt(np.maximum(E - E0, 0) * _ETOK)
    onset = 0.5 * (1 + np.tanh((k - 2.6) / 0.45))
    return step * (1 + chi_k(species, k) * onset) + feat


def _broaden(E_fine, mu, lorentz_fwhm=1.67, gauss_fwhm=1.4):
    dE = E_fine[1] - E_fine[0]
    x = np.arange(-60, 60 + dE / 2, dE)
    kern = voigt_profile(x, gauss_fwhm / 2.3548, lorentz_fwhm / 2)
    kern /= kern.sum()
    pad = x.size // 2
    mup = np.concatenate([np.full(pad, mu[0]), mu, np.full(pad, mu[-1])])
    return np.convolve(mup, kern, mode='same')[pad:pad + mu.size]


def energy_grid(pre=150.0, post=600.0):
    """ 5 eV pre-edge, 0.5 eV across the edge, 0.05 1/A steps in k """
    e1 = np.arange(E0 - pre, E0 - 20, 5.0)
    e2 = np.arange(E0 - 20, E0 + 40, 0.5)
    k = np.arange(np.sqrt(40 * _ETOK), np.sqrt(post * _ETOK) + 1e-9, 0.05)
    return np.concatenate([e1, e2, E0 + k**2 / _ETOK])


def reference_spectra(energy):
    """ Normalized mu(E) of (precursor, intermediate, ZIF-8), (3, n_E) """
    E_fine = np.arange(energy.min() - 70, energy.max() + 70, 0.1)
    return np.array([np.interp(energy, E_fine,
                               _broaden(E_fine, _intrinsic_mu(sp, E_fine)))
                     for sp in SPECIES])


# --------------------------------------------------------------- kinetics
T_REF = 298.15
KINETICS = dict(k1=0.02, Ea1=30.0,       # P -> I        (1/s at 25 C, kJ/mol)
                kn=5e-6, Ean=75.0,       # I -> Z        nucleation
                kg=5e-3, Eag=45.0)       # I + Z -> 2 Z  growth


def rate_constants(temperature_c, params=None):
    """ (k1, kn, kg) in 1/s at a temperature in C """
    p = dict(KINETICS, **(params or {}))
    T = temperature_c + 273.15
    f = {n: p['k' + n] * np.exp(-p['Ea' + n] * 1e3 / R_GAS
                                * (1 / T - 1 / T_REF)) for n in '1ng'}
    return f['1'], f['n'], f['g']


def concentrations(time_s, temperature_c, params=None):
    """ Zn fractions (P, I, Z) at times after mixing, constant temperature """
    k1, kn, kg = rate_constants(temperature_c, params)

    def rhs(_, x):
        P, I, Z = x
        r1, rn, rg = k1 * P, kn * I, kg * I * Z
        return [-r1, r1 - rn - rg, rn + rg]

    t = np.asarray(time_s, dtype=float)
    sol = solve_ivp(rhs, (0.0, t.max()), [1.0, 0.0, 0.0], t_eval=t,
                    method='LSODA', rtol=1e-10, atol=1e-13)
    C = np.clip(sol.y.T, 0, None)
    return C / C.sum(axis=1, keepdims=True)


# ------------------------------------------------------------ measurement
class Dataset(dict):
    """ dict with attribute access """
    __getattr__ = dict.__getitem__


def simulate(dt=5.0, dead_time=10.0, temperatures=RUN_TEMPERATURES,
             durations_min=RUN_DURATIONS, n0=2.0e7, n_oversample=12, seed=0,
             energy=None):
    """
    Simulate the four isothermal ZIF-8 synthesis runs.

    Parameters
    ----------
    dt : float
        Time per (averaged) spectrum, s.
    dead_time : float
        Time from mixing to the first spectrum, s.
    temperatures, durations_min : sequences
        Temperature (C) and measuring time (min) of each run.
    n0 : float
        Incident photons per energy point per spectrum (sets the noise).

    Returns
    -------
    Dataset (dict with attribute access):
        energy (n_E,); run (n,) run number 0, 1, ...; time (n,) s after
        mixing; temperature (n,) C; run_temperatures; D (n, n_E)
        normalized mu(E); sigma (n, n_E) estimated uncertainty; sigma_true;
        D_clean; C_true (n, 3) Zn fractions (precursor, intermediate,
        ZIF-8); references (3, n_E) spectra of the three species; species;
        kinetics (true parameters, k at 25 C in 1/s, Ea in kJ/mol); E0.
    """
    rng = np.random.default_rng(seed)
    energy = energy_grid() if energy is None else np.asarray(energy, float)
    S = reference_spectra(energy)
    runs, times, temps, Cs = [], [], [], []
    for r, (Tc, dur) in enumerate(zip(temperatures, durations_min)):
        t = np.arange(dead_time, dur * 60 + 1e-9, dt)
        runs.append(np.full(t.size, r))
        times.append(t)
        temps.append(np.full(t.size, float(Tc)))
        Cs.append(concentrations(t, Tc))
    run, time, temp = map(np.concatenate, (runs, times, temps))
    C = np.vstack(Cs)
    D_clean = C @ S

    jump = 0.3
    bg = 1.6 * (energy / E0)**-2.8                 # methanol, Hmim, windows
    mut = bg + jump * D_clean
    flux = 1 + 0.05 * rng.standard_normal(len(temperatures))   # per run
    N0 = n0 * flux[run][:, None] * (1 - 0.2 * ((energy - 9850) / 450)**2)
    sig_mut = np.sqrt(1.0 / N0 + np.exp(mut) / N0)
    D = (mut + sig_mut * rng.standard_normal(mut.shape) - bg) / jump
    sigma_true = sig_mut / jump
    nu = n_oversample - 1
    sigma = sigma_true * np.sqrt(rng.chisquare(nu, sigma_true.shape) / nu)

    return Dataset(energy=energy, run=run, time=time, temperature=temp,
                   run_temperatures=tuple(float(x) for x in temperatures),
                   D=D, sigma=sigma, sigma_true=sigma_true, D_clean=D_clean,
                   C_true=C, references=S, species=SPECIES,
                   kinetics=dict(KINETICS), E0=E0)


def true_params(t_ref_k):
    """ True (log10 k1, log10 kn, log10 kg, Ea1, Ean, Eag) with k at t_ref
    (K), the parameter order of the notebook's MassActionKinetics model """
    k = rate_constants(t_ref_k - 273.15)
    p = KINETICS
    return np.array([*np.log10(k), p['Ea1'], p['Ean'], p['Eag']])


# ------------------------------------------------------- tutorial helpers
COLORS = {'precursor': '#1f77b4', 'intermediate': '#d62728',
          'ZIF-8': '#2ca02c'}


def order_like(ST, references):
    """ Component order that best matches the reference spectra """
    from scipy.optimize import linear_sum_assignment
    cc = np.array([[np.corrcoef(s, r)[0, 1] for s in np.asarray(ST)]
                   for r in np.asarray(references)])
    return list(linear_sum_assignment(-cc)[1])


def plot_runs(ds, C, title='', axes=None, truth=True):
    """ Concentrations of every run against time (minutes), one panel per
    run; thick pale lines: the truth. C columns in SPECIES order. """
    import matplotlib.pyplot as plt
    labels = np.unique(ds.run)
    if axes is None:
        _, axes = plt.subplots(1, labels.size, figsize=(13, 3.2), sharey=True)
    for ax, r in zip(axes, labels):
        m = ds.run == r
        tm = ds.time[m] / 60
        for j, sp in enumerate(SPECIES):
            if truth:
                ax.plot(tm, ds.C_true[m, j], color=COLORS[sp], lw=4, alpha=0.3)
            ax.plot(tm, C[m, j], color=COLORS[sp], label=sp)
        ax.set(xlabel='time (min)',
               title='{:.0f} °C'.format(ds.run_temperatures[r]))
    axes[0].set_ylabel('Zn fraction')
    if title:
        axes[0].figure.suptitle(title, y=1.02)
    axes[-1].legend(fontsize=8, title='thick: truth' if truth else None)
    plt.tight_layout()
    return axes


def save_tsv(ds, folder):
    """ Write the dataset as tab-separated text files (as for the Cu data) """
    import os
    os.makedirs(folder, exist_ok=True)
    n = ds.D.shape[0]
    head = 'E\t' + '\t'.join(str(i) for i in range(n))
    for name, M in (('zif8_spectra.tsv', ds.D), ('zif8_sigma.tsv', ds.sigma)):
        np.savetxt(os.path.join(folder, name), np.column_stack([ds.energy, M.T]),
                   fmt='%.8g', delimiter='\t', header=head, comments='')
    cond = np.column_stack([np.arange(n), ds.run, ds.time, ds.temperature,
                            ds.C_true])
    np.savetxt(os.path.join(folder, 'zif8_conditions.tsv'), cond,
               fmt=['%d', '%d', '%.1f', '%.1f', '%.6f', '%.6f', '%.6f'],
               delimiter='\t', comments='',
               header='index\trun\ttime_s\ttemperature_C\tprecursor_true\t'
                      'intermediate_true\tZIF-8_true')
    np.savetxt(os.path.join(folder, 'zif8_references.tsv'),
               np.column_stack([ds.energy, ds.references.T]), fmt='%.8g',
               delimiter='\t', comments='',
               header='E\tprecursor\tintermediate\tZIF-8')
