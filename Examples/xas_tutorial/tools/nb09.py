from common import SETUP, MCR_SETTINGS_NOTE

NAME = '09_kinetic_models_zif8'
CELLS = [
('md', r"""# 09 · Kinetic models beyond first order: crystallisation of ZIF-8

**In this notebook you will learn**

* which kinetic models pyMCR provides, and what each one describes: mass-action reaction networks, nucleation and growth (Finke–Watzky, Avrami, Gualtieri) and the classical solid-state models;
* how to fit **several experiments together**, e.g. runs at different temperatures, with shared activation energies;
* two ways of getting kinetics out of MCR: fitting a model *after* MCR, or building it *into* MCR (hard-soft, notebook 05);
* how to choose between models, and what XAS alone can and cannot tell you about nucleation and growth.

## The example: ZIF-8 forming in solution

ZIF-8 is a metal-organic framework made of Zn²⁺ ions linked by 2-methylimidazolate (mim). It forms
at room temperature when a zinc salt solution is mixed with an excess of 2-methylimidazole (Hmim).
The simulated experiment follows this by Zn K-edge XAS at four temperatures, 25 to 55 °C.

The (simulated) chemistry has three Zn species:

| Species | What it is | Zn environment |
|---|---|---|
| **precursor** | Zn(NO₃)₂ dissolved in methanol | octahedral, 6 O at 2.08 Å |
| **intermediate** | Zn–methylimidazolate complexes and pre-nucleation clusters | tetrahedral, 4 N at 2.00 Å, disordered |
| **ZIF-8** | the crystalline framework | tetrahedral, 4 N at 1.99 Å, ordered, Zn···Zn at 6 Å |

and three steps:

1. **ligand exchange**, precursor → intermediate: fast, first order;
2. **nucleation**, intermediate → ZIF-8: slow, it starts the crystals;
3. **autocatalytic growth**, intermediate + ZIF-8 → 2 ZIF-8: the more crystal there is, the faster it grows.

Steps 2 and 3 are the **Finke–Watzky** mechanism. They give the typical S-shaped (sigmoidal) curve
of crystallisation: an induction period while the first nuclei form, then rapid growth.

**An important limitation of XAS.** XAS sees the local environment of the Zn atoms. A nucleus and
a large crystal of ZIF-8 have the same local structure, and therefore the same spectrum. XAS can
tell *how much* Zn is in ZIF-8, but not whether it sits in many small crystals or a few large
ones. Methods such as SAXS or XRD see the particle size."""),
('code', SETUP + """

import zif8_simulation as zs          # the simulated ZIF-8 experiment (file in this folder)
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm, ConstraintKinetic
from pymcr.kinetics import MassActionKinetics, FinkeWatzky, SolidStateKinetics, Gualtieri
from pymcr.metrics import lof, reduced_chi_square
from pymcr.noise import separable_sigma

from pymcr.fileio import load_columns

# Read the data from the text files in data/, as you would read your own (layout: notebook 00)
E, D = load_columns(os.path.join('data', 'zif8_spectra.tsv'))       # all four runs, one spectrum per row
E_sigma, sigma_measured = load_columns(os.path.join('data', 'zif8_sigma.tsv'))
assert np.array_equal(E, E_sigma)
cond = np.loadtxt(os.path.join('data', 'zif8_conditions.tsv'), delimiter='\\t', skiprows=1)
run = cond[:, 1].astype(int)   # which run each spectrum belongs to: 0, 1, 2, 3
t = cond[:, 2]                 # time since mixing (s); it restarts at 0 for every run
T_celsius = cond[:, 3]         # temperature of each spectrum (°C)

# Known only because the data are simulated, used to check the results: the true fractions
# (columns 4-6 of the conditions file), the spectra of the three species and the true kinetics.
_, references = load_columns(os.path.join('data', 'zif8_references.tsv'))
run_temperatures = [T_celsius[run == r][0] for r in range(run.max() + 1)]
ds = zs.Dataset(energy=E, D=D, sigma=sigma_measured, run=run, time=t, temperature=T_celsius,
                run_temperatures=run_temperatures, C_true=cond[:, 4:7],
                references=references, kinetics=zs.KINETICS)

for r, Tc in enumerate(ds.run_temperatures):
    m = run == r
    print(f'run {r}: {Tc:.0f} °C, {m.sum()} spectra, {t[m].min():.0f}-{t[m].max():.0f} s after mixing')
print('data matrix D:', D.shape)"""),
('md', """## Several experiments in one data matrix

The four runs are stacked on top of each other: the first 539 rows are the 25 °C run, the next
359 the 35 °C run, and so on. This is called **row-wise augmentation**. MCR then finds *one* set
of spectra that must describe all four runs. That is a strong extra condition: a spectrum that
only fits one run is rejected. The arrays `run`, `t` and `ds.temperature` say which run, time and
temperature each row belongs to.

Let's look at the three species' spectra (known here because the data are simulated) and at the
data of the 25 °C run."""),
('code', """E = ds.energy
xanes = (E > 9640) & (E < 9720)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for j, sp in enumerate(zs.SPECIES):
    ax[0].plot(E[xanes], ds.references[j, xanes], color=zs.COLORS[sp], label=sp)
ax[0].set(xlabel='Energy (eV)', ylabel='normalized μ(E)', title='the three species (truth)')
ax[0].legend()
m25 = np.flatnonzero(run == 0)
for tmin in [0.2, 2, 15, 22, 26, 44]:
    i = m25[np.argmin(abs(t[m25] - 60 * tmin))]
    ax[1].plot(E[xanes], D[i, xanes], label=f'{tmin:g} min')
ax[1].set(xlabel='Energy (eV)', title='data, 25 °C run'); ax[1].legend(fontsize=8)
plt.tight_layout()"""),
('md', """**What to look for:**

* **The precursor** (octahedral Zn) has one intense white line. The two tetrahedral species have a lower, split white line.
* **The intermediate and ZIF-8 look very similar.** Both are ZnN₄ tetrahedra. They differ in small details: the sharper features of the ordered framework, e.g. near 9676 eV. Separating them is the hard part of this analysis.
* **In the data**, the white line drops within the first two minutes (ligand exchange), then nothing changes for about 15 minutes (induction period), then the ZIF-8 features appear.

## The kinetic models in pyMCR

All models are used in the same way: you create the model with the times of your spectra, and it
becomes a function `model(params) → C`, which `ConstraintKinetic` can fit.

| Model | Describes | Parameters |
|---|---|---|
| `MassActionKinetics` | any network of reactions written as equations, e.g. `'I + Z -> 2 Z'` | one rate constant per reaction |
| `FinkeWatzky` | nucleation A → B and autocatalytic growth A + B → 2B; optionally agglomeration (`steps=4`) | k1 (nucleation), k2 (growth) |
| `SolidStateKinetics` | a single transformation with a classical solid-state law: Avrami (JMAK), Prout–Tompkins, reaction order, contracting volume (R2, R3), diffusion (D1–D4), Šesták–Berggren | k plus the model's own, e.g. the Avrami exponent n |
| `Gualtieri` | crystallisation as nucleation probability × growth | k_g, n, a (time of fastest nucleation), b (spread of nucleation) |
| `FirstOrderKinetics` | first-order networks (notebook 05) | rate constants |

`SolidStateKinetics` and `Gualtieri` describe one transformation only: they return two columns,
the untransformed and the transformed fraction (1 − α, α).

**Options shared by the new models:**

* `temperature=` (in **kelvin**): every rate constant then follows the Arrhenius law and gets two parameters, `log10_k` at a reference temperature `t_ref` and `Ea` in kJ/mol (the reason for this form is explained in notebook 05). It can be one temperature, one per spectrum (several runs), or a temperature programme of any shape (ramp, curve, ramp and hold). Measured temperatures should be smoothed first with `smooth_temperature`: noise does not change the result, but it slows the calculation down.
* `runs=`: which experiment each spectrum belongs to. Time restarts and the reaction starts again at every run.
* `per_run=[...]`: parameters that get their own value in every run. The others are shared.
* `fixed={...}`: hold parameters at given values.
* `combine=`: add species together into one output column, e.g. nuclei and crystals that have the same spectrum.

Rate constants are given as **log₁₀ k** (k in 1/s if the times are in seconds), so −2 means
0.01 per second. `model.param_names` lists the parameters in order, `model.pack({...})` builds the
parameter vector from names, and `model.bounds` gives sensible limits.

Let's look at the shapes these models produce:"""),
('code', """tt = np.linspace(0, 1800, 400)          # 30 minutes, in seconds
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))

fw = FinkeWatzky(tt)                    # A -> B, A + B -> 2 B
print('FinkeWatzky parameters:', fw.param_names)
for lk1 in [-3, -4, -5, -6]:            # slower and slower nucleation, same growth rate
    ax[0].plot(tt / 60, fw([lk1, -2.0])[:, 1], label=f'log10 k1 = {lk1}')
fw4 = FinkeWatzky(tt, steps=4, combine=[['A'], {'B': 1, 'C': 2}])   # with agglomeration
ax[0].plot(tt / 60, fw4([-5, -2, -1.5, -2])[:, 1], 'k--', label='4-step, -5 (agglomeration)')
ax[0].set(title='Finke-Watzky: nucleation rate', xlabel='time (min)', ylabel='fraction transformed')
ax[0].legend(fontsize=7)

av = SolidStateKinetics(tt, 'avrami')
print('Avrami parameters:', av.param_names)
for n in [1, 2, 3, 4]:
    ax[1].plot(tt / 60, av([np.log10(1 / 600), n])[:, 1], label=f'Avrami n = {n}')
for name in ['R3', 'D3']:
    s = SolidStateKinetics(tt, name)
    ax[1].plot(tt / 60, s([np.log10(1 / 900)])[:, 1], '--', label=name)
ax[1].set(title='solid-state models', xlabel='time (min)'); ax[1].legend(fontsize=7)

gu = Gualtieri(tt, fixed={'n': 3})
print('Gualtieri parameters (n fixed):', gu.param_names)
for b in [30, 100, 200]:
    ax[2].plot(tt / 60, gu([np.log10(1 / 400), 600, b])[:, 1], label=f'b = {b} s')
ax[2].set(title='Gualtieri: spread of nucleation b (a = 600 s)', xlabel='time (min)')
ax[2].legend(fontsize=7)
plt.tight_layout()"""),
('md', """**What to look for:**

* **Finke–Watzky (left):** the ratio of nucleation to growth rate sets the **induction time**. A 10× slower nucleation delays the curve by a fixed amount but hardly changes its steepness. Agglomeration (dashed) uses up small particles and slows the later growth.
* **Avrami (middle):** the exponent n sets the **shape**. n = 1 has no induction period; n = 3 or 4 is strongly S-shaped. For crystallisation, n reflects how nucleation happens and the dimension of growth. Contracting-volume (R3) and diffusion (D3) models never accelerate: they describe reactions that slow down as they proceed, e.g. a reaction front moving into particles.
* **Gualtieri (right):** nucleation happens mostly around time a, spread over about b. A narrow spread gives a steep curve.

Different models can produce very similar curves. A good fit alone does not prove a mechanism.

## Step 1: soft MCR of all runs together

As in the earlier notebooks: non-negativity, closure, and initial spectra taken from the data
(the first spectrum, one in the induction period and the last spectrum of the 25 °C run)."""),
('code', """i_start, i_mid, i_end = m25[0], m25[np.argmin(abs(t[m25] - 600))], m25[-1]
soft = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
             tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
             c_constraints=[ConstraintNonneg(), ConstraintNorm()],
             st_constraints=[ConstraintNonneg()])
soft.fit(D, ST=D[[i_start, i_mid, i_end]])

order = zs.order_like(soft.ST_opt_, ds.references)     # which component is which species
C_soft, ST_soft = soft.C_opt_[:, order], soft.ST_opt_[order]
zs.plot_runs(ds, C_soft, 'soft MCR')
print('largest error per species (precursor, intermediate, ZIF-8):',
      np.abs(C_soft - ds.C_true).max(axis=0).round(3))"""),
('md', MCR_SETTINGS_NOTE + """

**What to look for:**

* **ZIF-8 is recovered well** at all four temperatures: the curves follow the truth (thick lines).
* **The precursor and the intermediate are not.** During the first minutes the split between them is wrong by up to about 0.18. The precursor is present only at the very start, so MCR has too little information to separate the two spectra cleanly: some precursor spectrum is mixed into the intermediate and vice versa (rotational ambiguity, notebook 06).

## Step 2: fitting models to the MCR result afterwards

A common approach is to take the ZIF-8 fraction from MCR (like a crystallinity curve from XRD)
and fit kinetic models to it. `ConstraintKinetic` can do this on its own: `transform(target)`
fits the model to the columns of `target`. Here the target has two columns, (1 − α, α), with α
the ZIF-8 fraction.

We fit three models to all four runs at once, each with its own rate constants per run
(`per_run`):

* **Avrami** with an induction time `t0`, one exponent n for all runs;
* **Finke–Watzky**;
* **Gualtieri** with n fixed at 3 (three-dimensional growth)."""),
('code', """alpha = C_soft[:, 2]                         # ZIF-8 fraction from soft MCR
target = np.column_stack([1 - alpha, alpha])

models = {
    'Avrami': SolidStateKinetics(t, 'avrami', induction=True, runs=run, per_run=['log10_k', 't0']),
    'Finke-Watzky': FinkeWatzky(t, runs=run, per_run=['log10_k1', 'log10_k2']),
    'Gualtieri': Gualtieri(t, runs=run, per_run=['log10_kg', 'a', 'b'], fixed={'n': 3}),
}
start = {'Avrami': {'log10_k': -2.5, 't0': 300, 'n': 2},              # starting values, by name
         'Finke-Watzky': {'log10_k1': -5, 'log10_k2': -2},
         'Gualtieri': {'log10_kg': -2.5, 'a': 600, 'b': 100}}
fits = {}
for name, model in models.items():
    fit = ConstraintKinetic(model, params=model.pack(start[name]))   # bounds: model.bounds
    fit.transform(target.copy())
    fits[name] = fit
    rms = np.sqrt(((model(fit.params_)[:, 1] - alpha)**2).mean())
    print(f'{name:13s} RMS deviation from the MCR curve: {rms:.4f}')

axes = zs.plot_runs(ds, C_soft, truth=False)
for name, ls in zip(fits, ['-', '--', ':']):
    for r, ax in enumerate(axes):
        m = run == r
        ax.plot(t[m] / 60, models[name](fits[name].params_)[m, 1], 'k', ls=ls, lw=1,
                label=name if r == 0 else None)
axes[0].legend(fontsize=7)
plt.tight_layout()"""),
('md', """All three models follow the ZIF-8 curve closely (black lines). Now the parameters, run by run.
`model.as_dict(params)` names them:"""),
('code', """for name in fits:
    d = models[name].as_dict(fits[name].params_)
    print(name)
    for key in sorted(set(k.split('[')[0] for k in d)):
        vals = [d[k] for k in d if k.split('[')[0] == key]
        print(f'   {key:9s}', '  '.join(f'{v:8.3g}' for v in vals))"""),
('md', """**What to look for:**

* **Avrami:** n ≈ 3.4 for all runs, and k and t0 change smoothly with temperature.
* **Finke–Watzky:** both rate constants increase steadily with temperature.
* **Gualtieri:** a and b (when and over how long nucleation happens) change smoothly with temperature. But **k_g jumps around**, to implausible values in some runs (here 10²·⁵ per second at 35 °C). The nucleation term alone can describe these curves, so the growth term is not needed and k_g is undetermined: where it ends up depends on details of the optimisation. Implausible values, or values at a bound, are a warning sign: the data do not determine that parameter.

### Arrhenius analysis

If a rate constant follows k = A·exp(−Eₐ/RT), then ln k plotted against 1/T is a straight line
with slope −Eₐ/R."""),
('code', """invT = 1 / (np.array(ds.run_temperatures) + 273.15)

def arrhenius_ea(log10_k):
    \"\"\"Ea (kJ/mol) from log10 k at the four run temperatures.\"\"\"
    slope = np.polyfit(invT, np.log(10) * np.asarray(log10_k), 1)[0]
    return -slope * 8.314462618 / 1e3

def per_run(name, key):
    d = models[name].as_dict(fits[name].params_)
    return [d[f'{key}[{r}]'] for r in range(4)]

plt.figure(figsize=(6, 4))
for (name, key, label) in [('Avrami', 'log10_k', 'Avrami k'),
                           ('Finke-Watzky', 'log10_k1', 'FW k1 (nucleation)'),
                           ('Finke-Watzky', 'log10_k2', 'FW k2 (growth)')]:
    lk = per_run(name, key)
    plt.plot(1000 * invT, lk, 'o-', label=f'{label}: Ea = {arrhenius_ea(lk):.0f} kJ/mol')
plt.xlabel('1000 / T (1/K)'); plt.ylabel('log10 k'); plt.legend(fontsize=8)
plt.title('Arrhenius plot'); plt.tight_layout()
p = ds.kinetics
print(f"true values: nucleation {p['Ean']:.0f}, growth {p['Eag']:.0f} kJ/mol")"""),
('md', """**What to look for:**

* **The Avrami rate constant gives about the growth activation energy.** For this mechanism, its single k mostly reflects the growth step.
* **Finke–Watzky separates nucleation and growth,** and gets the growth Eₐ right. Its nucleation Eₐ is less accurate: it inherits the errors of the soft MCR curve.

This approach is simple, and it works with any MCR result. Its weakness: the kinetic model never
feeds back into MCR, so the errors of the soft solution, such as the precursor/intermediate mixing
seen above, stay in.

## Step 3: hard-soft MCR with the full mechanism

Now the model goes into the MCR (notebook 05): at every iteration, the concentrations of all
three species are replaced by the best-fitting solution of the rate equations.

`MassActionKinetics` takes the mechanism as written in chemistry:

```python
['P -> I', 'I -> Z', 'I + Z -> 2 Z']     # ligand exchange, nucleation, growth
```

By default each species' reaction order is its coefficient on the left side, so
`'I + Z -> 2 Z'` has the rate k·[I]·[Z]. Different orders can be given, e.g.
`('I + Z -> 2 Z', {'Z': 2/3})` for growth proportional to the crystal surface.

Because all four runs share the same spectra *and* the same activation energies, one model
describes all of them: 3 rate constants at the reference temperature (40 °C) and 3 activation
energies, **6 parameters for 1316 spectra**."""),
('code', """T_kelvin = ds.temperature + 273.15              # pyMCR's kinetic models use kelvin
mech = MassActionKinetics(t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'],
                          species=['P', 'I', 'Z'],          # column order = order of our spectra
                          rate_names=['1', 'n', 'g'],       # k1: exchange, kn: nucleation, kg: growth
                          temperature=T_kelvin, runs=run, t_ref=313.15)
print('parameters:', mech.param_names)

kin = ConstraintKinetic(mech, params=mech.pack({'log10_k1': -1.5, 'log10_kn': -5, 'log10_kg': -2,
                                                'Ea1': 50, 'Ean': 50, 'Eag': 50}))
hs = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=100, tol_increase=None,
           tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
           c_constraints=[ConstraintNonneg(), kin],
           st_constraints=[ConstraintNonneg()])
t0 = time.perf_counter()
hs.fit(D, ST=ST_soft)                  # start from the soft spectra (same species order)
print(f'hard-soft fit: {time.perf_counter() - t0:.0f} s')
zs.plot_runs(ds, hs.C_opt_, 'hard-soft MCR (Finke-Watzky mechanism, all runs)')
print('largest error per species, soft:     ', np.abs(C_soft - ds.C_true).max(axis=0).round(3))
print('largest error per species, hard-soft:', np.abs(hs.C_opt_ - ds.C_true).max(axis=0).round(3))"""),
('md', """**What to look for:** all three species now follow the truth, including the first minutes,
where soft MCR mixed up the precursor and the intermediate. The fast ligand-exchange step is
seen at all four temperatures, and the model makes them consistent.

### The parameters and their uncertainty

After the fit, `kin.params_` holds the parameters and `kin.params_std_` their standard errors.
**These standard errors are indicative only:** they are computed from how well the model fits
the MCR concentrations, and do not include the uncertainty of the spectra. In practice the real
uncertainty is several times larger. For reliable error bars, repeat the experiment or the fit
(e.g. with different starting values, data subsets or bootstrap)."""),
('code', """true = zs.true_params(313.15)          # truth, in the same parameter order
print(f'{"parameter":10s} {"fitted":>9s} {"± std":>8s} {"true":>9s}')
for name, f, s, tr in zip(mech.param_names, kin.params_, kin.params_std_, true):
    print(f'{name:10s} {f:9.3f} {s:8.4f} {tr:9.3f}')

corr = kin.params_corr_
fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(6), mech.param_names, rotation=60); ax.set_yticks(range(6), mech.param_names)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center', fontsize=7,
                color='white' if abs(corr[i, j]) > 0.6 else 'black')
plt.colorbar(im); ax.set_title('parameter correlation'); plt.tight_layout()"""),
('md', """**What to look for:**

* **All six parameters are recovered**, including the activation energies of nucleation and growth.
* **The correlation matrix** shows which parameters the data can separate. Values near ±1 mean "a change in one can be compensated by the other".
* **Nucleation and growth rate are strongly anti-correlated (−0.98), and so are their activation energies.** Faster nucleation with slower growth gives almost the same curve. XAS mainly measures *when* crystallisation happens and *how fast it then proceeds*; turning this into separate nucleation and growth rates relies on the model.

How to separate nucleation and growth better:

* **more runs** over a wider temperature range (see step 5 for what one run alone gives);
* **seeded experiments:** adding ZIF-8 seeds at the start (`c0={'P': 0.95, 'Z': 0.05}`) makes growth visible without nucleation;
* **a second technique:** SAXS or XRD measured at the same times. The same row-augmentation idea works for columns: place the XRD pattern next to the XAS spectrum in each row, and MCR fits one C to both.

## Step 4: is the mechanism right?

A kinetic model always converges to *something*. To check it, compare it with an alternative.
Here the simplest alternative: two first-order steps, P → I → Z, without autocatalysis."""),
('code', """simple = MassActionKinetics(t, ['P -> I', 'I -> Z'], species=['P', 'I', 'Z'],
                            temperature=T_kelvin, runs=run, t_ref=313.15)
kin_simple = ConstraintKinetic(simple, params=simple.pack({'log10_k1': -1.5, 'log10_k2': -2.5,
                                                           'Ea1': 50, 'Ea2': 50}))
hs_simple = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=100, tol_increase=None,
                  tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
                  c_constraints=[ConstraintNonneg(), kin_simple],
                  st_constraints=[ConstraintNonneg()])
hs_simple.fit(D, ST=ST_soft)

sig, _ = separable_sigma(ds.sigma)          # smooth noise model (notebook 04)
for name, m in [('soft MCR', soft), ('Finke-Watzky', hs), ('first order', hs_simple)]:
    print(f'{name:13s} LOF {lof(m.C_opt_, m.ST_opt_, D, m.D_opt_):.3f} %   reduced chi2 '
          f'{reduced_chi_square(m.C_opt_, m.ST_opt_, D, m.D_opt_, sigma=sig):.2f}')

fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
m = run == 0
for name, mm, c in [('Finke-Watzky', hs, 'C2'), ('first order', hs_simple, 'C3')]:
    ax[0].plot(t[m] / 60, mm.C_opt_[m, 2], color=c, label=f'{name}: ZIF-8')
    res = (D - mm.D_opt_) / sig                          # residual in units of the noise
    ax[1].plot(t[m] / 60, np.sqrt((res[m]**2).mean(axis=1)), color=c, lw=0.8, label=name)
ax[0].plot(t[m] / 60, ds.C_true[m, 2], 'k', lw=4, alpha=0.25, label='truth')
ax[0].set(xlabel='time (min)', ylabel='ZIF-8 fraction', title='25 °C run'); ax[0].legend(fontsize=8)
ax[1].axhline(1, color='k', lw=0.8)
ax[1].set(xlabel='time (min)', ylabel='RMS residual / σ', title='residual of every spectrum, 25 °C run')
ax[1].legend(fontsize=8); plt.tight_layout()"""),
('md', """**What to look for:**

* **The first-order model cannot make an induction period.** Its ZIF-8 curve starts rising immediately (left).
* **The fit statistics show it.** With the right mechanism, χ²ᵣ is close to 1 (the fit is as good as the noise allows) and the LOF is as low as soft MCR's. The wrong mechanism has a much higher LOF and χ²ᵣ.
* **The residual of every spectrum (right)** shows *where* the wrong model fails: at the start (ligand exchange), during the induction period, where it already produces ZIF-8, and during crystallisation. Its fitted spectra cannot make up for the wrong concentrations. A good model leaves residuals at the noise level (1) everywhere.

Compare models this way: by the LOF or χ²ᵣ against soft MCR, by structure in the residual, and
by whether the parameters make physical sense.

## Step 5: what do several runs buy?

Fit the same mechanism to the 25 °C run alone (no temperature, so no activation energies):"""),
('code', """one = run == 0
mech1 = MassActionKinetics(t[one], ['P -> I', 'I -> Z', 'I + Z -> 2 Z'], species=['P', 'I', 'Z'],
                           rate_names=['1', 'n', 'g'])
kin1 = ConstraintKinetic(mech1, params=mech1.pack({'log10_k1': -1.5, 'log10_kn': -5, 'log10_kg': -2}))
hs1 = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=100, tol_increase=None,
            tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
            c_constraints=[ConstraintNonneg(), kin1], st_constraints=[ConstraintNonneg()])
hs1.fit(D[one], ST=ST_soft)

true25 = np.log10(zs.rate_constants(25.0))
print(f'{"25 °C only":10s} {"fitted":>9s} {"± std":>8s} {"true":>9s}')
for name, f, s, tr in zip(mech1.param_names, kin1.params_, kin1.params_std_, true25):
    print(f'{name:10s} {f:9.3f} {s:8.4f} {tr:9.3f}')
print('correlation of log10_kn and log10_kg:', kin1.params_corr_[1, 2].round(3))
print('largest C error, 25 °C run alone:', np.abs(hs1.C_opt_ - ds.C_true[one]).max(axis=0).round(3))"""),
('md', """**What to look for:**

* **One run gives rate constants at one temperature only.** Activation energies need several temperatures, or a temperature ramp (notebook 05).
* **Nucleation and growth are just as strongly correlated** with one run as with four. The extra runs add the temperature dependence; separating nucleation from growth needs different information, such as seeding or a second technique.
* **The concentrations of this run are recovered just as well.** This run has long periods where one species is almost pure, which makes it easy. Fitting all runs together pays off when single runs are less favourable: every run must be described by the same spectra and the same activation energies, so each run helps to pin down the others.

## Key points

* **Choose a model that describes the chemistry.** `MassActionKinetics` for reaction networks written as equations; `FinkeWatzky` for nucleation and autocatalytic growth; `SolidStateKinetics` for the classical solid-state laws (Avrami and others); `Gualtieri` for crystallisation curves with separate nucleation and growth terms.
* **Several experiments can be fitted together:** stack them as rows, and give `runs=`, the temperature (kelvin) and `per_run=` for parameters that differ between runs.
* **Fitting after MCR** (step 2) is quick and works with any result, but it inherits the errors of the soft solution. **Hard-soft MCR** (step 3) feeds the model back into the spectra and gives the most accurate concentrations and parameters.
* **Compare models** by LOF, χ²ᵣ and the residual over time, and check the parameters: values at a bound, or correlations close to ±1, mean the data do not determine them.
* **Know what XAS measures:** the local environment of the absorbing atom. Nuclei and crystals look the same, so nucleation and growth rates come from the shape of the curve and are strongly correlated.

**For your own data** (e.g. a MOF synthesis followed by XAS):

```python
mech = MassActionKinetics(t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'], species=['P', 'I', 'Z'],
                          rate_names=['1', 'n', 'g'],
                          temperature=T_celsius + 273.15, runs=run_number)
kin = ConstraintKinetic(mech, params=mech.pack({...starting values by name...}))
mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(),
            c_constraints=[ConstraintNonneg(), kin], st_constraints=[ConstraintNonneg()])
mcr.fit(D, ST=spectra_from_a_soft_mcr)
print(mech.as_dict(kin.params_), kin.params_corr_.round(2))
```

**Further reading:** M. A. Watzky, R. G. Finke, *J. Am. Chem. Soc.* 119, 10382 (1997)
(nucleation and autocatalytic growth); A. F. Gualtieri, *Phys. Chem. Miner.* 28, 719 (2001)
(crystallisation kinetics); A. Khawam, D. R. Flanagan, *J. Phys. Chem. B* 110, 17315 (2006)
(solid-state kinetic models); S. Vyazovkin et al., *Thermochim. Acta* 520, 1 (2011) (ICTAC
recommendations for kinetic analysis)."""),
]
