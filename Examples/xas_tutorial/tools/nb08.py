from common import SETUP

NAME = '08_complete_workflow'
CELLS = [
('md', """# 08 · A complete analysis of realistic data

This notebook puts the tools from notebooks 01–07 together on the **realistic** dataset. It
contains the typical complications of real in-situ data:
* spectra that change slightly with temperature;
* a monochromator glitch;
* an uncertainty estimate that is itself noisy.

Follow it as a **recipe** for your own data. At each step, the text says *why* the step is done
and *what to look for*.

| step | question | tool |
|---|---|---|
| 1 | How noisy is each point? | `separable_sigma` |
| 2 | How many components? Are the references usable? | `rank_statistics`, `target_transform`, `efa` |
| 3 | Where to start? | `spa` |
| 4 | Fit with chemical knowledge | `McrAR` + constraints + `sigma` |
| 5 | Is the fit good? What is missing? | `fit_report`, per-spectrum χ², residual map |
| 6 | How unique is the answer? | `mcr_bands` |
| 7 | Kinetic parameters | `ConstraintKinetic` |
| 8 | Check against the truth (possible only for simulations) | |"""),
('code', SETUP + """

from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import (ConstraintNonneg, ConstraintNorm, ConstraintEqual,
                               ConstraintUnimodal, ConstraintKinetic)
from pymcr.noise import separable_sigma, floor_sigma
from pymcr.factor import rank_statistics, efa, target_transform
from pymcr.metrics import fit_report, reduced_chi_square
from pymcr.ambiguity import mcr_bands
from pymcr.spa import spa

from pymcr.fileio import load_columns

# Read the data from the text files, as you would read your own (file layout: notebook 00)
E, D = load_columns(os.path.join('data', 'cu_tpr_spectra.tsv'))           # D: one spectrum per row
E_sigma, sigma_measured = load_columns(os.path.join('data', 'cu_tpr_sigma.tsv'))
assert np.array_equal(E, E_sigma)                                           # same energy axis
cond = np.loadtxt(os.path.join('data', 'cu_tpr_conditions.tsv'), delimiter='\\t', skiprows=1)
t, T = cond[:, 1], cond[:, 2]           # time (s) and temperature (°C) of each spectrum

# Reference spectra measured at 25 °C (used in step 2, as you would use measured standards)
E_ref, references = load_columns(os.path.join('data', 'cu_tpr_references_25C.tsv'))
assert np.array_equal(E, E_ref)

# Collect everything in one object for the plotting helpers. C_true (the true fractions,
# columns 3-5 of the conditions file) and the kinetic parameters are known only because the
# data are simulated; they are used only to check the results (steps 7 and 8).
ds = sim.Dataset(energy=E, D=D, sigma=sigma_measured, time=t, temperature=T,
                 references=references, C_true=cond[:, 3:6], kinetics=sim.KINETICS)
print('spectra:', D.shape, ' references:', references.shape)"""),
('md', """## Step 1 · Noise model

**Why:** a smooth noise model gives better weights than the raw, noisy uncertainty estimate
(notebook 04). It is also needed to scale the data for the rank tests in step 2.

The glitch energies are excluded by giving them a very large σ, so that their systematic error
cannot influence the concentrations."""),
('code', """sig_sep, info = separable_sigma(ds.sigma)            # sigma ~ a(spectrum) x b(energy)
print(f"separable model: weight_efficiency {info['weight_efficiency']:.3f}")
glitch = np.abs(E - 9346) < 4                         # energies at the glitch
sigma = sig_sep.copy(); sigma[:, glitch] *= 1e3       # weights ~0 there: excluded"""),
('md', """**What to look for:** a `weight_efficiency` of about 0.82 looks like an 18 % loss. Most of it
reflects the scatter of the *estimate* itself, not a real shortcoming of the model (notebook 04
showed the model matches the true σ).

## Step 2 · How many components, and can the references be used?

**Why:** MCR needs the number of components, and you need to know whether reference spectra
can be imposed as known spectra."""),
('code', """rs = rank_statistics(D / sigma)                       # rank tests on noise-scaled data
print('F-test:', rs['n_f'], '  IND minimum:', rs['n_ind'])
print('singular values of the scaled data:', np.sqrt(rs['eigenvalues'][:7]).round(0))
tt = target_transform(D / sigma, 3, ds.references / sigma.mean(0))
print('SPOIL of the 25 C references (< 3 good, > 6 bad):',
      {sp: round(float(v), 1) for sp, v in zip(sim.SPECIES, tt['spoil'])})"""),
('md', """**What to look for:**

* **The tests suggest 5 components,** but three singular values are far larger than the rest.
  Three species is what the chemistry predicts. The two small extra signals are the temperature
  dependence of the spectra (notebooks 00 and 02). We use **3 components**, and check in step 5
  whether that is good enough.
* **The 25 °C references fail target testing,** Cu foil especially (SPOIL far above 6), so they
  do not match the hot in-situ species. **We will not fix any spectrum**; MCR determines all three.

EFA shows roughly when each species is present. This helps choose equality constraints in step 4."""),
('code', """res = efa(D / sigma, 3)
for j in range(3):
    p = res['present'][:, j]
    print(f'EFA component {j}: present from {T[p].min():.0f} to {T[p].max():.0f} C')"""),
('md', """## Step 3 · Starting spectra

**Why:** SPA picks starting spectra automatically and robustly (notebook 02).

SPA returns the spectra in no particular order. Our constraints in step 4 refer to specific
species (component 0 = CuO, 1 = Cu₂O, 2 = Cu), so we sort the chosen spectra:
* the one closest to the middle of the reaction becomes the Cu₂O start;
* of the other two, the earlier one becomes CuO and the later one Cu."""),
('code', """idx = spa(D / sigma, 3)                                  # 3 spectrum indices
idx = sorted(idx, key=lambda i: abs(T[i] - 248))         # most "mixed" spectrum first
idx = [min(idx[1:], key=lambda i: T[i]), idx[0], max(idx[1:], key=lambda i: T[i])]
print('starting spectra measured at', T[idx].round(), 'C  (used as CuO, Cu2O, Cu)')"""),
('md', """## Step 4 · Weighted MCR with chemical constraints

**Why:** constraints carry the chemical knowledge that limits rotational ambiguity (notebook 03).

* **Non-negativity:** fractions and spectra cannot be negative.
* **Unimodality for Cu₂O:** an intermediate rises once and falls once.
* **Equality for the pure regions:** as a first guess from the EFA windows, pure CuO below 180 °C and pure Cu above 300 °C.
* **Closure, last:** the fractions add up to 1.
* **`sigma`:** the noise model from step 1."""),
('code', """known = np.full((len(T), 3), np.nan)                       # NaN = unknown
known[T < 180] = [1, 0, 0]; known[T > 300] = [0, 0, 1]     # first guess of the pure windows
mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
            tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
            c_constraints=[ConstraintNonneg(), ConstraintUnimodal(components=[1]),
                           ConstraintEqual(known), ConstraintNorm()],
            st_constraints=[ConstraintNonneg()])
t0 = time.perf_counter()
mcr.fit(D, ST=D[idx], sigma=sigma)
print(f'fit: {time.perf_counter() - t0:.1f} s')"""),
('md', """## Step 5 · Is the fit good, and what is missing?

**Why:** before interpreting a result, check that the model describes the data, and find where
it does not.

* **Reduced χ² per spectrum,** using the measured uncertainty and leaving out the glitch: ≈ 1 is good, and larger values mean the model misses something in that spectrum.
* **The residual map,** the data minus the fit, divided by σ: random speckle is good, and patterns point to a missing effect."""),
('code', """keep = ~glitch                                          # leave the glitch energies out
rep = fit_report(mcr.C_opt_, mcr.ST_opt_, D[:, keep], mcr.D_opt_[:, keep], sigma=sig_sep[:, keep])
print(f"LOF {rep['lof']:.3f} %   R-factor {rep['r_factor']:.2e}   reduced chi2 {rep['reduced_chi_square']:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(T, rep['reduced_chi_square_per_sample'])
ax[0].set(xlabel='Temperature (°C)', ylabel='reduced χ² of each spectrum', title='Fit quality vs temperature')
im = ax[1].pcolormesh(E, T, (D - mcr.D_opt_) / sig_sep, shading='auto', cmap='RdBu_r', vmin=-5, vmax=5)
ax[1].set(xlim=(8960, 9400), xlabel='Energy (eV)', ylabel='Temperature (°C)', title='(data − fit) / σ')
plt.colorbar(im, ax=ax[1]); plt.tight_layout()"""),
('md', """**What to look for.** The LOF is small (0.14 %), so by that measure alone the fit looks
excellent. The diagnostics show two problems:

1. **A sharp spike in χ² just below 180 °C.** The "pure CuO below 180 °C" window reaches into
   the start of the reaction. A few % of Cu₂O already exists there, too little for EFA to detect,
   and the constraint forces it to zero. **Fix: use more conservative windows.**
2. **χ² rises towards the ends of each species' temperature range, and the residual shows
   EXAFS-like stripes.** MCR gives each species *one fixed* spectrum, which ends up as a kind of
   average over the temperatures where that species exists. The real spectra change with
   temperature (thermal damping of EXAFS), so they match this average best in the middle of the
   range. This is **model error, not noise**.

We refit with conservative windows, then check whether the thermal effect affects the
concentrations. To do that, we fit only the region near the edge (below 9010 eV), where thermal
effects are smallest, and compare."""),
('code', """known = np.full((len(T), 3), np.nan)
known[T < 150] = [1, 0, 0]; known[T > 320] = [0, 0, 1]     # conservative windows

def constrained_fit(D_, ST0, sigma_):
    \"\"\"The same constrained, weighted MCR as above, on any (sub)set of energies.\"\"\"
    m = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
              tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
              c_constraints=[ConstraintNonneg(), ConstraintUnimodal(components=[1]),
                             ConstraintEqual(known), ConstraintNorm()],
              st_constraints=[ConstraintNonneg()])
    m.fit(D_, ST=ST0, sigma=sigma_)
    return m

mcr = constrained_fit(D, D[idx], sigma)
rep = fit_report(mcr.C_opt_, mcr.ST_opt_, D[:, keep], mcr.D_opt_[:, keep], sigma=sig_sep[:, keep])
print(f"conservative windows: reduced chi2 {rep['reduced_chi_square']:.2f}")
plt.figure(figsize=(7, 3.5))
plt.plot(T, rep['reduced_chi_square_per_sample'])
plt.xlabel('Temperature (°C)'); plt.ylabel('reduced χ² of each spectrum'); plt.tight_layout()

# Cross-check: fit only the near-edge region (< 9010 eV), where thermal effects are smallest
ne = E < 9010
mx = constrained_fit(D[:, ne], D[idx][:, ne], sigma[:, ne])
o = sim.order_like(mx.ST_opt_, ds.references[:, ne])
o_full = sim.order_like(mcr.ST_opt_, ds.references)
print('near-edge only (< 9010 eV): reduced chi2',
      round(reduced_chi_square(mx.C_opt_, mx.ST_opt_, D[:, ne], mx.D_opt_, sigma=sig_sep[:, ne]), 2),
      '  largest difference of the fractions from the full-range fit',
      np.abs(mx.C_opt_[:, o] - mcr.C_opt_[:, o_full]).max().round(3))"""),
('md', """**What to look for:**

* **The spike has gone.**
* **The near-edge fit agrees with the full-range fit** (fractions within about 0.01), and its χ² is much closer to 1. So the remaining misfit is thermal, and **the concentrations are robust to it**.

When reporting, you can:
* quote χ² with a floored σ (notebook 04);
* add a fourth component to absorb the thermal change, and then check that it makes chemical sense.

## Step 6 · How unique is the answer?

**Why:** a good fit does not prove a unique answer (notebook 06). `mcr_bands` gives the range of
equally good solutions under non-negativity and closure. Our extra constraints narrow it further,
so this is an upper limit."""),
('code', """bands = mcr_bands(mcr.C_opt_, mcr.ST_opt_, closure=True)
o = sim.order_like(mcr.ST_opt_, ds.references)
for j, sp in zip(o, sim.SPECIES):
    print(f"{sp:5s} signal share {bands['scf'][j]:.3f}  (possible range {bands['scf_min'][j]:.3f} - {bands['scf_max'][j]:.3f})")"""),
('md', """**What to look for:** Cu₂O has by far the widest range. Its profile is the least certain
result so far. Without a valid Cu₂O reference (step 2), a kinetic model is the remaining way to
pin it down.

## Step 7 · Kinetic parameters (hard-soft MCR)

**Why:** a kinetic model gives activation energies and removes most of the ambiguity in the Cu₂O
profile (notebook 05). We start from the spectra of step 5 and use the temperature-ramp model of
notebook 05, which is also provided as `sim.tpr_model` with the same parameters.

**Give the model a smooth temperature.** The temperatures read from the file are rounded to
0.001 °C; a measured thermocouple reading is noisier still. The model integrates the rate
equations through this temperature curve, and every small kink forces the solver into tiny
steps: here the fit becomes about 10× slower, with no effect on the result. The sample really
followed the programmed linear ramp, so we fit a straight line to the temperatures and give the
model that. For curved programmes, or ramp and hold, use
`pymcr.kinetics.smooth_temperature(t, T, breaks=[...])`: it removes the noise and keeps the
corners of the programme (`breaks`, the times where it changes) sharp."""),
('code', """T_ramp = np.polyval(np.polyfit(t, T, 1), t)        # the programmed linear ramp, fitted to T
print(f'largest deviation of the read temperatures from the fitted ramp: {np.abs(T - T_ramp).max():.4f} °C')

kin = ConstraintKinetic(sim.tpr_model(t, T_ramp), params=[-2.0, 80, -2.0, 100],
                        bounds=([-6, 20, -6, 20], [2, 300, 2, 300]))
hs = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=120, tol_increase=None,
           tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
           c_constraints=[ConstraintNonneg(), kin], st_constraints=[ConstraintNonneg()])
t0 = time.perf_counter()
hs.fit(D, ST=mcr.ST_opt_, sigma=sigma)
print(f'hard-soft fit: {time.perf_counter() - t0:.0f} s')

R_GAS, T_REF = sim.R_GAS, 250 + 273.15
p = ds.kinetics                         # true values (simulation only)
true = [np.log10(p['A1'] * np.exp(-p['Ea1'] / (R_GAS * T_REF))), p['Ea1'] / 1e3,
        np.log10(p['A2'] * np.exp(-p['Ea2'] / (R_GAS * T_REF))), p['Ea2'] / 1e3]
for n, f, tr in zip(['log10 k1 at 250 C', 'Ea1 (kJ/mol)', 'log10 k2 at 250 C', 'Ea2 (kJ/mol)'], kin.params_, true):
    print(f'{n:18s} fitted {f:8.3f}   true {tr:8.3f}')"""),
('md', """**What to look for:** the first activation energy is recovered very well. The second is about
10 % too high. The fixed spectra cannot follow the thermal changes, and part of that model error
is absorbed by the kinetic parameters, most visibly in the second step.

With real data, treat such parameters as estimates whose uncertainty depends on the model.
Compare them with an analysis of the near-edge region only, or with a model that includes the
thermal effect.

## Step 8 · Comparison with the truth

Possible only because the data are simulated. With real data, steps 5–7 are your checks."""),
('code', """fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
e1 = sim.plot_vs_truth(ds, mcr.C_opt_, mcr.ST_opt_, 'soft MCR (steps 4-5)', axes=axes[0])
e2 = sim.plot_vs_truth(ds, hs.C_opt_, hs.ST_opt_, 'hard-soft (step 7)', axes=axes[1])
print('largest error per species, soft     ', e1.round(3))
print('largest error per species, hard-soft', e2.round(3))"""),
('md', """## Summary

| step | tool | what it contributed |
|---|---|---|
| noise model | `separable_sigma`, large σ at the glitch | sensible weights; the artefact excluded; usable rank tests |
| rank, target test | `rank_statistics`, `target_transform` | 3 species plus small thermal signals; 25 °C references not valid in situ |
| starting point | `spa` | robust start, no manual picking |
| constraints | non-negativity, unimodality, equality windows, closure | CuO and Cu well determined; Cu₂O partly ambiguous |
| diagnostics | `fit_report`, per-spectrum χ², residual map | equality window too wide (fixed); thermal model error found; near-edge cross-check |
| ambiguity | `mcr_bands` | Cu₂O identified as the least certain result |
| kinetics | `ConstraintKinetic` + temperature-ramp model | activation energies; Cu₂O profile pinned down |

**General lessons**

* Look at the diagnostics (per-spectrum χ², residual map), not only at one overall number.
* Use knowledge (pure regions, kinetics), but choose it conservatively and check it.
* Report ambiguity and model error together with the result."""),
]
