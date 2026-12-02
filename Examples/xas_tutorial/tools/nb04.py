from common import SETUP, MCR_SETTINGS_NOTE

NAME = '04_weighted_mcr'
CELLS = [
('md', r"""# 04 · Using measurement uncertainties (weighted MCR)

**In this notebook you will learn**

* what weighting is, and why it can help;
* how to give pyMCR an uncertainty for every data point;
* why a *smoothed* uncertainty is often better than the raw values;
* how to deal with artefacts such as monochromator glitches.

## The idea

Ordinary MCR treats every data point as equally reliable: it minimises the plain sum of squared
differences, Σ (D − C Sᵀ)².

In reality some points are noisier than others: above the edge, at low beam intensity, or at a
glitch. **Weighted** least squares gives each point an influence proportional to how reliable it
is. It divides each difference by that point's uncertainty σ before squaring:

$$\min \sum_{ij} \left(\frac{D_{ij} - (C S^T)_{ij}}{\sigma_{ij}}\right)^2$$

A point with half the uncertainty therefore counts four times as much (weight = 1/σ²).

In pyMCR you only add `sigma=` to `fit`. It can be:

* **one number** (all points equally noisy; same as no weighting);
* **one value per spectrum**, shape (n_spectra, 1), e.g. for a decaying beam;
* **one value per energy**, shape (1, n_energies);
* **a full table, one value per data point**, e.g. from the acquisition system.

This notebook uses data **with the glitch** but without temperature effects, to focus on the noise."""),
('code', SETUP + """

from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm
from pymcr.noise import separable_sigma, floor_sigma
from pymcr.metrics import reduced_chi_square

ds = sim.simulate(temperature_effects=False, glitch=True)
D, T, E = ds.D, ds.temperature, ds.energy"""),
('md', """## Raw uncertainties or a smooth model?

The acquisition system's σ is itself an **estimate** with its own error (here ±20 %, notebook 00).
Using it directly has a subtle problem. Points whose σ happens to be *underestimated* get too
much weight, and those points are random.

A **noise model** avoids this. `separable_sigma` describes the uncertainty as

  σ(spectrum i, energy j) ≈ a(i) × b(j)

* **a** is one factor per spectrum: it captures changes during the experiment, e.g. beam intensity.
* **b** is one factor per energy: it captures the energy dependence, e.g. the edge or the glitch.

Fitting a few hundred factors to ~300,000 noisy values averages the scatter out. The function
also reports how well this simple model fits:

* `r2_log`: fraction of the variation of σ (on a log scale) the model explains; 1 = perfect;
* `rms_log_ratio`: typical deviation, e.g. 0.2 ≈ 20 %;
* **`weight_efficiency`**: how much precision you would lose by using the model if the raw values were exact; 1 = no loss.

Below we compare the model's fit to the noisy estimate and to the true σ (known here only
because this is a simulation)."""),
('code', """sig_sep, info = separable_sigma(ds.sigma)          # model of the measured sigma
_, info_true = separable_sigma(ds.sigma_true)       # for comparison: model of the true sigma
for name, i in (('measured sigma', info), ('true sigma', info_true)):
    print(f"{name:15s} r2_log {i['r2_log']:.3f}  rms_log_ratio {i['rms_log_ratio']:.3f}  "
          f"weight_efficiency {i['weight_efficiency']:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
ax[0].plot(E, info['b']); ax[0].set(xlabel='Energy (eV)', title='b: noise factor per energy')
ax[1].plot(T, info['a']); ax[1].set(xlabel='Temperature (°C)', title='a: noise factor per spectrum')
plt.tight_layout()"""),
('md', """**What to look for:**

* **The model fits the *true* σ almost perfectly** (`r2_log` 0.98). The noise really is separable here.
* **Against the measured σ it looks worse** (`r2_log` 0.29), but the difference is mostly the measurement's own 20 % scatter, not something the model misses.
* **The energy factor b** shows higher noise above the edge (the sample absorbs more, so fewer X-rays get through), the gradual change of beam intensity with energy, and the spike at the glitch.
* **The spectrum factor a** shows only random scatter of about ±2 %, with no trend: the beam was stable throughout. With a decaying beam or top-up refills, this is where the change would show.

## Which σ gives the most accurate result?

A clean test: hold the spectra fixed at the truth and fit only the concentrations. Rotational
ambiguity then plays no role, and any difference comes from how the noise is weighted.
(`NNLS().fit(A, B, weights=...)` is the regression pyMCR uses inside each step.)"""),
('code', """def c_error(sig):
    r = NNLS()
    # one fit per spectrum: spectrum ~ references^T x fractions, weighted by 1/sigma^2
    r.fit(ds.references.T, D.T, weights=None if sig is None else (1 / sig**2).T)
    return np.sqrt(((r.X_.T - ds.C_true)**2).mean())      # RMS error of the fractions

for name, s in [('no weighting', None), ('measured sigma (raw, per point)', ds.sigma),
                ('separable model of measured sigma', sig_sep), ('true sigma (best possible)', ds.sigma_true)]:
    print(f'{name:36s} RMS error of the fractions {c_error(s):.5f}')"""),
('md', """* **The separable model is as good as the true σ.** Its scatter is averaged out.
* **The raw per-point estimate is slightly *worse* than no weighting.** Its random errors give individual points the wrong weight.
* **All differences are small here,** because the noise varies only about twofold across this dataset.

Weighting matters most when the noise varies strongly: a decaying beam, top-up refills, dilute
samples, or very different counting times. The full per-point σ is the right choice when the noise
is genuinely *not* separable, i.e. when it changes in a way no per-spectrum × per-energy model can
follow. `weight_efficiency` tells you what the simplification costs.

## Glitches: errors that σ does not describe

σ describes *random* noise. A monochromator glitch also leaves a small **systematic** distortion
in the data, which no σ accounts for.

* **The part that is the same in every spectrum** looks like a real spectral feature, so MCR puts it into the component spectra, as a small spike.
* **The part that varies between spectra** ends up in the residual or, if it is large enough, as an extra component (notebook 02).

To stop such points from influencing the concentrations, **give them a very large σ**. Their
weight becomes practically zero. The spectra at those energies are then meaningless; mask them
when plotting."""),
('code', """glitch = np.abs(E - 9346) < 4                       # energies within 4 eV of the glitch
print('grid points in the glitch window:', E[glitch].round(1), 'eV')
sig_x = sig_sep.copy()
sig_x[:, glitch] *= 1e3                              # 1000x larger sigma -> weight 1e-6: excluded

def mcr_fit(sigma):
    \"\"\"MCR with non-negativity and closure, weighted by sigma (None = unweighted).\"\"\"
    m = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
              tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
              c_constraints=[ConstraintNonneg(), ConstraintNorm()],
              st_constraints=[ConstraintNonneg()])
    m.fit(D, ST=D[[0, np.argmin(abs(T - 248)), -1]], sigma=sigma)
    return m

m_all, m_x = mcr_fit(sig_sep), mcr_fit(sig_x)        # glitch included / excluded
o = sim.order_like(m_all.ST_opt_, ds.references)     # which component is which species
ox = sim.order_like(m_x.ST_opt_, ds.references)
w = (E > 9290) & (E < 9400)
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for j, sp in zip(o, sim.SPECIES):
    if sp == 'Cu2O':
        continue          # Cu2O's spectrum is still ambiguous (notebook 06): it differs over a wide range
    ax[0].plot(E[w], m_all.ST_opt_[j, w] - ds.references[sim.SPECIES.index(sp), w], '.-',
               color=sim.COLORS[sp], label=sp)
ax[0].axvspan(9342, 9350, color='0.85')
ax[0].set(xlabel='Energy (eV)', title='fitted spectrum − true spectrum (CuO, Cu)'); ax[0].legend()
art = ds.D[:, w] - ds.D_clean[:, w]                  # the errors in the data near the glitch
ax[1].plot(E[w], art.mean(0), '.-', label='average over all spectra (systematic)')
ax[1].plot(E[w], art.std(0), '.-', label='spread between spectra (random)')
ax[1].set(xlabel='Energy (eV)', title='errors in the data near the glitch'); ax[1].legend()
plt.tight_layout()
print('largest change in the fractions when the glitch is excluded:',
      np.abs(m_all.C_opt_[:, o] - m_x.C_opt_[:, ox]).max().round(4))"""),
('md', """**What to look for:**

* **Right:** the data have a systematic bump at the glitch, the average error. The random spread is also a little higher there.
* **Left:** the bump reappears as a spike in the fitted CuO and Cu spectra (shaded area).

Here excluding the glitch changes the fractions only very slightly, because the glitch falls on
just two energy points. Larger or broader glitches, or ones whose size changes during the
experiment, should be excluded.

## Reduced χ²: is σ right?

The reduced χ² (notebook 01) compares the residual with σ:

* **≈ 1:** both the model and σ are right.
* **Clearly above 1:** the model misses something (a component, temperature effects), or σ is underestimated.
* **Clearly below 1:** σ is overestimated.

If χ²ᵣ stays well above 1 because of model errors you cannot remove, the weights 1/σ² are
over-confident. `floor_sigma` then adds an extra uncertainty to every point, which limits how much
any single point can dominate:

```python
sigma_use = floor_sigma(sig_sep, rel_floor=0.2)   # adds 20 % of the median sigma (in quadrature)
```"""),
('code', """for s_, name in [(sig_sep, 'separable sigma'), (floor_sigma(sig_sep, rel_floor=0.5), 'with a floor (50 % of median)')]:
    m = mcr_fit(s_)
    print(f"{name:30s} reduced chi2 relative to the sigma used: "
          f"{reduced_chi_square(m.C_opt_, m.ST_opt_, D, m.D_opt_, sigma=s_):.3f}")"""),
('md', """The floor makes σ larger, so χ²ᵣ drops. Use a floor to stop a few points dominating the fit,
not to make χ²ᵣ look better.

## Speed

Both kinds of σ give exact weighted fits.
* **A separable σ** lets pyMCR solve all spectra with one shared calculation per step. It is the fastest option.
* **A full per-point σ** needs a separate small calculation for each spectrum. pyMCR still does these all at once, so it remains much faster than solving spectrum by spectrum (notebook 07)."""),
('code', """for name, s in [('separable sigma', sig_sep), ('per-point sigma', ds.sigma)]:
    t0 = time.perf_counter(); m = mcr_fit(s); dt = time.perf_counter() - t0
    print(f'{name:16s} {dt:5.2f} s for {m.n_iter} iterations')"""),
('md', MCR_SETTINGS_NOTE + """

## Key points

* `fit(D, ..., sigma=...)` weights every point by 1/σ². σ can be a number, per spectrum, per energy, or one value per point.
* A measured σ is itself noisy. **A smooth model (`separable_sigma`) is usually as good as the truth, and better than the raw values.** Check `weight_efficiency`.
* **Never divide data by a raw, noisy σ** before rank tests (notebook 02).
* **Systematic artefacts** (glitches) are not described by σ. Exclude such points with a very large σ.
* **χ²ᵣ ≫ 1** means model error or underestimated σ. `floor_sigma` keeps the weights realistic.

**For your own data:** `sig_model, info = separable_sigma(sigma_measured)`, check
`info['weight_efficiency']`, then `mcr.fit(D, ..., sigma=sig_model)`."""),
]
