from common import SETUP, MCR_SETTINGS_NOTE

NAME = '10_outliers'
CELLS = [
('md', """# 10 · Outliers: bad spectra and glitches

**In this notebook you will learn**

* why a few bad spectra or energy points can spoil an MCR result, and what the damage looks like;
* the two ways pyMCR handles them:
  * **Phase 1, step by step:** find them before any MCR (`neighbour_outliers`), give them a lower
    weight (`outlier_sigma`), refit, and check the fit (`residual_outliers`);
  * **Phase 2, in one call:** `fit(..., robust='huber')`, which repeats detection and fitting
    until the result is stable;
* what the three ways of down-weighting do (`'huber'`, `'inflate'`, `'hard'`);
* how outliers bias the rate constants of a kinetic (hard-soft) fit, and why down-weighting is
  preferable to removing them;
* how the tools avoid mistaking real chemistry for outliers.

## Why outliers matter

MCR-ALS minimises the sum of **squared** differences. A spectrum that is wrong by 10 times the
noise counts 100 times as much as a normal one, so a handful of bad spectra can pull the resolved
spectra, and through them all concentrations. In QEXAFS, typical causes are:

* **whole spectra:** a beam dump or top-up injection during a scan, a gas bubble in the beam, a
  detector saturating, a partial scan;
* **energy points:** monochromator glitches whose size varies from scan to scan.

Outliers also mislead the steps *before* the fit. SPA and SIMPLISMA (notebook 02) pick the most
extreme spectra as starting estimates, and an outlier is extreme by definition.

## The approach in pyMCR

* **Nothing is removed.** Bad spectra stay in `D`, so time, temperature and runs stay aligned
  (important for kinetic models, notebooks 05 and 09) and every spectrum still gets fractions.
  Instead, outliers get a **larger uncertainty σ**, i.e. a smaller weight in the weighted fit of
  notebook 04.
* **Conservative by default.** A spectrum or energy point is flagged only if it deviates clearly
  (by default at least 1.5 times the local noise level and 8 robust standard deviations). If
  nothing is flagged, nothing changes.
* **Real chemistry is protected.** Real outliers are isolated. A fast reaction, a short-lived
  intermediate or a missing component affects many consecutive spectra, or a range of energies
  in a smooth way. These are reported as *suspect* with a warning, never down-weighted.

## The two phases

```
Phase 1: step by step (you decide)            Phase 2: one call, fit(..., robust='huber')

D -> neighbour_outliers -> flags              D -> neighbour_outliers -> weights -> fit
        | look at them                                                  ^          |
        v                                                               |          v
     outlier_sigma -> weights                                   weights <- residual_outliers
        v                                                     (repeated until the flags
     fit(sigma=..., init_exclude=...)                           no longer change)
        v
     residual_outliers (check)
```

Phase 1 shows every intermediate result, which is the best way to learn what the tools do and to
check a new kind of data. Phase 2 does the same automatically, and adds the iteration: outliers
that only show up in the residuals of a fit are down-weighted too.

We use the realistic simulated dataset (temperature effects and the monochromator glitch,
notebook 00)."""),
('code', SETUP + """
import warnings

from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm
from pymcr.outliers import neighbour_outliers, residual_outliers, outlier_sigma
from pymcr.metrics import fit_report

ds = sim.simulate()                     # realistic: temperature effects and glitch
D, E, T, sigma = ds.D, ds.energy, ds.temperature, ds.sigma
n, m = D.shape
print(n, 'spectra x', m, 'energies;  species:', ds.species)"""),
('md', """# Part A · The data

## Clean data are left alone

`neighbour_outliers` compares every spectrum with its neighbours in time: the reference for
spectrum *i* is the straight line between spectra *i*−1 and *i*+1 (extrapolated at the start and
end of a run). In time-resolved data, neighbouring spectra are nearly identical, so the
difference is mostly noise.

Two scores come out:

* **per spectrum:** how large its difference is, relative to the typical level of nearby spectra
  (`spectrum_ratio`; 1 = typical);
* **per energy point:** the same, relative to nearby energies (`energy_ratio`).

Because both are *ratios to the local level*, slow changes of the noise (e.g. a decaying beam, or
the higher noise above the edge) do not count, only isolated excesses do."""),
('code', """res_clean = neighbour_outliers(D, sigma=sigma)
print('flagged spectra:', res_clean['spectra'], '  flagged energies:', res_clean['energies'])
print(f"largest spectrum ratio {np.nanmax(res_clean['spectrum_ratio']):.2f}, "
      f"largest energy ratio {np.nanmax(res_clean['energy_ratio']):.2f}")
print('outlier_sigma returns the input unchanged:', outlier_sigma(res_clean, sigma) is sigma)

fig, ax = plt.subplots(1, 2, figsize=(13, 3.2))
ax[0].plot(T, res_clean['spectrum_ratio'], lw=0.8); ax[0].axhline(1.5, color='r', ls='--', label='min_ratio')
ax[0].set(xlabel='Temperature (°C)', ylabel='ratio to local level', title='Spectra'); ax[0].legend()
ax[1].plot(E, res_clean['energy_ratio'], lw=0.8); ax[1].axhline(1.5, color='r', ls='--')
ax[1].set(xlabel='Energy (eV)', title='Energy points'); plt.tight_layout()"""),
('md', """Nothing is flagged: all ratios stay well below 1.5. The temperature effects and the glitch in
this dataset change slowly from spectrum to spectrum, so they are not outliers. A fit with
`sigma=outlier_sigma(...)` is then *identical* to one without it.

## A contaminated copy

Now we add typical faults to a copy of the data, at known places:

| spectra | fault |
|---|---|
| 3 single spectra | intensity 3 % too low (normalisation error, e.g. during an injection) |
| 2 single spectra | a wavy distortion (e.g. a bubble) |
| 2 single spectra | a step half-way through the scan (beam loss) |
| 2 *adjacent* spectra | 8 times the normal noise |

and, at three energy points, a new glitch whose size changes randomly from spectrum to spectrum.
The plots show each fault as the difference between the spectrum and the mean of its two
neighbours (left; the normal spectrum also shows the new glitch near 9356 eV), and the same
difference over time at the glitch and at a normal energy point (right; the spikes at the normal
point are the bad spectra)."""),
('code', """rng = np.random.default_rng(10)
Dx = D.copy()
bad = {'intensity -3 %': [95, 410, 702], 'wavy': [250, 640], 'step': [330, 815], 'noisy pair': [520, 521]}
for i in bad['intensity -3 %']:
    Dx[i] *= 0.97
for i in bad['wavy']:
    Dx[i] += 0.03 * np.sin(np.arange(m) / 6)
for i in bad['step']:
    Dx[i, m // 2:] += 0.03
for i in bad['noisy pair']:
    Dx[i] += 8 * sigma[i] * rng.standard_normal(m)
bad_spectra = np.sort(np.concatenate([v for v in bad.values()]))
bad_energies = [120, 121, 280]
Dx[:, bad_energies] += 15 * sigma[:, bad_energies] * rng.standard_normal((n, 3))
good = np.setdiff1d(np.arange(n), bad_spectra)          # spectra without faults
print('bad spectra:', bad_spectra, '\\nbad energy points:', bad_energies, '=', E[bad_energies].round(1), 'eV')

fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
for k, (kind, idx) in enumerate(bad.items()):
    i = idx[0]
    ax[0].plot(E, Dx[i] - 0.5 * (Dx[i - 1] + Dx[i + 1]) - 0.06 * k, lw=0.8, label=f'{kind} (spectrum {i})')
i = 600
ax[0].plot(E, Dx[i] - 0.5 * (Dx[i - 1] + Dx[i + 1]) - 0.06 * 4, 'k', lw=0.8, label=f'normal (spectrum {i})')
ax[0].set(xlabel='Energy (eV)', ylabel='spectrum - neighbours (offset)', title='Bad spectra')
ax[0].legend(fontsize=8, loc='lower left')
for j, off, label in [(280, 0.0, 'glitch'), (300, -0.03, 'normal point (offset)')]:
    dev = Dx[1:-1, j] - 0.5 * (Dx[:-2, j] + Dx[2:, j])          # deviation from the neighbouring spectra
    ax[1].plot(T[1:-1], dev + off, lw=0.6, label=f'{label}, {E[j]:.0f} eV')
ax[1].set(xlabel='Temperature (°C)', ylabel='spectrum - neighbours', title='A glitch over time')
ax[1].legend(fontsize=8); plt.tight_layout()"""),
('md', """# Part B · What outliers do to ordinary MCR-ALS

The same fit as in the earlier notebooks: automatic start with SPA, non-negativity and closure,
weighted by the measured σ (notebook 04). We compare with the true fractions (known here because
the data are simulated) and with the same fit on the clean data.

The errors are computed only over the spectra *without* faults, so they measure how much the
outliers distort everything else.

""" + MCR_SETTINGS_NOTE),
('code', """def fit(data, sig, exclude=None, n_components=3, **options):
    mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=150, tol_increase=None,
                tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
                c_constraints=[ConstraintNonneg(), ConstraintNorm()],
                st_constraints=[ConstraintNonneg()])
    mcr.fit(data, init='spa', n_components=n_components, sigma=sig, init_exclude=exclude, **options)
    return mcr

def ordered(mcr):
    \"\"\" C and S^T with the components in the order of ds.species \"\"\"
    o = sim.order_like(mcr.ST_opt_, ds.references)
    return mcr.C_opt_[:, o], mcr.ST_opt_[o]

def errors(mcr):
    C, ST = ordered(mcr)
    vs_true = np.sqrt(((C[good] - ds.C_true[good])**2).mean())
    vs_clean = np.sqrt(((C[good] - C_clean[good])**2).mean())
    st_change = np.abs(ST - ST_clean).max()
    return vs_true, vs_clean, st_change

summary = {}                                           # all fits, for the table at the end
def report(name, mcr, dt=None):
    e_true, e_clean, st = errors(mcr)
    summary[name] = (e_true, e_clean, st, dt)
    print(f'{name:28s} fractions: RMS error vs truth {e_true:.4f}, vs the clean fit {e_clean:.4f};'
          f'  spectra: largest change {st:.4f}')

def compare(fits, title):
    \"\"\" Fractions (top) and the change of the resolved spectra relative to the clean fit (bottom) \"\"\"
    fig, ax = plt.subplots(2, 3, figsize=(14, 6.2))
    for k, species in enumerate(ds.species):
        ax[0, k].plot(T, ds.C_true[:, k], 'k--', lw=1, label='truth')
        for label, (mcr, col) in fits.items():
            C, ST = ordered(mcr)
            ax[0, k].plot(T, C[:, k], color=col, lw=1, label=label)
            ax[1, k].plot(E, ST[k] - ST_clean[k], color=col, lw=0.8, label=label)
        for j in bad_energies:
            ax[1, k].axvline(E[j], color='grey', lw=0.5, ls=':')
        ax[0, k].set(title=species, xlabel='Temperature (°C)', ylabel='fraction')
        ax[1, k].set(xlabel='Energy (eV)', ylabel='spectrum - clean fit')
    ax[0, 0].legend(fontsize=8); ax[1, 0].legend(fontsize=8)
    fig.suptitle(title); plt.tight_layout()

t0 = time.perf_counter(); clean = fit(D, sigma); dt = time.perf_counter() - t0
C_clean, ST_clean = ordered(clean)
report('clean data', clean, dt)
t0 = time.perf_counter(); plain = fit(Dx, sigma); dt = time.perf_counter() - t0
report('contaminated, ordinary fit', plain, dt)
print('\\nstarting spectra chosen by SPA:', plain.init_idx_,
      '-> outliers among them:', sorted(set(plain.init_idx_) & set(bad_spectra)) or 'none')

compare({'clean data': (clean, 'C0'), 'contaminated, ordinary fit': (plain, 'C3')},
        'Ordinary MCR-ALS: clean vs contaminated data')"""),
('md', """**What to look for:**

* **SPA chose bad spectra as starting estimates.** Two of the three it picked are outliers: being
  unusual is exactly what SPA looks for.
* **The fractions of the good spectra move.** Fewer than 1.5 % of the spectra and 1 % of the
  energy points are bad, yet the error of the fractions relative to the truth roughly doubles.
* **The resolved spectra change too** (bottom row), mostly around the edge, where the spectra of
  the three species differ most. The outliers *rotate* the solution: each resolved spectrum
  becomes a slightly different mixture of the true ones, and the fractions of every spectrum
  shift with it. That is why Cu₂O no longer goes back to zero and Cu ends at about 0.8.

# Part C · Phase 1, step by step

## Step 1: find the outliers"""),
('code', """res = neighbour_outliers(Dx, sigma=sigma)
print('flagged spectra :', res['spectra'])
print('flagged energies:', res['energies'], '=', E[res['energies']].round(1), 'eV')
print('all faults found, nothing else:', set(res['spectra']) == set(bad_spectra)
      and set(res['energies']) == set(bad_energies))
print('suspect blocks  :', res['suspect_spectra'], res['suspect_energies'])

fig, ax = plt.subplots(1, 2, figsize=(13, 3.2))
ax[0].semilogy(np.arange(n), res['spectrum_ratio'], lw=0.8)
ax[0].semilogy(res['spectra'], res['spectrum_ratio'][res['spectra']], 'ro', ms=4, label='flagged')
ax[0].axhline(1.5, color='r', ls='--'); ax[0].set(xlabel='Spectrum', ylabel='ratio to local level'); ax[0].legend()
ax[1].semilogy(E, res['energy_ratio'], lw=0.8)
ax[1].semilogy(E[res['energies']], res['energy_ratio'][res['energies']], 'ro', ms=4)
ax[1].axhline(1.5, color='r', ls='--'); ax[1].set(xlabel='Energy (eV)'); plt.tight_layout()"""),
('md', """Every fault is found, and nothing else. The two adjacent noisy spectra are found as well: the
detection is repeated with flagged spectra left out of the references, so one bad spectrum does
not make its neighbours look bad.

## Step 2: look at what was flagged

Before down-weighting anything, check the list. `spectrum_ratio` says how much larger the
spectrum's deviation is than is typical nearby, and `spectrum_z` how unusual that is (in robust
standard deviations). A flagged spectrum that coincides with a known event (an injection, a
temperature jump, a valve switch) deserves a closer look: is it really faulty, or did the sample
change?"""),
('code', """print(' spectrum   T (°C)   ratio      z   injected fault')
for i in res['spectra']:
    kind = [k for k, v in bad.items() if i in v]
    print(f'{i:9d} {T[i]:8.1f} {res["spectrum_ratio"][i]:7.1f} {res["spectrum_z"][i]:6.0f}   {kind[0] if kind else "-"}')
print('\\n energy    E (eV)   ratio      z')
for j in res['energies']:
    print(f'{j:7d} {E[j]:9.1f} {res["energy_ratio"][j]:7.1f} {res["energy_z"][j]:6.0f}')"""),
('md', """The intensity errors are the mildest faults (ratios around 3), yet still far above the threshold.

## Step 3: down-weighting, three ways

`outlier_sigma(res, sigma, method=...)` returns σ with **only the flagged spectra and energy
points enlarged**; everything else keeps exactly its σ. With ρ the item's ratio to the local
level (from step 2):

| method | σ becomes | weight (1/σ²) becomes | meaning |
|---|---|---|---|
| `'huber'` (default) | σ × √ρ | weight / ρ | reduced in proportion to the excess, as in Huber's robust regression |
| `'inflate'` | σ × ρ | weight / ρ² | treated as having ρ times the noise |
| `'hard'` | σ × 1000 | weight × 10⁻⁶ | practically rejected |

A spectrum flagged *and* at a flagged energy point gets both factors. The plots show the
resulting relative weights for every spectrum (left) and every energy point (right)."""),
('code', """methods = ('huber', 'inflate', 'hard')
sig_out = {meth: outlier_sigma(res, sigma, method=meth) for meth in methods}
ok_e = np.setdiff1d(np.arange(m), res['energies'])          # an unflagged energy ...
ok_s = good[0]                                              # ... and an unflagged spectrum

fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
for k, meth in enumerate(methods):
    w_spec = (sigma[:, ok_e[0]] / sig_out[meth][:, ok_e[0]])**2        # relative weight per spectrum
    w_en = (sigma[ok_s] / sig_out[meth][ok_s])**2                      # relative weight per energy
    ax[0].semilogy(np.arange(n), w_spec, lw=0.8, color=f'C{k}', label=meth)
    ax[0].semilogy(res['spectra'], w_spec[res['spectra']], 'o', ms=4, color=f'C{k}')
    ax[1].semilogy(E, w_en, lw=0.8, color=f'C{k}', label=meth)
    ax[1].semilogy(E[res['energies']], w_en[res['energies']], 'o', ms=4, color=f'C{k}')
ax[0].set(xlabel='Spectrum', ylabel='relative weight', title='Weight of every spectrum', ylim=(3e-7, 3))
ax[1].set(xlabel='Energy (eV)', title='Weight of every energy point', ylim=(3e-7, 3))
ax[0].legend(); plt.tight_layout()

print(' spectrum   ratio   weight: huber  inflate     hard')
for i in res['spectra'][:5]:
    rho = res['spectrum_ratio'][i]
    print(f'{i:9d} {rho:7.1f} {1 / rho:14.3f} {1 / rho**2:8.4f} {1e-6:8.0e}')
print('unchanged elsewhere:', all(np.array_equal(s[np.ix_(good, ok_e)], sigma[np.ix_(good, ok_e)])
                                  for s in sig_out.values()))"""),
('md', """* **All other spectra and energy points keep weight 1** exactly.
* **`'huber'`** leaves the mild intensity errors (ρ ≈ 3) a third of their weight; the strong faults
  get much less.
* **`'inflate'`** is stronger: weight 1/ρ², about 0.1 for the intensity errors.
* **`'hard'`** removes everything flagged, however mild.

## Step 4: refit with each method

The flagged spectra are also passed as `init_exclude`, so that SPA does not start from them.

A down-weighted spectrum still gets fractions. They are fitted to that spectrum alone, so its
weight does not matter for them; the weight only controls how much the spectrum shapes the
resolved spectra."""),
('code', """phase1 = {}
for meth in methods:
    t0 = time.perf_counter()
    phase1[meth] = fit(Dx, sig_out[meth], exclude=res['spectra'])
    report(f'Phase 1, {meth}', phase1[meth], time.perf_counter() - t0)
print('starting spectra chosen by SPA:', phase1['huber'].init_idx_)

compare({'contaminated, ordinary fit': (plain, 'C3'), 'Phase 1, huber': (phase1['huber'], 'C2')},
        'Down-weighting the outliers (Phase 1, huber)')

# error of the fractions per spectrum, relative to the clean fit
fig, ax = plt.subplots(figsize=(13, 3.2))
for label, mcr, col in [('ordinary fit', plain, 'C3'), ('huber', phase1['huber'], 'C2'),
                        ('inflate', phase1['inflate'], 'C1'), ('hard', phase1['hard'], 'C4')]:
    C, _ = ordered(mcr)
    ax.semilogy(T, np.sqrt(((C - C_clean)**2).mean(1)), lw=0.8, color=col, label=label)
for i in bad_spectra:
    ax.axvline(T[i], color='grey', lw=0.5, ls=':')
ax.set(xlabel='Temperature (°C)', ylabel='|C - C clean fit| (RMS)',
       title='Change of the fractions of every spectrum (dotted: bad spectra)')
ax.legend(fontsize=8, ncol=4); plt.tight_layout()"""),
('md', """* **All three methods bring the result back to the clean fit.** The remaining differences are a
  small fraction of the damage done by the outliers, and the resolved spectra no longer show the
  glitches or the distortions.
* **The fractions of the bad spectra themselves** (the peaks at the dotted lines) still differ
  from the clean fit: those spectra *are* different. Down-weighting stops them from distorting
  the others; it does not repair them.
* **The gentle default (`'huber'`) is usually enough.** `'hard'` makes sense only when you are sure
  the flagged data are useless.

## Step 5: check the fit afterwards

`residual_outliers(D, D_fit)` applies the same scores to the residuals of a fit. It uses the
model instead of the neighbours, so it does not depend on the time order and still works when
the data change quickly from one spectrum to the next.

The maps show the residuals divided by σ for the ordinary and the down-weighted fit."""),
('code', """with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    r_plain = residual_outliers(Dx, plain.D_opt_, sigma=sigma)
    r_rob = residual_outliers(Dx, phase1['huber'].D_opt_, sigma=sigma)
print('ordinary fit  : spectra', r_plain['spectra'], ' energies', r_plain['energies'])
print('down-weighted : spectra', r_rob['spectra'], ' energies', r_rob['energies'])
print('suspect energy points (down-weighted fit):', [f'{E[a]:.0f} eV' for a, b in r_rob['suspect_energies']])

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a, (label, mcr) in zip(ax, [('ordinary fit', plain), ('Phase 1, huber', phase1['huber'])]):
    Z = (Dx - mcr.D_opt_) / sigma
    im = a.pcolormesh(E, np.arange(n), np.abs(Z), cmap='magma', vmin=0, vmax=6,
                      shading='nearest', rasterized=True)         # the energy grid is not uniform
    a.set(xlabel='Energy (eV)', ylabel='Spectrum', title=f'|residual| / sigma, {label}')
plt.colorbar(im, ax=ax, shrink=0.8)"""),
('md', """* **The same faults are found in both fits.** They are still in the data, as thin lines in the
  residual maps (horizontal: bad spectra; vertical: glitches); in the down-weighted fit they no
  longer distort the result.
* **The bright bands in the EXAFS region**, strongest at high temperature (upper part of the
  maps), are the temperature effects (Debye-Waller damping, notebook 02) that 3 fixed spectra
  cannot describe. They look the same in both fits: down-weighting the outliers does not hide a
  model limitation.
* **A few energy points in these bands are reported as suspect, with a warning.** The misfit
  there changes smoothly with temperature, so it is reported, not down-weighted.

# Part D · Phase 2, in one call

With `robust='huber'` (or `'inflate'`, `'hard'`), `McrAR.fit` runs Phase 1 itself and adds an
iteration:

1. **Before the fit:** `neighbour_outliers`; what it finds is down-weighted and kept out of the
   starting estimates.
2. **Fit.**
3. **Check:** `residual_outliers` on the residuals (always with the *original* σ). It adds
   glitched energy points. Spectra are decided by the neighbour test, which compares each
   spectrum with its neighbours directly: a spectrum it found normal but the residuals did not is
   far more likely a model misfit than an outlier (e.g. the most extreme spectrum of a fit that has
   not fully converged).
4. **If the flags changed:** refit with the new weights, and go back to 3. At most `robust_iter`
   refits (default 3).

Every stage is a complete fit with fixed weights, and every refit starts **from the same point as
the first fit** (your C or Sᵀ, or `init` without the spectra flagged so far), not from the
previous solution. A distorted solution is a valid starting point for ALS: because of rotational
ambiguity (notebook 06) the refit would hardly move away from it and keep most of the distortion.
If nothing is flagged, the result is identical to an ordinary fit. Options for the detection go in `robust_kwargs`, e.g.
`{'runs': run_number}` for stacked experiments. The results are in `outliers_` (the final flags
and scores), `robust_sigma_` (the σ used) and `robust_history_` (what each stage flagged)."""),
('code', """t0 = time.perf_counter()
auto = fit(Dx, sigma, robust='huber')                      # prints a warning: the suspect energy points
dt = time.perf_counter() - t0
for h in auto.robust_history_:
    print(f"  {h['detector']:9s} detection: {h['spectra'].size} spectra, {h['energies'].size} energy points flagged")
print('found exactly the faults:', set(auto.outliers_['spectra']) == set(bad_spectra)
      and set(auto.outliers_['energies']) == set(bad_energies))
report('Phase 2, robust=huber', auto, dt)
print('largest difference to Phase 1 (huber):', np.abs(ordered(auto)[0] - ordered(phase1['huber'])[0]).max())"""),
('md', """* **One check was enough here.** The residuals showed the same items as the neighbour test, so no
  refit was needed, and the result equals Phase 1 with `'huber'`.
* **The warning** lists the same suspect energy points as in step 5; they are reported, not
  down-weighted.

## When the iteration matters

The neighbour test needs spectra in time order and smooth changes from one spectrum to the next.
When that does not hold (e.g. spectra from different samples, or very fast reactions), switch it
off with `robust_kwargs={'neighbours': False}`. Then only the residuals of the fits are used, and
the iteration does all the work: the first fit is an ordinary one, distorted by the outliers; its
residuals reveal them, and the refit (from SPA without the flagged spectra) undoes the
distortion. In this mode, give the fit enough iterations to converge: an unconverged fit leaves
its largest misfit at the most extreme spectra, which can then be mistaken for outliers.

Below, the same data with `robust_iter` = 0 to 3, i.e. stopped after each stage."""),
('code', """print(' refits   flagged spectra   flagged energies   all faults found   error vs clean fit')
stages = {}
for k in range(4):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)          # suspects: as above
        t0 = time.perf_counter()
        stages[k] = fit(Dx, sigma, robust='huber', robust_iter=k, robust_kwargs={'neighbours': False})
        dt = time.perf_counter() - t0
    o = stages[k].outliers_
    ns = 0 if o is None else o['spectra'].size
    ne = 0 if o is None else o['energies'].size
    found = o is not None and set(bad_spectra) <= set(o['spectra']) and set(bad_energies) <= set(o['energies'])
    print(f'{k:7d} {ns:17d} {ne:18d} {str(found):>18s} {errors(stages[k])[1]:20.4f}')
report('Phase 2, residuals only', stages[3], dt)
print('stages actually run with robust_iter=3:', [h['detector'] for h in stages[3].robust_history_])"""),
('md', """* **`robust_iter=0`** with the neighbour test off is an ordinary fit: nothing is checked yet.
* **After one refit** the residuals of the distorted first fit have already revealed the faults,
  and the result is close to the clean fit.
* **The next check** finds the same flags, so the iteration stops early: `robust_iter` is a
  maximum, not a fixed number.

## Fit quality without the outliers

`fit_report(..., outliers=mcr.outliers_)` leaves the flagged spectra and energy points out of
the overall fit quality (and out of the degrees of freedom), so a few bad spectra do not dominate
it. The per-spectrum values are still given for every spectrum."""),
('code', """rep_all = fit_report(auto.C_opt_, auto.ST_opt_, Dx, sigma=sigma)
rep = fit_report(auto.C_opt_, auto.ST_opt_, Dx, sigma=sigma, outliers=auto.outliers_)
print(f"reduced chi-square: all data {rep_all['reduced_chi_square']:.1f}, "
      f"without the flagged data {rep['reduced_chi_square']:.2f}")
print(f"lack of fit (%)   : all data {rep_all['lof']:.3f}, without the flagged data {rep['lof']:.3f}")
print('left out:', rep['excluded_samples'], rep['excluded_features'])"""),
('md', """# Part E · Outliers and a kinetic model

Hard-soft MCR (notebook 05) replaces the fractions at every iteration by the best-fitting
solution of a rate law, and gives rate constants. How much do outliers affect *them*, and what is
better: removing the outliers, or down-weighting them?

For a clear test we build an **isothermal** experiment from the three Cu reference spectra:
CuO → Cu₂O → Cu with first-order rate constants k₁ = 0.15 and k₂ = 0.06 per minute, 360 spectra
over 60 minutes, with the same noise as the TPR data. `FirstOrderKinetics` (notebook 05) is the
model.

The faults are those of Part A, but stronger and concentrated where they hurt most: 12 spectra
in the **first 20 minutes**, where the fractions change fastest and the rate constants are
determined (intensity 10 % too low, a wavy distortion, or a step), plus the three glitched energy
points.

Five fits, all with the measured σ:

| fit | what is done |
|---|---|
| clean data | the reference |
| contaminated | an ordinary hard-soft fit |
| outliers removed | the bad spectra and glitched energies deleted from `D` and σ, and the model rebuilt on the remaining times |
| `robust='huber'` | down-weighted, nothing removed; the per-spectrum weights are also used in the fit of the rate constants (`ConstraintKinetic.row_weights`) |
| `robust='hard'` | weight 10⁻⁶, i.e. practically removed, but without touching any array |"""),
('code', """from pymcr.constraints import ConstraintKinetic
from pymcr.kinetics import FirstOrderKinetics

nk = 360
tk = np.linspace(0, 60, nk)                                   # minutes
k_true = np.array([0.15, 0.06])
Ck_true = FirstOrderKinetics(tk, [(0, 1), (1, 2)])(k_true)
sig_k = sigma[:nk]                                            # the same noise level as before
Dk = Ck_true @ ds.references + sig_k * np.random.default_rng(3).standard_normal((nk, m))

rng_k = np.random.default_rng(1)
Dkx = Dk.copy()
bad_k = np.array([3, 6, 9, 14, 18, 22, 27, 31, 36, 44, 52, 61])    # first 20 minutes
for j, i in enumerate(bad_k):
    if j % 3 == 0:
        Dkx[i] *= 0.9                                         # intensity -10 %
    elif j % 3 == 1:
        Dkx[i] += 0.05 * np.sin(np.arange(m) / 6)             # wavy
    else:
        Dkx[i, m // 2:] += 0.05                               # step
Dkx[:, bad_energies] += 15 * sig_k[:, bad_energies] * rng_k.standard_normal((nk, 3))

def hard_soft(data, t, sig, **options):
    kin = ConstraintKinetic(FirstOrderKinetics(t, [(0, 1), (1, 2)]), [0.1, 0.1])   # A -> B -> C
    mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=400, tol_increase=None,   # hard-soft converges slowly
                tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
                c_constraints=[ConstraintNonneg(), ConstraintNorm(), kin],
                st_constraints=[ConstraintNonneg()])
    t0 = time.perf_counter()
    mcr.fit(data, init='spa', n_components=3, sigma=sig, **options)
    return mcr, kin, time.perf_counter() - t0

keep = np.setdiff1d(np.arange(nk), bad_k)                     # for the removal
keep_e = np.setdiff1d(np.arange(m), bad_energies)
kin_fits = {}
with warnings.catch_warnings():
    warnings.simplefilter('ignore', UserWarning)
    kin_fits['clean data'] = hard_soft(Dk, tk, sig_k)
    kin_fits['contaminated'] = hard_soft(Dkx, tk, sig_k)
    kin_fits['outliers removed'] = hard_soft(Dkx[np.ix_(keep, keep_e)], tk[keep], sig_k[np.ix_(keep, keep_e)])
    kin_fits["robust='huber'"] = hard_soft(Dkx, tk, sig_k, robust='huber')
    kin_fits["robust='hard'"] = hard_soft(Dkx, tk, sig_k, robust='hard')

k_clean = kin_fits['clean data'][1].params_
print(f"{'fit':18s} {'k1':>8s} {'k2':>8s}   {'error vs truth (%)':>19s}   {'error / params_std_':>20s}  spectra  time (s)")
for name, (mcr, kin, dt) in kin_fits.items():
    dev = (kin.params_ / k_true - 1) * 100
    in_std = (kin.params_ - k_true) / kin.params_std_
    print(f'{name:18s} {kin.params_[0]:8.4f} {kin.params_[1]:8.4f}   {dev[0]:+9.2f} {dev[1]:+9.2f}   '
          f'{in_std[0]:+9.1f} {in_std[1]:+9.1f}  {mcr.C_opt_.shape[0]:7d}  {dt:8.1f}')
print(f'{"true values":18s} {k_true[0]:8.4f} {k_true[1]:8.4f}')
print('flagged by robust:', kin_fits["robust='huber'"][0].outliers_['spectra'])"""),
('code', """fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={'width_ratios': [1.6, 1]})
early = tk <= 25
for k, species in enumerate(ds.species):
    ax[0].plot(tk[early], Ck_true[early, k], 'k--', lw=1, label='truth' if k == 0 else None)
    for name, col in [('contaminated', 'C3'), ("robust='huber'", 'C2')]:
        mcr = kin_fits[name][0]
        C = mcr.C_opt_[:, sim.order_like(mcr.ST_opt_, ds.references)]
        ax[0].plot(tk[early], C[early, k], color=col, lw=1, label=name if k == 0 else None)
for i in bad_k:
    ax[0].axvline(tk[i], color='grey', lw=0.5, ls=':')
ax[0].set(xlabel='Time (min)', ylabel='fraction', title='Fitted fractions, first 25 min (dotted: bad spectra)')
ax[0].legend(fontsize=8)

names = list(kin_fits)
x = np.arange(len(names))
for j, lab in enumerate(['k1', 'k2']):
    dev = [(kin_fits[nm][1].params_[j] / k_true[j] - 1) * 100 for nm in names]
    ax[1].bar(x + (j - 0.5) * 0.38, dev, 0.38, label=lab)
ax[1].axhline(0, color='k', lw=0.8)
ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=20, fontsize=8)
ax[1].set(ylabel='error vs truth (%)', title='Rate constants'); ax[1].legend()
plt.tight_layout()"""),
('md', """**What to look for:**

* **On clean data the rate constants are exact** (within 0.05 % of the truth).
* **The outliers bias them by several percent** (k₁ about +5 %, k₂ about −3 %). The rate law
  cannot follow individual bad spectra, so the fitted fractions (left) stay smooth even through
  the faults, but the outliers distort the resolved spectra, and the rate law is then fitted to
  slightly wrong fractions: k₁ comes out too fast. The model limits the damage; it does not
  remove it.
* **The reported uncertainty gives no warning.** The bias is about 25 times `params_std_`, the
  linearised standard error of the rate constants (notebook 05), which only describes the noise.
  A biased result with tight error bars is the typical signature of outliers.
* **Removing and down-weighting both restore the rate constants** to within about 0.1 % of the
  truth. `'hard'` gives the same result as removal; `'huber'` keeps a little of the bad spectra's
  weight and is slightly less exact here, still far closer than the ordinary fit.
* **Down-weighting is the simpler and safer route.** Removal meant deleting rows *and* columns
  of `D` and σ consistently, rebuilding the model on the remaining times (with several runs or a
  temperature program, every array has to be cut the same way), and the deleted spectra get no
  fractions. `robust=...` changes nothing in the data or the model: every spectrum keeps its
  place and its fractions, and the down-weighted spectra also get less weight in the fit of the
  rate constants (`ConstraintKinetic.row_weights`).
* **Hard-soft fits converge slowly.** With 100 iterations instead of 400, even the clean fit was
  still about 2 % off the true k₁ in this example. Check that the rate constants no longer change
  before comparing results.

# Part F · The safeguards

**Too few components.** A fit with only 2 components cannot describe Cu₂O. Its residuals are
large for a long stretch of the experiment and at the energies where Cu₂O differs. That is a
model problem, not a set of outliers, so `residual_outliers` reports it as suspect, with a
warning, and flags nothing:"""),
('code', """two = fit(D, sigma, n_components=2)
r_two = residual_outliers(D, two.D_opt_, sigma=sigma)      # prints a warning
print('flagged spectra :', r_two['spectra'], '  flagged energies:', r_two['energies'])
print('suspect energies:', [f'{E[a]:.0f}-{E[b - 1]:.0f} eV' if b - a > 1 else f'{E[a]:.0f} eV'
                            for a, b in r_two['suspect_energies']])"""),
('md', """Here the misfit at those energies changes smoothly with time (it follows the Cu₂O fraction), and
a glitch does not: its size changes randomly from spectrum to spectrum. Energy points whose
residual is correlated in time are therefore never flagged. Along the time axis, the deviation is
spread over hundreds of spectra, so no single spectrum stands out.

**A fast change over several spectra.** Here 6 consecutive spectra deviate (e.g. a short
temperature excursion or a fast reaction step). More than `max_block_spectra` (3) consecutive
deviating spectra are reported as suspect, not flagged:"""),
('code', """Db = D.copy()
Db[400:406] += 0.01 * np.linspace(0, 1, m)                # 6 consecutive spectra deviate (a different trend)
Db[400:406] *= 1 + 0.02 * np.sin(np.arange(6))[:, None]
r_b = neighbour_outliers(Db, sigma=sigma)                 # prints a warning
print('flagged spectra:', r_b['spectra'], '  suspect blocks:', r_b['suspect_spectra'])"""),
('md', """**Too many outliers.** `outlier_sigma` (and therefore `robust=...`) refuses to down-weight more than
5 % of the spectra or energy points (`max_fraction`). That many "outliers" usually means a problem
with the model or the data, which down-weighting would hide.

# Summary

All fits of this notebook. The errors are over the spectra without faults; "largest change" is
the largest difference of the resolved spectra from the clean fit."""),
('code', """print(f"{'fit':28s} {'error vs truth':>15s} {'vs clean fit':>13s} {'spectra: largest change':>24s} {'time (s)':>9s}")
for name, (e_true, e_clean, st, dt) in summary.items():
    print(f'{name:28s} {e_true:15.4f} {e_clean:13.4f} {st:24.4f} {dt:9.1f}')"""),
('md', """## Recipe

**Phase 2, in one call** (routine analyses):

```python
mcr.fit(D, init='spa', n_components=3, sigma=sigma, robust='huber',
        robust_kwargs={'runs': run_number})                 # neighbours=False if not in time order
print(mcr.outliers_['spectra'], mcr.outliers_['energies'])  # then look at them
report = fit_report(mcr.C_opt_, mcr.ST_opt_, D, sigma=sigma, outliers=mcr.outliers_)
```

**Phase 1, step by step** (new kinds of data, or to decide yourself):

```python
from pymcr.outliers import neighbour_outliers, residual_outliers, outlier_sigma

res = neighbour_outliers(D, runs=run_number, sigma=sigma)   # 1. find
print(res['spectra'], res['energies'], res['suspect_spectra'], res['suspect_energies'])  # 2. look
sig = outlier_sigma(res, sigma, method='huber')               # 3. down-weight (unchanged if nothing flagged)
mcr.fit(D, init='spa', n_components=3, sigma=sig, init_exclude=res['spectra'])   # 4. refit
check = residual_outliers(D, mcr.D_opt_, sigma=sigma)         # 5. check
```

**Limitations to keep in mind**

* **The neighbour test needs spectra in time order** and changes that are smooth from one spectrum
  to the next. Pass `runs=` when several experiments are stacked.
* **A genuine change confined to 1-3 spectra looks exactly like an outlier.** No method can tell
  them apart without more information: check what is flagged, and raise `min_ratio` or lower
  `max_block_spectra` if needed.
* **A glitch that is the same in every spectrum** is invisible to the neighbour test. It is also
  harmless to MCR, which absorbs it into the spectra (notebook 04 shows how to mask it).
* **`residual_outliers` is not a test for the number of components** (notebook 02); it only
  warns when the residuals look structured."""),
]
