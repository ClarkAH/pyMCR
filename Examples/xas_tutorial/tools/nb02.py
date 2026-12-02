from common import SETUP

NAME = '02_components_and_initialisation'
CELLS = [
('md', """# 02 · How many species, and where to start?

Before running MCR you must decide two things:

1. **How many components** (species) *k* to look for.
2. **A starting guess** for the spectra or concentrations.

**In this notebook you will learn** to use:

| question | tool |
|---|---|
| how many independent signals are in the data? | `svd` (scree plot), `rank_statistics` (statistical tests) |
| when does each species appear and disappear? | `efa` (evolving factor analysis) |
| does a reference spectrum fit the data? | `target_transform` (target testing) |
| a starting guess without manual picking | `McrAR.fit(init='simplisma' / 'spa' / 'efa', n_components=k)` |

All of these rely on a mathematical tool called the **singular value decomposition (SVD)**.
It splits the data into independent "directions" of variation, ordered by importance. The size of
each is its **singular value**. Real chemical changes give a few large singular values; pure noise
gives many small ones of similar size."""),
('code', SETUP + """

from pymcr.simplisma import svd, simplisma
from pymcr.factor import rank_statistics, efa, target_transform
from pymcr.noise import separable_sigma
from pymcr.spa import spa
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm

ideal = sim.simulate(temperature_effects=False, glitch=False)   # exactly 3 species + noise
real = sim.simulate()                                            # + temperature effects and glitch
D, T = ideal.D, ideal.temperature"""),
('md', """## The scree plot

Plot the singular values from largest to smallest (a "scree plot", named after the rubble at
the foot of a cliff). Look for the point where the curve drops to a flat floor: that floor is the
noise, and the values above it are signals."""),
('code', """# the 10 largest singular values; spectra='rows': one spectrum per row of D (the default)
sv_ideal, _ = svd.svd(ideal.D, 10, plot=False, spectra='rows')
sv_real, _ = svd.svd(real.D, 10, plot=False, spectra='rows')
plt.figure(figsize=(6, 3.8))
plt.semilogy(range(1, 11), sv_ideal, 'o-', label='ideal data')
plt.semilogy(range(1, 11), sv_real, 's--', label='realistic data')
plt.xlabel('component number'); plt.ylabel('singular value'); plt.legend()
plt.tight_layout()"""),
('md', """**What to look for:** for the ideal data, the values level off after component 3. That
matches three species. For the realistic data the drop is less clear: components 4 and 5 are
small, but above the noise floor. We will see why below.

## Statistical tests

Judging a scree plot by eye is subjective. `rank_statistics` applies two classical tests from
Malinowski's factor analysis:

* **IND** (indicator function): its minimum suggests the number of components.
* **F-test:** counts how many components are statistically significant compared with the noise.

These tests assume that **all data points have the same noise level**. Ours do not: the noise
depends on energy (notebook 00). So we first divide the data by a noise estimate. Use a *smooth*
estimate here, such as the separable model from `separable_sigma` (explained in notebook 04).
Dividing by the raw per-point estimate multiplies each point by a slightly wrong number (±20 %).
That adds far more "noise" than the data contain and spoils the test, as the last line shows."""),
('code', """sig_smooth, _ = separable_sigma(ideal.sigma)      # smooth noise model of the ideal data
for label, data, scale in [('ideal, scaled by smooth sigma', ideal.D, sig_smooth),
                           ('ideal, not scaled', ideal.D, 1.0),
                           ('realistic, scaled by smooth sigma', real.D, separable_sigma(real.sigma)[0]),
                           ('ideal, scaled by RAW sigma (wrong)', ideal.D, ideal.sigma)]:
    rs = rank_statistics(data / scale)
    print(f"{label:38s} F-test: {rs['n_f']}   IND minimum: {rs['n_ind']}")"""),
('md', """* **Ideal data:** both tests find the 3 species.
* **Realistic data:** they find 5. The two extra "components" are real but small signals, not species:
  - the glitch artefact, which changes slightly from spectrum to spectrum;
  - the changes of the spectra with temperature.

**Rank tests count independent signals, not chemical species.** In practice, try *k* = 3, 4, …
and judge which result makes chemical sense (notebook 08).

## Evolving factor analysis (EFA): when does each species exist?

EFA repeats the SVD on a growing set of spectra:
* **forward:** spectra 1…i, for increasing i;
* **backward:** spectra i…N, for decreasing i.

When a new species appears in the forward direction, a new singular value rises above the noise
level (dotted line). In the backward direction, the same happens when a species disappears, read
from the end. This gives the temperature window in which each species is present, without any
MCR fit."""),
('code', """res = efa(D / sig_smooth, 3)                      # 3 components, data scaled by the noise
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].semilogy(T, res['forward']); ax[0].set(title='forward: species appearing', xlabel='Temperature (°C)')
ax[1].semilogy(T, res['backward']); ax[1].set(title='backward: species disappearing (read from the right)', xlabel='Temperature (°C)')
for a in ax: a.axhline(res['threshold'], color='k', ls=':'); a.set_ylabel('singular value')
plt.tight_layout()
for j in range(3):
    p = res['present'][:, j]
    print(f'component {j}: present from {T[p].min():.0f} to {T[p].max():.0f} C')"""),
('md', """**What to look for:** in the forward plot, the second and third curves rise out of the noise
at about 160 °C and 220 °C, when Cu₂O and Cu appear. The windows printed below the plot can be
used for equality constraints (notebook 03). Treat their edges as approximate: species present
at only a few % stay below the threshold.

## Target testing: do the reference spectra fit the data?

Suppose you have reference spectra, measured on pure compounds. Do they belong in this dataset?
`target_transform` asks: can this reference be written as a combination of the main *k*
components of the data? It returns **SPOIL**, which compares the misfit with what noise alone
would cause. Malinowski's guide:

* below 3: acceptable;
* 3–6: moderately acceptable;
* above 6: the reference does not belong."""),
('code', """for name, d in (('ideal', ideal), ('realistic', real)):
    s = separable_sigma(d.sigma)[0]
    tt = target_transform(d.D / s, 3, d.references / s.mean(axis=0))   # scale both by the noise
    print(f"{name:10s} SPOIL  " + "  ".join(f'{sp}: {v:6.1f}' for sp, v in zip(sim.SPECIES, tt['spoil'])))"""),
('md', """* **Ideal data:** all three references pass easily.
* **Realistic data:** they fail, Cu foil most clearly. The references were "measured" at 25 °C, but metallic Cu only exists here above about 250 °C, where its EXAFS is strongly damped (notebook 00).

Target testing therefore also warns you **not** to fix a reference spectrum in MCR when it was
measured under different conditions.

## Automatic starting guesses

Instead of picking spectra by hand, McrAR can choose a start itself. Pass `init=` and the number
of components:

| `init=` | how it chooses | good to know |
|---|---|---|
| `'simplisma'` | the "purest" spectra: those most different from the average, relative to a noise level (`simplisma_noise`, in % of the largest mean value) | classic method; needs non-negative data |
| `'spa'` | successive projections: first the most extreme spectrum, then the spectrum least explained by those already chosen, and so on | robust with noisy data and weak components; the order of the components is arbitrary |
| `'efa'` | concentration windows from EFA, as an initial C | uses the order of the spectra (time / temperature) |

The indices of the chosen spectra are stored in `init_idx_`. The starting guess is also passed
through the constraints before the first iteration."""),
('code', """def new_mcr():
    # the "better set-up" from notebook 01
    return McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=200,
                 c_constraints=[ConstraintNonneg(), ConstraintNorm()],
                 st_constraints=[ConstraintNonneg()])

fig, axes = plt.subplots(3, 2, figsize=(12, 10))
for row, init in enumerate(['simplisma', 'spa', 'efa']):
    m = new_mcr()
    t0 = time.perf_counter()
    m.fit(D, init=init, n_components=3)          # no ST= or C= needed
    dt = time.perf_counter() - t0
    err = sim.plot_vs_truth(ideal, m.C_opt_, m.ST_opt_, f"init='{init}'", axes=axes[row])
    chosen = '' if m.init_idx_ is None else f"started from the spectra at {np.round(T[m.init_idx_]).astype(int)} C"
    print(f"{init:9s} {dt:4.1f} s   largest error per species {err.round(3)}   {chosen}")"""),
('md', """**What to look for:** all three methods end at nearly the same result, and it is the same as
with the hand-picked start in notebook 01. They differ in their starting points, not in the final
answer. That answer still has the Cu₂O problem, which no choice of start can fix.

The selection functions can also be called on their own, e.g. to see what they would choose:"""),
('code', """idx = spa(D, 3)                          # D with one spectrum per row
print('SPA would start from the spectra at', np.round(T[idx]), 'C')

# simplisma.pure expects the data transposed (one spectrum per COLUMN):
S, C_u, C_c, LOF = simplisma.pure(D.T, 3, 5.0, True, plot=False, verbose=False)
print('SIMPLISMA with a sum-to-one fit: worst lack of fit of a single spectrum %.2f %%' % LOF.max())"""),
('md', """## Key points

* **The number of components:** the scree plot and `rank_statistics` (on noise-scaled data) suggest it, but they count *signals*, not species. Decide with chemical judgement.
* **EFA** shows *when* species are present. This is useful for constraints.
* **Target testing** (SPOIL) checks whether a reference spectrum is consistent with the data.
* **`init='spa'`** is a robust automatic start. The start matters less than the constraints (next notebook).

**For your own data:** run `rank_statistics(D / separable_sigma(sigma)[0])` and `efa(...)`
first, then fit with `init='spa', n_components=k` for a few values of *k*."""),
]
