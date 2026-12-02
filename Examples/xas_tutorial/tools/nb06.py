from common import SETUP, MCR_SETTINGS_NOTE

NAME = '06_ambiguity_and_mvr'
CELLS = [
('md', """# 06 · When is the answer unique? Rotational ambiguity

**In this notebook you will learn**

* what rotational ambiguity is, and why the fit quality cannot reveal it;
* how to see it, by fitting from several starting points;
* how to measure it, with MCR-BANDS (`mcr_bands`);
* how to reduce it: with minimum-volume regularisation (`mvr=`), and with chemical knowledge.

## The idea, in plain terms

Suppose Cu₂O were never present on its own. A spectrum that is "70 % Cu₂O + 30 % CuO" could then
be explained in two ways:
* by the true Cu₂O spectrum, at the true fraction;
* by a slightly different "Cu₂O" spectrum that already contains some CuO, at a different fraction.

**Both reproduce the data equally well.** Mathematically, for any invertible matrix T,

  C Sᵀ = (C T)(T⁻¹ Sᵀ)

so C·T and T⁻¹·Sᵀ fit the data exactly as well. Only the constraints rule some of these
alternatives out. Whatever freedom is left is the **rotational ambiguity**."""),
('code', SETUP + """

from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm, ConstraintEqual
from pymcr.ambiguity import mcr_bands
from pymcr.metrics import lof

ds = sim.simulate(temperature_effects=False, glitch=False)   # ideal data
D, T = ds.D, ds.temperature
ST0 = D[[0, np.argmin(abs(T - 248)), -1]]

def fit(ST, mvr=None, c_constraints=None):
    \"\"\"MCR (NNLS, 300 iterations) from starting spectra ST; optional MVR and C constraints.\"\"\"
    m = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
              tol_n_increase=None, tol_n_above_min=None, tol_err_change=None, mvr=mvr,
              c_constraints=c_constraints or [ConstraintNonneg(), ConstraintNorm()],
              st_constraints=[ConstraintNonneg()])
    m.fit(D, ST=ST)
    return m"""),
('md', MCR_SETTINGS_NOTE + """

## 1. Seeing it: same data, different starting points

We start MCR five times from slightly different spectra (random changes of about 30 %). The lack
of fit (LOF) of each result is printed in the legend."""),
('code', """rng = np.random.default_rng(1)
starts = [np.abs(ST0 + 0.3 * ST0.std() * rng.standard_normal(ST0.shape)) for _ in range(5)]

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
sols = []
for i, st in enumerate(starts):
    m = fit(st)
    o = sim.order_like(m.ST_opt_, ds.references)     # which component is which species
    sols.append(m.C_opt_[:, o])
    ax[0].plot(T, m.C_opt_[:, o[1]], lw=1, label=f'start {i}: LOF {lof(m.C_opt_, m.ST_opt_, D, m.D_opt_):.4f} %')
    ax[1].plot(ds.energy, m.ST_opt_[o[1]], lw=1)
ax[0].plot(T, ds.C_true[:, 1], 'k', lw=3, alpha=0.3, label='truth')
ax[1].plot(ds.energy, ds.references[1], 'k', lw=3, alpha=0.3)
ax[0].set(xlabel='Temperature (°C)', title='Cu₂O fraction'); ax[0].legend(fontsize=7)
ax[1].set(xlim=(8960, 9060), xlabel='Energy (eV)', title='Cu₂O spectrum')
plt.tight_layout()
sols = np.array(sols)
print('largest difference of the fractions between runs (from their mean):',
      np.abs(sols - sols.mean(0)).max().round(3))"""),
('md', """**What to look for:**

* **Every run fits equally well** (the same LOF in the legend), yet the Cu₂O profiles differ.
* **All of them are clearly wrong.** They put 17–30 % "Cu₂O" in the sample at 30 °C, before the reaction has even started, and the "Cu₂O spectrum" they find is really a mixture of species.

The data alone cannot exclude this, but chemical knowledge can: there is no Cu₂O before the
reaction starts. That is exactly what the equality constraints in section 3b add.

## 2. Measuring it: MCR-BANDS

Rather than trying random starts, `mcr_bands` searches systematically for the **most extreme
solutions that still fit equally well** and obey non-negativity (and closure, if requested).

It reports, for each component, the range of its **signal contribution**: the share of the total
signal that the component carries. The share is `scf` in the output, from "signal contribution
function".
* **A narrow range** (min ≈ max): that component is well determined.
* **A wide range:** it is ambiguous.

It also returns **bands**: the lowest and highest possible value of every profile."""),
('code', """m = fit(ST0)
o = sim.order_like(m.ST_opt_, ds.references)
t0 = time.perf_counter()
bands = mcr_bands(m.C_opt_, m.ST_opt_, closure=True)     # enforce non-negativity and closure
print(f'mcr_bands took {time.perf_counter() - t0:.1f} s')
for j, sp in zip(o, sim.SPECIES):
    print(f"{sp:5s} signal share {bands['scf'][j]:.3f}   possible range {bands['scf_min'][j]:.3f} - {bands['scf_max'][j]:.3f}")

fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
for a, j, sp in zip(ax, o, sim.SPECIES):
    a.fill_between(T, bands['C_lo'][:, j], bands['C_hi'][:, j], color=sim.COLORS[sp], alpha=0.25,
                   label='all equally good solutions')
    a.plot(T, ds.C_true[:, sim.SPECIES.index(sp)], 'k', lw=1, label='truth')
    a.set(title=sp, xlabel='Temperature (°C)'); a.legend(fontsize=8)
plt.tight_layout()"""),
('md', """**What to look for:** with only non-negativity and closure, the bands are wide, especially for
Cu₂O. The truth lies inside them, but so do many other answers.

`mcr_bands` only knows about non-negativity and closure. If your fit used more constraints
(equality, unimodality, kinetics), the true range is narrower than these bands. Read them as an
upper limit.

## 3a. Reducing it with minimum-volume regularisation (MVR)

Among all equally good solutions, MVR prefers the one whose spectra are **most similar to each
other**. Geometrically, the spectra span the smallest "volume". `McrAR(mvr=...)` adds a small
penalty for volume to the fit:

* **`mvr` sets the strength of the penalty,** relative to the fit error. Typical values are 0.1–1.
* **MVR needs closure** (`ConstraintNorm`). Otherwise the spectra could simply shrink while the concentrations grow."""),
('code', """for mvr in (None, 0.1):
    sols = []
    for st in starts:
        mm = fit(st, mvr=mvr)
        sols.append(mm.C_opt_[:, sim.order_like(mm.ST_opt_, ds.references)])
    sols = np.array(sols)
    print(f'mvr={str(mvr):5s} difference between runs {np.abs(sols - sols.mean(0)).max():.3f}   '
          f'largest error vs the truth {np.abs(sols - ds.C_true).max():.3f}')"""),
('md', """**What to look for:** with MVR, all five runs give almost the same answer, so the result is
**reproducible**. Yet it is still far from the truth.

Unique does not mean correct. The minimum-volume solution is the true one only when the data
contain nearly pure spectra of every species. Here Cu₂O never exceeds about 43 %, so the true
spectra are further apart than the minimum-volume ones. Use MVR to get a reproducible, well-defined
answer, and check it against the bands and your chemical knowledge.

## 3b. Reducing it with knowledge

Constraints that encode real knowledge narrow the range of possible answers:"""),
('code', """known = np.full((len(T), 3), np.nan); known[T < 150] = [1, 0, 0]; known[T > 320] = [0, 0, 1]
cons = [ConstraintNonneg(), ConstraintEqual(known), ConstraintNorm()]
sols = []
for st in starts:
    mm = fit(st, c_constraints=cons)
    sols.append(mm.C_opt_[:, sim.order_like(mm.ST_opt_, ds.references)])
sols = np.array(sols)
print(f'equality constraints:               difference between runs {np.abs(sols - sols.mean(0)).max():.3f}   '
      f'largest error {np.abs(sols - ds.C_true).max():.3f}')

# + the Cu2O reference spectrum (valid here: ideal data, no temperature effects)
st_known = np.full(ds.references.shape, np.nan); st_known[1] = ds.references[1]
sols = []
for st in starts:
    st = st[sim.order_like(st, ds.references)]          # put the starting spectra in species order
    mm = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
               tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
               c_constraints=cons, st_constraints=[ConstraintNonneg(), ConstraintEqual(st_known)])
    mm.fit(D, ST=st)
    sols.append(mm.C_opt_)
sols = np.array(sols)
print(f'equality + Cu2O reference spectrum: difference between runs {np.abs(sols - sols.mean(0)).max():.3f}   '
      f'largest error {np.abs(sols - ds.C_true).max():.3f}')"""),
('md', """* **Equality constraints** fix CuO and Cu and reduce the error, but some freedom in the Cu₂O profile remains.
* **A valid reference for the intermediate** removes almost all of it: every run gives the true answer.

When no valid reference exists, a kinetic model (notebook 05) plays the same role.

## Key points

* **Rotational ambiguity:** different solutions fit the data equally well. The fit quality cannot detect it, so always check.
* **Diagnose it** by fitting from several starting points, and **measure it** with `mcr_bands`, which gives an upper limit when you use extra constraints.
* **MVR** (`mvr=0.1`) makes results reproducible, but can be biased when no species is nearly pure.
* **The real cure is information:** pure regions (equality constraints), valid reference spectra, or a kinetic model."""),
]
