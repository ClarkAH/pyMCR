from common import SETUP, MCR_SETTINGS_NOTE

NAME = '03_constraints'
CELLS = [
('md', """# 03 · Adding chemical knowledge: constraints

Notebook 01 ended with a problem: the data alone allow many answers (rotational ambiguity).
**Constraints** narrow them down by adding what we know about the chemistry.

**In this notebook you will learn**

* which constraints pyMCR offers, and when to use each;
* how to tell MCR which parts of the experiment are pure ("equality constraints");
* why the order of constraints matters;
* how to fix a known reference spectrum, and when *not* to.

| constraint | acts on | what it says | XAS example |
|---|---|---|---|
| `ConstraintNonneg` | C, Sᵀ | no negative values | fractions and absorption are ≥ 0 |
| `ConstraintNorm` | C | each row sums to 1 (closure) | fractions of all Cu species add up to 1 |
| `ConstraintEqual` | C or Sᵀ | some values are known | "pure CuO below 150 °C"; a known spectrum |
| `ConstraintUnimodal` | C | a profile has a single maximum | an intermediate first rises, then falls |
| `c_fix` / `st_fix` (in `fit`) | C or Sᵀ | keep whole components at their starting values | a trusted reference spectrum |
| `ConstraintKinetic` | C | profiles follow a rate law | notebook 05 |

pyMCR applies the constraints **in the order of the list** after every least-squares step, so
the **last** one in the list is always satisfied exactly. They are also applied to the starting
guess, so every iteration satisfies them."""),
('code', SETUP + """

from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import (ConstraintNonneg, ConstraintNorm, ConstraintEqual,
                               ConstraintUnimodal)

ds = sim.simulate(temperature_effects=False, glitch=False)    # ideal data
D, T = ds.D, ds.temperature
ST0 = D[[0, np.argmin(abs(T - 248)), -1]]      # starting spectra: CuO-like, mixture, Cu-like
                                               # (this order fixes the component order: 0=CuO, 1=Cu2O, 2=Cu)

def fit(c_constraints, st_constraints=None, **kw):
    \"\"\"Run MCR-ALS with the given constraints for exactly 300 iterations.\"\"\"
    m = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
              tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
              c_constraints=c_constraints,
              st_constraints=st_constraints or [ConstraintNonneg()])
    m.fit(D, **kw)
    return m

base = fit([ConstraintNonneg(), ConstraintNorm()], ST=ST0)
print('non-negativity + closure: largest error per species',
      sim.plot_vs_truth(ds, base.C_opt_, base.ST_opt_, 'baseline').round(3))"""),
('md', MCR_SETTINGS_NOTE + """

This is the starting point from notebook 01: good for CuO and Cu, uncertain for Cu₂O.

## Equality constraints: "we know these values"

We know two things about this experiment without any analysis:

* **Below 150 °C nothing has happened yet**, so the sample is pure CuO: the fractions are [1, 0, 0].
* **Above 320 °C the reduction is complete**, so the sample is pure Cu: [0, 0, 1].

`ConstraintEqual` takes a table with the **same shape as C** (one row per spectrum, one column
per species). Each cell either holds a **known value**, or **`NaN`** ("not a number"), which means
"unknown, let MCR decide". We start with a table that is entirely `NaN` and fill in what we know.

Choose such windows **conservatively**. A window that reaches into the reaction forces small but
real amounts of other species to zero and distorts the result. Notebook 08 shows how to detect
this."""),
('code', """known = np.full((len(T), 3), np.nan)   # 889 x 3 table, all "unknown"
known[T < 150] = [1, 0, 0]              # spectra below 150 C: pure CuO
known[T > 320] = [0, 0, 1]              # spectra above 320 C: pure Cu
print(f'{np.isfinite(known).all(1).sum()} of {len(T)} spectra have known composition')

eq = fit([ConstraintNonneg(), ConstraintEqual(known), ConstraintNorm()], ST=ST0)
print('+ equality: largest error per species',
      sim.plot_vs_truth(ds, eq.C_opt_, eq.ST_opt_, '+ equality').round(3))"""),
('md', """**What to look for:** the CuO and Cu spectra now match the truth almost exactly, because the
pure regions show them directly. The Cu₂O profile is still uncertain where all three species
coexist: Cu₂O is never pure, so no window shows its spectrum.

Equality constraints can also say only that a species is **absent**, leaving the others free,
e.g. `known[T < 150, 1] = 0` (no Cu₂O below 150 °C).

## Unimodality: an intermediate rises, then falls

An intermediate in a sequence A → B → C is first formed and then consumed, so its profile has a
single maximum. `ConstraintUnimodal(components=[1])` enforces this for component 1 (Cu₂O) only.
Each time, it replaces the profile by the closest single-maximum curve."""),
('code', """uni = fit([ConstraintNonneg(), ConstraintUnimodal(components=[1]),
           ConstraintEqual(known), ConstraintNorm()], ST=ST0)
print('+ unimodal: largest error per species',
      sim.plot_vs_truth(ds, uni.C_opt_, uni.ST_opt_, '+ unimodal').round(3))"""),
('md', """**What to look for:** almost no change, because the profile already had a single maximum.
Unimodality matters for noisier data, or when an unconstrained profile develops a second,
unphysical bump. It costs nothing to include when it is chemically justified.

## The order of constraints matters

Closure divides every row of C by its sum. A constraint applied *after* closure can change the
values again, so the rows may no longer sum to 1. **Put the constraint that must hold exactly
last**, usually closure:"""),
('code', """for order, cons in [('unimodal, then closure', [ConstraintNonneg(), ConstraintUnimodal(components=[1]), ConstraintNorm()]),
                    ('closure, then unimodal', [ConstraintNonneg(), ConstraintNorm(), ConstraintUnimodal(components=[1])])]:
    m = fit(cons, ST=ST0)
    print(f'{order:24s} largest deviation of a row sum from 1: {np.abs(m.C_opt_.sum(1) - 1).max():.1e}')"""),
('md', """With closure last, the rows sum to 1 to machine precision (about 1e-16). With closure first,
they do not.

## Fixing a known spectrum

If you trust a reference spectrum (e.g. a reference compound measured under the *same*
conditions), you can impose it. This removes most of the remaining ambiguity. There are two
equivalent ways:

* **`ConstraintEqual` on Sᵀ:** a table shaped like Sᵀ (3 × 333), with the known row filled in and the other rows `NaN`.
* **`st_fix=[1]` in `fit`:** keep component 1 of the *starting* spectra unchanged throughout.

**Caution:** only do this when the reference really matches the in-situ species. Notebook 02
showed that 25 °C references do *not* match the hot, realistic data. Here we use the ideal data,
where they do."""),
('code', """st_known = np.full(ds.references.shape, np.nan)   # 3 x 333 table, all unknown
st_known[1] = ds.references[1]                     # row 1 (Cu2O) is known
ref = fit([ConstraintNonneg(), ConstraintEqual(known), ConstraintNorm()], ST=ST0,
          st_constraints=[ConstraintNonneg(), ConstraintEqual(st_known)])
print('+ Cu2O reference: largest error per species',
      sim.plot_vs_truth(ds, ref.C_opt_, ref.ST_opt_, '+ known Cu2O spectrum').round(3))

# The same with st_fix: put the reference into the starting spectra and keep it fixed
ST0_ref = ST0.copy(); ST0_ref[1] = ds.references[1]
fx = fit([ConstraintNonneg(), ConstraintEqual(known), ConstraintNorm()], ST=ST0_ref, st_fix=[1])
print('st_fix gives the same result:', np.allclose(fx.C_opt_, ref.C_opt_, atol=1e-6))"""),
('md', """**What to look for:** with one valid reference spectrum, all three profiles match the truth
within about 0.004.

## Constraints hold from the very first iteration

pyMCR also applies the constraints to the **starting guess**, so every result it records obeys
them, even after a single iteration. Here we start from a deliberately bad C (negative values,
rows not summing to 1):"""),
('code', """bad_C = np.random.default_rng(0).normal(0.3, 0.5, (len(T), 3))   # random, with negative values
bad_C[:, 0] = np.abs(bad_C[:, 0]) + 0.1    # (a row with only negative values would become all zeros,
                                           #  and an all-zero row cannot be scaled to sum to 1)
m = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=1,
          c_constraints=[ConstraintNonneg(), ConstraintNorm()],
          st_constraints=[ConstraintNonneg()])
m.fit(D, C=bad_C)
print('after 1 iteration:  smallest C value', m.C_opt_.min(),
      '  largest |row sum - 1|', np.abs(m.C_opt_.sum(1) - 1).max(),
      '  smallest spectrum value', m.ST_opt_.min().round(4))"""),
('md', """## Key points

* Constraints turn chemical knowledge into rules the solution must obey. They are the main tool against rotational ambiguity.
* **Equality constraints** (a table of known values, `NaN` = unknown) are very effective when parts of the experiment are pure. Choose the windows conservatively.
* **Unimodality** suits intermediates.
* **Order matters:** the last constraint in the list holds exactly, so put closure last.
* **A valid reference spectrum** removes most of the remaining ambiguity. An *invalid* one (wrong temperature or conditions) biases the result.

**For your own data:** start with `[ConstraintNonneg(), ConstraintEqual(known), ConstraintNorm()]`
for C, with windows taken from the experiment or from EFA (notebook 02)."""),
]
