from common import SETUP

NAME = '07_large_datasets'
CELLS = [
('md', """# 07 · Very large datasets

**In this notebook you will learn**

* why speed matters for QEXAFS data;
* how much faster pyMCR's solver is than solving one spectrum at a time, and that it gives the same answer;
* what a complete fit of ~18,000 spectra costs;
* practical tips for large datasets.

## Why speed matters

QEXAFS can record several spectra per second, so one experiment easily gives tens of thousands of
spectra. Every MCR iteration solves one small non-negative least-squares problem **per spectrum**
(the C step) and one **per energy point** (the Sᵀ step). Hundreds of iterations therefore mean
millions of small problems.

pyMCR solves **all spectra at once**. The problems share the same matrix (the current spectra),
so the expensive part is computed only once, and the rest is done for all spectra together. The
answer is **exactly** the same as solving them one at a time with SciPy's standard `nnls`.

Here: the same experiment recorded at 4 spectra per second, about 17,800 spectra."""),
('code', SETUP + """

from scipy.optimize import nnls                       # SciPy's one-problem-at-a-time solver
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm
from pymcr.noise import separable_sigma

t0 = time.perf_counter()
big = sim.simulate(dt=0.25, temperature_effects=False, glitch=False)   # one spectrum every 0.25 s
print(f'{big.D.shape[0]} spectra x {big.D.shape[1]} energies, simulated in {time.perf_counter() - t0:.0f} s')
D = big.D"""),
('md', """## One C step: pyMCR vs one-at-a-time

We time one C step, i.e. the fractions for all spectra given the three spectra. SciPy is timed on
the first 2000 spectra and scaled up, to save time. The largest difference between the two
answers shows that they agree."""),
('code', """S = big.references
A, B = S.T, D.T                                   # solve A x = b for every spectrum b (columns of B)

t0 = time.perf_counter(); r = NNLS(); r.fit(A, B); t_batch = time.perf_counter() - t0
sub = slice(0, 2000)
t0 = time.perf_counter(); X_ref = np.array([nnls(A, b)[0] for b in B[:, sub].T]).T
t_loop = (time.perf_counter() - t0) * B.shape[1] / 2000
print(f'C step, {B.shape[1]} spectra: SciPy one-at-a-time ~{t_loop:.2f} s, pyMCR {t_batch:.3f} s '
      f'({t_loop / t_batch:.0f}x faster); largest difference {np.abs(r.X_[:, sub] - X_ref).max():.1e}')

# The same with an uncertainty for every point (notebook 04)
W = (1 / big.sigma**2).T                          # weights = 1 / sigma^2
t0 = time.perf_counter(); r.fit(A, B, weights=W); t_w = time.perf_counter() - t0
t0 = time.perf_counter()
X_ref = np.array([nnls(A * np.sqrt(w)[:, None], b * np.sqrt(w))[0]
                  for b, w in zip(B[:, sub].T, W[:, sub].T)]).T
t_wloop = (time.perf_counter() - t0) * B.shape[1] / 2000
print(f'weighted, sigma per point: SciPy ~{t_wloop:.2f} s, pyMCR {t_w:.3f} s '
      f'({t_wloop / t_w:.0f}x faster); largest difference {np.abs(r.X_[:, sub] - X_ref).max():.1e}')"""),
('md', """**What to look for:** the differences are at the level of rounding errors (around 1e-13 or
smaller), so the answers are identical in practice. The exact speed-up depends on the
computer and on the size of the problem.

## Complete fits

100 iterations, starting automatically (`init='spa'`), without weighting, with the separable noise
model, and with the full per-point σ:"""),
('code', """def run(sigma=None, n_iter=100):
    m = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=n_iter, tol_increase=None,
              tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
              c_constraints=[ConstraintNonneg(), ConstraintNorm()],
              st_constraints=[ConstraintNonneg()])
    t0 = time.perf_counter(); m.fit(D, init='spa', n_components=3, sigma=sigma)
    return m, time.perf_counter() - t0

sig_sep, _ = separable_sigma(big.sigma)
for name, s in [('no weighting', None), ('separable sigma', sig_sep), ('per-point sigma', big.sigma)]:
    m, dt = run(s)
    o = sim.order_like(m.ST_opt_, big.references)
    print(f'{name:16s} {dt:6.1f} s  ({dt / m.n_iter:.2f} s per iteration)   '
          f'largest error per species {np.abs(m.C_opt_[:, o] - big.C_true).max(0).round(3)}')"""),
('md', """A complete fit of ~18,000 spectra takes about half a minute without weighting or with a separable σ, and about twice as long with a per-point σ. The errors are those of
unconstrained MCR (the Cu₂O ambiguity, notebook 06), not of the solver: add the constraints from
notebook 03 for real analyses.

## Tips for large datasets

* **Use `NNLS`** for both regressions. It is exact, and with pyMCR's batched solver it is fast.
* **Prefer a separable σ** (`separable_sigma`) when its `weight_efficiency` is close to 1. It is the fastest weighted option, and often the most precise (notebook 04).
* **Up to 8 components** are solved fully in a batch. With more, pyMCR falls back to a slower loop; the answer is still exact.
* **Work in two stages:** explore on averaged spectra first (e.g. 5-s averages, `dt=5`), then fit the full dataset starting from that result (`fit(D, ST=previous.ST_opt_)`). This saves a lot of time.
* **Approximate solvers** (e.g. HALS, used in some NMF software) are faster per step, but they never fully solve each step. On strongly overlapping XAS spectra this biases the result, which is why pyMCR uses the exact solver."""),
]
