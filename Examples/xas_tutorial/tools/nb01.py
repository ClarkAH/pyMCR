from common import SETUP

NAME = '01_mcr_basics'
CELLS = [
('md', r"""# 01 · MCR-ALS basics

**In this notebook you will learn**

* how MCR-ALS finds concentrations and spectra from the data alone;
* how to run it with pyMCR, and which settings matter most;
* how to check whether a fit is good (fit-quality metrics);
* why a good fit is still not proof of a correct answer.

## The idea

Notebook 00 showed that the data obey **D = C Sᵀ** (+ noise):

| matrix | shape here | meaning |
|---|---|---|
| **D** | 889 spectra × 333 energies | what we measured |
| **C** | 889 spectra × 3 species | fraction of each species in each spectrum (unknown) |
| **Sᵀ** | 3 species × 333 energies | spectrum of each pure species (unknown) |

MCR-ALS ("multivariate curve resolution by alternating least squares") finds C and Sᵀ by
improving a guess, one half at a time:

1. **Start** with a guess of the spectra Sᵀ.
2. **C step:** with Sᵀ fixed, find the C that best reproduces D. This is a *least-squares* fit: it minimises the sum of squared differences between D and C Sᵀ.
3. **Sᵀ step:** with that C fixed, find the Sᵀ that best reproduces D.
4. After each step, apply **constraints**: rules that physically sensible results must obey, e.g. no negative concentrations.
5. **Repeat** steps 2–4 until nothing improves any more. Each repetition is one **iteration**.

This notebook uses the **ideal** dataset (no temperature effects, no glitch), so the basic
behaviour is easy to see."""),
('code', SETUP + """

from pymcr.mcr import McrAR                                   # the MCR-ALS engine
from pymcr.regressors import OLS, NNLS                        # how each least-squares step is solved
from pymcr.constraints import ConstraintNonneg, ConstraintNorm

ds = sim.simulate(temperature_effects=False, glitch=False)   # ideal data
D, T = ds.D, ds.temperature                                   # data matrix and temperatures
print('D has shape', D.shape, '(spectra, energies)')"""),
('md', """## Step 1: a starting guess

MCR-ALS needs a starting guess for either the spectra or the concentrations. A simple, common
choice is a few **measured** spectra where we expect each species to dominate:

* the first spectrum (30 °C), which should be mostly CuO;
* one from the middle of the reaction (248 °C), our best guess for Cu₂O;
* the last spectrum (400 °C), which should be mostly Cu.

Notebook 02 shows automatic ways to choose these.

## A first fit with the default settings

By default, McrAR solves each step by ordinary least squares (**OLS**), with no restrictions,
and then sets any negative values to zero (`ConstraintNonneg`)."""),
('code', """i_mid = np.argmin(abs(T - 248))      # index of the spectrum closest to 248 C
ST0 = D[[0, i_mid, -1]]              # starting spectra: rows 0, i_mid and the last row

mcr = McrAR(max_iter=100)            # default settings, at most 100 iterations
mcr.fit(D, ST=ST0)                   # run MCR-ALS starting from these spectra

print('iterations run:', mcr.n_iter, '   best iteration:', mcr.n_iter_opt)
# Compare with the true answer (only possible for simulated data):
err = sim.plot_vs_truth(ds, mcr.C_opt_, mcr.ST_opt_, 'default McrAR')
print('largest error in the fractions, per species:', err.round(3))"""),
('md', """**How to read these plots** (used throughout the tutorial): the thick, pale lines are the true
answer, and the thin lines are the MCR result. The left panel shows the fractions, and the right
panel the spectra.

This first fit is poor. The default settings stop as soon as the error increases
(`tol_increase=0`). OLS followed by setting negatives to zero is not guaranteed to reduce the
error every time, so this fit stopped after two iterations. It essentially returned the starting
guess: the 248 °C mixture was taken as pure "Cu₂O", so its profile reaches 1.

## A better set-up

Two changes fix this:

* **Closure** (`ConstraintNorm` on C). The fractions of the species must add up to 1 for every spectrum. This also fixes a basic freedom of MCR: multiplying a concentration profile by 2 and dividing its spectrum by 2 gives exactly the same data, so without extra information the *scale* of each component is undetermined. Closure removes this freedom, because for normalized spectra the fractions must sum to 1.
* **NNLS** regressions (non-negative least squares) instead of OLS followed by clipping. NNLS finds the best fit *among* non-negative solutions, rather than fitting freely and then cutting off negatives. Each step is then a true best fit, so the error can never increase from one iteration to the next.

Constraints are given as lists: `c_constraints` act on C, `st_constraints` on Sᵀ."""),
('code', """mcr = McrAR(c_regr=NNLS(), st_regr=NNLS(),        # non-negative least squares for both steps
            max_iter=200,                           # at most 200 iterations
            c_constraints=[ConstraintNonneg(), ConstraintNorm()],   # C >= 0, rows sum to 1
            st_constraints=[ConstraintNonneg()])                    # spectra >= 0
mcr.fit(D, ST=ST0)
err = sim.plot_vs_truth(ds, mcr.C_opt_, mcr.ST_opt_, 'NNLS + closure')
print('largest error in the fractions, per species:', err.round(3))"""),
('md', """**What to look for:** CuO and Cu now match the truth closely. The Cu₂O profile has the right
shape and timing, but it is too high and too wide, and its spectrum is not quite right. We come
back to this below.

## What the result contains

After `fit`, the McrAR object holds:

| attribute | meaning |
|---|---|
| `C_opt_`, `ST_opt_` | the best concentrations and spectra found |
| `D_opt_` | the data reconstructed from them, `C_opt_ @ ST_opt_` |
| `err` | the error after every half-iteration (by default the mean squared difference between D and the reconstruction) |
| `n_iter`, `n_iter_opt` | number of iterations run, and the one that gave the best result |
| `exit_...` | which stopping rule ended the fit |

**Stopping rules** (arguments of `McrAR`):
* `max_iter`: the maximum number of iterations;
* `tol_increase`: stop if the error rises by more than this fraction;
* `tol_n_increase`: stop after this many consecutive increases;
* `tol_err_change`: stop when the error changes by less than this;
* `tol_n_above_min`: stop after this many iterations without beating the best so far."""),
('code', """print('iterations', mcr.n_iter, '   best', mcr.n_iter_opt)
print('stopped because:', [a for a in vars(mcr) if a.startswith('exit_') and getattr(mcr, a)])
plt.figure(figsize=(6, 3.5))
plt.semilogy(mcr.err)
plt.xlabel('half-iteration'); plt.ylabel('error (mean squared residual)'); plt.title('Convergence')
plt.tight_layout()"""),
('md', """**What to look for:** the error falls quickly at first and then levels off. A flat curve means
further iterations change little. Here the fit reached the 200-iteration limit while still
improving very slowly, which is common.

## How good is the fit?

The **residual** is the difference between the data and the reconstruction, `D − C Sᵀ`. The
module `pymcr.metrics` summarises it in the numbers XAS users know:

| metric | meaning | rule of thumb |
|---|---|---|
| `lof` (lack of fit) | size of the residual relative to the data, in % | usually well below 1 % for good XAS data |
| `r_factor` | Σ residual² / Σ data², as in Athena/Larch linear-combination fitting | smaller is better |
| `variance_explained` | % of the variation in the data that the model reproduces | close to 100 % |
| `reduced_chi_square` (χ²ᵣ) | the residual compared with the expected noise σ | **≈ 1** when the model fits to within the noise; ≫ 1 means something is missing from the model |

All of them take `(C, ST, D, D_reconstructed)`. Most also accept `axis=1` to get one value per
spectrum. `fit_report` calculates them all at once."""),
('code', """from pymcr.metrics import lof, r_factor, reduced_chi_square, fit_report

rep = fit_report(mcr.C_opt_, mcr.ST_opt_, D, mcr.D_opt_, sigma=ds.sigma_true)
for key in ('lof', 'r_factor', 'variance_explained', 'reduced_chi_square'):
    print(f'{key:22s} {rep[key]:.6g}')

fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].plot(T, rep['r_factor_per_sample'])
ax[0].set(xlabel='Temperature (°C)', ylabel='R-factor', yscale='log', title='R-factor of each spectrum')
im = ax[1].pcolormesh(ds.energy, T, (D - mcr.D_opt_) / ds.sigma_true, shading='auto',
                      cmap='RdBu_r', vmin=-4, vmax=4)
ax[1].set(xlim=(8960, 9200), xlabel='Energy (eV)', ylabel='Temperature (°C)',
          title='Residual divided by the noise σ')
plt.colorbar(im, ax=ax[1]); plt.tight_layout()"""),
('md', """**What to look for:**
* **χ²ᵣ ≈ 1:** the model describes the data down to the noise level.
* **The residual map is random speckle**, with no stripes or patches. Structure in this map would point to something the model misses (notebook 08 has an example).
* **The per-spectrum R-factor** shows whether some spectra fit worse than their neighbours. A single spike usually means a bad spectrum (a beam dump, a detector problem); a broad hump means the model misses something during part of the experiment.

## A good fit is not necessarily the right answer

The fit is perfect, yet the Cu₂O result differs from the truth. Other combinations of C and Sᵀ
reproduce the data *equally well* while still obeying the constraints. This is called
**rotational ambiguity**, and it is the most important limitation of MCR. The fit-quality
numbers cannot reveal it.

The reason here: Cu₂O is never pure, so the data never show its spectrum on its own. Notebooks 03,
05 and 06 show how extra knowledge pins the answer down.

> Any of the metrics can also be used as McrAR's error function, e.g. `McrAR(err_fcn=lof)`. This
> changes only the reported `err` values and the meaning of `tol_err_change`. The solution stays
> the same, because they all measure the same residual.

## Key points

* MCR-ALS alternates two least-squares fits (C, then Sᵀ) and applies constraints after each.
* For XAS, use **NNLS** regressions and **closure** (`ConstraintNorm`) as the basic set-up.
* Check the fit with χ²ᵣ (≈ 1) and the residual map (no structure).
* A perfect fit can still be one of many possible answers: rotational ambiguity.

**For your own data:** arrange spectra as rows of `D`, normalise them, choose starting spectra
(or use `init=`, notebook 02), and start from the "better set-up" above."""),
]
