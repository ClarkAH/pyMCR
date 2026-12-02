from common import SETUP

NAME = '05_kinetics_hard_soft'
CELLS = [
('md', """# 05 · Fitting a kinetic model (hard-soft MCR)

**In this notebook you will learn**

* what "hard-soft" MCR is, and what it gives you (rate constants, activation energies);
* how to use the built-in model for simple isothermal reactions;
* how to write your own model, here for a temperature ramp;
* how to run the fit and judge the result.

## The idea

Ordinary ("soft") MCR lets the concentration profiles take any shape the constraints allow. If
the reaction follows a known **rate law**, we can require it: at every iteration the
concentrations are replaced by the best-fitting solution of the rate equations. Only the spectra
stay free.

This is called **hard-soft MCR**: the concentrations follow a *hard* (physical) model, and the
spectra stay *soft*. It has two benefits:

1. **Physical parameters:** rate constants and activation energies come out of the fit.
2. **Less ambiguity:** the profiles must follow the model, which removes most of the rotational ambiguity.

In pyMCR this is the constraint `ConstraintKinetic(model, params)`. A **model** is simply a
Python function that takes a list of parameters and returns the concentration table C, with
one row per spectrum and one column per species."""),
('code', SETUP + """

from scipy.integrate import solve_ivp                     # solves rate equations numerically
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from pymcr.constraints import ConstraintNonneg, ConstraintNorm, ConstraintEqual, ConstraintKinetic
from pymcr.kinetics import FirstOrderKinetics

ds = sim.simulate(temperature_effects=False, glitch=False)   # ideal data
D, T, t = ds.D, ds.temperature, ds.time                       # t: time of each spectrum in seconds"""),
('md', """## The built-in model: reactions at constant temperature

`FirstOrderKinetics(t, reactions)` describes networks of first-order reactions at **constant
temperature**:
* each reaction is a pair `(from_species, to_species)`;
* each reaction has one rate constant.

For A → B → C:"""),
('code', """t_iso = np.linspace(0, 30, 200)                          # 0-30 minutes
model = FirstOrderKinetics(t_iso, [(0, 1), (1, 2)])      # species 0 -> 1 -> 2, i.e. A -> B -> C
C_iso = model([0.3, 0.1])                                # rate constants 0.3 and 0.1 per minute
plt.figure(figsize=(6, 3.5))
plt.plot(t_iso, C_iso)
plt.xlabel('time (min)'); plt.ylabel('fraction'); plt.legend(['A', 'B', 'C'])
plt.title('FirstOrderKinetics([0.3, 0.1])'); plt.tight_layout()"""),
('md', """## Writing a model for a temperature ramp

In our experiment the temperature rises all the time, so the rate constants change too. They
follow the **Arrhenius law**: k = A·exp(−Eₐ / RT), with activation energy Eₐ and gas constant R.
Constant-rate first-order kinetics cannot describe this, so we write our own model function.

The function below:
1. takes 4 parameters, 2 for each reaction step (see the note below);
2. computes the rate constants at every moment from the temperature at that moment;
3. integrates the rate equations from "pure CuO" at the start (`solve_ivp`);
4. returns the fractions of CuO, Cu₂O and Cu at the times of the spectra.

The rate equations are those of the simulation: each step is also sped up by the amount of
reduced copper already present (`eps + ...`).

**A note on the parameters.** Instead of the pre-exponential factor A, the function uses the
rate constant at a reference temperature in the middle of the reaction (250 °C), as log₁₀.
A and Eₐ are strongly linked: almost any change in one can be compensated by the other, which
makes fitting them directly very difficult. The rate at 250 °C and Eₐ are much more independent."""),
('code', """R_GAS, T_REF = 8.314462618, 250 + 273.15        # J/(mol K); reference temperature in K

def make_tpr_model(time_s, temperature_c, eps=0.35):
    Tk = temperature_c + 273.15                   # temperatures in kelvin

    def model(params):
        lk1, ea1, lk2, ea2 = params               # log10 k(250 C) [1/s] and Ea [kJ/mol], for both steps

        def k(lk, ea, T):                         # Arrhenius, written relative to T_REF
            return 10**lk * np.exp(-ea * 1e3 / R_GAS * (1 / T - 1 / T_REF))

        def rates(tt, x):                         # x = fractions of (CuO, Cu2O, Cu) at time tt
            Tt = np.interp(tt, time_s, Tk)        # temperature at time tt
            r1 = k(lk1, ea1, Tt) * x[0] * (eps + x[1] + x[2])   # CuO  -> Cu2O
            r2 = k(lk2, ea2, Tt) * x[1] * (eps + x[2])          # Cu2O -> Cu
            return [-r1, r1 - r2, r2]

        sol = solve_ivp(rates, (time_s[0], time_s[-1]), [1.0, 0.0, 0.0], t_eval=time_s,
                        method='LSODA', rtol=1e-8, atol=1e-11)
        return np.clip(sol.y.T, 0, None)          # table: one row per spectrum, 3 columns
    return model

model = make_tpr_model(t, T)
t0 = time.perf_counter(); C_test = model([-2.0, 80, -2.0, 100])   # try it once
print(f'one evaluation of the model takes {1e3 * (time.perf_counter() - t0):.0f} ms; '
      f'it returns a table of shape {C_test.shape}')"""),
('md', """## Running the hard-soft fit

Two practical points:

* **Start from a good soft solution.** Its spectra are a much better starting point than raw guesses. We use the result with equality constraints from notebook 03.
* **Give starting values and bounds for the parameters.** `bounds=(lower, upper)` keeps the parameter search in a sensible range: here log₁₀ k between −6 and 2, and Eₐ between 20 and 300 kJ/mol.

The kinetic constraint goes **last** in the list, so the concentrations follow the model
exactly. The model's fractions already sum to 1, so closure is not needed. Every iteration
re-fits the 4 parameters, so this is slower than ordinary MCR: about ten seconds here."""),
('code', """# 1. Soft MCR with equality constraints (as in notebook 03)
known = np.full((len(T), 3), np.nan)
known[T < 150] = [1, 0, 0]; known[T > 320] = [0, 0, 1]
soft = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300, tol_increase=None,
             tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
             c_constraints=[ConstraintNonneg(), ConstraintEqual(known), ConstraintNorm()],
             st_constraints=[ConstraintNonneg()])
soft.fit(D, ST=D[[0, np.argmin(abs(T - 248)), -1]])

# 2. Hard-soft MCR: concentrations from the kinetic model, starting from the soft spectra
kin = ConstraintKinetic(model, params=[-2.0, 80, -2.0, 100],          # starting values
                        bounds=([-6, 20, -6, 20], [2, 300, 2, 300]))   # (lower, upper)
hs = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=150, tol_increase=None,
           tol_n_increase=None, tol_n_above_min=None, tol_err_change=None,
           c_constraints=[ConstraintNonneg(), kin],
           st_constraints=[ConstraintNonneg()])
t0 = time.perf_counter()
hs.fit(D, ST=soft.ST_opt_)
print(f'hard-soft fit: {time.perf_counter() - t0:.0f} s')

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
e_soft = sim.plot_vs_truth(ds, soft.C_opt_, soft.ST_opt_, 'soft (equality constraints)', axes=axes[0])
e_hard = sim.plot_vs_truth(ds, hs.C_opt_, hs.ST_opt_, 'hard-soft (kinetic model)', axes=axes[1])
print('largest error per species, soft     ', e_soft.round(3))
print('largest error per species, hard-soft', e_hard.round(3))"""),
('md', """**What to look for:** the hard-soft profiles (bottom) are smooth model curves and follow the
truth much more closely than the soft result (top), especially for Cu₂O.

## The fitted parameters

After the fit, the parameters are in `kin.params_`. For simulated data we can compare them with
the true values:"""),
('code', """p = ds.kinetics            # the parameters used to simulate the data
true = [np.log10(p['A1'] * np.exp(-p['Ea1'] / (R_GAS * T_REF))), p['Ea1'] / 1e3,
        np.log10(p['A2'] * np.exp(-p['Ea2'] / (R_GAS * T_REF))), p['Ea2'] / 1e3]
names = ['log10 k1 at 250 C', 'Ea1 (kJ/mol)', 'log10 k2 at 250 C', 'Ea2 (kJ/mol)']
for n, f, tr in zip(names, kin.params_, true):
    print(f'{n:18s} fitted {f:8.3f}   true {tr:8.3f}')"""),
('md', """The activation energies are recovered to within a few kJ/mol.

The remaining differences come from the noise and from a last bit of freedom: a little
spectral shape can be traded against the kinetic parameters.

## Key points

* **Hard-soft MCR:** the concentrations follow a rate law, and the spectra stay free. It gives rate constants and activation energies, and removes most of the ambiguity.
* **A model is any function** `params → C` (one row per spectrum, one column per species). `FirstOrderKinetics` covers isothermal first-order networks. Writing your own model, as above, works for any rate law.
* **Ready-made models for other rate laws** (reaction networks with any orders, nucleation and growth, Avrami and other solid-state models, all with optional Arrhenius temperature dependence, including ramps) are shown in **notebook 09**. A similar model can be built with `MassActionKinetics` from separate steps, e.g. `'CuO + Cu -> Cu2O + Cu'` for the acceleration by metallic Cu, but each step then has its own rate constant. A hand-written model, as above, can tie parameters together exactly.
* **Start from a converged soft MCR solution,** give sensible starting values and bounds, and put `ConstraintKinetic` last.
* **The model must describe the chemistry.** A wrong rate law still converges, but to biased parameters and a structured residual. Compare models by their lack of fit.
* **Options:**
  - `ConstraintKinetic(..., components=[0, 1])` applies the model to some species only, e.g. when a spectator species is present;
  - `scale=True` is for concentrations that are not fractions (no closure)."""),
]
