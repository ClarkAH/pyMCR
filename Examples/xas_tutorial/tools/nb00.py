from common import SETUP

NAME = '00_simulated_dataset'
CELLS = [
('md', r"""# 00 · The example dataset: reduction of CuO in hydrogen

**In this notebook you will learn**

* what the example experiment is, and what its data look like;
* the one idea that makes MCR possible: **a measured spectrum of a mixture is a weighted sum of the spectra of the pure species**;
* how pyMCR expects data to be arranged;
* how to load your own data from a text file.

All tutorial notebooks use the same **simulated** experiment, produced by
[`cu_tpr_simulation.py`](cu_tpr_simulation.py). Simulated data have one big advantage for
learning: the right answer is known, so every result can be checked. The simulation is
realistic in its physics, but it is not measured data, and its parameters are illustrative.

## The experiment

A sample of copper(II) oxide, CuO, is heated from 30 to 400 °C at 5 °C per minute in pure
hydrogen. Hydrogen removes the oxygen step by step:

**CuO → Cu₂O → Cu**  (copper(II) oxide → copper(I) oxide → copper metal)

While this happens, X-ray absorption spectra at the Cu K edge are recorded every 5 seconds
(quick-scanning XAFS, "QEXAFS"). We want to know **which copper species are present at each
temperature, and how much of each**, without assuming in advance what their spectra look like.
That is the question multivariate curve resolution (MCR) answers.

> **Note on the reaction direction.** In H₂ copper oxide is *reduced*, so the sequence is
> CuO → Cu₂O → Cu. The reverse sequence, Cu → Cu₂O → CuO, is the *oxidation* that happens in
> O₂ or air.

<details>
<summary><b>What exactly is simulated?</b> (click to expand)</summary>

| | |
|---|---|
| Reaction kinetics | two consecutive steps with Arrhenius (temperature-dependent) rates. The reaction speeds up once some metal has formed, because H₂ splits easily on copper metal; this gives a slow start (induction period). Cu₂O appears briefly as an intermediate. |
| XANES (edge region) | the edge positions and features reported for Cu metal, Cu₂O and CuO, e.g. the strong Cu₂O peak near 8981.5 eV and the weak CuO pre-edge peak near 8977 eV |
| EXAFS (oscillations above the edge) | computed from the real crystal structures. Thermal vibrations damp the oscillations as the sample gets hotter, so **every spectrum depends slightly on temperature**, as in a real experiment |
| Instrument | energy resolution of the monochromator and the natural width of the Cu 1s core level |
| Measurement noise | counting statistics in transmission, an energy-dependent beam intensity with a **monochromator glitch** near 9346 eV, and an **uncertainty estimate for every data point**, as a data-acquisition system would supply it |
</details>"""),
('code', SETUP),
('code', """ds = sim.simulate()          # generate the realistic dataset (always the same: fixed random seed)

print(f"D: {ds.D.shape[0]} spectra x {ds.D.shape[1]} energy points, "
      f"{ds.energy.min():.0f}-{ds.energy.max():.0f} eV")
print(f"one spectrum every {ds.time[1] - ds.time[0]:.0f} s, "
      f"from {ds.temperature[0]:.0f} to {ds.temperature[-1]:.0f} C")
print('available fields:', sorted(ds))"""),
('md', """## How the data are organised

pyMCR, like most MCR software, works with a **data matrix `D`**, a table of numbers:

* **one row per spectrum**: here 889 rows, one per time step (or temperature);
* **one column per energy point**: here 333 columns.

So `D[i]` is the i-th spectrum, and `D[:, j]` is how the absorption at energy j changes during
the experiment.

`ds` contains, among other things:

| field | meaning |
|---|---|
| `D` | the measured spectra (normalized absorption μ(E)), shape (889, 333) |
| `energy`, `time`, `temperature` | the axes |
| `sigma` | the uncertainty of every data point, as estimated by the acquisition system (`sigma_true` is the exact value, known only because this is a simulation) |
| `C_true` | the true fraction of copper in each species, for every spectrum: shape (889, 3) |
| `references` | spectra of the three pure compounds at 25 °C, like reference samples measured separately |

## The pure-species spectra

* **XANES**, the region within about 50 eV of the edge, is sensitive to the oxidation state and the local geometry. The three species are easy to tell apart here.
* **EXAFS**, the gentle oscillations further above the edge, carries information on the neighbouring atoms. It is usually shown as k²χ(k) against the photoelectron wavenumber k.

All spectra are **normalized**: the absorption before the edge is set to 0 and well above the
edge to 1. This makes spectra of different samples directly comparable."""),
('code', """fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for sp, r in zip(sim.SPECIES, ds.references):
    ax[0].plot(ds.energy, r, color=sim.COLORS[sp], label=sp)    # zoom on the edge
    ax[1].plot(ds.energy, r, color=sim.COLORS[sp], label=sp)    # whole energy range
ax[0].set(xlim=(8960, 9060), xlabel='Energy (eV)', ylabel='Normalized μ(E)', title='XANES')
ax[1].set(xlabel='Energy (eV)', title='Full range (-150 to +600 eV)')
k = np.arange(2, 12.5, 0.05)                                     # photoelectron wavenumber, 1/Å
for sp in sim.SPECIES:
    ax[2].plot(k, k**2 * sim.chi_k(sp, k, 25), color=sim.COLORS[sp], label=sp)
ax[2].set(xlabel='k (1/Å)', ylabel='k² χ(k)', title='EXAFS at 25 °C')
for a in ax: a.legend()
plt.tight_layout()"""),
('md', """**What to look for:** the edge moves to higher energy with oxidation state (Cu⁰ < Cu⁺ < Cu²⁺).
Cu₂O has a sharp peak just at the edge, and CuO has the highest "white line" maximum near 8998 eV.
Metallic Cu has the strongest EXAFS oscillations.

## The key idea behind MCR: mixtures are weighted sums

For normalized spectra, the spectrum of a mixture is the sum of the pure spectra, each multiplied
by the fraction of copper in that form. For a spectrum at a time when, say, 40 % of the copper is
CuO, 35 % Cu₂O and 25 % Cu:

  spectrum = 0.40 × spectrum(CuO) + 0.35 × spectrum(Cu₂O) + 0.25 × spectrum(Cu)

Written for all spectra at once, this is a matrix product:

  **D = C · Sᵀ** + noise

* **C** (concentrations): one row per spectrum, one column per species, holding the fractions.
* **Sᵀ** (spectra): one row per species, holding its spectrum.

MCR works backwards: given only **D**, it finds **C** and **Sᵀ**. Let us check the idea on one
spectrum from the middle of the reaction:"""),
('code', """i = np.argmin(abs(ds.temperature - 245))         # the spectrum measured closest to 245 C
frac = ds.C_true[i]                               # its true composition
print('composition at %.0f C:' % ds.temperature[i],
      ', '.join(f'{sp} {f:.2f}' for sp, f in zip(sim.SPECIES, frac)))

mixture = frac @ ds.references                    # 0.xx*CuO + 0.xx*Cu2O + 0.xx*Cu
plt.figure(figsize=(7, 3.8))
plt.plot(ds.energy, ds.D[i], '.', ms=3, label='measured spectrum')
plt.plot(ds.energy, mixture, label='weighted sum of the 25 °C references')
plt.xlim(8960, 9060); plt.xlabel('Energy (eV)'); plt.ylabel('Normalized μ(E)'); plt.legend()
plt.tight_layout()"""),
('md', """The weighted sum reproduces the measured spectrum closely. It is not exact, because the
measured spectrum is noisy and was taken at 245 °C, whereas the references are at 25 °C (more
on this below).

## How the composition changes

The concentrations are fractions of the total copper, so the three always add up to 1. This
property is called **closure**, and MCR can use it (notebook 01)."""),
('code', """fig, ax = plt.subplots(figsize=(7, 4))
for j, sp in enumerate(sim.SPECIES):
    ax.plot(ds.temperature, ds.C_true[:, j], color=sim.COLORS[sp], label=sp)
ax.set(xlabel='Temperature (°C)', ylabel='fraction of Cu', title='True composition (what MCR should find)')
top = ax.secondary_xaxis('top', functions=(lambda T: (T - 30) / 5, lambda m: 30 + 5 * m))
top.set_xlabel('time (min)')
ax.legend()
i = ds.C_true[:, 1].argmax()
print(f"Cu2O reaches at most {ds.C_true[i, 1]:.0%} of the copper, at {ds.temperature[i]:.0f} C")"""),
('md', """**What to look for:** CuO starts to disappear above about 200 °C. Cu₂O builds up and then
disappears again, which is typical of an intermediate. Metallic Cu appears last. Cu₂O is **never
pure**: it never exceeds about 43 % of the copper. Notebooks 03 and 06 show why this makes its
spectrum hard to determine.

## The measured data

Spectral changes are easier to see as differences from the first spectrum."""),
('code', """fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
for T in (30, 220, 245, 260, 400):
    i = np.argmin(abs(ds.temperature - T))
    ax[0].plot(ds.energy, ds.D[i], lw=0.8, label=f'{T} °C')
ax[0].set(xlim=(8960, 9060), xlabel='Energy (eV)', ylabel='Normalized μ(E)', title='Selected spectra')
ax[0].legend()
im = ax[1].pcolormesh(ds.energy, ds.temperature, ds.D - ds.D[:1], shading='auto',
                      cmap='RdBu_r', vmin=-0.4, vmax=0.4)
ax[1].set(xlim=(8960, 9100), xlabel='Energy (eV)', ylabel='Temperature (°C)',
          title='Every spectrum minus the first one')
plt.colorbar(im, ax=ax[1], label='change in μ(E)')
plt.tight_layout()"""),
('md', """**What to look for:** almost nothing changes below 200 °C. Between about 200 and 280 °C the
spectra change quickly, and after that they barely change.

## Noise, and the uncertainty estimate

Every measured value has a random error. Its typical size is called the **uncertainty** or
standard deviation, **σ** (sigma).

* The uncertainty is **not the same everywhere**. It is larger above the edge, where the sample absorbs more and fewer X-rays reach the detector, and much larger at the glitch, where the beam intensity briefly drops.
* `ds.sigma` is what the acquisition system reports. It is only an *estimate*, worked out from a few repeated readings of each point, so it is itself uncertain: here by about ±20 %.
* At the glitch, the data also contain a small **systematic** error (a distortion, not random noise), which σ does not describe.

Notebook 04 shows how to use these uncertainties."""),
('code', """fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(ds.energy, ds.sigma[0], '.', ms=2, label='estimate (first spectrum)')
ax[0].plot(ds.energy, ds.sigma_true[0], label='true value')
ax[0].set(xlabel='Energy (eV)', ylabel='σ (normalized units)', title='Uncertainty of each point')
ax[0].legend()
ratio = (ds.sigma / ds.sigma_true).ravel()
ax[1].hist(ratio, bins=80)
ax[1].set(xlabel='estimated σ / true σ', title=f'The estimate scatters by {ratio.std():.0%}')
g = np.abs(ds.energy - 9346) < 25
for i in (0, 300, 600):
    ax[2].plot(ds.energy[g], ds.D[i, g] - ds.D_clean[i, g], '.-', lw=0.6, label=f'spectrum {i}')
ax[2].set(xlabel='Energy (eV)', ylabel='measured − noise-free', title='Errors around the glitch')
ax[2].legend()
plt.tight_layout()"""),
('md', """## Temperature changes the spectra a little

Hot atoms vibrate more. This blurs the EXAFS oscillations (the Debye–Waller effect), most
strongly for copper metal. In this experiment metallic Cu only exists at high temperature, so
its in-situ spectrum differs from a room-temperature reference.

This matters because the simple picture **D = C Sᵀ** assumes that each species has *one fixed*
spectrum. With temperature effects that is only approximately true, as in any real heating
experiment. Notebooks 02 and 08 show how to recognise and handle this."""),
('code', """fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for T, ls in ((25, '-'), (250, '--'), (400, ':')):
    ax[0].plot(k, k**2 * sim.chi_k('Cu', k, T), ls, color='k', label=f'Cu metal, {T} °C')
    ref = sim.reference_spectra(ds.energy, T)          # spectra of the 3 species at temperature T
    ax[1].plot(ds.energy, ref[2], ls, color='k', label=f'Cu metal, {T} °C')
ax[0].set(xlabel='k (1/Å)', ylabel='k² χ(k)', title='EXAFS oscillations shrink when hot'); ax[0].legend()
ax[1].set(xlim=(8990, 9200), ylim=(0.7, 1.35), xlabel='Energy (eV)', title='The same in the spectrum')
ax[1].legend()
plt.tight_layout()"""),
('md', """## Using your own data (or the exported files)

The same dataset is saved as tab-separated text in [`data/`](data/). The layout is the one
spreadsheet programs and most beamline software use: **energy in the first column, one spectrum
per following column**, with a header line (`E 0 1 2 …`).

pyMCR needs **one spectrum per row**, so the table has to be transposed after reading.
`pymcr.fileio.load_columns` does this: it returns the energy (first column) and `D` with one
spectrum per row. It detects the header line and the separator (tab, comma or spaces) itself."""),
('code', """from pymcr.fileio import load_columns, save_columns

energy, D_file = load_columns(os.path.join('data', 'cu_tpr_spectra.tsv'))
print('shape for pyMCR:', D_file.shape, '(spectra, energy points)')
print('same as the simulation (to the precision of the file):', np.allclose(D_file, ds.D, atol=1e-7))

# The uncertainties are in a file with the same layout:
energy_s, sigma_file = load_columns(os.path.join('data', 'cu_tpr_sigma.tsv'))
assert np.array_equal(energy, energy_s)     # always check that the energy axes agree

# The conditions file has one row per spectrum, so it is read directly with numpy:
cond = np.loadtxt(os.path.join('data', 'cu_tpr_conditions.tsv'), delimiter='\\t', skiprows=1)
temperature = cond[:, 2]      # columns: index, time_s, temperature_C, CuO_true, Cu2O_true, Cu_true

# The same by hand, without the helper: read, then transpose
table = np.loadtxt(os.path.join('data', 'cu_tpr_spectra.tsv'), delimiter='\\t', skiprows=1)
print('by hand gives the same:', np.array_equal(table[:, 1:].T, D_file))"""),
('md', """`save_columns` writes results back in the same layout, e.g. after an MCR fit (notebook 01):

```python
names = ['CuO', 'Cu2O', 'Cu']
save_columns('components.tsv', energy, mcr.ST_opt_, labels=names)        # one spectrum per column
save_columns('fractions.tsv', temperature, mcr.C_opt_, labels=names,
             x_label='T', layout='columns')                               # one profile per column
```"""),
('md', """## Options used in the notebooks

```python
sim.simulate(temperature_effects=False, glitch=False)  # "ideal": exactly D = C Sᵀ + noise
sim.simulate()                                          # realistic (default)
sim.simulate(dt=0.25)                                   # ~17,800 spectra (4 per second)
```

The first notebooks use the ideal version so that each method can be seen clearly. Notebook 08
uses the realistic version.

| Notebook | Topic |
|---|---|
| 01 | MCR-ALS basics and how to judge a fit |
| 02 | How many species? Where to start? |
| 03 | Adding chemical knowledge (constraints) |
| 04 | Using measurement uncertainties |
| 05 | Fitting a kinetic model (activation energies) |
| 06 | When are results unique? (rotational ambiguity) |
| 07 | Very large datasets |
| 08 | A complete analysis of realistic data |
| 09 | Kinetic models beyond first order (a second dataset: ZIF-8 crystallisation) |

## Key points

* MCR rests on **D = C Sᵀ**: every measured spectrum is a weighted sum of a few pure-species spectra.
* pyMCR expects **one spectrum per row** of `D`.
* Real data have noise that varies from point to point, occasional artefacts (glitches), and spectra that change slightly with temperature. The later notebooks deal with each of these."""),
]
