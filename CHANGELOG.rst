=========
Changelog
=========

This document records all notable changes to 
`pyMCR <https://github.com/usnistgov/pyMCR>`_.

This project adheres to `PEP 440 -- Version Identification 
and Dependency Specification <https://www.python.org/dev/peps/pep-0440/>`_.

Unreleased
----------

**Possibly result-changing for existing code**

-   Requires Python >= 3.10 (``python_requires``; tested with 3.10-3.13,
    NumPy 2.2-2.5 and SciPy 1.15-1.18)
-   Initial C / S^T estimates (caller-provided or automatic) are now passed
    through the constraints before the first iteration (on a copy; ``c_fix`` /
    ``st_fix`` components keep their values). Previously the first
    half-iteration, which can be recorded as ``C_opt_`` / ``ST_opt_``, could
    violate the constraints. Results can change for callers whose initial
    estimates violated their constraints
-   ``NNLS.residual_`` is the residual 2-norm (as returned by
    scipy.optimize.nnls), also with weights
-   Importing pyMCR no longer configures logging (it used to set the
    ``pymcr`` logger to DEBUG and attach a stdout handler, so every fit
    printed messages). By default only warnings are shown;
    ``McrAR.fit(..., verbose=True)`` and ``simplisma.pure(..., verbose=True)``
    print their messages to stdout, and a user's logging configuration is
    respected. ``fit`` no longer changes the logger level

**Initialization and number of components**

-   ``McrAR.fit(D, init=..., n_components=...)``: automatic initial estimates
    with ``init='simplisma'`` (with ``simplisma_noise``, default 5.0),
    ``'spa'`` or ``'efa'``; ``init_idx_`` records the selected spectra.
    Opt-in; existing calls are unchanged
-   ``pymcr.spa``: preconditioned successive projection algorithm
-   ``pymcr.factor``: ``rank_statistics`` (Malinowski RE, IND, F-test),
    ``target_transform`` (target testing with SPOIL), ``efa`` (evolving
    factor analysis)

**Constraints and models**

-   ``ConstraintEqual``: known values (NaN = free), for C or S^T
-   ``ConstraintUnimodal``: exact least-squares unimodal regression, O(n)
    per profile, optionally for selected components
-   Kinetic hard-soft MCR: see the next section
-   Minimum-volume regularization: ``McrAR(mvr=..., mvr_delta=...)``
-   ``pymcr.ambiguity.mcr_bands``: MCR-BANDS feasible ranges under
    non-negativity and closure

**Kinetic modelling (hard-soft MCR)**

-   ``ConstraintKinetic(model, params)``: the concentrations follow a
    kinetic model ``params -> C`` at every iteration (hard-soft MCR); any
    callable works, e.g. a hand-written rate law. Options: ``components``
    (model only some columns of C), ``bounds`` (default: the model's
    ``bounds``, otherwise (0, inf)), ``scale`` (free amplitude per profile)
-   Parameter uncertainties: ``params_std_``, ``params_cov_`` and
    ``params_corr_`` (linearized; indicative, useful to find correlated or
    undetermined parameters)
-   Robust and fast parameter fit: finite-difference step suited to models
    solved numerically (``diff_step=1e-5``; scipy's default step is
    dominated by ODE-solver noise), parameter scaling
    (``lsq_kwargs={'x_scale': 'jac'}``), and a Jacobian reused across MCR
    iterations while the parameters barely change (``jac_reuse_tol``,
    ``jac_max_age``), with a single Gauss-Newton step once converged:
    2.5-3.5x fewer model evaluations per hard-soft fit.
    ``n_model_calls_`` / ``n_quick_steps_`` count them
-   Models in ``pymcr.kinetics``:

    -   ``FirstOrderKinetics``: first-order networks at constant
        temperature (matrix exponential)
    -   ``MassActionKinetics``: any reaction network written as equations
        (``'I + Z -> 2 Z'``), mass-action or user-given (fractional)
        orders, catalysts, solved numerically
    -   ``FinkeWatzky``: nucleation and autocatalytic growth, two-step
        (analytical solution) or four-step with agglomeration
    -   ``SolidStateKinetics``: Avrami-Erofeev (JMAK, optional induction
        time), Prout-Tompkins, reaction order, contracting area/volume
        (R2, R3), diffusion (D1-D4), Sestak-Berggren
    -   ``Gualtieri``: crystallisation with separate nucleation and growth

-   Options shared by the parameterized models: Arrhenius temperature
    dependence relative to a reference temperature (``log10_k``, ``Ea``);
    several experiments fitted together (``runs``) with shared or per-run
    parameters (``per_run``); ``fixed`` parameters; species summed into one
    output column (``combine``, optionally weighted, e.g. nuclei and
    crystals with the same spectrum); ``param_names``, ``bounds``,
    ``pack`` (parameter vector from names) and ``as_dict``
-   Temperature programs of any shape (ramps, curves, ramp and hold): the
    temperature is interpolated between the spectra with a smooth,
    shape-preserving cubic (``temperature_interp='pchip'``, default, or
    ``'linear'``) and the Arrhenius law is evaluated exactly at every
    solver step. ``smooth_temperature`` removes readout noise from measured
    temperature logs (per run; ``breaks`` keep the corners of the program
    sharp; ``timescale``, default 1 % of the run), which otherwise slows
    the solver ~10x without changing the result

**Weighted MCR (measurement uncertainties)**

-   ``McrAR.fit(..., sigma=...)``: weighted ALS with a scalar, per-spectrum,
    per-energy or per-element uncertainty; ``OLS`` / ``NNLS`` accept
    ``weights``
-   ``NNLS.fit`` / ``OLS.fit`` accept separable weights as a tuple
    ``(w_rows, w_cols)`` (W_ij = w_rows[i] * w_cols[j], never formed).
    ``McrAR.fit`` detects a separable ``sigma`` once and uses this path, and
    divides D by sigma once instead of every iteration
-   ``pymcr.noise``: ``separable_sigma`` (best per-spectrum x per-energy
    approximation of a measured sigma, with a misfit report) and
    ``floor_sigma``

**Outliers** (``pymcr.outliers``; opt-in, existing results unchanged)

-   ``neighbour_outliers``: model-free detection of bad spectra and energy
    points (glitches) before any MCR, by comparing every spectrum with the
    interpolation of its neighbours in time (per run; extrapolated at run
    edges); repeated with the flagged spectra left out of the references
-   ``residual_outliers``: the same scores on the residuals of a fit
-   Scores are ratios of the RMS residual to its local level (rolling
    median over neighbouring spectra / energies), so slow changes of the
    noise do not count; conservative defaults (``min_ratio=1.5``,
    ``threshold=8`` robust standard deviations)
-   Safeguards for real chemistry: more than ``max_block_spectra`` /
    ``max_block_energies`` (3) consecutive deviating items, and energy
    points whose residual changes smoothly in time (lag-1 autocorrelation >
    0.3, e.g. a missing component), are reported as suspect with a warning,
    never flagged
-   ``outlier_sigma``: uncertainty for ``fit(sigma=...)`` that down-weights
    only the flagged items (``'huber'``, default, ``'inflate'`` or
    ``'hard'``); nothing is removed, a separable sigma stays separable, the
    input is returned unchanged when nothing is flagged, and more than
    ``max_fraction`` (5 %) flagged raises an error
-   ``McrAR.fit(..., init_exclude=...)`` and ``spa(..., exclude=...)``:
    spectra that ``init='spa'`` / ``'simplisma'`` must not choose as initial
    estimates
-   ``McrAR.fit(..., robust='huber' | 'inflate' | 'hard')``: all of the
    above in one call. ``neighbour_outliers`` before the fit (outliers
    down-weighted and excluded from ``init``), then alternating fits and
    ``residual_outliers`` checks until the flags no longer change
    (``robust_iter``, default 3). Every stage is a complete fit with fixed
    weights from the same starting point (the given C / S^T, or ``init``
    without the flagged spectra), not from the previous, distorted
    solution; identical to an ordinary fit when nothing is flagged. With
    the neighbour test on, it decides which spectra are outliers (residual
    flags count only for spectra it could not score); the residual checks
    add glitched energy points. Options in ``robust_kwargs``; results in
    ``outliers_``, ``robust_sigma_`` and ``robust_history_``
-   ``ConstraintKinetic(row_weights=...)``: per-sample weights in the
    parameter fit; set automatically by ``fit(..., robust=...)`` so that
    down-weighted spectra do not distort the rate constants
-   ``residual_outliers`` flags a spectrum only if the part of its residual
    not shared with its nearest unflagged spectra passes the thresholds
    (a shared residual is a model misfit, e.g. of an unconverged fit)
-   ``fit_report(..., outliers=...)``: overall metrics without the flagged
    spectra and energy points (per-sample values for all spectra)
-   Tutorial notebook ``10_outliers``: the effect of outliers on MCR results
    and on the rate constants of a first-order hard-soft fit (contaminated
    vs removed vs down-weighted), Phase 1 step by step, Phase 2 in one
    call, the safeguards

**Fit-quality metrics** (``pymcr.metrics``)

-   ``r_factor`` (Athena/Larch LCF definition), documented and tested
    ``lof``, ``variance_explained``, ``chi_square`` and ``reduced_chi_square``
    (optional noise ``sigma``), all with ``axis`` for whole-data,
    per-spectrum or per-energy values, plus ``fit_report``. ``mse`` gained
    ``axis``

**Performance**

-   ``NNLS`` solves all columns together: one shared QR of A, then exact
    passive-set enumeration with KKT checks (k <= 8 components), falling
    back to scipy on the QR-reduced problem. Same solutions as before
    (verified against scipy to ~1e-12); a 300-iteration MCR of 30,000
    spectra went from 730 s to 89 s
-   Weighted ALS with a full per-element ``sigma`` no longer loops over
    scipy.optimize.nnls: the per-column weighted normal equations
    (Jacobi-equilibrated) are stacked and solved for all columns at once
    with the same exact passive-set / KKT search (``NNLS`` and ``OLS``;
    scipy fallback for singular columns or k > 8)
-   Hard-soft (kinetic) MCR: see Kinetic modelling above
-   ``simplisma.pure`` selection vectorized (same selections; ~30-50x
    faster; memory no longer grows with n_samples**2)

**SIMPLISMA / SVD module**

-   ``simplisma.pure`` gained keyword-only ``plot`` and ``verbose`` options
    (default ``True``); progress is logged on the ``pymcr.simplisma`` logger
    instead of printed. Already-selected samples are never re-selected;
    warns on near-zero/negative mean + noise offset and on numerically
    dependent selections; validates ``nr``
-   ``simplisma.pure(..., lcf_flag=True)`` uses pyMCR's ``NNLS`` +
    ``ConstraintNorm`` (one non-negative regression, rows normalized to sum
    to 1; no MCR iteration) instead of the absent ``pymcr.lcf`` module; LOF
    (``metrics.lof``) is 100 * sqrt(sum(r**2) / sum(d**2)) per sample
-   ``svd.svd`` uses a single exact SVD (scikit-learn no longer needed),
    gained keyword-only ``plot`` and validates ``nSVD``
-   ``svd.svd`` gained keyword-only ``spectra='rows' | 'columns'`` to state
    the data layout (default ``'rows'``, unchanged behaviour); the
    docstrings of ``svd.svd`` and ``simplisma.pure`` point out their
    opposite default layouts

**File input/output**

-   ``pymcr.fileio``: ``load_columns`` reads text files with the energy (or
    another x axis) in the first column and one spectrum per column, with
    automatic header and separator detection, and returns ``x`` and ``D``
    with one spectrum per row; ``save_columns`` writes spectra (``ST_opt_``,
    ``D``) or profiles (``C_opt_``, ``layout='columns'``) in that layout

**Fixes**

-   NumPy 2 incompatibilities (``np.int``, ``np.in1d``, ``np.alltrue``)
-   Default regressors/constraints/kwargs were shared between McrAR
    instances (mutable default arguments)
-   A ``post_half_fcn`` passed to ``fit`` was overridden by ``fit_kwargs``
    (wrong variable checked)
-   ``ConstraintNorm`` produced NaN for all-zero rows
-   ``NNLS`` with more than 8 components (or degenerate columns): the
    scipy.optimize.nnls fallback on the QR-reduced problem can return a
    non-optimal solution with some SciPy versions (seen with 1.15 for
    ill-conditioned data). Its KKT conditions are now checked and violating
    columns re-solved on the full problem
-   Log message typo
-   GitHub Actions: tests run on Python 3.10-3.13 (3.9 is no longer
    available on the runners) with current action versions (checkout v5,
    setup-python v6, codecov v5); a failed coverage upload no longer fails
    the build

**Documentation and examples**

-   ``Examples/xas_tutorial/``: ten executed Jupyter notebooks, from basic
    MCR-ALS to a complete workflow, covering all features above, written for
    non-expert users. They use a simulated in-situ Cu K-edge QEXAFS dataset
    (temperature-programmed reduction CuO -> Cu2O -> Cu in H2;
    ``cu_tpr_simulation.py``) and, in notebook 09 (kinetic models), a
    simulated Zn K-edge dataset of ZIF-8 crystallisation at four
    temperatures (``zif8_simulation.py``). Both are also provided as
    tab-separated text files in ``Examples/xas_tutorial/data/``. The
    notebooks are generated from ``Examples/xas_tutorial/tools/``
-   Usage guide: SIMPLISMA initialization, fit-quality metrics, an XAS
    workflow section and the use of measured uncertainties; API reference
    for the new modules and constraints

0.5.1 (21-10-25)
-----------------

-   Fixed numpy deprecated dtype specifications

0.5.0 (21-10-25)
-----------------

-   Providing sklearn-like features
    -   Added fit_transform method that acts like the `sklearn NMF fit_transform 
        method <https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.NMF.html#sklearn.decomposition.NMF.fit>`_.
        -   Returns C_
    -   Added components_ attribute, which is synonymous with ST_
    -   Added fit_kwargs parameter to McrAR that will pass forward to the fit and fit_transform methods
    -   One can, e.g., set the ST or C guess from instantiation instead of calling fit or fit_transform

0.4.0 (21-10-22)
-----------------

-   Moved to Github actions for CD
-   Logging setup by default upon importing the library.
-   Updated Jupyter Notebooks to reflect the change to the logging setup
-   Minor bug fixes

0.3.3 (21-10-22)
-----------------
-   Moved to Github actions for CI

0.3.2 (19-06-25)
----------------

-   Jupyter Notebook in Examples from `JRes NIST publication <https://doi.org/10.6028/jres.124.018>`_.
-   Minor tweeks and fixes
-   Added Conda-Forge badge


0.3.1 (19-05-17)
-----------------

-   Implemented logging and removed print() statements
-   Removed Jupyter Notebook from forthcoming pub -- will return in the future with better examples
-   Minor fixes to CI


0.3.0 (19-04-22)
-----------------

-   Documentation: https://pages.nist.gov/pyMCR or build locally via Sphinx
-   Added Jupyter Notebook that generates images from forthcoming publication.
-   Perform semi-learning: assigning some input ST or C components to be static in fit method.
-   Main class pymcr.mcr.McrAls renamed to pymcr.mcr.McrAR 
-   **Constraints**

    -   Non-negative cumulative summation
    -   Zero end-points
    -   Zero (approx) cumulative summation end-points (can specify nodes as well)
    -   Compress or cut values above or below a threshold value
    -   Replace sum-across-features samples (e.g., 0 concentration) with prescribed target
    -   Enforce a plane ("planarize"). E.g., a concentration image is a plane.

0.2.1 (18-05-16)
----------------

-   Improved Demo Notebook documentation

0.2.0 (18-05-02)
----------------

-   **Total re-write** that is incompatible with earlier version
-   Built-in solvers: non-negative least squares (scipy.optimize.nnls), ordinary 
    least squares (scipy.linalg.lstsq)
-   Native support for scikit-learn estimators as least squares solvers / regressor
-   Can now explicitly list and order constraints.

0.1.1a0 (17-12-18)
------------------

-   Concentration and spectral mean relative distance tracked across
    iterations


0.1.0 (17-12-15)
----------------

-   Initial version
