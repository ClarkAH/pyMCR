Usage and Examples
==================

Some examples are also available in Jupyter Notebook format in the ``Examples/`` directory of the repository.

Basic Usage
-----------

.. code:: python

    from pymcr.mcr import McrAR
    mcrar = McrAR()
    
    # MCR assumes a system of the form: D = CS^T
    #
    # Data that you will provide (hyperspectral context):
    # D [n_pixels, n_frequencies]  # Hyperspectral image unraveled in space (2D)
    #
    # initial_spectra [n_components, n_frequencies]  ## S^T in the literature
    # OR
    # initial_conc [n_pixels, n_components]   ## C in the literature

    # If you have an initial estimate of the spectra
    mcrar.fit(D, ST=initial_spectra)

    # Otherwise, if you have an initial estimate of the concentrations
    mcrar.fit(D, C=initial_conc)

Data Layout and Text Files
--------------------------

pyMCR expects one spectrum per **row**: ``D`` has shape (n_spectra, n_points),
``C`` (n_spectra, n_components) and ``ST`` (n_components, n_points). The same
layout is used by ``pymcr.factor``, ``pymcr.spa``, ``pymcr.noise``,
``pymcr.metrics`` (``axis=1``: one value per spectrum) and ``svd.svd``. The
exception is ``simplisma.pure``, which takes one spectrum per column.

Many programs write the opposite layout: the energy in the first column and
one spectrum per column. ``pymcr.fileio`` converts on reading and writing:

.. code:: python

    from pymcr.fileio import load_columns, save_columns

    energy, D = load_columns('spectra.tsv')        # header and separator detected
    _, sigma = load_columns('sigma.tsv')           # same layout, if available
    mcrar.fit(D, ST=initial_spectra, sigma=sigma)

    names = ['A', 'B', 'C']
    save_columns('components.tsv', energy, mcrar.ST_opt_, labels=names)
    save_columns('fractions.tsv', time, mcrar.C_opt_, labels=names,
                 x_label='t', layout='columns')


SIMPLISMA Initialization (opt-in)
---------------------------------

Without an initial estimate, SIMPLISMA can supply one. It selects the
``n_components`` purest spectra (rows of ``D``) as the initial S^T,
shape ``(n_components, n_features)``; C is then calculated by the normal MCR
regression. Nothing is plotted or printed.

.. code:: python

    from pymcr.mcr import McrAR
    from pymcr.regressors import NNLS
    from pymcr.constraints import ConstraintNonneg

    mcrar = McrAR(c_regr=NNLS(), st_regr=NNLS(),
                  c_constraints=[ConstraintNonneg()],
                  st_constraints=[ConstraintNonneg()])

    # D [n_samples, n_features]
    mcrar.fit(D, init='simplisma', n_components=3, simplisma_noise=5.0)

    print(mcrar.ST_opt_.shape)  # (3, n_features)

-   ``n_components`` is required and is never estimated; it must satisfy
    ``1 <= n_components <= min(n_samples, n_features)``.
-   ``simplisma_noise`` (default ``5.0``) is the allowed-noise offset, in
    percent of the maximum mean spectrum value. Increase it to make SIMPLISMA
    less likely to pick low-intensity, noisy variables.
-   ``init`` cannot be combined with ``C`` or ``ST`` (including via
    ``fit_kwargs``); that raises ``TypeError`` rather than replacing your
    estimate.


Fit Quality Metrics
-------------------

``pymcr.metrics`` provides the measures commonly reported in MCR-ALS and XAS
linear-combination fitting. With residual r = D - C S^T:

-   ``r_factor``: sum(r²) / sum(D²), as in Athena/Larch LCF
-   ``lof``: lack of fit (%), 100·sqrt(r_factor), as in MCR-ALS
-   ``variance_explained``: 100·(1 - r_factor) (%), as in MCR-ALS
-   ``chi_square`` / ``reduced_chi_square``: optionally weighted by the noise
    standard deviation ``sigma``

Each takes ``axis=None`` (whole data set), ``axis=1`` (per spectrum) or
``axis=0`` (per energy point). ``fit_report`` returns all of them:

.. code:: python

    from pymcr.metrics import fit_report, lof

    mcrar = McrAR(err_fcn=lof)     # report err as LOF (%) during fitting
    mcrar.fit(D, ST=initial_spectra)

    report = fit_report(mcrar.C_opt_, mcrar.ST_opt_, D, sigma=noise_std)
    print(report['lof'], report['r_factor'], report['reduced_chi_square'])
    worst = report['r_factor_per_sample'].argmax()   # least well-fit spectrum

-   The lower-is-better metrics are all monotonic in the residual sum of
    squares, so any of them as ``err_fcn`` gives the same solution as the
    default ``mse``; only the reported ``err`` values and the units of
    ``tol_err_change`` change.
-   Reduced chi-square counts k·(n_samples + n_features - k) parameters for k
    components overall, and k per spectrum (as in LCF) for ``axis=1``. It is
    only an absolute goodness-of-fit (~1) when ``sigma`` is the true noise
    level; otherwise use it to compare models, e.g. different numbers of
    components.
-   To score a sub-range (e.g. the XANES region), pass sliced arrays:
    ``r_factor(C, ST[:, m], D[:, m], D_calc[:, m])``.


Default: Ordinary Least-Squares (OLS) with Non-Negativity Constraints
---------------------------------------------------------------------

Using OLS and post-iterative non-negativity constraints is a classic way of performing MCR-ALS. 
OLS algorithms are often faster in practice, but NNLS method may converge MCR faster.

.. code:: python

    from pymcr.mcr import McrAR
    mcrar = McrAR()

    # Equivalent to

    mcrar = McrAR(c_regr='OLS', st_regr='OLS')

    # Equivalent to

    from pymcr.mcr import McrAR
    from pymcr.regressors import OLS
    from pymcr.constraints import ConstraintNonneg

    mcrar = McrAR(c_regr=OLS(), st_regr=OLS(), c_constraints=[ConstraintNonneg()],
                  st_constraints=[ConstraintNonneg()])

    # Then use the fit method with initial guesses of ST or C.

Non-Negative Least-Squares (NNLS), No Constraints
--------------------------------------------------

Using OLS and post-iterative non-negativity constraints is a classic way of performing MCR-ALS. 
OLS algorithms are often faster in practice, but NNLS method may converge MCR faster.

.. code:: python

    from pymcr.mcr import McrAR
    from pymcr.regressors import NNLS

    mcrar = McrAR(c_regr=NNLS(), st_regr=NNLS(), c_constraints=[], st_constraints=[])

    # Then use the fit method with initial guesses of ST or C.

Mix NNLS and OLS Regressors, Non-Negativity and Sum-to-1 (i.e., Norm) Constraints
----------------------------------------------------------------------------------

In this example, NNLS is used to regress the signature/spectrum and OLS is used for
abundance/concentration. Additionally, the ConstraintNorm imposes that after each iteration
the summation of all concentrations for each data point sums-to-one. This is common and
physical for many use-cases such as spectroscopy (as long as all analytes have a signature
[i.e., no 0-intensity signatures])

.. code:: python

    from pymcr.mcr import McrAR
    from pymcr.regressors import NNLS, OLS
    from pymcr.constraints import ConstraintNonneg, ConstraintNorm

    # Note constraint order matters
    mcrar = McrAR(max_iter=100, st_regr='NNLS', c_regr='OLS', 
                  c_constraints=[ConstraintNonneg(), ConstraintNorm()])

    # Equivalent to

    # Note constraint order matters
    mcrar = McrAR(max_iter=100, st_regr=NNLS(), c_regr=OLS(), 
                  c_constraints=[ConstraintNonneg(), ConstraintNorm()])

    # Then use the fit method with initial guesses of ST or C.

Ridge-Regression from Scikit-Learn
----------------------------------

In this example, NNLS is used to regress the signatures/spectra but a ridge
regression regressor is imported from `scikit-learn <http://scikit-learn.org/stable/modules/linear_model.html#ridge-regression>`_

.. code:: python

    from pymcr.mcr import McrAR
    from pymcr.regressors import NNLS
    from pymcr.constraints import ConstraintNonneg, ConstraintNorm

    from sklearn.linear_model.ridge import Ridge

    # Note that an instance of Ridge can be instantiated (with hyperparameters)
    # within the instantiation of McrAR.
    mcrar = McrAR(max_iter=100, tol_increase=2, tol_err_change=1e-10,
                  c_regr=Ridge(alpha=1), st_regr=NNLS(), 
                  c_constraints=[ConstraintNonneg(), ConstraintNorm()])

    # Then use the fit method with initial guesses of ST or C.


Single-Gaussian Distribution Spectral Fitting with LMFIT
---------------------------------------------------------

In this example, the `LMFIT Library <https://lmfit.github.io/lmfit-py/>`_ is used to perform Gaussian distribution fitting on each spectral component. 
A longer example of this can be found in the ``Examples/NIST_JRes_Paper`` Jupyter Notebook.

.. code:: python

    import numpy as np

    from lmfit.models import GaussianModel

    from pymcr.mcr import McrAR
    from pymcr.constraints import Constraint, ConstraintNorm
    
    class ConstraintSingleGauss(Constraint):
        """
        Perform a nonlinear least-squares fitting to enforce a Gaussian. 

        Parameters
        ----------
        copy : bool
            Make copy of input data, A; otherwise, overwrite (if mutable)

        axis : int
            Axis to perform fitting over

        """
        def __init__(self, copy=False, axis=-1):
            """ A must be non-negative"""
            self.copy = copy
            self.axis = axis
            
        def transform(self, A):
            """ Fit """
            n_components = list(A.shape)
            x = np.arange(n_components[self.axis])
            n_components.pop(self.axis)
            assert len(n_components)==1, "Input must be 2D"
            n_components = n_components[0]
            
            A_fit = 0*A
            
            for num in range(n_components):
                if (self.axis == -1) | (self.axis == 1):
                    y = A[num, :]
                else:
                    y = A[:, num]
                    
                mod = GaussianModel()
                pars = mod.guess(y, x=x)
                out = mod.fit(y, pars, x=x)
                
                if (self.axis == -1) | (self.axis == 1):
                    A_fit[num,:] = 1*out.best_fit
                else:
                    A_fit[:, num] = 1*out.best_fit
                
            if self.copy:
                return A_fit
            else:
                A *= 0
                A += A_fit
                return A

    mcrar = McrAR(max_iter=1000, st_regr='NNLS', c_regr='NNLS', 
                  c_constraints=[ConstraintNorm()],
                  st_constraints=[ConstraintSingleGauss()])


Semi-Learned Fitting
---------------------

In semi-learned fitting, one has *a priori* knowledge about some or all of the spectra and/or concentration components. To use this information,
the known entities are put into the initial guesses and the "fix" parameter is used to tell the fit method the indices. Effectively the fit method
will **not** alter these values during iterations.


.. code:: python

    # Example 1: 2 known concentration maps
    # D: Mixture Spectra
    # C_guess: Concentration guesses, but the 0 and 1 indices are known ahead of time
    
    mcrar.fit(D, C=C_guess, c_fix=[0,1])

    # Example 1: 2 known concentration maps, 1 known spectrum
    # D: Mixture Spectra
    # C_guess: Concentration guesses, but the 0 and 1 indices are known ahead of time
    # St_guess: Spectra guesses, but the 0-index is known ahead of time
    # c_first: In first iteration, solve for C first (fixed St)?

    mcrar.fit(D_known, C=C_guess, ST=St_guess, c_fix=[0,1], st_fix=[0], c_first=True)


XAS Workflow: Model Choice, Constraints and Ambiguity
-----------------------------------------------------

A typical operando / time-resolved XANES analysis, with D shaped
(n_spectra, n_energies), spectra in experimental order at times t, and noise
standard deviation sigma:

.. code:: python

    import numpy as np
    from pymcr.factor import rank_statistics, target_transform, efa
    from pymcr.mcr import McrAR
    from pymcr.regressors import NNLS
    from pymcr.constraints import (ConstraintNonneg, ConstraintNorm,
                                   ConstraintUnimodal, ConstraintEqual,
                                   ConstraintKinetic)
    from pymcr.kinetics import FirstOrderKinetics
    from pymcr.ambiguity import mcr_bands
    from pymcr.metrics import fit_report

    # 1. How many components? Which references are in the data?
    rs = rank_statistics(D / sigma)          # scale by noise (see notes)
    print(rs['n_ind'], rs['n_f'])            # IND minimum, F-test count
    tt = target_transform(D, 3, references)  # (n_refs, n_energies)
    print(tt['spoil'])                       # < 3 acceptable, > 6 reject

    # 2. Where is each species present? (EFA, ordered series)
    ef = efa(D, 3)
    absent = ConstraintEqual(np.where(ef['absent'], 0, np.nan))  # optional

    # 3. Fit: noise-weighted, known t=0 state, unimodal profiles
    known = np.full((D.shape[0], 3), np.nan)
    known[0] = [1, 0, 0]                     # first spectrum: pure species 0
    mcrar = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=200,
                  c_constraints=[ConstraintNonneg(), ConstraintNorm(),
                                 ConstraintUnimodal(), ConstraintEqual(known)],
                  st_constraints=[ConstraintNonneg()])
    mcrar.fit(D, init='efa', n_components=3, sigma=sigma)

    # 3b. Alternatives: kinetic hard-soft model; minimum-volume regularization
    kin = ConstraintKinetic(FirstOrderKinetics(t, [(0, 1), (1, 2)]),
                            [0.5, 0.1])      # A -> B -> C, initial rates
    hs = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=200,
               c_constraints=[ConstraintNonneg(), ConstraintNorm(), kin])
    hs.fit(D, init='spa', n_components=3, sigma=sigma)
    print(kin.params_)                       # fitted rate constants

    # Other rate laws, e.g. nucleation and autocatalytic growth, several
    # isothermal runs stacked in D with shared activation energies
    # (temperature in K; parameters log10 k at t_ref and Ea in kJ/mol):
    # mech = MassActionKinetics(t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'],
    #                           temperature=T_K, runs=run_number)
    # kin = ConstraintKinetic(mech, mech.pack({...}))   # bounds: mech.bounds

    mv = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=200, mvr=0.5,
               c_constraints=[ConstraintNonneg(), ConstraintNorm()])
    mv.fit(D, init='spa', n_components=3)

    # 4. Fit quality and rotational ambiguity
    rep = fit_report(mcrar.C_opt_, mcrar.ST_opt_, D, sigma=sigma)
    print(rep['lof'], rep['reduced_chi_square'])
    bands = mcr_bands(mcrar.C_opt_, mcrar.ST_opt_, closure=True)
    print(bands['scf_min'], bands['scf_max'])

Notes:

-   **Number of components**: IND assumes uniform noise; with
    energy-dependent noise it can grossly overestimate, so scale by sigma
    (or rely on the F-test, which was robust in tests).
-   **Initialization**: ``init='spa'`` (preconditioned SPA) is the most
    robust choice for noisy data or weak spectra; ``'simplisma'`` needs the
    noise offset and assumes non-negative data; ``'efa'`` uses the sample
    order. Selected spectra are in ``mcrar.init_idx_``. Automatic initial
    estimates are passed through the constraints before fitting.
-   **sigma** (weighted ALS): a scalar, per-spectrum ``(n_spectra, 1)``,
    per-energy ``(1, n_energies)`` or a full array. With heteroscedastic
    noise it improved recovered concentrations ~15x in tests, and gives
    reduced chi-square ~1 when sigma is right.
-   **Measured per-element uncertainties** (e.g. from the acquisition
    system) can be passed directly as ``sigma``; every regression step is
    then still an exact weighted NNLS, solved for all spectra together.
    A *separable* sigma (one factor per spectrum times one per energy) is
    faster still, because all spectra share one factorization, and it is
    often the more precise choice: an estimated sigma is itself noisy, and
    weighting by 1/sigma_hat**2 over-weights points whose uncertainty
    happens to be underestimated. Check how separable your sigma is:

    .. code:: python

        from pymcr.noise import separable_sigma, floor_sigma

        sigma_sep, info = separable_sigma(sigma_measured)
        print(info['r2_log'], info['rms_log_ratio'],
              info['weight_efficiency'])
        # optionally bound the weights (zero / tiny reported sigma)
        sigma_use = floor_sigma(sigma_sep, rel_floor=0.1)
        mcrar.fit(D, init='spa', n_components=k, sigma=sigma_use)

    ``weight_efficiency`` near 1 (say > 0.95) means the separable model
    loses almost nothing; ``mask`` excludes glitches from the fit. In a
    30k-spectra simulation with 20 % scatter in the measured sigma, the
    separable approximation gave more precise concentrations and spectra
    than the raw measured sigma (C error 0.0116 vs 0.0121, true sigma
    0.0113, unweighted 0.0134). If reduced chi-square stays well above 1,
    systematic errors (energy drift, glitches, missing components)
    dominate the counting noise: then temper the weights (``floor_sigma``)
    rather than trusting 1/sigma**2 fully.
-   **Constraint order**: constraints are applied in list order; the last
    ones hold exactly, earlier ones approximately.
-   **mvr** favours the minimum-volume solution among equally good ones and
    requires closure (ConstraintNorm). Without pure samples, it reduced the
    spread of solutions from different starting points from ~7% to ~0.3%
    with an unchanged fit (mvr=1.0). Typical values 0.1-1.
-   **mcr_bands** reports the feasible range of each component's signal
    contribution under non-negativity and closure only; other constraints
    used in the fit (unimodality, equality, kinetics, mvr) narrow the true
    range further.
