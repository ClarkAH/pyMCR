.. -*- mode: rst -*-

.. image:: https://github.com/CCampJr/pyMCR/actions/workflows/python-app.yml/badge.svg
    :alt: pytest
    :target: https://github.com/CCampJr/pyMCR/actions/workflows/python-app.yml
    
.. image:: https://codecov.io/gh/CCampJr/pyMCR/branch/master/graph/badge.svg
    :alt: Codecov
    :target: https://codecov.io/gh/CCampJr/pyMCR

.. image:: https://img.shields.io/pypi/pyversions/pyMCR.svg
    :alt: PyPI - Python Version
    :target: https://pypi.org/project/pyMCR/

.. image:: https://img.shields.io/pypi/v/pyMCR.svg
    :alt: PyPI Project Page
    :target: https://pypi.org/project/pyMCR/

.. image:: https://anaconda.org/conda-forge/pymcr/badges/version.svg
    :alt: Anaconda Cloud
    :target: https://anaconda.org/conda-forge/pymcr

.. image:: https://img.shields.io/badge/License-NIST%20Public%20Domain-green.svg
    :alt: NIST Public Domain
    :target: https://github.com/usnistgov/pyMCR/blob/master/LICENSE.md

pyMCR: Multivariate Curve Resolution in Python
===============================================================

Documentation available online at https://pages.nist.gov/pyMCR

Software DOI: https://doi.org/10.18434/M32064

Manuscript DOI: https://doi.org/10.6028/jres.124.018

pyMCR is a small package for performing multivariate curve resolution.
It implements an alternating regression scheme (MCR-AR). The most common
implementation is with ordinary least-squares regression, MCR-ALS.

MCR with non-negativity constraints on both matrices is the same as non-negative matrix factorization (NMF). Historically,
other names were used for MCR as well:

-   Self modeling mixture analysis (SMMA)
-   Self modeling curve resolution (SMCR)

This version adds tools aimed at time- and temperature-resolved spectroscopy,
in particular in-situ X-ray absorption spectroscopy (XAS/QEXAFS) with tens of
thousands of spectra: component-number estimation, automatic initialization,
chemical constraints, kinetic (hard-soft) modelling of reactions and
crystallisation, weighting by measured uncertainties, outlier detection,
ambiguity analysis and XAS fit-quality metrics. See the
`XAS tutorial notebooks <./Examples/xas_tutorial>`_.

Available methods:

-   Regressors:

    -   `Ordinary least squares <https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html>`_ (default)
    -   Non-negatively constrained least squares (``NNLS``). Exact, with the
        same solutions as `scipy.optimize.nnls
        <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html>`_,
        but solving all spectra together (much faster for large datasets)
    -   Weighted versions of both, with per-spectrum, per-energy or
        per-element weights
    -   Native support for `scikit-learn linear model regressors
        <http://scikit-learn.org/stable/modules/linear_model.html>`_
        (e.g., `LinearRegression <http://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares>`_,
        `RidgeRegression <http://scikit-learn.org/stable/modules/linear_model.html#ridge-regression>`_,
        `Lasso <http://scikit-learn.org/stable/modules/linear_model.html#lasso>`_)

-   Constraints

    -   Non-negativity
    -   Normalization (e.g., closure: fractions sum to one)
    -   Equality: known values of C or S^T (``ConstraintEqual``)
    -   Unimodality, e.g. of intermediates (``ConstraintUnimodal``)
    -   Kinetic models (``ConstraintKinetic``, see below)
    -   Zero end-points
    -   Zero (approx) end-points of cumulative summation (can specify nodes as well)
    -   Non-negativity of cumulative summation
    -   Compress or cut values above or below a threshold value
    -   Replace sum-across-features samples (e.g., 0 concentration) with prescribed target
    -   Enforce a plane ("planarize"). E.g., a concentration image is a plane.

-   Kinetic (hard-soft) modelling (``ConstraintKinetic``, ``pymcr.kinetics``)

    -   The concentrations follow a kinetic model at every iteration; the
        spectra stay free. Gives rate constants and activation energies and
        removes most of the rotational ambiguity
    -   Ready-made models: first-order and general mass-action reaction
        networks (written as equations, e.g. ``'I + Z -> 2 Z'``),
        Finke-Watzky nucleation and autocatalytic growth, solid-state models
        (Avrami/JMAK, Prout-Tompkins, reaction order, contracting geometry,
        diffusion, Sestak-Berggren) and the Gualtieri crystallisation model;
        or any function ``params -> C``
    -   Arrhenius temperature dependence for isothermal runs or temperature
        programs of any shape; several experiments fitted together with
        shared or per-run parameters; smoothing of measured temperature
        logs (``smooth_temperature``)
    -   Parameter uncertainties and correlations; a fast, robust parameter
        fit (reused Jacobians, scaled parameters)
    -   Per-spectrum weights in the parameter fit
        (``ConstraintKinetic(row_weights=...)``), set automatically by
        ``fit(..., robust=...)`` so that outlier spectra do not bias the
        rate constants

-   Regularization

    -   Minimum-volume regularization (``McrAR(mvr=...)``)

-   Initialization (``McrAR.fit(D, init=..., n_components=...)``)

    -   SIMPLISMA, successive projection algorithm (SPA), evolving factor
        analysis (EFA)
    -   Also usable on their own: purest variables with SIMPLISMA
        (``pymcr.simplisma.simplisma.pure``), purest spectra with SPA
        (``pymcr.spa.spa``)

-   Factor analysis (``pymcr.factor``)

    -   Number of components: Malinowski real error, IND and F-test
        (``rank_statistics``); singular values (``simplisma.svd``)
    -   Evolving factor analysis (``efa``)
    -   Target testing of reference spectra with SPOIL (``target_transform``)

-   Measurement uncertainties (``McrAR.fit(D, ..., sigma=...)``)

    -   Weighted MCR-ALS with a scalar, per-spectrum, per-energy or
        per-element uncertainty
    -   Noise models: separable approximation of a measured uncertainty,
        uncertainty floor (``pymcr.noise``)

-   Outliers (``pymcr.outliers``)

    -   Detection of bad spectra and glitched energy points, before any
        MCR without a model (``neighbour_outliers``) or from the residuals
        of a fit (``residual_outliers``); conservative by default
    -   Down-weighting instead of removal (``outlier_sigma``, for
        ``fit(sigma=...)``); nothing changes when nothing is flagged
    -   Three ways of down-weighting: ``'huber'`` (weight / excess,
        default), ``'inflate'`` (weight / excess²), ``'hard'`` (practically
        rejected); a spectrum keeps its place and its fractions
    -   Safeguards: consecutive deviating spectra (a fast change, a
        short-lived species), residuals shared with the neighbouring
        spectra, and energy points whose residual changes smoothly in time
        (a model misfit, e.g. a missing component) are reported as
        suspect with a warning, never down-weighted; at most 5 % of the
        data can be down-weighted
    -   Outliers kept out of the automatic initial estimates
        (``fit(..., init_exclude=...)``)
    -   Phase 1, step by step: detect, inspect, ``outlier_sigma``, refit,
        check
    -   Phase 2, in one call: ``McrAR.fit(..., robust='huber')``: detection
        before the fit, then alternating fits and residual checks until
        the flags no longer change, every refit from the original start;
        identical to an ordinary fit when nothing is flagged; also applied
        to the parameter fit of kinetic models. Results in ``outliers_``,
        ``robust_sigma_`` and ``robust_history_``
    -   Fit quality without the flagged data
        (``fit_report(..., outliers=...)``)

-   Error metrics / fit quality (``pymcr.metrics``)

    -   Mean-squared error (default loss function)
    -   Lack of fit (LOF), R-factor (as in Athena/Larch linear-combination
        fitting), variance explained, chi-square and reduced chi-square, for
        the whole dataset, per spectrum or per energy; ``fit_report``

-   Rotational ambiguity

    -   MCR-BANDS feasible ranges (``pymcr.ambiguity.mcr_bands``)

-   Other options

    -   Fix known targets (C and/or ST, and let others vary)
    -   Data conditioning: standardization (``pymcr.condition.standardize``)
    -   Progress messages on request (``fit(..., verbose=True)``, see
        Logging below)
    -   Read and write text files with the energy in the first column and one
        spectrum per column (``pymcr.fileio.load_columns``, ``save_columns``)

What it **does** do:

-   Approximate the concentration and spectral matrices via minimization routines.
    This is the core the MCR-ALS methods.
-   Enable the application of constraints in a user-defined order:
    sum-to-one (closure), non-negativity, normalization, maximum limits,
    known values, unimodality and kinetic models.
-   Help choose the number of components and the initial estimates, find
    and down-weight outliers, and assess the fit quality and the rotational
    ambiguity of the result.

What it **does not** do:

-   Decide the number of components for you. The statistical tests count
    independent signals, which can include instrumental or thermal effects
    as well as chemical species, so the choice needs judgement.
-   Provide a graphical user interface. For other MCR-ALS packages see:

    - In MATLAB: https://mcrals.wordpress.com/
    - In R: https://cran.r-project.org/web/packages/ALS/index.html

Dependencies
------------

**Note**: These are the versions tested by the continuous integration
(GitHub Actions) and in development. Older versions of NumPy and SciPy may
work.

-   python >= 3.10

    - Tested with 3.10, 3.11, 3.12 and 3.13

-   numpy

    - Tested with 2.2 (Python 3.10) to 2.5

-   scipy

    - Tested with 1.15 (Python 3.10) to 1.18

-   matplotlib, optional: plots in ``pymcr.simplisma`` and the example
    notebooks

-   scikit-learn, optional (0.2.0): only for scikit-learn regressors

Known Issues
------------


Installation
------------

**Note**: the ``pyMCR`` releases on PyPI and conda-forge are the upstream
NIST version (https://github.com/usnistgov/pyMCR). They do not include the
XAS, kinetics and other tools described above; install this version from
https://github.com/ClarkAH/pyMCR instead.

Using pip (hard install)
~~~~~~~~~~~~~~~~~~~~~~~~

.. code::

    pip install git+https://github.com/ClarkAH/pyMCR

Using pip (soft install [can update with git])
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code::

    # Clone from github and enter the new directory
    git clone https://github.com/ClarkAH/pyMCR
    cd pyMCR

    pip install -e .

    # To update in the future
    git pull

Upstream version
~~~~~~~~~~~~~~~~

.. code::

    pip install pyMCR

Logging
--------

pyMCR reports progress through Python's native logging module (loggers
``pymcr``, ``pymcr.mcr``, ``pymcr.simplisma``, ...). Importing pyMCR does
not configure logging, so by default only warnings are shown.

-   ``McrAR.fit(..., verbose=True)`` and ``simplisma.pure(..., verbose=True)``
    print their messages (iterations, exit reason, selected variables) to
    stdout.
-   To see all messages, including the exit reason of every fit, or to send
    them elsewhere, configure logging; pyMCR then uses that configuration:

.. code:: python

    import logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')   # all INFO messages
    # or only pyMCR's, e.g. to a file:
    logger = logging.getLogger('pymcr')
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.FileHandler('pymcr.log'))

- Logging module docs: https://docs.python.org/3/library/logging.html
- Logging tutorial: https://docs.python.org/3/howto/logging.html#logging-basic-tutorial

Usage
-----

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

A typical set-up for normalized XAS spectra (one spectrum per row of ``D``),
with an automatic initial estimate, closure and measured uncertainties:

.. code:: python

    from pymcr.mcr import McrAR
    from pymcr.regressors import NNLS
    from pymcr.constraints import ConstraintNonneg, ConstraintNorm
    from pymcr.noise import separable_sigma
    from pymcr.metrics import fit_report

    sigma_model, info = separable_sigma(sigma_measured)   # smooth noise model

    mcrar = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=300,
                  c_constraints=[ConstraintNonneg(), ConstraintNorm()],
                  st_constraints=[ConstraintNonneg()])
    mcrar.fit(D, init='spa', n_components=3, sigma=sigma_model)

    report = fit_report(mcrar.C_opt_, mcrar.ST_opt_, D, mcrar.D_opt_,
                        sigma=sigma_model)
    print(report['lof'], report['r_factor'], report['reduced_chi_square'])

The same fit, protected against outlier spectra and monochromator glitches:
they are found, down-weighted (not removed) and kept out of the initial
estimate; with no outliers the result is identical to the fit above:

.. code:: python

    mcrar.fit(D, init='spa', n_components=3, sigma=sigma_model,
              robust='huber', robust_kwargs={'runs': run_number})
    print(mcrar.outliers_['spectra'], mcrar.outliers_['energies'])
    report = fit_report(mcrar.C_opt_, mcrar.ST_opt_, D, sigma=sigma_model,
                        outliers=mcrar.outliers_)

or step by step, to inspect every stage:

.. code:: python

    from pymcr.outliers import neighbour_outliers, residual_outliers, outlier_sigma

    res = neighbour_outliers(D, sigma=sigma_model)   # before any MCR
    sig = outlier_sigma(res, sigma_model)            # only flagged items change
    mcrar.fit(D, init='spa', n_components=3, sigma=sig,
              init_exclude=res['spectra'])
    check = residual_outliers(D, mcrar.D_opt_, sigma=sigma_model)

A kinetic (hard-soft) fit, e.g. precursor -> intermediate, then nucleation
and autocatalytic growth, for several isothermal runs stacked in ``D`` (time
``t`` restarting at every run, temperature in kelvin):

.. code:: python

    from pymcr.constraints import ConstraintKinetic
    from pymcr.kinetics import MassActionKinetics

    mech = MassActionKinetics(t, ['P -> I', 'I -> Z', 'I + Z -> 2 Z'],
                              rate_names=['1', 'n', 'g'],
                              temperature=T_kelvin, runs=run_number)
    kin = ConstraintKinetic(mech, mech.pack({'log10_k1': -1.5, 'log10_kn': -5,
                                             'log10_kg': -2, 'Ea1': 50,
                                             'Ean': 50, 'Eag': 50}))
    hs = McrAR(c_regr=NNLS(), st_regr=NNLS(), max_iter=100,
               c_constraints=[ConstraintNonneg(), kin],
               st_constraints=[ConstraintNonneg()])
    hs.fit(D, ST=mcrar.ST_opt_)              # start from a soft MCR result
    print(mech.as_dict(kin.params_), kin.params_std_)

For a measured temperature log, pass
``pymcr.kinetics.smooth_temperature(t, T, runs=run_number)`` instead of the raw
readings.

Example Results
---------------

Command line and Jupyter notebook examples are provided in the ``Examples/`` folder. Examples of instantiating
the McrAR class with different regressors available in the `documentation <https://pages.nist.gov/pyMCR>`_ .

``Examples/xas_tutorial/`` contains a series of executed notebooks on in-situ
XAS data, from the basics of MCR-ALS to a complete analysis. They use a
simulated Cu K-edge QEXAFS experiment (temperature-programmed reduction of
CuO in H2) and a simulated Zn K-edge experiment (crystallisation of the
metal-organic framework ZIF-8 at four temperatures), both also provided as
tab-separated text files:

-   ``00`` the example dataset; ``01`` MCR-ALS basics and fit quality;
    ``02`` number of components and initialization; ``03`` constraints;
    ``04`` measured uncertainties; ``05`` kinetic hard-soft MCR;
    ``06`` rotational ambiguity and minimum-volume MCR; ``07`` large
    datasets; ``08`` a complete workflow; ``09`` kinetic models
    (nucleation and growth, several temperatures); ``10`` outliers (bad
    spectra and glitches: their effect on MCR results and on the rate
    constants of a kinetic fit, step-by-step and automatic
    down-weighting, safeguards)

From ``Examples/Demo.ipynb``:

.. image:: ./Examples/mcr_spectra_retr.png

.. image:: ./Examples/mcr_conc_retr.png


Citing this Software
--------------------

If you use *pyMCR*, citing the following article is much appreciated:

-   `C. H. Camp Jr., "pyMCR: A Python Library for Multivariate Curve Resolution 
    Analysis with Alternating Regression (MCR-AR)", Journal of Research of 
    National Institute of Standards and Technology 124, 1-10 (2019)
    <https://doi.org/10.6028/jres.124.018>`_.


References
----------

-   `W. H. Lawton and E. A. Sylvestre, "Self Modeling Curve Resolution", 
    Technometrics 13, 617–633 (1971). <https://www.jstor.org/stable/1267173>`_
-   https://mcrals.wordpress.com/theory/
-   `J. Jaumot, R. Gargallo, A. de Juan, and R. Tauler, "A graphical user-friendly 
    interface for MCR-ALS: a new tool for multivariate curve resolution in
    MATLAB", Chemometrics and Intelligent Laboratory Systems 76, 101-110 
    (2005). <http://www.sciencedirect.com/science/article/pii/S0169743904002874>`_
-   `J. Felten, H. Hall, J. Jaumot, R. Tauler, A. de Juan, and A. Gorzsás, 
    "Vibrational spectroscopic image analysis of biological material using 
    multivariate curve resolution–alternating least squares (MCR-ALS)", Nature Protocols 
    10, 217-240 (2015). <https://www.nature.com/articles/nprot.2015.008>`_
    

LICENSE
----------
This software was developed by employees of the National Institute of Standards 
and Technology (NIST), an agency of the Federal Government. Pursuant to 
`title 17 United States Code Section 105 <http://www.copyright.gov/title17/92chap1.html#105>`_, 
works of NIST employees are not subject to copyright protection in the United States and are 
considered to be in the public domain. Permission to freely use, copy, modify, 
and distribute this software and its documentation without fee is hereby granted, 
provided that this notice and disclaimer of warranty appears in all copies.

THE SOFTWARE IS PROVIDED 'AS IS' WITHOUT ANY WARRANTY OF ANY KIND, EITHER 
EXPRESSED, IMPLIED, OR STATUTORY, INCLUDING, BUT NOT LIMITED TO, ANY WARRANTY 
THAT THE SOFTWARE WILL CONFORM TO SPECIFICATIONS, ANY IMPLIED WARRANTIES OF 
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND FREEDOM FROM INFRINGEMENT, 
AND ANY WARRANTY THAT THE DOCUMENTATION WILL CONFORM TO THE SOFTWARE, OR ANY 
WARRANTY THAT THE SOFTWARE WILL BE ERROR FREE. IN NO EVENT SHALL NIST BE LIABLE 
FOR ANY DAMAGES, INCLUDING, BUT NOT LIMITED TO, DIRECT, INDIRECT, SPECIAL OR 
CONSEQUENTIAL DAMAGES, ARISING OUT OF, RESULTING FROM, OR IN ANY WAY CONNECTED 
WITH THIS SOFTWARE, WHETHER OR NOT BASED UPON WARRANTY, CONTRACT, TORT, OR 
OTHERWISE, WHETHER OR NOT INJURY WAS SUSTAINED BY PERSONS OR PROPERTY OR 
OTHERWISE, AND WHETHER OR NOT LOSS WAS SUSTAINED FROM, OR AROSE OUT OF THE 
RESULTS OF, OR USE OF, THE SOFTWARE OR SERVICES PROVIDED HEREUNDER.

Contact
-------
Charles H Camp Jr: `charles.camp@nist.gov <mailto:charles.camp@nist.gov>`_

Contributors
-------------

-   Charles H Camp Jr
-   Charles Le Losq (charles.lelosq@anu.edu.au)
-   Robert Kern (rkern@enthought.com)
-   Joshua Taillon (joshua.taillon@nist.gov)
-   Adam H Clark (adam.clark@psi.ch): XAS tools, kinetic modelling and
    tutorial notebooks
