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
crystallisation, weighting by measured uncertainties, ambiguity analysis
and XAS fit-quality metrics. See the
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

-   Regularization

    -   Minimum-volume regularization (``McrAR(mvr=...)``)

-   Initialization (``McrAR.fit(D, init=..., n_components=...)``)

    -   SIMPLISMA, successive projection algorithm (SPA), evolving factor
        analysis (EFA)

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

-   Error metrics / fit quality (``pymcr.metrics``)

    -   Mean-squared error (default loss function)
    -   Lack of fit (LOF), R-factor (as in Athena/Larch linear-combination
        fitting), variance explained, chi-square and reduced chi-square, for
        the whole dataset, per spectrum or per energy; ``fit_report``

-   Rotational ambiguity

    -   MCR-BANDS feasible ranges (``pymcr.ambiguity.mcr_bands``)

-   Other options

    -   Fix known targets (C and/or ST, and let others vary)
    -   Read and write text files with the energy in the first column and one
        spectrum per column (``pymcr.fileio.load_columns``, ``save_columns``)

What it **does** do:

-   Approximate the concentration and spectral matrices via minimization routines.
    This is the core the MCR-ALS methods.
-   Enable the application of constraints: sum-to-one (closure),
    non-negativity, normalization, maximum limits, known values,
    unimodality and kinetic models.
-   Help choose the number of components and the initial estimates, and
    assess the fit quality and the rotational ambiguity of the result.

What it **does not** do:

-   Decide the number of components for you. The statistical tests count
    independent signals, which can include instrumental or thermal effects
    as well as chemical species, so the choice needs judgement.
-   Provide a graphical user interface. For other MCR-ALS packages see:

    - In MATLAB: https://mcrals.wordpress.com/
    - In R: https://cran.r-project.org/web/packages/ALS/index.html

Dependencies
------------

**Note**: These are the developmental system specs. Older versions of certain
packages may work.

-   python >= 3.4

    - Tested with 3.4.6, 3.5.4, 3.6.3, 3.6.5, 3.7.1; the current development
      version with 3.12

-   numpy (1.9.3)

    - Tested with 1.12.1, 1.13.1, 1.13.3, 1.14.3, 1.14.6; the current
      development version with 2.4

-   scipy (1.0.0)

    - Tested with 1.0.0, 1.0.1, 1.1.0; the current development version
      with 1.17

-   matplotlib, optional: plots in ``pymcr.simplisma`` and the example
    notebooks

-   scikit-learn, optional (0.2.0): only for scikit-learn regressors

Known Issues
------------


Installation
------------

Using pip (hard install)
~~~~~~~~~~~~~~~~~~~~~~~~

.. code::

    # Only Python 3.* installed
    pip install pyMCR

    # If you have both Python 2.* and 3.* you may need
    pip3 install pyMCR

Using pip (soft install [can update with git])
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code::
    
    # Make new directory for pyMCR and enter it
    # Clone from github
    git clone https://github.com/usnistgov/pyMCR

    # Only Python 3.* installed
    pip install -e .

    # If you have both Python 2.* and 3.* you may need instead
    pip3 install -e .

    # To update in the future
    git pull

Using setuptools
~~~~~~~~~~~~~~~~

You will need to `download the repository <https://github.com/usnistgov/pyMCR>`_
or clone the repository with git:

.. code::
    
    # Make new directory for pyMCR and enter it
    # Clone from github
    git clone https://github.com/usnistgov/pyMCR

Perform the install:

.. code::

    python setup.py install

Logging
--------

**New in pyMCR 0.4.*, the logging module is now automatically loaded and setup during import (via __init__.py) to print messages**. You do not need to do the logger setup below.


**New in pyMCR 0.3.1**, Python's native logging module is now used to capture messages. Though this is not as 
convenient as print() statements, it has many advantages.

- Logging module docs: https://docs.python.org/3.7/library/logging.html
- Logging tutorial: https://docs.python.org/3.7/howto/logging.html#logging-basic-tutorial
- Logging cookbook: https://docs.python.org/3.7/howto/logging-cookbook.html#logging-cookbook

A simple example that prints simplified logging messages to the stdout (command line):

.. code:: python

    import sys
    import logging
    
    # Need to import pymcr or mcr prior to setting up the logger
    from pymcr.mcr import McrAR

    logger = logging.getLogger('pymcr')
    logger.setLevel(logging.DEBUG)

    # StdOut is a "stream"; thus, StreamHandler
    stdout_handler = logging.StreamHandler(stream=sys.stdout)

    # Set the message format. Simple and removing log level or date info
    stdout_format = logging.Formatter('%(message)s')  # Just a basic message akin to print statements
    stdout_handler.setFormatter(stdout_format)

    logger.addHandler(stdout_handler)

    # Begin your code for pyMCR below
    

To show only warnings (e.g. in notebooks), set the level **after** importing pyMCR,
because the import sets it:

.. code:: python

    import logging
    import pymcr
    logging.getLogger('pymcr').setLevel(logging.WARNING)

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
    (nucleation and growth, several temperatures)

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
