.. _api:

API Reference
=============

This is not an exhaustive list of classes and functions,
but rather those most likely to be of interest to users and developer.
See :ref:`genindex` and :ref:`modindex` for a full list.

:mod:`pymcr.condition`: Functions to condition / preprocess data
---------------------------------------------------------------------

.. automodule:: pymcr.condition


Functions
~~~~~~~~~
.. currentmodule:: pymcr.condition

.. autosummary::
    

    pymcr.condition.standardize


:mod:`pymcr.constraints`: Built-in constraints
-----------------------------------------------

.. automodule:: pymcr.constraints

Classes
~~~~~~~
.. currentmodule:: pymcr.constraints

.. autosummary::
    
    pymcr.constraints.ConstraintNonneg
    pymcr.constraints.ConstraintCumsumNonneg
    pymcr.constraints.ConstraintZeroEndPoints
    pymcr.constraints.ConstraintZeroCumSumEndPoints
    pymcr.constraints.ConstraintNorm
    pymcr.constraints.ConstraintReplaceZeros
    pymcr.constraints.ConstraintCutBelow
    pymcr.constraints.ConstraintCompressBelow
    pymcr.constraints.ConstraintCutAbove
    pymcr.constraints.ConstraintCompressAbove
    pymcr.constraints.ConstraintPlanarize
    pymcr.constraints.ConstraintEqual
    pymcr.constraints.ConstraintUnimodal
    pymcr.constraints.ConstraintKinetic

:mod:`pymcr.mcr`: MCR Main Class for Computation
-----------------------------------------------------

.. automodule:: pymcr.mcr

Classes
~~~~~~~
.. currentmodule:: pymcr.mcr

.. autosummary::
    
    pymcr.mcr.McrAR

:mod:`pymcr.metrics`: Metrics used in pyMCR
--------------------------------------------

.. automodule:: pymcr.metrics


Functions
~~~~~~~~~
.. currentmodule:: pymcr.metrics

.. autosummary::
    

    pymcr.metrics.mse
    pymcr.metrics.r_factor
    pymcr.metrics.lof
    pymcr.metrics.variance_explained
    pymcr.metrics.chi_square
    pymcr.metrics.reduced_chi_square
    pymcr.metrics.fit_report

:mod:`pymcr.regressors`: Built-in regression methods
-----------------------------------------------------

.. automodule:: pymcr.regressors

Classes
~~~~~~~
.. currentmodule:: pymcr.regressors

.. autosummary::
    
    pymcr.regressors.LinearRegression
    pymcr.regressors.OLS
    pymcr.regressors.NNLS

:mod:`pymcr.factor`: Factor analysis (rank, target transformation, EFA)
-----------------------------------------------------------------------

.. automodule:: pymcr.factor

.. currentmodule:: pymcr.factor

.. autosummary::

    pymcr.factor.rank_statistics
    pymcr.factor.target_transform
    pymcr.factor.efa

:mod:`pymcr.spa`: Successive projection algorithm
--------------------------------------------------

.. automodule:: pymcr.spa

.. currentmodule:: pymcr.spa

.. autosummary::

    pymcr.spa.spa

:mod:`pymcr.kinetics`: Kinetic models for hard-soft MCR
--------------------------------------------------------

.. automodule:: pymcr.kinetics

.. currentmodule:: pymcr.kinetics

.. autosummary::

    pymcr.kinetics.FirstOrderKinetics
    pymcr.kinetics.MassActionKinetics
    pymcr.kinetics.FinkeWatzky
    pymcr.kinetics.SolidStateKinetics
    pymcr.kinetics.Gualtieri
    pymcr.kinetics.smooth_temperature

:mod:`pymcr.ambiguity`: Rotational ambiguity (MCR-BANDS)
---------------------------------------------------------

.. automodule:: pymcr.ambiguity

.. currentmodule:: pymcr.ambiguity

.. autosummary::

    pymcr.ambiguity.mcr_bands

:mod:`pymcr.noise`: Uncertainty models for weighted MCR
--------------------------------------------------------

.. automodule:: pymcr.noise

.. currentmodule:: pymcr.noise

.. autosummary::

    pymcr.noise.separable_sigma
    pymcr.noise.floor_sigma

:mod:`pymcr.outliers`: Bad spectra and glitches
-----------------------------------------------

.. automodule:: pymcr.outliers

.. currentmodule:: pymcr.outliers

.. autosummary::

    pymcr.outliers.neighbour_outliers
    pymcr.outliers.residual_outliers
    pymcr.outliers.outlier_sigma

:mod:`pymcr.fileio`: Spectra stored as columns in text files
-------------------------------------------------------------

.. automodule:: pymcr.fileio

.. currentmodule:: pymcr.fileio

.. autosummary::

    pymcr.fileio.load_columns
    pymcr.fileio.save_columns
