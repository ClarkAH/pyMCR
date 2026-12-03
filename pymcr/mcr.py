""" MCR Main Class for Computation"""
import sys as _sys

import numpy as _np
import logging as _logging

from pymcr.regressors import OLS, NNLS
from pymcr.constraints import ConstraintNorm
from pymcr.constraints import ConstraintNonneg
from pymcr.metrics import mse
from pymcr._verbose import with_verbose_output as _with_verbose_output

_INIT_METHODS = ('simplisma', 'spa', 'efa')


def _check_init_data(D, n_components, init, max_offset=0):
    """ Validate D and n_components for an automatic initializer """
    D = _np.asarray(D, dtype=float)
    if D.ndim != 2:
        raise ValueError('D must be a 2D array (n_samples, n_features) for '
                         'initialization; got shape {}'.format(D.shape))
    if not _np.all(_np.isfinite(D)):
        raise ValueError('D contains NaN or inf; cannot initialize')
    n_samples, n_features = D.shape

    if (isinstance(n_components, (bool, _np.bool_)) or
            not isinstance(n_components, (int, _np.integer))):
        raise TypeError('n_components must be an integer when '
                        "init={!r}; got {!r}".format(init, n_components))
    max_components = min(n_samples, n_features) - max_offset
    if not 1 <= n_components <= max_components:
        raise ValueError('n_components must satisfy 1 <= n_components <= '
                         'min(n_samples, n_features){} = {}; got {}'.format(
                             ' - 1' if max_offset else '', max_components,
                             n_components))
    return D


def _init_rows(D, n_components, init, exclude):
    """ Validated D and the indices of its rows an initializer may select
    from (all rows when exclude is None) """
    if exclude is None:
        D = _check_init_data(D, n_components, init)
        return D, _np.arange(D.shape[0])
    from pymcr.spa import _keep_indices
    D = _np.asarray(D, dtype=float)
    if D.ndim != 2:
        _check_init_data(D, n_components, init)      # raises
    keep = _keep_indices(D.shape[0], exclude)
    _check_init_data(D[keep], n_components, init)
    return D, keep


def _simplisma_init_st(D, n_components, noise=5.0, return_idx=False,
                       exclude=None):
    """
    Initial S^T estimate from SIMPLISMA, without plotting or printing.

    Parameters
    ----------
    D : ndarray
        Data matrix, shape (n_samples, n_features)

    n_components : int
        Number of pure components to select (1 <= n_components <=
        min(n_samples, n_features))

    noise : float
        SIMPLISMA allowed-noise offset, in percent of the maximum mean
        spectrum value (>= 0).

    return_idx : bool
        Also return the selected sample indices

    exclude : array-like of int or bool, optional
        Rows of D never to select (e.g. outliers)

    Returns
    -------
    ST : ndarray
        Shape (n_components, n_features). Each row is one of the purest
        sample spectra (rows) of D.
    idx : list of int
        Only if return_idx: the selected rows of D
    """
    from pymcr.simplisma import _purest_variables

    D, keep = _init_rows(D, n_components, 'simplisma', exclude)
    if (isinstance(noise, (bool, _np.bool_)) or
            not isinstance(noise, (int, float, _np.integer, _np.floating)) or
            not _np.isfinite(noise) or noise < 0):
        raise ValueError('simplisma_noise must be a finite number >= 0; '
                         'got {!r}'.format(noise))

    # SIMPLISMA selects columns of (n_features, n_samples) data
    if exclude is None:
        idx = _purest_variables(D.T, int(n_components), float(noise))
    else:
        idx = [int(keep[i]) for i in
               _purest_variables(D[keep].T, int(n_components), float(noise))]
    ST = D[idx]
    return (ST, idx) if return_idx else ST


def _spa_init_st(D, n_components, exclude=None):
    """ Initial S^T from SPA (preconditioned); returns (ST, idx) """
    from pymcr.spa import spa

    D, keep = _init_rows(D, n_components, 'spa', exclude)
    if exclude is None:
        idx = spa(D, int(n_components))
    else:
        idx = [int(keep[i]) for i in spa(D[keep], int(n_components))]
    return D[idx], idx


def _efa_init_c(D, n_components):
    """ Initial C from evolving factor analysis (ordered samples) """
    import warnings as _warnings
    from pymcr.factor import efa

    D = _check_init_data(D, n_components, 'efa', max_offset=1)
    res = efa(D, int(n_components))
    empty = _np.flatnonzero(~res['present'].any(axis=0))
    if empty.size:
        _warnings.warn('EFA found no window above the noise threshold for '
                       'component(s) {}; their initial concentrations are 0. '
                       'n_components may be too large.'.format(
                           empty.tolist()), UserWarning, stacklevel=3)
    return res['C']


# create logger for mcr.py and set default level
_logger = _logging.getLogger(__name__)


class McrAR:
    """
    Multivariate Curve Resolution - Alternating Regression

    D = CS^T


    Parameters
    ----------
    c_regr : str, class
        Instantiated regression class (or string, see Notes) for calculating
        the C matrix. Default (None): a new OLS()

    st_regr : str, class
        Instantiated regression class (or string, see Notes) for calculating
        the S^T matrix. Default (None): a new OLS()

    fit_kwargs : dict
        kwargs sent to fit and fit_transform methods

    c_fit_kwargs : dict
        kwargs sent to c_regr.fit method

    st_fit_kwargs : dict
        kwargs sent to st_regr.fit method

    c_constraints : list
        List of constraints applied to calculation of C matrix.
        Default (None): [ConstraintNonneg()]; pass [] for no constraints

    st_constraints : list
        List of constraints applied to calculation of S^T matrix.
        Default (None): [ConstraintNonneg()]; pass [] for no constraints

    max_iter : int
        Maximum number of iterations. One iteration calculates both C and S^T

    err_fcn : function
        Function to calculate error/differences after each least squares
        calculation (ie twice per iteration). Outputs to err attribute.
        Lower must be better. See pymcr.metrics (mse, r_factor, lof,
        chi_square, reduced_chi_square); all give the same solution, but
        tol_err_change is in units of the chosen metric.

    tol_increase : float
        Factor increase to allow in err attribute. Set to 0 for no increase
        allowed. E.g., setting to 1.0 means the err can double per iteration.

    tol_n_increase : int
        Number of consecutive iterations for which the err attribute can
        increase

    tol_err_change : float
        If err changes less than tol_err_change, per iteration, break.

    tol_n_above_min : int
        Number of half-iterations that can be performed without reaching a
        new error-minimum

    mvr : float, optional
        Minimum-volume regularization weight (default None: off). Each S^T
        step then minimizes ||D - C S^T||^2 + lambda * log det(S^T S + delta I),
        favouring the tightest (minimum-volume) of the equally good solutions
        (Fu, Huang, Sidiropoulos & Ma, IEEE Signal Process. Mag. 36, 59
        (2019)). mvr is relative: lambda = mvr * ||D - C0 S0^T||^2 /
        volume(S0) for the initial estimate, so mvr ~ 0.01-0.5. Requires the
        scale to be fixed by closure on C (ConstraintNorm in c_constraints),
        otherwise S^T shrinks while C grows. With mvr, err records the
        regularized objective, not err_fcn.

    mvr_delta : float
        delta in log det(S^T S + delta I), relative to the mean of
        diag(S0^T S0) of the initial estimate. Default 0.1.

    Attributes
    ----------
    err : list
        List of calculated errors (from err_fcn) after each least squares (ie
        twice per iteration)

    C_ : ndarray [n_samples, n_targets]
        Most recently calculated C matrix (that did not cause a tolerance
        failure)

    ST_ : ndarray [n_targets, n_features]
        Most recently calculated S^T matrix (that did not cause a tolerance
        failure)

    components_ : ndarray [n_targets, n_features]
        Synonym for ST_, providing sklearn like compatibility

    C_opt_ : ndarray [n_samples, n_targets]
        [Optimal] C matrix for lowest err attribute

    ST_opt_ : ndarray [n_targets, n_features]
        [Optimal] ST matrix for lowest err attribute

    n_iter : int
        Total number of iterations performed

    n_features : int
        Total number of features, e.g. spectral frequencies.

    n_samples : int
        Total number of samples (e.g., pixels)

    n_targets : int
        Total number of targets (e.g., pure analytes)

    n_iter_opt : int
        Iteration when optimal C and ST calculated

    exit_max_iter_reached : bool
        Exited iterations due to maximum number of iteration reached (max_iter
        parameter)

    exit_tol_increase : bool
        Exited iterations due to maximum fractional increase in error metric
        (via err_fcn)

    exit_tol_n_increase : bool
        Exited iterations due to maximum number of consecutive increases in
        error metric (via err fcn)

    exit_tol_err_change : bool
        Exited iterations due to error metric change that is smaller than
        tol_err_change

    exit_tol_n_above_min : bool
        Exited iterations due to maximum number of half-iterations for which
        the error metric increased above the minimum error

    Notes
    -----

    -   Built-in regressor classes (str can be used): OLS (ordinary least
        squares), NNLS (non-negatively constrained least squares). See
        mcr.regressors.
    -   Built-in regressor methods can be given as a string to c_regr, st_regr;
        though instantiating an imported class gives more flexibility.
    -   Setting any tolerance to None turns that check off

    """

    def __init__(self, c_regr=None, st_regr=None, fit_kwargs=None,
                 c_fit_kwargs=None, st_fit_kwargs=None, c_constraints=None,
                 st_constraints=None,
                 max_iter=50, err_fcn=mse,
                 tol_increase=0.0, tol_n_increase=10, tol_err_change=None,
                 tol_n_above_min=10, mvr=None, mvr_delta=0.1
                 ):
        """
        Multivariate Curve Resolution - Alternating Regression
        """

        # None -> a fresh default per instance (mutable defaults would be
        # shared between all McrAR objects)
        if c_regr is None:
            c_regr = OLS()
        if st_regr is None:
            st_regr = OLS()
        if c_constraints is None:
            c_constraints = [ConstraintNonneg()]
        if st_constraints is None:
            st_constraints = [ConstraintNonneg()]

        self.fit_kwargs = {} if fit_kwargs is None else fit_kwargs

        self.max_iter = max_iter

        self.tol_increase = tol_increase
        self.tol_n_increase = tol_n_increase
        self.tol_err_change = tol_err_change
        self.tol_n_above_min = tol_n_above_min

        self.err_fcn = err_fcn
        self.err = None

        if mvr is not None and (not _np.isfinite(mvr) or mvr < 0):
            raise ValueError('mvr must be None or a finite number >= 0')
        if not _np.isfinite(mvr_delta) or mvr_delta <= 0:
            raise ValueError('mvr_delta must be a finite number > 0')
        self.mvr = mvr
        self.mvr_delta = mvr_delta
        self.mvr_lambda_ = None
        self.mvr_delta_ = None
        self.init_idx_ = None
        self._sigma = None
        self._w_sep = None
        self.outliers_ = None
        self.robust_sigma_ = None
        self.robust_history_ = None
        self._in_robust = False

        self.c_constraints = list(c_constraints)
        self.st_constraints = list(st_constraints)

        self.c_regressor = self._check_regr(c_regr)
        self.st_regressor = self._check_regr(st_regr)
        self.c_fit_kwargs = {} if c_fit_kwargs is None else c_fit_kwargs
        self.st_fit_kwargs = {} if st_fit_kwargs is None else st_fit_kwargs

        self.C_ = None
        self.ST_ = None

        self.C_opt_ = None
        self.ST_opt_ = None
        self.n_iter_opt = None

        self.n_iter = None
        self.n_increase = None
        self.n_above_min = None

        self.exit_max_iter_reached = False
        self.exit_tol_increase = False
        self.exit_tol_n_increase = False
        self.exit_tol_err_change = False
        self.exit_tol_n_above_min = False

        # Saving every C or S^T matrix at each iteration
        # Could create huge memory usage
        self._saveall_st = False
        self._saveall_c = False
        self._saved_st = []
        self._saved_c = []

    def _check_regr(self, mth):
        """
            Check regressor method. If acceptable strings, instantiate and
            return object. If instantiated class, make sure it has a fit
            attribute.
        """
        if isinstance(mth, str):
            if mth.upper() == 'OLS':
                return OLS()
            elif mth.upper() == 'NNLS':
                return NNLS()
            else:
                raise ValueError('{} is unknown. Use NNLS or OLS.'.format(mth))
        elif hasattr(mth, 'fit'):
            return mth
        else:
            raise ValueError('Input class '
                             '{} does not have a \'fit\' method'.format(mth))

    @property
    def D_(self):
        """ D matrix with current C and S^T matrices """
        return _np.dot(self.C_, self.ST_)

    @property
    def D_opt_(self):
        """ D matrix with optimal C and S^T matrices """
        return _np.dot(self.C_opt_, self.ST_opt_)

    @property
    def n_features(self):
        """ Number of features """
        if self.ST_ is not None:
            return self.ST_.shape[-1]
        else:
            return None

    @property
    def n_targets(self):
        """ Number of targets """
        if self.C_ is not None:
            return self.C_.shape[1]
        else:
            return None

    @property
    def n_samples(self):
        """ Number of samples """
        if self.C_ is not None:
            return self.C_.shape[0]
        else:
            return None

    def _ismin_err(self, val):
        """ Is the current error the minimum """
        if len(self.err) == 0:
            return True
        else:
            return ([val > x for x in self.err].count(True) == 0)

    @_with_verbose_output('pymcr.mcr')
    def fit(self, D, C=None, ST=None, st_fix=None, c_fix=None, c_first=True,
            verbose=False, post_iter_fcn=None, post_half_fcn=None,
            init=None, n_components=None, simplisma_noise=5.0, sigma=None,
            init_exclude=None, robust=None, robust_iter=3,
            robust_kwargs=None):
        """
        Perform MCR-AR. D = CS^T. Solve for C and S^T iteratively.

        Parameters
        ----------
        D : ndarray
            D matrix

        C : ndarray
            Initial C matrix estimate. Only provide initial C OR S^T.

        ST : ndarray
            Initial S^T matrix estimate. Only provide initial C OR S^T.

        st_fix : list
            The spectral component numbers to keep fixed.

        c_fix : list
            The concentration component numbers to keep fixed.

        c_first : bool
            Calculate C first when both C and ST are provided. c_fix and st_fix
            must also be provided in this circumstance.

        verbose : bool
            Log iteration and per-least squares err results. See Notes.

        post_iter_fcn : function
            Function to perform after each iteration

        post_half_fcn : function
            Function to perform after half-iteration

        init : None, 'simplisma', 'spa' or 'efa'
            Opt-in automatic initial estimate, used instead of C/ST. Default
            None (C or ST must be provided, as before). No plots or printing.

            -   'simplisma': initial S^T = the n_components purest sample
                spectra (rows of D) selected by SIMPLISMA
            -   'spa': initial S^T = rows of D selected by the preconditioned
                successive projection algorithm (pymcr.spa); more robust to
                noisy or weak spectra
            -   'efa': initial C from evolving factor analysis
                (pymcr.factor.efa); samples must be in experimental order

            The selected rows are stored in init_idx_ (None for 'efa'). Must
            not be combined with C or ST (from fit or fit_kwargs): doing so
            raises TypeError.

        n_components : int
            Number of components for init. Required with init; it is never
            estimated (see pymcr.factor.rank_statistics). Must satisfy
            1 <= n_components <= min(n_samples, n_features) (minus 1 for
            'efa').

        simplisma_noise : float
            SIMPLISMA allowed-noise offset for init='simplisma', in percent of
            the maximum mean spectrum value. Default 5.0. Larger values
            reduce the preference for low-intensity (noisy) variables.

        sigma : float or ndarray, optional
            Noise standard deviation of D for weighted ALS (MCR-WALS;
            Wentzell et al., J. Chemometrics 20, 1 (2006)): each regression
            minimizes sum(((D - C S^T) / sigma)**2). A scalar, or an array
            broadcastable to D, e.g. (n_samples, 1) per spectrum or
            (1, n_features) per energy point. Requires pymcr OLS or NNLS
            regressors. err_fcn is then evaluated on D / sigma (e.g. mse
            becomes chi-square per element). Default None: unweighted.
            To down-weight outliers, see pymcr.outliers.outlier_sigma.

        init_exclude : array-like of int or bool, optional
            Rows of D that init='simplisma' or 'spa' must not select as
            initial spectra, e.g. outliers
            (pymcr.outliers.neighbour_outliers(D)['spectra']). Indices or a
            boolean mask. Not available for init='efa'.

        robust : None, 'huber', 'inflate' or 'hard'
            Opt-in down-weighting of outlier spectra and energy points
            (pymcr.outliers). Default None: an ordinary fit. Otherwise:

            1.  pymcr.outliers.neighbour_outliers finds outliers before the
                fit (needs spectra in time order; see robust_kwargs); they
                are down-weighted and never chosen by init.
            2.  Fit, then pymcr.outliers.residual_outliers on the residuals
                (with the sigma given here), then refit with the updated
                weights; repeated until the flagged spectra and energies no
                longer change, at most robust_iter times. With the
                neighbour test on, it decides which spectra are outliers
                (it compares them with their neighbours directly; residual
                flags count only for spectra it could not score), and the
                residual check adds energy points (glitches). With
                ``robust_kwargs={'neighbours': False}`` the residuals decide
                both; then fit to convergence, since an unconverged fit
                leaves its largest misfit at the most extreme spectra. Every refit starts
                from the same point as the first fit (the given C / S^T, or
                init without the flagged spectra; constraints with params_,
                e.g. ConstraintKinetic, from their initial parameters): a
                start from the previous, distorted solution would keep most
                of the distortion, because of rotational ambiguity.

            Weights come from pymcr.outliers.outlier_sigma with this method
            and multiply sigma (default 1), so the pymcr OLS or NNLS
            regressors are required once anything is flagged. Nothing
            changes if nothing is flagged. Constraints with a
            ``row_weights`` attribute (ConstraintKinetic) get the
            per-spectrum weights for the duration of the fit. Suspect
            blocks (pymcr.outliers) are never down-weighted; a warning lists
            them. Every stage is a complete fit with fixed weights, so err,
            C_opt_ etc. describe the last stage. Results: outliers_,
            robust_sigma_, robust_history_.

        robust_iter : int
            Maximum number of refits after the first robust fit (default 3).

        robust_kwargs : dict, optional
            Options for the detection: 'neighbours' (bool, default True:
            run neighbour_outliers before the first fit; set False when the
            spectra are not in time order, and then also
            'spectrum_window': None), 'runs', 'half_window',
            'spectrum_window', 'energy_window', 'threshold', 'min_ratio',
            'max_block_spectra', 'max_block_energies' (see
            pymcr.outliers), and for outlier_sigma 'max_fraction' and
            'hard_factor'.

        Notes
        -----

        -   Parameters to fit will SUPERCEDE anything in fit_kwargs, if provided during McrAR
            instantiation.
            -   Note that providing C (or ST) to fit_kwargs and providing ST (or C) to fit or
                fit_transform will raise an error.
            -   When in doubt, clear fit_kwargs via self.fit_kwargs = {}
            -   Does not affect verbose or c_first parameters
            -   init, n_components and simplisma_noise are only read from fit
                arguments, not fit_kwargs

        -   The c_constraints / st_constraints are also applied to the
            initial C / S^T estimate (a copy; the caller's arrays are not
            modified), so every recorded solution, including C_opt_ and
            ST_opt_, obeys them. Components listed in c_fix / st_fix keep
            their given values.

        -   pyMCR uses the native Python logging module (logger
            'pymcr.mcr'). With verbose=True the iteration and exit messages
            are printed to stdout, unless logging has been configured, in
            which case that configuration is used. With verbose=False only
            the exit reason is logged (level INFO), which is shown only if
            logging is configured to show INFO messages.

        """
        D = _np.asanyarray(D)
        if robust is not None:
            return self._fit_robust(
                D, dict(C=C, ST=ST, st_fix=st_fix, c_fix=c_fix,
                        c_first=c_first, verbose=verbose,
                        post_iter_fcn=post_iter_fcn,
                        post_half_fcn=post_half_fcn, init=init,
                        n_components=n_components,
                        simplisma_noise=simplisma_noise),
                sigma, init_exclude, robust, robust_iter, robust_kwargs)
        if robust_kwargs is not None:
            raise TypeError('robust_kwargs is only used with robust')
        if not getattr(self, '_in_robust', False):
            self.outliers_ = None
            self.robust_sigma_ = None
            self.robust_history_ = None
        if init is None:
            self.init_idx_ = None

        # Per-iteration messages only when verbose (printed: pymcr._verbose)
        def log_iter(*args):
            if verbose:
                _logger.info(*args)

        if self.fit_kwargs:
            temp = self.fit_kwargs.get('C')
            if (temp is not None) & (C is None):
                C = temp

            temp = self.fit_kwargs.get('ST')
            if (temp is not None) & (ST is None):
                ST = temp

            temp = self.fit_kwargs.get('st_fix')
            if (temp is not None) & (st_fix is None):
                st_fix = temp

            temp = self.fit_kwargs.get('c_fix')
            if (temp is not None) & (c_fix is None):
                c_fix = temp

            temp = self.fit_kwargs.get('post_iter_fcn')
            if (temp is not None) & (post_iter_fcn is None):
                post_iter_fcn = temp

            temp = self.fit_kwargs.get('post_half_fcn')
            if (temp is not None) & (post_half_fcn is None):
                post_half_fcn = temp

        if init is not None:
            if init not in _INIT_METHODS:
                raise ValueError('init must be None or one of {}; got '
                                 '{!r}'.format(_INIT_METHODS, init))
            if (C is not None) or (ST is not None):
                raise TypeError('init={!r} cannot be combined with a C or ST '
                                'estimate (including from fit_kwargs); '
                                'provide one or the other'.format(init))
            if n_components is None:
                raise TypeError('n_components must be provided when '
                                'init={!r}'.format(init))
            if init == 'simplisma':
                ST, self.init_idx_ = _simplisma_init_st(
                    D, n_components, noise=simplisma_noise, return_idx=True,
                    exclude=init_exclude)
            elif init == 'spa':
                ST, self.init_idx_ = _spa_init_st(D, n_components,
                                                  exclude=init_exclude)
            else:
                if init_exclude is not None:
                    raise TypeError("init_exclude is not available for "
                                    "init='efa'")
                C = _efa_init_c(D, n_components)
                self.init_idx_ = None
        elif n_components is not None:
            raise TypeError('n_components is only used with init')
        elif init_exclude is not None:
            raise TypeError('init_exclude is only used with init')

        # Ensure only C or ST provided
        if (C is None) & (ST is None):
            raise TypeError('C or ST estimate must be provided')
        elif (C is not None) & (ST is not None) & ((c_fix is None) |
                                                   (st_fix is None)):
            err_str1 = 'Only C or ST estimate must be provided, '
            raise TypeError(
                err_str1 + 'unless c_fix and st_fix are both provided')
        else:
            # Initial estimates must obey the constraints too: the first
            # half-iteration pairs the new matrix with the initial one and
            # can be recorded as the optimum. Copy first, since constraints
            # may work in place, so the caller's arrays are not modified.
            # Fixed components (c_fix / st_fix) keep their given values, as
            # in the iterations.
            self.C_ = None
            self.ST_ = None
            if C is not None:
                C0 = _np.array(C, dtype=float, subok=True)
                self.C_ = C0.copy()
                for constr in self.c_constraints:
                    self.C_ = constr.transform(self.C_)
                if c_fix:
                    self.C_[:, c_fix] = C0[:, c_fix]
            if ST is not None:
                ST0 = _np.array(ST, dtype=float, subok=True)
                self.ST_ = ST0.copy()
                for constr in self.st_constraints:
                    self.ST_ = constr.transform(self.ST_)
                if st_fix:
                    self.ST_[st_fix] = ST0[st_fix]

        W = self._setup_sigma(D, sigma)
        self._setup_mvr(D, W)
        if W is None:
            c_kwargs = self.c_fit_kwargs
        elif self._w_sep is not None:
            # separable: (per-feature, per-sample) weights for D^T
            c_kwargs = dict(self.c_fit_kwargs,
                            weights=(self._w_sep[1], self._w_sep[0]))
        else:
            c_kwargs = dict(self.c_fit_kwargs, weights=W.T)

        self.n_increase = 0
        self.n_above_min = 0
        self.err = []

        # Both C and ST provided. special_skip_c comes into play below
        both_condition = (self.ST_ is not None) & (self.C_ is not None)

        for num in range(self.max_iter):
            self.n_iter = num + 1

            # Both st and c provided, but c_first is False
            if both_condition & (num == 0) & (not c_first):
                special_skip_c = True
            else:
                special_skip_c = False

            if (self.ST_ is not None) & (not special_skip_c):
                # Debugging feature -- saves every S^T matrix in a list
                # Can create huge memory usage
                if self._saveall_st:
                    self._saved_st.append(self.ST_)

                # * Target is the feature of the regression
                self.c_regressor.fit(self.ST_.T, D.T, **c_kwargs)
                C_temp = self.c_regressor.coef_

                # Apply fixed C's
                if c_fix:
                    C_temp[:, c_fix] = self.C_[:, c_fix]

                # Apply c-constraints
                for constr in self.c_constraints:
                    C_temp = constr.transform(C_temp)

                # Apply fixed C's
                if c_fix:
                    C_temp[:, c_fix] = self.C_[:, c_fix]

                D_calc = _np.dot(C_temp, self.ST_)

                err_temp = self._criterion(C_temp, self.ST_, D, D_calc)

                if self._ismin_err(err_temp):
                    self.C_opt_ = 1 * C_temp
                    self.ST_opt_ = 1 * self.ST_
                    self.n_iter_opt = num + 1
                    self.n_above_min = 0
                else:
                    self.n_above_min += 1

                if self.tol_n_above_min is not None:
                    if self.n_above_min > self.tol_n_above_min:
                        err_str1 = 'Half-iterated {} times since ' \
                                   'min '.format(self.n_above_min)
                        err_str2 = 'error. Exiting.'
                        _logger.info(err_str1 + err_str2)
                        self.exit_tol_n_above_min = True
                        break

                # Calculate error fcn and check for tolerance increase
                if len(self.err) == 0:
                    self.err.append(1 * err_temp)
                    self.C_ = 1 * C_temp
                elif self.tol_increase is None:
                    self.err.append(1 * err_temp)
                    self.C_ = 1 * C_temp
                elif err_temp <= self.err[-1] * (1 + self.tol_increase):
                    self.err.append(1 * err_temp)
                    self.C_ = 1 * C_temp
                else:
                    err_str1 = 'Error increased above fractional' \
                               ' tol_increase (C iter). Exiting'
                    _logger.info(err_str1)
                    self.exit_tol_increase = True
                    break

                # Check if err went up
                if len(self.err) > 1:
                    if self.err[-1] > self.err[-2]:  # Error increased
                        self.n_increase += 1
                    else:
                        self.n_increase *= 0

                # Break if too many error-increases in a row
                if self.tol_n_increase is not None:
                    if self.n_increase > self.tol_n_increase:
                        out_str1 = 'Maximum error increases reached '
                        _logger.info(
                            out_str1 + '({}) (C iter). '
                                       'Exiting.'.format(self.tol_n_increase))
                        self.exit_tol_n_increase = True
                        break

                log_iter('Iter: {} (C)\t{}: '
                              '{:.4e}'.format(self.n_iter,
                                              self.err_fcn.__name__,
                                              err_temp))

                if post_half_fcn is not None:
                    post_half_fcn(self.C_, self.ST_, D, D_calc)

            if self.C_ is not None:

                # Debugging feature -- saves every C matrix in a list
                # Can create huge memory usage
                if self._saveall_c:
                    self._saved_c.append(self.C_)

                # * Target is the feature of the regression
                ST_temp = self._fit_st(D, W)

                # Apply fixed ST's
                if st_fix:
                    ST_temp[st_fix] = self.ST_[st_fix]

                # Apply ST-constraints
                for constr in self.st_constraints:
                    ST_temp = constr.transform(ST_temp)

                # Apply fixed ST's
                if st_fix:
                    ST_temp[st_fix] = self.ST_[st_fix]

                D_calc = _np.dot(self.C_, ST_temp)

                err_temp = self._criterion(self.C_, ST_temp, D, D_calc)

                # Calculate error fcn and check for tolerance increase
                if self._ismin_err(err_temp):
                    self.ST_opt_ = 1 * ST_temp
                    self.C_opt_ = 1 * self.C_
                    self.n_iter_opt = num + 1
                    self.n_above_min = 0
                else:
                    self.n_above_min += 1

                if self.tol_n_above_min is not None:
                    if self.n_above_min > self.tol_n_above_min:
                        err_str1 = 'Half-iterated {} times ' \
                                   'since min '.format(self.n_above_min)
                        err_str2 = 'error. Exiting.'
                        _logger.info(err_str1 + err_str2)
                        self.exit_tol_n_above_min = True
                        break

                if len(self.err) == 0:
                    self.err.append(1 * err_temp)
                    self.ST_ = 1 * ST_temp
                elif self.tol_increase is None:
                    self.err.append(1 * err_temp)
                    self.ST_ = 1 * ST_temp
                elif err_temp <= self.err[-1] * (1 + self.tol_increase):
                    self.err.append(1 * err_temp)
                    self.ST_ = 1 * ST_temp
                else:
                    err_str1 = 'Error increased above fractional ' \
                               'tol_increase (ST iter). Exiting'
                    _logger.info(err_str1)
                    self.exit_tol_increase = True
                    break

                # Check if err went up
                if len(self.err) > 1:
                    if self.err[-1] > self.err[-2]:  # Error increased
                        self.n_increase += 1
                    else:
                        self.n_increase *= 0

                # Break if too many error-increases in a row
                if self.tol_n_increase is not None:
                    if self.n_increase > self.tol_n_increase:
                        out_str = 'Maximum error increases reached '
                        _logger.info(out_str +
                                     '({}) (ST iter). '
                                     'Exiting.'.format(self.tol_n_increase))
                        self.exit_tol_n_increase = True
                        break

                log_iter('Iter: {} (ST)\t{}: '
                              '{:.4e}'.format(self.n_iter,
                                              self.err_fcn.__name__, err_temp))

                if post_half_fcn is not None:
                    post_half_fcn(self.C_, self.ST_, D, D_calc)

                if post_iter_fcn is not None:
                    post_iter_fcn(self.C_, self.ST_, D, D_calc)

            if self.n_iter >= self.max_iter:
                _logger.info('Max iterations reached ({}).'.format(num + 1))
                self.exit_max_iter_reached = True
                break

            self.n_iter = num + 1

            # Check if err changed (absolute value), per iteration, less
            #  than abs(tol_err_change)

            if (self.tol_err_change is not None) & (len(self.err) > 2):
                err_differ = _np.abs(self.err[-1] - self.err[-3])
                if err_differ < _np.abs(self.tol_err_change):
                    _logger.info('Change in err below tol_err_change '
                                 '({:.4e}). Exiting.'.format(err_differ))
                    self.exit_tol_err_change = True
                    break

    _ROBUST_METHODS = ('huber', 'inflate', 'hard')
    _ROBUST_DETECT = ('runs', 'spectrum_window', 'energy_window', 'threshold',
                      'min_ratio', 'max_block_spectra', 'max_block_energies')

    def _fit_robust(self, D, args, sigma, init_exclude, robust, robust_iter,
                    robust_kwargs):
        """ fit(..., robust=...): see fit """
        import warnings as _warnings
        from pymcr import outliers as _out

        if robust not in self._ROBUST_METHODS:
            raise ValueError('robust must be None or one of {}; got '
                             '{!r}'.format(self._ROBUST_METHODS, robust))
        if (isinstance(robust_iter, (bool, _np.bool_)) or
                not isinstance(robust_iter, (int, _np.integer)) or
                robust_iter < 0):
            raise ValueError('robust_iter must be an integer >= 0; got '
                             '{!r}'.format(robust_iter))
        kw = dict(robust_kwargs or {})
        allowed = set(self._ROBUST_DETECT) | {'neighbours', 'half_window',
                                              'max_fraction', 'hard_factor'}
        unknown = sorted(set(kw) - allowed)
        if unknown:
            raise TypeError('unknown robust_kwargs {}; allowed: {}'.format(
                unknown, sorted(allowed)))
        use_neighbours = kw.pop('neighbours', True)
        half_window = kw.pop('half_window', 1)
        sig_kw = dict(method=robust,
                      max_fraction=kw.pop('max_fraction', 0.05),
                      hard_factor=kw.pop('hard_factor', 1e3))
        detect_kw = kw                                  # only detection keys
        D = _np.asarray(D, dtype=float)

        init = args['init']
        weighted = [c for c in self.c_constraints
                    if hasattr(c, 'row_weights')]
        user_w = [c.row_weights for c in weighted]
        # constraints with fitted parameters (ConstraintKinetic) restart
        # from their initial parameters in every stage, like C / S^T
        stateful = [c for c in self.c_constraints + self.st_constraints
                    if hasattr(c, 'params_')]
        params0 = [_np.array(c.params_, dtype=float, copy=True)
                   for c in stateful]

        def stage_args(flagged_spectra):
            # every stage starts from the same point as the first: the
            # given C / S^T, or init without the flagged spectra (a start
            # from the previous, distorted solution would keep most of the
            # distortion, because of rotational ambiguity)
            sa = dict(args)
            sa['init_exclude'] = init_exclude
            if init in ('spa', 'simplisma') and flagged_spectra.size:
                excl = _np.zeros(D.shape[0], dtype=bool)
                if init_exclude is not None:
                    from pymcr.spa import _keep_indices
                    excl[:] = True
                    excl[_keep_indices(D.shape[0], init_exclude)] = False
                excl[flagged_spectra] = True
                sa['init_exclude'] = excl
            return sa

        def detect(fcn, *a, **k):
            # warnings of intermediate stages are collected; the final
            # result's suspects are reported once at the end
            with _warnings.catch_warnings():
                _warnings.simplefilter('ignore', UserWarning)
                return fcn(*a, **k)

        def run(result):
            sig = _out.outlier_sigma(result, sigma, **sig_kw) \
                if result is not None else sigma
            flagged = _np.zeros(0, dtype=int) if result is None \
                else result['spectra']
            for c, p in zip(stateful, params0):
                c.params_ = p.copy()
            # per-spectrum weights for constraints that accept them; the
            # user's own weights are kept (multiplied) and, if no spectrum
            # is flagged, left untouched
            f_s = None
            if result is not None and result['spectra'].size:
                f_s = _out._sigma_factors(result, robust,
                                          sig_kw['hard_factor'])[0]
            for c, uw in zip(weighted, user_w):
                if f_s is None:
                    c.row_weights = uw
                elif uw is None:
                    c.row_weights = 1.0 / f_s**2
                else:
                    c.row_weights = (_np.asarray(uw, dtype=float).ravel()
                                     / f_s**2)
            self.fit(D, sigma=sig, **stage_args(flagged))
            return sig

        history = []
        self._in_robust = True
        try:
            first = None
            if use_neighbours:
                first = detect(_out.neighbour_outliers, D, sigma=sigma,
                               half_window=half_window, **detect_kw)
            result = first
            sig_used = run(result)
            history.append(self._robust_summary(
                'neighbour' if use_neighbours else 'none', result))

            for _ in range(robust_iter):
                resid = detect(_out.residual_outliers, D, self.D_opt_,
                               sigma=sigma, **detect_kw)
                if first is not None:
                    # the neighbour test compares every spectrum with its
                    # neighbours directly; a spectrum it found normal but
                    # the residuals did not is far more likely a model
                    # misfit (e.g. the most extreme spectrum of a fit that
                    # has not fully converged) than an outlier. Residual
                    # flags count only for spectra it could not score.
                    unscored = _np.isnan(first['spectrum_ratio'])
                    resid = dict(resid, spectra=resid['spectra'][
                        unscored[resid['spectra']]])
                new = _out._combine(first, resid)
                history.append(self._robust_summary('residual', new))
                if result is not None and (
                        _np.array_equal(new['spectra'], result['spectra']) and
                        _np.array_equal(new['energies'], result['energies'])):
                    result = new
                    break
                if (result is None and new['spectra'].size == 0 and
                        new['energies'].size == 0):
                    result = new
                    break
                result = new
                sig_used = run(result)          # refit with the new weights
        finally:
            self._in_robust = False
            for c, uw in zip(weighted, user_w):
                c.row_weights = uw

        if result is not None:     # None: neighbours=False and robust_iter=0
            # stack: _warn_suspects, _fit_robust, fit, verbose wrapper, caller
            _out._warn_suspects(result,
                                detect_kw.get('max_block_spectra', 3),
                                detect_kw.get('max_block_energies', 3),
                                stacklevel=5)
        self.outliers_ = result
        self.robust_sigma_ = sig_used
        self.robust_history_ = history
        _logger.info('Robust fit: {} stage(s); {} spectra and {} energy '
                     'points down-weighted'.format(
                         len(history),
                         0 if result is None else result['spectra'].size,
                         0 if result is None else result['energies'].size))
        return None

    @staticmethod
    def _robust_summary(kind, result):
        if result is None:
            return dict(detector=kind, spectra=_np.zeros(0, dtype=int),
                        energies=_np.zeros(0, dtype=int))
        return dict(detector=kind, spectra=result['spectra'].copy(),
                    energies=result['energies'].copy())

    def _setup_sigma(self, D, sigma):
        """ Validate sigma; return weights 1/sigma**2 (shape of D) or None """
        self._w_sep = None
        if sigma is None:
            self._sigma = None
            return None
        try:
            sig = _np.broadcast_to(_np.asarray(sigma, dtype=float), D.shape)
        except ValueError:
            raise ValueError('sigma with shape {} cannot be broadcast to D '
                             'with shape {}'.format(_np.shape(sigma), D.shape))
        if not _np.all(_np.isfinite(sig)) or _np.any(sig <= 0):
            raise ValueError('sigma must be finite and > 0')
        for regr in (self.c_regressor, self.st_regressor):
            if not isinstance(regr, (OLS, NNLS)):
                raise TypeError('sigma (weighted ALS) requires pymcr OLS or '
                                'NNLS regressors; got {}'.format(
                                    type(regr).__name__))
        self._sigma = sig
        inv = 1.0 / sig
        self._D_over_sigma = D * inv
        self._inv_sigma = inv
        W = inv**2
        # Separable sigma_ij = a_i b_j (e.g. per-energy and/or per-spectrum
        # noise): detected once; the regressors then get (w_rows, w_cols)
        # and use one shared factorization per half-iteration
        a, b = sig[:, 0], sig[0, :] / sig[0, 0]
        if _np.allclose(sig, a[:, None] * b[None, :], rtol=1e-10, atol=0):
            self._w_sep = (1.0 / a**2, 1.0 / b**2)
        else:
            self._w_sep = None
        return W

    @staticmethod
    def _volume(ST, delta):
        """ log det(S^T S + delta I) - k log(delta) >= 0 """
        k = ST.shape[0]
        _, logdet = _np.linalg.slogdet(ST @ ST.T + delta * _np.eye(k))
        return logdet - k * _np.log(delta)

    def _setup_mvr(self, D, W):
        """ Fix lambda and delta for minimum-volume regularization """
        import warnings as _warnings

        self.mvr_lambda_ = None
        self.mvr_delta_ = None
        self._mvr_st_ref = None
        if not self.mvr:
            return
        if not any(isinstance(c, ConstraintNorm) for c in self.c_constraints):
            _warnings.warn('mvr without closure on C (ConstraintNorm in '
                           'c_constraints): the scale is not fixed, so S^T '
                           'can shrink while C grows', UserWarning,
                           stacklevel=3)
        # Preliminary partner estimate when only C or only S^T was given
        C, ST = self.C_, self.ST_
        if ST is None:
            ST = _np.linalg.lstsq(C, D, rcond=None)[0]
            self._mvr_st_ref = ST
        if C is None:
            C = _np.linalg.lstsq(ST.T, D.T, rcond=None)[0].T
        ST = _np.asarray(ST, dtype=float)
        delta = self.mvr_delta * _np.mean(_np.einsum('ij,ij->i', ST, ST))
        self.mvr_delta_ = delta if delta > 0 else 1.0
        R = D - C @ ST
        sse = (R**2).sum() if W is None else (W * R**2).sum()
        vol = self._volume(ST, self.mvr_delta_)
        self.mvr_lambda_ = self.mvr * sse / vol if vol > 0 else 0.0

    def _fit_st(self, D, W):
        """ S^T regression step, with weights and/or volume regularization """
        if self.mvr_lambda_:
            ref = self.ST_ if self.ST_ is not None else self._mvr_st_ref
            k = ref.shape[0]
            # Majorize log det at ref: lambda * tr(Y^-1 S^T S), Y = ref ref^T
            # + delta I, i.e. k extra least-squares rows sqrt(lambda) L^T S^T
            # with L L^T = Y^-1
            Y = ref @ ref.T + self.mvr_delta_ * _np.eye(k)
            L = _np.linalg.cholesky(_np.linalg.inv(Y))
            A = _np.vstack([self.C_, _np.sqrt(self.mvr_lambda_) * L.T])
            B = _np.vstack([D, _np.zeros((k, D.shape[1]))])
            kwargs = dict(self.st_fit_kwargs)
            if W is not None:
                kwargs['weights'] = _np.vstack([W, _np.ones((k, D.shape[1]))])
            self.st_regressor.fit(A, B, **kwargs)
        else:
            if W is None:
                kwargs = self.st_fit_kwargs
            elif self._w_sep is not None:
                kwargs = dict(self.st_fit_kwargs, weights=self._w_sep)
            else:
                kwargs = dict(self.st_fit_kwargs, weights=W)
            self.st_regressor.fit(self.C_, D, **kwargs)
        return self.st_regressor.coef_.T

    def _criterion(self, C, ST, D, D_calc):
        """ err value: err_fcn (on D / sigma if weighted), or the MVR
        objective (weighted SSE + lambda * volume) when mvr is active """
        if self.mvr_lambda_:
            R = D - D_calc
            if self._sigma is not None:
                R *= self._inv_sigma
            sse = _np.einsum('ij,ij->', R, R)
            return sse + self.mvr_lambda_ * self._volume(ST, self.mvr_delta_)
        if self._sigma is not None:
            return self.err_fcn(C, ST, self._D_over_sigma,
                                D_calc * self._inv_sigma)
        return self.err_fcn(C, ST, D, D_calc)

    def fit_transform(self, D, **kwargs):
        """
        This performs the same purpose as the fit method, but returns the C_ matrix.
        Really, it's just to enable sklearn-expectant APIs compatible with pyMCR.

        It is recommended to use the fit method and retrieve your results from C_ and ST_

        See documentation for the fit method

        Returns
        --------

        C_ : ndarray
            C-matrix is returned

        """

        self.fit(D, **kwargs)

        return self.C_

    @property
    def components_(self):
        """ This is just provided for sklearn-like functionality """

        return self.ST_

if __name__ == '__main__':  # pragma: no cover
    # PyMCR uses the Logging facility to capture messaging
    # Sends logging messages to stdout (prints them)
    stdout_handler = _logging.StreamHandler(stream=_sys.stdout)
    stdout_format = _logging.Formatter('%(message)s')
    stdout_handler.setFormatter(stdout_format)
    _logger.addHandler(stdout_handler)

    M = 21
    N = 21
    P = 101
    n_components = 2

    C_img = _np.zeros((M, N, n_components))
    C_img[..., 0] = _np.dot(_np.ones((M, 1)), _np.linspace(0, 1, N)[None, :])
    C_img[..., 1] = 1 - C_img[..., 0]

    St_known = _np.zeros((n_components, P))
    St_known[0, 40:60] = 1
    St_known[1, 60:80] = 2

    C_known = C_img.reshape((-1, n_components))

    D_known = _np.dot(C_known, St_known)

    mcrar = McrAR()
    mcrar.fit(D_known, ST=St_known, verbose=True)
    # assert_equal(1, mcrar.n_iter_opt)
    assert ((mcrar.D_ - D_known) ** 2).mean() < 1e-10
    assert ((mcrar.D_opt_ - D_known) ** 2).mean() < 1e-10

    mcrar = McrAR()
    mcrar.fit(D_known, C=C_known)
    # assert_equal(1, mcrar.n_iter_opt)
    assert ((mcrar.D_ - D_known) ** 2).mean() < 1e-10
    assert ((mcrar.D_opt_ - D_known) ** 2).mean() < 1e-10
