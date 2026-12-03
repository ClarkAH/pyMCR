"""
Built-in constraints

All classes need a transform class. Note, unlike sklearn, transform can copy
or overwrite input depending on copy attribute.
"""

from abc import (ABC as _ABC, abstractmethod as _abstractmethod)

import numpy as _np

__all__ = ['Constraint', 'ConstraintNonneg', 'ConstraintCumsumNonneg',
           'ConstraintZeroEndPoints', 'ConstraintZeroCumSumEndPoints',
           'ConstraintNorm', 'ConstraintCutBelow', 'ConstraintCutAbove',
           'ConstraintCompressBelow', 'ConstraintCutAbove',
           'ConstraintCompressAbove', 'ConstraintReplaceZeros',
           'ConstraintPlanarize', 'ConstraintEqual', 'ConstraintUnimodal',
           'ConstraintKinetic']


def _nonzero_sum(A, axis):
    """ Sum along axis with zero sums replaced by 1, so all-zero rows/columns
    are left unchanged by normalization instead of becoming NaN """
    div = A.sum(axis=axis)
    return _np.where(div == 0, 1, div)


class Constraint(_ABC):
    """ Abstract class for constraints

    Parameters
    ----------
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """

    def __init__(self, copy=True):
        self.copy = copy

    @_abstractmethod
    def transform(self, A):
        """ Transform A input based on constraint """


class ConstraintNonneg(Constraint):
    """
    Non-negativity constraint. All negative entries made 0.

    Parameters
    ----------
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """
    def __init__(self, copy=False):
        """ A must be non-negative"""
        super().__init__(copy)

    def transform(self, A):
        """ Apply nonnegative constraint"""
        if self.copy:
            return A*(A > 0)
        else:
            A *= (A > 0)
            return A

class ConstraintCumsumNonneg(Constraint):
    """
    Cumulative-Summation non-negativity constraint. All negative
     entries made 0.

    Parameters
    ----------
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """
    def __init__(self, axis=-1, copy=False):
        """ A must be non-negative"""
        super().__init__(copy)
        self.axis = axis

    def transform(self, A):
        """ Apply cumsum nonnegative constraint"""

        if self.copy:
            return A*(_np.cumsum(A, self.axis) > 0)
        else:
            A *= (_np.cumsum(A, self.axis) > 0)
            return A


class ConstraintZeroEndPoints(Constraint):
    """
    Enforce the endpoints (or the mean over a range) is zero

    Parameters
    ----------
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)

    axis : int
        Axis to operate on

    span : int
        Number of pixels along the ends to average.
    """
    def __init__(self, axis=-1, span=1, copy=False):
        """ A must be non-negative"""
        super().__init__(copy)
        if [0, 1, -1].count(axis) != 1:
            raise TypeError('Axis must be 0, 1, or -1')

        self.axis = axis
        self.span = span

    def transform(self, A):
        """ Apply cumsum nonnegative constraint"""

        pix_vec = _np.arange(A.shape[self.axis])
        if (self.axis == 0):
            if self.span == 1:
                slope = (A[-1, :] - A[0, :]) / (pix_vec[-1] - pix_vec[0])
                intercept = A[0, :]
            else:
                slope = ((A[-self.span:, :].mean(axis=0) -
                        A[:self.span, :].mean(axis=0)) /
                        (pix_vec[-self.span:].mean() -
                        pix_vec[:self.span].mean()))
                intercept = (A[:self.span, :] -
                            _np.dot(pix_vec[:self.span, None],
                                    slope[None, :])).mean(axis=0)
            if self.copy:
                return A - _np.dot(pix_vec[:, None],
                                slope[None, :]) - intercept[None, :]
            else:
                A -= (_np.dot(pix_vec[:, None],
                            slope[None, :]) + intercept[None, :])
                return A
        else:
            if self.span == 1:
                slope = (A[:, -1] - A[:, 0]) / (pix_vec[-1] - pix_vec[0])
                intercept = A[:, 0]
            else:
                slope = ((A[:, -self.span:].mean(axis=1) -
                        A[:, :self.span].mean(axis=1)) /
                        (pix_vec[-self.span:].mean() -
                        pix_vec[:self.span].mean()))
                intercept = (A[:, :self.span] -
                            _np.dot(slope[:, None],
                                    pix_vec[None, :self.span])).mean(axis=1)

            if self.copy:
                return A - _np.dot(slope[:, None],
                                pix_vec[None, :]) - intercept[:, None]
            else:
                A -= (_np.dot(slope[:, None],
                            pix_vec[None, :]) + intercept[:, None])
                return A

class ConstraintZeroCumSumEndPoints(Constraint):
    """
    Enforce the endpoints of the cumsum (or the mean over a range) is
    near-zero. Note: this is an approximation.

    Parameters
    ----------
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    nodes : list of int
        In addition to end-points, other points to ensure are approximately 0
    axis : int
        Axis to operate on

    span : int
        Number of pixels along the ends to average.
    """
    def __init__(self, nodes=None, axis=-1, copy=False):
        """ A must be non-negative"""
        super().__init__(copy)

        self.nodes = nodes
        if [0, 1, -1].count(axis) != 1:
            raise TypeError('Axis must be 0, 1, or -1')

        self.axis = axis

    def transform(self, A):
        """ Apply cumsum nonnegative constraint"""

        meaner = A.mean(self.axis)

        if self.nodes:
            self.nodes = set(self.nodes)
            self.nodes.update({0, A.shape[self.axis]})
            self.nodes.discard(-1)
            self.nodes = list(self.nodes)

            if (self.axis == 0):
                if self.copy:
                    temp = 1.0*A
                    for num in range(len(self.nodes) - 1):
                        n0 = self.nodes[num]
                        n1 = self.nodes[num+1]
                        temp[n0:n1, :] -= temp[n0:n1, :].mean(self.axis)[None, :]
                    return temp
                else:
                    for num in range(len(self.nodes) - 1):
                        n0 = self.nodes[num]
                        n1 = self.nodes[num+1]
                        A[n0:n1, :] -= A[n0:n1, :].mean(self.axis)[None, :]
                    return A
            else:
                if self.copy:
                    temp = 1.0*A
                    for num in range(len(self.nodes) - 1):
                        n0 = self.nodes[num]
                        n1 = self.nodes[num+1]
                        temp[:, n0:n1] -= temp[:, n0:n1].mean(self.axis)[:, None]
                    return temp
                else:
                    for num in range(len(self.nodes) - 1):
                        n0 = self.nodes[num]
                        n1 = self.nodes[num+1]
                        A[:, n0:n1] -= A[:, n0:n1].mean(self.axis)[:, None]
                    return A
        else:
            if (self.axis == 0):
                if self.copy:
                    return A - meaner[None, :]
                else:
                    A -= meaner[None, :]
                    return A
            else:
                if self.copy:
                    return A - meaner[:, None]
                else:
                    A -= meaner[:, None]
                    return A


class ConstraintNorm(Constraint):
    """
    Normalization constraint.

    Parameters
    ----------
    axis : int
        Which axis of input matrix A to apply normalization acorss.
    fix : list
        Keep fix-axes as-is and normalize the remaining axes based on the
        residual of the fixed axes.
    set_zeros_to_feature : int
        Set all samples which sum-to-zero across axis to 1 for a particular
         feature (See Notes)
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)

    Notes
    -----

    -   For set_zeros_to_feature, assuming the data represents concentration
         with a matrix [n_samples, n_features] and the axis is across the
         features, for every sample that sums to 0 across axis, would be
         replaced with a vector [n_features] of zeros except at
         set_zeros_to_feature, which would equal 1. I.e., this pixel is
         now pure substance of index value set_zeros_to_feature.


    """
    def __init__(self, axis=-1, fix=None, copy=False):
        """Normalize along axis"""
        super().__init__(copy)
        if fix is None:
            self.fix = fix
        elif isinstance(fix, int):
            self.fix = [fix]
        elif isinstance(fix, (list, tuple)):
            self.fix = fix
        elif isinstance(fix, _np.ndarray):
            if _np.issubdtype(fix.dtype, _np.integer):
                self.fix = fix.tolist()
            else:
                raise TypeError('ndarrays must be of dtype int')
        else:
            raise TypeError('Parameter fix must be of type None, int, list,',
                            'tuple, ndarray')

        if not ((axis == 0) | (axis == 1) | (axis == -1)):
            raise ValueError('Axis must be 0,1, or -1')
        self.axis = axis

    def transform(self, A):
        """ Apply normalization constraint """

        if self.copy:
            if self.axis == 0:
                if not self.fix:  # No fixed axes
                    return A / _nonzero_sum(A, self.axis)[None, :]
                else:  # Fixed axes
                    fix_locs = self.fix
                    not_fix_locs = [v for v in _np.arange(A.shape[0]).tolist()
                                    if self.fix.count(v) == 0]
                    scaler = _np.ones(A.shape)
                    div = A[not_fix_locs, :].sum(axis=0)[None, :]
                    div[div == 0] = 1
                    scaler[not_fix_locs, :] = ((1 - A[fix_locs, :].sum(axis=0)[None, :]) / div)

                    return A * scaler
            else:  # Axis = 1 / -1
                if not self.fix:  # No fixed axes
                    return A / _nonzero_sum(A, self.axis)[:, None]
                else:  # Fixed axis
                    fix_locs = self.fix
                    not_fix_locs = [v for v in _np.arange(A.shape[-1]).tolist()
                                    if self.fix.count(v) == 0]
                    scaler = _np.ones(A.shape)
                    div = A[:, not_fix_locs].sum(axis=-1)[:, None]
                    div[div == 0] = 1
                    scaler[:, not_fix_locs] = ((1 - A[:, fix_locs].sum(axis=-1)[:, None]) / div)

                    return A * scaler
        else:  # Overwrite original data
            if A.dtype != float:
                raise TypeError('A.dtype must be float for',
                                'in-place math (copy=False)')

            if self.axis == 0:
                if not self.fix:  # No fixed axes
                    A /= _nonzero_sum(A, self.axis)[None, :]
                    return A
                else:  # Fixed axes
                    fix_locs = self.fix
                    not_fix_locs = [v for v in _np.arange(A.shape[0]).tolist()
                                    if self.fix.count(v) == 0]
                    scaler = _np.ones(A.shape)
                    div = A[not_fix_locs, :].sum(axis=0)[None, :]
                    div[div == 0] = 1
                    scaler[not_fix_locs, :] = ((1 - A[fix_locs, :].sum(axis=0)[None, :]) / div)
                    A *= scaler
                    return A
            else:  # Axis = 1 / -1
                if not self.fix:  # No fixed axes
                    A /= _nonzero_sum(A, self.axis)[:, None]
                    return A
                else:  # Fixed axis
                    fix_locs = self.fix
                    not_fix_locs = [v for v in _np.arange(A.shape[-1]).tolist()
                                    if self.fix.count(v) == 0]
                    scaler = _np.ones(A.shape)
                    div = A[:, not_fix_locs].sum(axis=-1)[:, None]
                    div[div == 0] = 1
                    scaler[:, not_fix_locs] = ((1 - A[:, fix_locs].sum(axis=-1)[:, None]) / div)
                    A *= scaler
                    return A


class ConstraintReplaceZeros(Constraint):
    """
    Samples that sum-to-zero across axis are replaced with a vector of 0's except
    for a 1 at feature if a single value. In a concentration context, e.g., samples with
    no concentration are replaced with 100% concentration of a set feature. If multiple
    features given, equal amounts of each feature (summing to 1) are used.

    Parameters
    ----------
    axis : int
        Which axis of input matrix A to apply normalization acorss.
    feature : int, list, tuple
        Set all samples which sum-to-zero across axis to fval for a particular
         feature (or fractional) for multiple features.
    fval : float
        Value of summation across axis of replacement vector.
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)

    """

    def __init__(self, axis=-1, feature=None, fval=1, copy=False):
        """Replace sum-to-zero samples with new feature vector along axis"""
        super().__init__(copy)
        self.fval = fval
        if feature is None:
            self.feature = feature
        elif isinstance(feature, int):
            self.feature = [feature]
        elif isinstance(feature, (list, tuple)):
            self.feature = feature
        elif isinstance(feature, _np.ndarray):
            if _np.issubdtype(feature.dtype, _np.integer):
                self.feature = feature.tolist()
            else:
                raise TypeError('ndarrays must be of dtype int')
        else:
            raise TypeError('Parameter feature must be of type None, int, list, tuple, ndarray')

        if not ((axis == 0) | (axis == 1) | (axis == -1)):
            raise ValueError('Axis must be 0,1, or -1')
        self.axis = axis

    def transform(self, A):
        """ Apply constraint """

        if self.feature:
            replacement = _np.zeros(A.shape[self.axis])
            replacement[self.feature] = self.fval
            replacement /= replacement.sum()
            replacement *= self.fval

            if self.copy:
                A_out = 1*A
                if self.axis == 0:
                    A_out[:, A_out.sum(axis=0) == 0] = replacement[:, None]
                else:  # Axis 1 / -1
                    A_out[A_out.sum(axis=-1) == 0] = replacement
                return A_out
            else:
                if self.axis == 0:
                    A[:, A.sum(axis=0) == 0] = replacement[:, None]
                else:  # Axis 1 / -1
                    A[A.sum(axis=-1) == 0] = replacement
                return A
        else:
            return A


class _CutExclude(Constraint):
    """
    Parent class for methods that cut and can exclude

    Parameters
    ----------

    value : float
        Cutoff value
    axis_sumnz : int
        If not None, cut below value only applied where sum across specified
        axis does not go to 0, i.e. all values cut.
    exclude : int, list , tuple, ndarray
        Exclude targets
    exclude_axis : int
        Along which axis to enumerate targets
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """
    def __init__(self, value=0, axis_sumnz=None, exclude=None,
                 exclude_axis=-1, copy=False):
        """ """
        super().__init__(copy)
        self.value = value
        self.axis = axis_sumnz
        self.exclude = exclude
        self.exclude_axis = exclude_axis

        self._excl_mat = None

    def _make_excl_mat(self, A_shape):
        X, Y = _np.meshgrid(_np.arange(A_shape[1]), _np.arange(A_shape[0]))
        if self.exclude is None:
            self._excl_mat = _np.zeros(X.shape, dtype=bool)
        else:
            if self.exclude_axis == 0:
                self._excl_mat = _np.isin(Y.ravel(), self.exclude).reshape(Y.shape)
            else:
                self._excl_mat = _np.isin(X.ravel(), self.exclude).reshape(X.shape)


class ConstraintCutBelow(_CutExclude):
    """
    Cut values below (and not-equal to) a certain threshold.

    Parameters
    ----------

    value : float
        Cutoff value
    axis_sumnz : int
        If not None, cut below value only applied where sum across specified
        axis does not go to 0, i.e. all values cut.
    exclude : int, list , tuple, ndarray
        Exclude targets
    exclude_axis : int
        Along which axis to enumerate targets
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """
    def __init__(self, value=0, axis_sumnz=None, exclude=None, exclude_axis=-1, copy=False):
        """ Initialize """
        super().__init__(value=value, axis_sumnz=axis_sumnz, exclude=exclude,
                         exclude_axis=exclude_axis, copy=copy)

    def transform(self, A):
        """ Apply cut-below value constraint"""
        if self._excl_mat is None:
            self._make_excl_mat(A.shape)

        if self.axis is None:
            if self.copy:
                return A*((A >= self.value) | self._excl_mat)
            else:
                A *= ((A >= self.value) | self._excl_mat)
                return A
        else:
            if self.copy:
                return A*(_np.all(A < self.value, axis=self.axis, keepdims=True) +
                        (A >= self.value) + self._excl_mat)
            else:
                A *= (_np.all(A < self.value, axis=self.axis, keepdims=True) +
                    (A >= self.value) + self._excl_mat)
                return A

class ConstraintCompressBelow(Constraint):
    """
    Compress values below (and not-equal to) a certain threshold (set to value)

    Parameters
    ----------

    value : float
        Cutoff value
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """

    def __init__(self, value=0, copy=False):
        """  """
        super().__init__(copy)
        self.value = value

    def transform(self, A):
        """ Apply compress-below value constraint"""

        if self.copy:
            return A*(A >= self.value) + self.value*(A < self.value)
        else:
            temp = self.value*(A < self.value)
            A *= (A >= self.value)
            A += temp
            return A


class ConstraintCutAbove(_CutExclude):
    """
    Cut values above (and not-equal to) a certain threshold

    Parameters
    ----------

    value : float
        Cutoff value
    axis_sumnz : int
        If not None, cut above value only applied where sum across specified
        axis does not go to 0, i.e. all values cut.
    exclude : int, list , tuple, ndarray
        Exclude targets
    exclude_axis : int
        Along which axis to enumerate targets
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """
    def __init__(self, value=0, axis_sumnz=None, exclude=None, exclude_axis=-1, copy=False):
        """ """
        super().__init__(value=value, axis_sumnz=axis_sumnz, exclude=exclude,
                         exclude_axis=exclude_axis, copy=copy)

    def transform(self, A):
        """ Apply cut-above value constraint"""

        if self._excl_mat is None:
            self._make_excl_mat(A.shape)
        if self.axis is None:
            if self.copy:
                return A*((A <= self.value) | self._excl_mat)
            else:
                A *= ((A <= self.value) | self._excl_mat)
                return A
        else:
            if self.copy:
                return A*(_np.all(A > self.value, axis=self.axis, keepdims=True) +
                        (A <= self.value) + self._excl_mat)
            else:
                A *= (_np.all(A > self.value, axis=self.axis, keepdims=True) +
                    (A <= self.value) + self._excl_mat)
                return A


class ConstraintCompressAbove(Constraint):
    """
    Compress values above (and not-equal to) a certain threshold (set to value)

    Parameters
    ----------

    value : float
        Cutoff value
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)
    """

    def __init__(self, value=0, copy=False):
        """  """
        super().__init__(copy)
        self.value = value

    def transform(self, A):
        """ Apply compress-above value constraint"""

        if self.copy:
            return A*(A <= self.value) + self.value*(A > self.value)
        else:
            temp = self.value*(A > self.value)
            A *= (A <= self.value)
            A += temp
            return A

class ConstraintPlanarize(Constraint):
    """
    Set a particular target to a plane

    Parameters
    ----------

    target : int, list, tuple
        Target numbers to set to a fitted plane
    shape : tuple, list
        Shape of array (M,N) which is (Y,X)
    use_vals_above : float
        Only calculate based on values above (not including)
    use_vals_below : float
        Only calculate based on values below (not including)
    lims_to_plane : bool
        The returned plane will be limited to the range of the optionally supplied
        use_vals_below, use_vals above.
    scaler : float
        A large value that is much bigger than any values in the input array.
        Needed to ensure SVD properly creates plane. If None, auto-calculates.
    recalc_scaler : bool
        Auto-calculate for every new input (does not use previously provided or
        calculated value)
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)

    Notes
    -----

    -   This uses an SVD to calculate the vector normal to the plane that fits the input data. It
        assumes that the 3rd singular vector is the normal; thus, the x and y vectors for the data need
        be larger than the variance of the input data. Scaler enables this by scaling the auto-generated
        x and y vectors to be much larger than the max-min of the input data

    """

    def __init__(self, target, shape, use_vals_above=None, use_vals_below=None,
                 lims_to_plane=True, scaler=None, recalc_scaler=False, copy=False):
        super().__init__(copy)
        if isinstance(target, int):
            self.target = [target]
        elif isinstance(target, (list, tuple, _np.ndarray)):
            self.target = target
        else:
            raise TypeError('target must be an int, list, 2D ndarray, or tuple')

        self.shape = shape
        self.copy = copy
        self.scaler = scaler
        self.recalc = recalc_scaler
        self.use_above = use_vals_above
        self.use_below = use_vals_below
        self.lims_to_plane = lims_to_plane

        self._x = None
        self._y = None
        self._X = None
        self._Y = None

        if scaler is not None:
            self._setup_xy(scaler)

    def _setup_xy(self, scaler):

        self.scaler = scaler
        self._x = scaler*_np.arange(self.shape[1], dtype=float)
        self._y = scaler*_np.arange(self.shape[0], dtype=float)

        self._X, self._Y = _np.meshgrid(self._x, self._y)
        self._X = self._X.ravel()
        self._Y = self._Y.ravel()

    def transform(self, A):
        """ Set targets, t, to fit planes """

        if (self.scaler is None) | (self.recalc):
            self._setup_xy(1e3 * _np.abs(A.max() - A.min()))

        if self.copy:
            A2 = 1*A

        for t in self.target:
            X2 = 1*self._X
            Y2 = 1*self._Y
            Z2 = 1*A[:, t]

            Stack = _np.vstack((X2, Y2, Z2))

            if self.use_above is not None:
                X2 = X2[Z2 > self.use_above]
                Y2 = Y2[Z2 > self.use_above]
                Z2 = Z2[Z2 > self.use_above]
                Stack = _np.vstack((X2, Y2, Z2))

            if self.use_below is not None:
                X2 = X2[Z2 < self.use_below]
                Y2 = Y2[Z2 < self.use_below]
                Z2 = Z2[Z2 < self.use_below]
                Stack = _np.vstack((X2, Y2, Z2))

            Stack = Stack - Stack.mean(axis=-1)[:, None]

            U, s, Vh = _np.linalg.svd(Stack, full_matrices=False)
            norm_to_plane = 1*U[:, -1]

            plane = (((-norm_to_plane[0] * (self._X - X2.mean())) -
                    (norm_to_plane[1] * (self._Y - Y2.mean()))) /
                    norm_to_plane[2]) + Z2.mean()

            if self.lims_to_plane:
                if self.use_above is not None:
                    plane[plane < self.use_above] = self.use_above
                if self.use_below is not None:
                    plane[plane > self.use_below] = self.use_below
            if not self.copy:
                A[:, t] = plane
            else:
                A2[:, t] = plane
        if self.copy:
            return A2
        else:
            return A


class ConstraintEqual(Constraint):
    """
    Equality constraint: known values are imposed, all others left free.

    Parameters
    ----------
    values : ndarray
        Same shape as the constrained matrix (C: (n_samples, n_components);
        S^T: (n_components, n_features)). Known entries hold their value; free
        entries are NaN.
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)

    Notes
    -----
    Generalizes McrAR's c_fix/st_fix (whole components) to individual
    entries, e.g. (for C with 3 components):

    -   sample 0 is pure component 0: ``values[0] = [1, 0, 0]``
    -   component 2 is absent in samples 0-49: ``values[:50, 2] = 0``
    -   EFA absence windows:
        ``ConstraintEqual(np.where(efa_result['absent'], 0, np.nan))``

    Constraints are applied in list order; put this one after
    non-negativity and before closure (ConstraintNorm) unless the known
    values already satisfy closure.
    """
    def __init__(self, values, copy=False):
        super().__init__(copy)
        self.values = _np.asarray(values, dtype=float)
        self._known = ~_np.isnan(self.values)

    def transform(self, A):
        """ Apply equality constraint """
        if A.shape != self.values.shape:
            raise ValueError('ConstraintEqual values have shape {}, but the '
                             'constrained matrix has shape {}'.format(
                                 self.values.shape, A.shape))
        if self.copy:
            A = _np.array(A, dtype=float)
        A[self._known] = self.values[self._known]
        return A


def _prefix_isotonic_sse(y):
    """ SSE of the least-squares nondecreasing fit to y[:i], i = 0..n """
    sse = _np.zeros(y.size + 1)
    sums, counts, sumsq = [], [], []
    total = 0.0
    for i, v in enumerate(y):
        s, c, q = v, 1, v * v
        # Pool adjacent violators: merge while previous block mean > this one
        while sums and sums[-1] * c > s * counts[-1]:
            ps, pc, pq = sums.pop(), counts.pop(), sumsq.pop()
            total -= pq - ps * ps / pc
            s, c, q = s + ps, c + pc, q + pq
        sums.append(s)
        counts.append(c)
        sumsq.append(q)
        total += q - s * s / c
        sse[i + 1] = total
    return sse


def _isotonic_fit(y):
    """ Least-squares nondecreasing fit (pool adjacent violators) """
    sums, counts = [], []
    for v in y:
        s, c = v, 1
        while sums and sums[-1] * c > s * counts[-1]:
            s += sums.pop()
            c += counts.pop()
        sums.append(s)
        counts.append(c)
    return _np.repeat(_np.array(sums) / _np.array(counts), counts)


def _unimodal_fit(y):
    """
    Least-squares unimodal fit: nondecreasing then nonincreasing. Any such
    sequence splits into an increasing prefix and a decreasing suffix, so the
    optimum is the best split of prefix/suffix isotonic fits (Bro and
    Sidiropoulos 1998; Stout 2008), O(n).
    """
    y = _np.asarray(y, dtype=float)
    pre = _prefix_isotonic_sse(y)                    # inc fit of y[:m]
    suf = _prefix_isotonic_sse(y[::-1])[::-1]        # dec fit of y[m:]
    m = int(_np.argmin(pre + suf))
    out = _np.empty_like(y)
    if m:
        out[:m] = _isotonic_fit(y[:m])
    if m < y.size:
        out[m:] = _isotonic_fit(y[m:][::-1])[::-1]
    return out


class ConstraintUnimodal(Constraint):
    """
    Unimodality constraint: each profile is replaced by its least-squares
    unimodal fit (rises to a single maximum, then falls; monotonic profiles
    are unimodal too).

    Parameters
    ----------
    axis : int
        Axis along which profiles run. Default 0: columns of C (samples in
        experimental order), i.e. concentration profiles.
    components : list of int, optional
        Indices along the other axis to constrain (e.g. only intermediates).
        Default: all.
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)

    Notes
    -----
    Exact least-squares unimodal regression (R. Bro and N. D. Sidiropoulos,
    J. Chemometrics 12, 223 (1998)). Use with samples ordered in time,
    temperature, etc.

    Constraints are applied in list order and only the last is guaranteed
    exactly: closure (ConstraintNorm) after this rescales rows and can
    slightly break unimodality, and vice versa.
    """
    def __init__(self, axis=0, components=None, copy=False):
        super().__init__(copy)
        if axis not in (0, 1, -1):
            raise ValueError('axis must be 0, 1 or -1')
        self.axis = axis
        self.components = components

    def transform(self, A):
        """ Apply unimodality constraint """
        if self.copy:
            A = _np.array(A, dtype=float)
        prof = A if self.axis == 0 else A.T          # profiles are columns
        idx = range(prof.shape[1]) if self.components is None \
            else self.components
        for j in idx:
            prof[:, j] = _unimodal_fit(prof[:, j])
        return A


class ConstraintKinetic(Constraint):
    """
    Hard-soft kinetic constraint: C (or selected columns) is replaced each
    time by the best least-squares fit of a kinetic model.

    Parameters
    ----------
    model : callable
        ``model(params) -> C_model`` with shape (n_samples, n_model), e.g.
        pymcr.kinetics.FirstOrderKinetics
    params : array_like
        Initial parameters (e.g. rate constants). Updated after every fit and
        used as the next starting point.
    components : list of int, optional
        Columns of C described by the model, in model-column order. Default:
        all columns (n_model must equal n_components).
    bounds : tuple, optional
        (lower, upper) bounds for params, as in scipy.optimize.least_squares.
        Default: ``model.bounds`` if the model defines it (the models in
        pymcr.kinetics other than FirstOrderKinetics), else (0, inf):
        non-negative rate constants.
    scale : bool
        If True, each model profile also gets a free scale factor (for C not
        in the model's units, e.g. without closure). Default False: use with
        closure (ConstraintNorm) so C is in mole fractions, like the model.
    jac_reuse_tol : float or None
        The Jacobian of the model (forward differences, one model evaluation
        per parameter) is reused, also in later MCR iterations, as long as
        every parameter is within ``jac_reuse_tol * (1 + |p|)`` of where it
        was computed and it is at most ``jac_max_age`` MCR iterations old.
        Once MCR has converged the parameters hardly change, so most
        Jacobians are saved, and a single Gauss-Newton step usually replaces
        the least-squares run (see Notes). Default 1e-3; None: a new
        Jacobian at every step.
    jac_max_age : int
        Recompute the Jacobian after this many MCR iterations even if the
        parameters have not moved, so that the final fit uses a Jacobian at
        the converged parameters. Default 5.
    diff_step : float
        Relative finite-difference step, h = diff_step * max(1, |p|).
        Default 1e-5. Models solved numerically (rate equations) are
        accurate to about their solver tolerance, so the step must be much
        larger than that: scipy's default (1.5e-8) gives Jacobians that are
        dominated by solver noise.
    lsq_kwargs : dict, optional
        Extra options for scipy.optimize.least_squares. Default
        ``{'x_scale': 'jac'}``, which scales the parameters by their
        sensitivity (rate constants and activation energies differ in size
        by orders of magnitude).
    row_weights : array_like (n_samples,), optional
        Weight of every sample (row of C) in the parameter fit, >= 0, e.g.
        to down-weight outlier spectra. Default None: all equal. Set by
        ``McrAR.fit(..., robust=...)`` for the duration of the fit
        (multiplied with any weights given here).
    copy : bool
        Make copy of input data, A; otherwise, overwrite (if mutable)

    Attributes
    ----------
    params_ : ndarray
        Fitted parameters from the latest transform
    n_model_calls_ : int
        Number of model evaluations so far (all transforms)
    scales_ : ndarray
        Fitted scale factors (ones if scale=False)
    params_std_, params_cov_, params_corr_ : ndarray
        Standard errors, covariance and correlation matrix of params_ from
        the latest fit, s^2 (J^T J)^-1 with s^2 = residual sum of squares /
        (n_residuals - n_params). They describe how well the model is
        determined by the soft concentration profiles; they do not include
        the uncertainty of the spectra and assume uncorrelated residuals,
        so they are indicative (use them to spot strongly correlated or
        undetermined parameters; bootstrap or repeat fits for error bars).

    Notes
    -----
    Implements hard-soft MCR (A. de Juan, M. Maeder, M. Martinez, R. Tauler,
    Chemom. Intell. Lab. Syst. 54, 123 (2000)). Use only on C
    (c_constraints).

    Each transform fits the model by least squares, starting from the
    previous parameters. When a reused Jacobian is available, one
    Gauss-Newton step is tried first; if it would reduce the cost by less
    than ``ftol`` (relative, default 1e-8, as in least_squares), the fit has
    converged and least_squares is skipped. ``n_model_calls_`` and
    ``n_quick_steps_`` count model evaluations and such steps.
    """
    def __init__(self, model, params, components=None, bounds=None,
                 scale=False, jac_reuse_tol=1e-3, jac_max_age=5,
                 diff_step=1e-5, lsq_kwargs=None, row_weights=None,
                 copy=False):
        super().__init__(copy)
        self.model = model
        self.row_weights = row_weights
        self.params_ = _np.asarray(params, dtype=float).ravel()
        self.components = components
        if bounds is None:
            bounds = getattr(model, 'bounds', (0, _np.inf))
        self.bounds = bounds
        self.scale = scale
        self.scales_ = None
        self.params_std_ = None
        self.params_cov_ = None
        self.params_corr_ = None
        self.jac_reuse_tol = jac_reuse_tol
        self.jac_max_age = jac_max_age
        self.diff_step = diff_step
        self.lsq_kwargs = dict({'x_scale': 'jac'}, **(lsq_kwargs or {}))
        self.n_model_calls_ = 0
        self.n_quick_steps_ = 0
        self._jac = None              # [x where computed, J, age]
        self._jac_wkey = None         # row weights the Jacobian belongs to

    def _row_weights(self, n):
        """ Validated row weights (n,), or None """
        if self.row_weights is None:
            return None
        w = _np.asarray(self.row_weights, dtype=float).ravel()
        if w.size != n:
            raise ValueError('row_weights must have one value per sample '
                             '({}); got {}'.format(n, w.size))
        if not _np.all(_np.isfinite(w)) or _np.any(w < 0):
            raise ValueError('row_weights must be finite and >= 0')
        return w

    def _scaled(self, M, target, w=None):
        if not self.scale:
            return M, _np.ones(M.shape[1])
        Mw = M if w is None else M * w[:, None]
        with _np.errstate(divide='ignore', invalid='ignore'):
            a = (Mw * target).sum(axis=0) / (Mw * M).sum(axis=0)
        a = _np.where(_np.isfinite(a), a, 0.0)
        return M * a, a

    def _uncertainty(self, res):
        """ Linearized parameter covariance from a least_squares result """
        J = _np.asarray(res.jac, dtype=float)
        dof = J.shape[0] - J.shape[1]
        if dof <= 0:
            self.params_std_ = self.params_cov_ = self.params_corr_ = None
            return
        s2 = 2.0 * res.cost / dof
        cov = s2 * _np.linalg.pinv(J.T @ J)
        std = _np.sqrt(_np.clip(_np.diag(cov), 0, None))
        with _np.errstate(divide='ignore', invalid='ignore'):
            corr = cov / _np.outer(std, std)
        self.params_cov_ = cov
        self.params_std_ = std
        self.params_corr_ = _np.clip(_np.nan_to_num(corr), -1.0, 1.0)

    def _quick_step(self, resid, jac, lb, ub):
        """
        Once MCR has converged the parameters are already optimal to within
        what the data determine. With the reused Jacobian, one Gauss-Newton
        step is computed; if it would reduce the cost by less than ``ftol``
        (relative, the criterion least_squares itself uses; default 1e-8),
        the step is taken if it does not increase the cost and no
        least_squares run is needed (1-2 model evaluations instead of
        ~10-20). Returns None to fall back to least_squares.
        """
        from types import SimpleNamespace
        x0 = self.params_
        if self._jac is None or self._jac[2] > self.jac_max_age:
            return None
        J = jac(x0)
        if J is not self._jac[1]:     # Jacobian had to be recomputed
            return None
        r0 = resid(x0)
        c0 = r0 @ r0
        delta = _np.linalg.lstsq(J, -r0, rcond=None)[0]
        lin = r0 + J @ delta
        if c0 - lin @ lin > self.lsq_kwargs.get('ftol', 1e-8) * c0:
            return None
        self.n_quick_steps_ += 1
        x1 = x0 + delta
        if _np.all(x1 >= lb) and _np.all(x1 <= ub):
            r1 = resid(x1)
            if r1 @ r1 <= c0:
                return SimpleNamespace(x=x1, jac=J, cost=0.5 * (r1 @ r1))
        return SimpleNamespace(x=x0.copy(), jac=J, cost=0.5 * c0)

    def transform(self, A):
        """ Fit the model to A[:, components] and replace them """
        from scipy.optimize import least_squares as _least_squares

        if self.copy:
            A = _np.array(A, dtype=float)
        cols = list(range(A.shape[1])) if self.components is None \
            else list(self.components)
        target = A[:, cols]
        w = self._row_weights(target.shape[0])
        sw = None if w is None else _np.sqrt(w)[:, None]
        wkey = None if w is None else w.tobytes()
        if wkey != self._jac_wkey:    # residuals changed: new Jacobian
            self._jac = None
            self._jac_wkey = wkey

        cache = {}                    # recent evaluations: x -> (model, residual)

        def evaluate(p):
            key = _np.asarray(p, dtype=float).tobytes()
            if key in cache:
                return cache[key]
            M = _np.asarray(self.model(p), dtype=float)
            self.n_model_calls_ += 1
            if M.shape != target.shape:
                raise ValueError('model returned shape {}, expected {}'.format(
                    M.shape, target.shape))
            r = self._scaled(M, target, w)[0] - target
            if sw is not None:
                r = r * sw
            r = r.ravel()
            if len(cache) >= 4:
                cache.pop(next(iter(cache)))
            cache[key] = (M, r)
            return M, r

        def resid(p):
            return evaluate(p)[1]

        lb, ub = (_np.broadcast_to(_np.asarray(b, dtype=float),
                                   self.params_.shape) for b in self.bounds)

        def jac(p):
            tol = self.jac_reuse_tol
            if tol is not None and self._jac is not None:
                x0, J, age = self._jac
                if (age <= self.jac_max_age and x0.shape == p.shape and
                        J.shape[0] == target.size and
                        _np.all(_np.abs(p - x0) <= tol * (1 + _np.abs(x0)))):
                    return J
            r0 = evaluate(p)[1]
            J = _np.empty((r0.size, p.size))
            for i in range(p.size):           # forward differences
                h = self.diff_step * max(1.0, abs(p[i]))
                if p[i] + h > ub[i]:
                    h = -h
                q = p.copy()
                q[i] += h
                J[:, i] = (evaluate(q)[1] - r0) / (q[i] - p[i])
            self._jac = [p.copy(), J, 0]
            return J

        if self.scale or self.jac_reuse_tol is None:
            self._jac = None          # not reused across transforms
        elif self._jac is not None:
            self._jac[2] += 1         # one more transform (MCR iteration)
        res = None
        if self.jac_reuse_tol is not None:
            res = self._quick_step(resid, jac, lb, ub)
        if res is None:
            res = _least_squares(resid, self.params_, jac=jac,
                                 bounds=self.bounds, **self.lsq_kwargs)
        self.params_ = res.x
        self._uncertainty(res)
        M, self.scales_ = self._scaled(evaluate(res.x)[0], target, w)
        A[:, cols] = M
        return A


if __name__ == '__main__':  # pragma: no cover
    A = _np.array([[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 10]]).astype(float)
    A_transform = _np.array([[1, 2, 3, 4], [4, 0, 0, 0], [0, 0, 0, 0]]).astype(float)

    constr = ConstraintCutAbove(copy=True, value=4)
    out = constr.transform(A)

    from numpy.testing import assert_allclose as _assert_allclose
    _assert_allclose(out, A_transform)
