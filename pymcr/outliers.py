"""
Outlier detection for MCR: whole spectra and energy points.

Outliers are never removed. They are down-weighted through the measurement
uncertainty of weighted MCR-ALS (``McrAR.fit(..., sigma=...)``), so every
spectrum keeps its place in D (time, temperature and run alignment, e.g.
for kinetic models, are unchanged) and still gets concentrations.

Typical use::

    from pymcr.outliers import neighbour_outliers, outlier_sigma

    res = neighbour_outliers(D, runs=run_number)     # before any MCR
    print(res['spectra'], res['energies'], res['suspect_spectra'])
    sigma = outlier_sigma(res)                       # None if nothing flagged
    mcrar.fit(D, init='spa', n_components=3, sigma=sigma,
              init_exclude=res['spectra'])

or, after a first fit, ``residual_outliers(D, mcrar.D_opt_)``. Both steps,
repeated until the flags no longer change, are done by
``mcrar.fit(D, ..., robust='huber')``.

Detection
---------
Both detectors compute standardized residuals Z (differences from the
neighbouring spectra in time, or the residuals of an MCR fit) and two
scores:

-   per spectrum: the RMS of Z over the energies, divided by its rolling
    median over the neighbouring spectra in time (within each run);
-   per energy point: the RMS of Z over the spectra, divided by its rolling
    median over the neighbouring energy points.

Each score is a ratio to the local level, so slow changes of the noise
(e.g. decaying flux, higher noise at high k) do not count; isolated
excesses do. A spectrum or energy point is flagged when its ratio exceeds
``min_ratio`` AND its log-ratio is more than ``threshold`` robust standard
deviations above the median. The defaults are conservative (rarely flag
clean data).

Safeguards
----------
-   Blocks of consecutive flagged spectra longer than ``max_block_spectra``
    (energy points: ``max_block_energies``) are not flagged but reported as
    suspect, with a warning: real outliers are isolated, whereas a fast
    reaction, a short-lived intermediate or a missing component affects
    many consecutive spectra (or a range of energies, e.g. the edge).
-   A glitch varies randomly from spectrum to spectrum. Energy points whose
    residual changes smoothly in time (lag-1 autocorrelation > 0.3) are
    structured, e.g. where a model with too few components misfits the
    edge; they are reported as suspect, not flagged.
-   Likewise, :func:`residual_outliers` only flags a spectrum if the part
    of its residual that its neighbours do not share passes the
    thresholds.
-   :func:`outlier_sigma` refuses to down-weight more than
    ``max_fraction`` of the spectra or energy points.
-   Nothing changes unless something is flagged: :func:`outlier_sigma`
    then returns sigma unchanged.

Notes
-----
Spectra must be rows of D in experimental (time) order, and energy points
columns in energy order. The neighbour test cannot see a glitch that is
identical in every spectrum (it cancels in the differences); such a glitch
is also harmless for MCR, since it is absorbed into the spectra like a
constant. :func:`residual_outliers` sees glitches that the fitted model
cannot reproduce.
"""
import warnings as _warnings

import numpy as _np
from numpy.lib.stride_tricks import sliding_window_view as _swv

__all__ = ['neighbour_outliers', 'residual_outliers', 'outlier_sigma']

_MAD_TO_SD = 1.4826
# energy points whose residual has a larger lag-1 autocorrelation in time
# are structured (suspect), not glitches. White noise over n spectra gives
# about +-1/sqrt(n) (0.1 for 100 spectra).
_MAX_AUTOCORR = 0.3


# ---------------------------------------------------------------- helpers
def _check_D(D, name='D'):
    D = _np.asarray(D, dtype=float)
    if D.ndim != 2:
        raise ValueError('{} must be a 2D array (n_spectra, n_energies); got '
                         'shape {}'.format(name, D.shape))
    if not _np.all(_np.isfinite(D)):
        raise ValueError('{} contains NaN or inf'.format(name))
    return D


def _segments(runs, n):
    """ Slices of consecutive rows with the same run label """
    if runs is None:
        return [slice(0, n)]
    runs = _np.asarray(runs).ravel()
    if runs.size != n:
        raise ValueError('runs must have one label per spectrum ({}); got '
                         '{}'.format(n, runs.size))
    edges = _np.concatenate([[0], _np.flatnonzero(runs[1:] != runs[:-1]) + 1,
                             [n]])
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def _check_window(window, name):
    if window is None:
        return None
    if (isinstance(window, (bool, _np.bool_)) or
            not isinstance(window, (int, _np.integer)) or window < 3):
        raise ValueError('{} must be None or an integer >= 3; got '
                         '{!r}'.format(name, window))
    return int(window) | 1                      # odd, centred


def _rolling_median(x, segments, window):
    """ Centred rolling median of x within each segment (NaN ignored);
    the edges use the first / last full window. window None: the median
    of the segment. """
    out = _np.full(x.shape, _np.nan)
    for sl in segments:
        xs = x[sl]
        if _np.all(_np.isnan(xs)):
            continue
        if window is None or xs.size <= window:
            out[sl] = _np.nanmedian(xs)
            continue
        h = window // 2
        with _warnings.catch_warnings():
            _warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN window
            med = _np.nanmedian(_swv(xs, window), axis=1)
        full = _np.concatenate([_np.full(h, med[0]), med, _np.full(h, med[-1])])
        bad = _np.isnan(full)
        if bad.any():
            full[bad] = _np.nanmedian(xs)
        out[sl] = full
    return out


def _center_spread(ratio, n_avg):
    """ Median and robust standard deviation of log(ratio) (None if fewer
    than 3 finite values) """
    d = _np.log(ratio)
    ok = _np.isfinite(d)
    if ok.sum() < 3:
        return None
    med = _np.median(d[ok])
    spread = _MAD_TO_SD * _np.median(_np.abs(d[ok] - med))
    # never below the scatter expected from noise alone: sd of the log of
    # an RMS over n_avg values ~ 1 / sqrt(2 n_avg)
    return med, max(spread, 1.0 / _np.sqrt(2.0 * max(n_avg, 1)))


def _flag(ratio, n_avg, threshold, min_ratio):
    """ Robust z-score of log(ratio) and the flags (NaN ratio: not flagged) """
    z = _np.full(ratio.shape, _np.nan)
    cs = _center_spread(ratio, n_avg)
    if cs is None:
        return z, _np.zeros(ratio.shape, dtype=bool)
    med, spread = cs
    d = _np.log(ratio)
    ok = _np.isfinite(d)
    z[ok] = (d[ok] - med) / spread
    flags = ok.copy()
    flags[ok] = (z[ok] > threshold) & (ratio[ok] > min_ratio)
    return z, flags


def _shared_with_neighbours(Z, i, usable, segment, e_ok, k=4):
    """ RMS of the part of Z[i] (over e_ok) that is not shared with the
    mean residual of its k nearest usable spectra in the same segment, and
    the RMS of Z[i]; None if there are no such spectra """
    cand = _np.arange(segment.start, segment.stop)
    cand = cand[usable[cand] & (cand != i)]
    if cand.size == 0:
        return None
    nb = cand[_np.argsort(_np.abs(cand - i), kind='stable')[:k]]
    zi = Z[i, e_ok]
    zn = Z[nb][:, e_ok].mean(axis=0)
    nn = float(zn @ zn)
    a = max(float(zi @ zn) / nn, 0.0) if nn > 0 else 0.0
    unique = zi - a * zn
    return _np.sqrt(_np.mean(unique**2)), _np.sqrt(_np.mean(zi**2))


def _blocks(flags, segments, max_block):
    """ Unflag runs of > max_block consecutive flags; return them as
    [(start, stop), ...] (stop exclusive) """
    suspect = []
    for sl in segments:
        f = flags[sl]
        if not f.any():
            continue
        padded = _np.concatenate([[False], f, [False]]).astype(int)
        starts = _np.flatnonzero(_np.diff(padded) == 1)
        stops = _np.flatnonzero(_np.diff(padded) == -1)
        for a, b in zip(starts, stops):
            if b - a > max_block:
                flags[sl.start + a:sl.start + b] = False
                suspect.append((int(sl.start + a), int(sl.start + b)))
    return suspect


def _autocorr(z, rows, segments):
    """ Lag-1 autocorrelation (about 0) of z over consecutive usable rows
    within each segment """
    num = den = 0.0
    for sl in segments:
        zz = z[sl][rows[sl]]
        if zz.size < 3:
            continue
        num += float(_np.dot(zz[1:], zz[:-1]))
        den += float(_np.dot(zz, zz))
    return num / den if den > 0 else 0.0


def _detect(Z, segments, spectrum_window, energy_window, threshold,
            min_ratio, max_block_spectra, max_block_energies, kind,
            shared_check=False):
    """ Spectrum and energy scores from standardized residuals Z (rows of
    NaN: spectra without a score). shared_check: flagged spectra must
    still pass after removing the residual they share with their
    neighbours (for fit residuals) """
    n, m = Z.shape
    valid = _np.all(_np.isfinite(Z), axis=1)
    Z2 = _np.where(valid[:, None], Z, 0.0)**2
    all_e = [slice(0, m)]
    flag_s = _np.zeros(n, dtype=bool)
    flag_e = _np.zeros(m, dtype=bool)
    for it in range(6):
        # first pass: medians of Z^2, which a few extreme spectra or energy
        # points cannot dominate; then RMS without the flagged rows /
        # columns, until the flags no longer change
        e_ok = ~flag_e if (~flag_e).sum() >= 3 else _np.ones(m, dtype=bool)
        s_ok = valid & ~flag_s
        if s_ok.sum() < 3:
            s_ok = valid
        r = _np.full(n, _np.nan)
        if it == 0:
            # median of chi-square(1) = 0.455: same scale as the RMS
            r[valid] = _np.sqrt(_np.median(Z2[valid], axis=1) / 0.455)
            q = _np.sqrt(_np.median(Z2[s_ok], axis=0) / 0.455)
        else:
            r[valid] = _np.sqrt(Z2[valid][:, e_ok].mean(axis=1))
            q = _np.sqrt(Z2[s_ok].mean(axis=0))
        prev = (flag_s, flag_e)
        with _np.errstate(divide='ignore', invalid='ignore'):
            ratio_s = r / _rolling_median(r, segments, spectrum_window)
            ratio_e = q / _rolling_median(q, all_e, energy_window)
        ratio_s[~_np.isfinite(ratio_s)] = _np.nan
        ratio_e[~_np.isfinite(ratio_e)] = _np.nan
        z_s, flag_s = _flag(ratio_s, e_ok.sum(), threshold, min_ratio)
        z_e, flag_e = _flag(ratio_e, s_ok.sum(), threshold, min_ratio)
        if (it > 0 and _np.array_equal(flag_s, prev[0]) and
                _np.array_equal(flag_e, prev[1])):
            break

    deviating = flag_s.copy()                  # including suspect blocks
    sus_s = _blocks(flag_s, segments, max_block_spectra)
    sus_e = _blocks(flag_e, all_e, max_block_energies)
    # a glitch varies randomly from spectrum to spectrum; a residual that
    # changes smoothly in time is structured (e.g. model misfit), not an
    # outlier
    s_ok = valid & ~deviating
    for j in _np.flatnonzero(flag_e):
        if _autocorr(Z[:, j], s_ok, segments) > _MAX_AUTOCORR:
            flag_e[j] = False
            sus_e.append((int(j), int(j) + 1))
    sus_e = _merge_ranges(sus_e)               # join touching ranges
    if shared_check and flag_s.any():
        # an outlier's fault is its own; a model misfit is shared by the
        # neighbouring spectra (with a similar shape). Only the part of the
        # residual not shared with the nearest unflagged spectra counts.
        cs = _center_spread(ratio_s, e_ok.sum())
        usable = valid & ~deviating
        seg_of = _np.empty(n, dtype=int)
        for s, sl in enumerate(segments):
            seg_of[sl] = s
        for i in _np.flatnonzero(flag_s):
            out = _shared_with_neighbours(Z, i, usable, segments[seg_of[i]],
                                          e_ok)
            if out is None or cs is None:
                continue
            rms_unique, rms_all = out
            ratio_u = ratio_s[i] * rms_unique / rms_all
            z_u = (_np.log(ratio_u) - cs[0]) / cs[1]
            if not (ratio_u > min_ratio and z_u > threshold):
                flag_s[i] = False
                sus_s.append((int(i), int(i) + 1))
        sus_s = _merge_ranges(sus_s)
    return dict(_deviating=deviating, spectra=_np.flatnonzero(flag_s),
                energies=_np.flatnonzero(flag_e),
                spectrum_ratio=ratio_s, energy_ratio=ratio_e,
                spectrum_z=z_s, energy_z=z_e,
                suspect_spectra=sus_s, suspect_energies=sus_e,
                shape=(n, m), method=kind)


def _warn_suspects(res, max_block_spectra, max_block_energies, stacklevel=3):
    kind = res['method']
    sus_s, sus_e = res['suspect_spectra'], res['suspect_energies']
    if sus_s:
        _warnings.warn(
            '{}: {} range(s) of deviating spectra {} were NOT flagged: more '
            'than {} consecutive spectra, or a residual shared with the '
            'neighbouring spectra. This is typical of a fast change, a '
            'short-lived species or a model misfit (e.g. a missing '
            'component) rather than of outliers; inspect them '
            '(result["suspect_spectra"]).'.format(
                kind, len(sus_s), sus_s[:5], max_block_spectra),
            UserWarning, stacklevel=stacklevel)
    if sus_e:
        _warnings.warn(
            '{}: {} deviating energy range(s) {} were NOT flagged: longer '
            'than {} points, or with a residual that changes smoothly in '
            'time. This is typical of a region the model does not describe '
            '(e.g. a missing component), not of glitches; inspect them '
            '(result["suspect_energies"]).'.format(
                kind, len(sus_e), sus_e[:5], max_block_energies),
            UserWarning, stacklevel=stacklevel)


def _check_common(threshold, min_ratio, max_block_spectra, max_block_energies):
    if not (_np.isfinite(threshold) and threshold > 0):
        raise ValueError('threshold must be > 0; got {!r}'.format(threshold))
    if not (_np.isfinite(min_ratio) and min_ratio >= 1):
        raise ValueError('min_ratio must be >= 1; got {!r}'.format(min_ratio))
    for name, v in (('max_block_spectra', max_block_spectra),
                    ('max_block_energies', max_block_energies)):
        if (isinstance(v, (bool, _np.bool_)) or
                not isinstance(v, (int, _np.integer)) or v < 1):
            raise ValueError('{} must be an integer >= 1; got {!r}'.format(
                name, v))


def _smooth_energy_scale(E, rows, energy_window):
    """ Per-energy noise scale of residuals E: robust (MAD) over the
    spectra, then a rolling median over energy, so that narrow glitches do
    not standardize themselves away """
    Er = E[rows]
    mad = _MAD_TO_SD * _np.median(_np.abs(Er - _np.median(Er, axis=0)), axis=0)
    s = _rolling_median(mad, [slice(0, E.shape[1])],
                        energy_window if energy_window else None)
    pos = s[s > 0]
    floor = 1e-3 * _np.median(pos) if pos.size else 1.0
    return _np.maximum(s, floor)


def _standardize(E, sigma, rows, energy_window):
    if sigma is None:
        return E / _smooth_energy_scale(E, rows, energy_window)[None, :]
    try:
        sig = _np.broadcast_to(_np.asarray(sigma, dtype=float), E.shape)
    except ValueError:
        raise ValueError('sigma with shape {} cannot be broadcast to D with '
                         'shape {}'.format(_np.shape(sigma), E.shape))
    if not _np.all(_np.isfinite(sig)) or _np.any(sig <= 0):
        raise ValueError('sigma must be finite and > 0')
    return E / sig


# ---------------------------------------------------------------- public
def neighbour_outliers(D, runs=None, half_window=1, sigma=None,
                       spectrum_window=21, energy_window=15, threshold=8.0,
                       min_ratio=1.5, max_block_spectra=3,
                       max_block_energies=3):
    """
    Model-free outlier detection: compare every spectrum with its
    neighbours in time. Use it before any MCR (initialization and rank
    estimation are the steps most easily misled by an outlier).

    The reference for spectrum i is built from the ``half_window`` nearest
    spectra on each side, in the same run: the element-wise median of each
    side, linearly interpolated to i (exact for a linear trend; with the
    default ``half_window=1``, the interpolation between the nearest
    spectra on either side). The detection is repeated with the deviating
    spectra left out of the references, so that an outlier does not make
    its neighbours look bad.

    The first and last ``half_window`` spectra of each run have no
    neighbours on one side; their reference is extrapolated linearly from
    the next ``2 * half_window`` spectra. Residuals are scaled by the
    expected noise of the reference, so extrapolated (noisier) and
    interpolated spectra are scored alike. Runs need at least
    ``2 * half_window + 1`` spectra to be scored.

    Parameters
    ----------
    D : ndarray (n_spectra, n_energies)
        Spectra as rows, in time order; energy points in energy order.
    runs : array-like (n_spectra,), optional
        Run label of every spectrum. Neighbours are taken within a run (a
        run is a block of consecutive rows with the same label).
    half_window : int
        Neighbours on each side (default 1: the nearest, which keeps the
        error from curvature of a fast change smallest). A larger value
        lowers the noise of the reference for very noisy data.
    sigma : float or ndarray, optional
        Noise standard deviation of D (as for ``McrAR.fit``), used only to
        standardize the differences. Default: a robust, smooth per-energy
        estimate from the data.
    spectrum_window, energy_window : int or None
        Rolling-median windows defining the local level of the spectrum
        and energy scores (None: the overall median).
    threshold : float
        Robust z-score of log(ratio) above which an item is flagged
        (default 8, conservative).
    min_ratio : float
        Minimum ratio of the RMS residual to its local level to flag an
        item (default 1.5, conservative).
    max_block_spectra, max_block_energies : int
        Longer runs of consecutive deviating items are reported as suspect
        and not flagged (default 3).

    Returns
    -------
    result : dict
        'spectra', 'energies': indices of the flagged spectra and energy
        points; 'spectrum_ratio', 'energy_ratio': RMS residual relative to
        the local level (1 = typical; NaN: no score); 'spectrum_z',
        'energy_z': robust z-scores; 'suspect_spectra',
        'suspect_energies': unflagged blocks [(start, stop), ...];
        'shape' and 'method'. Pass it to :func:`outlier_sigma`.
    """
    D = _check_D(D)
    n, m = D.shape
    if (isinstance(half_window, (bool, _np.bool_)) or
            not isinstance(half_window, (int, _np.integer)) or
            half_window < 1):
        raise ValueError('half_window must be an integer >= 1; got '
                         '{!r}'.format(half_window))
    _check_common(threshold, min_ratio, max_block_spectra, max_block_energies)
    spectrum_window = _check_window(spectrum_window, 'spectrum_window')
    energy_window = _check_window(energy_window, 'energy_window')
    segments = _segments(runs, n)

    h = int(half_window)
    flagged = _np.zeros(n, dtype=bool)
    res = None
    for _ in range(4):
        # references from unflagged neighbours only, so that a flagged
        # spectrum does not make its neighbours look bad
        E = _neighbour_residual(D, segments, h, ~flagged)
        rows = _np.all(_np.isfinite(E), axis=1)
        if rows.sum() < 3:
            raise ValueError('too few spectra to score (runs need at least '
                             '2 * half_window + 1 = {} spectra)'.format(
                                 2 * h + 1))
        Z = _standardize(_np.where(rows[:, None], E, 0.0), sigma, rows,
                         energy_window)
        Z[~rows] = _np.nan
        res = _detect(Z, segments, spectrum_window, energy_window, threshold,
                      min_ratio, max_block_spectra, max_block_energies,
                      'neighbour_outliers')
        new = res.pop('_deviating')
        if _np.array_equal(new, flagged):
            break
        flagged = new
    _warn_suspects(res, max_block_spectra, max_block_energies)
    return res


def _neighbour_residual(D, segments, h, usable):
    """
    D minus a reference from two groups of h usable spectra in the same
    segment: the element-wise median of each group, linearly interpolated
    (or extrapolated) to the spectrum's position from the groups' mean
    positions. Exact for a linear trend, also when excluded spectra leave
    gaps.

    -   Interior: the h nearest usable spectra on each side (interpolation).
    -   Near the segment edges: the 2h nearest on the inner side, as a near
        and a far group (extrapolation).

    Each row is divided by sqrt(1 + var(reference) / var(spectrum)) for
    white noise, so that interpolated and (noisier) extrapolated rows are on
    the same scale. Rows without enough usable spectra are NaN.
    """
    E = _np.full(D.shape, _np.nan)
    v_med = 1.0 / h if h <= 2 else _np.pi / (2.0 * h)   # var(median of h)
    for sl in segments:
        u = _np.flatnonzero(usable[sl]) + sl.start      # usable rows
        i = _np.arange(sl.start, sl.stop)
        left = _np.searchsorted(u, i, side='left')      # u[:left] < i
        right = _np.searchsorted(u, i, side='right')    # u[right:] > i
        n_r = u.size - right
        both = (left >= h) & (n_r >= h)
        only_r = ~both & (n_r >= 2 * h)                 # extrapolate
        only_l = ~both & ~only_r & (left >= 2 * h)
        offs = _np.arange(h)
        A = _np.zeros((i.size, h), dtype=int)           # group A, group B
        B = _np.zeros((i.size, h), dtype=int)
        A[both] = u[left[both][:, None] - h + offs]
        B[both] = u[right[both][:, None] + offs]
        A[only_r] = u[right[only_r][:, None] + offs]
        B[only_r] = u[right[only_r][:, None] + h + offs]
        A[only_l] = u[left[only_l][:, None] - h + offs]
        B[only_l] = u[left[only_l][:, None] - 2 * h + offs]
        ok = both | only_r | only_l
        if not ok.any():
            continue
        rows_i, A, B = i[ok], A[ok], B[ok]
        pa, pb = A.mean(axis=1), B.mean(axis=1)
        t = (rows_i - pa) / (pb - pa)
        scale = _np.sqrt(1.0 + v_med * ((1 - t)**2 + t**2))[:, None]
        t = t[:, None]
        for c in range(0, rows_i.size, 2000):           # bounded memory
            cs = slice(c, c + 2000)
            ma = _np.median(D[A[cs]], axis=1)
            mb = _np.median(D[B[cs]], axis=1)
            E[rows_i[cs]] = (D[rows_i[cs]] - (ma + t[cs] * (mb - ma))) \
                / scale[cs]
    return E


def residual_outliers(D, D_fit, sigma=None, runs=None, spectrum_window=21,
                      energy_window=15, threshold=8.0, min_ratio=1.5,
                      max_block_spectra=3, max_block_energies=3):
    """
    Outlier detection from the residuals of a fit, D - D_fit (e.g.
    ``McrAR.D_opt_``). Same scores, thresholds and safeguards as
    :func:`neighbour_outliers`.

    A model with too few components leaves structured residuals in
    consecutive spectra or over a range of energies; these are reported as
    suspect blocks, not flagged. In addition, a flagged spectrum must still
    pass the thresholds after removing the part of its residual that it
    shares with its nearest unflagged spectra (their mean residual, scaled
    to fit): an outlier's fault is its own, whereas a misfit (e.g. growing
    towards the end of the series, or an incompletely converged fit) is
    shared by the neighbours. Check the number of components before
    down-weighting anything.

    Parameters
    ----------
    D, D_fit : ndarray (n_spectra, n_energies)
    sigma : float or ndarray, optional
        Noise standard deviation (as for ``McrAR.fit``); standardizes the
        residuals. Default: a robust, smooth per-energy estimate.
    runs, spectrum_window, energy_window, threshold, min_ratio,
    max_block_spectra, max_block_energies
        As for :func:`neighbour_outliers`. Use spectrum_window=None when
        the spectra are not in time order.

    Returns
    -------
    result : dict
        As for :func:`neighbour_outliers`.
    """
    D = _check_D(D)
    D_fit = _check_D(D_fit, 'D_fit')
    if D_fit.shape != D.shape:
        raise ValueError('D_fit must have the shape of D {}; got {}'.format(
            D.shape, D_fit.shape))
    _check_common(threshold, min_ratio, max_block_spectra, max_block_energies)
    spectrum_window = _check_window(spectrum_window, 'spectrum_window')
    energy_window = _check_window(energy_window, 'energy_window')
    segments = _segments(runs, D.shape[0])
    rows = _np.ones(D.shape[0], dtype=bool)
    Z = _standardize(D - D_fit, sigma, rows, energy_window)
    res = _detect(Z, segments, spectrum_window, energy_window, threshold,
                  min_ratio, max_block_spectra, max_block_energies,
                  'residual_outliers', shared_check=True)
    res.pop('_deviating')
    _warn_suspects(res, max_block_spectra, max_block_energies)
    return res


def outlier_sigma(result, sigma=None, method='huber', max_fraction=0.05,
                  hard_factor=1e3):
    """
    Uncertainty for ``McrAR.fit(..., sigma=...)`` that down-weights the
    flagged spectra and energy points of a detection result.

    Only flagged items change: sigma is multiplied by f_i for a flagged
    spectrum i and by f_j for a flagged energy point j, where rho is the
    item's ratio to its local level ('spectrum_ratio', 'energy_ratio'):

    -   'huber' (default): f = sqrt(rho), i.e. weight 1 / rho; the
        Huber-type down-weighting, proportional to the excess
    -   'inflate': f = rho, i.e. weight 1 / rho**2; treats the item as
        having rho times the noise
    -   'hard': f = hard_factor (weight ~ 0): rejection

    Down-weighting a whole spectrum does not change its own concentrations
    (they do not depend on the overall weight of the spectrum); it stops it
    from shaping the resolved spectra.

    Parameters
    ----------
    result : dict
        From :func:`neighbour_outliers` or :func:`residual_outliers`.
    sigma : float or ndarray, optional
        The noise model otherwise used (broadcast to D); default 1
        everywhere (unweighted). A separable sigma (per spectrum x per
        energy) stays separable, keeping the fast solvers.
    method : 'huber', 'inflate' or 'hard'
    max_fraction : float
        Raise ValueError if more than this fraction of the spectra or of
        the energy points is flagged (default 0.05): that many "outliers"
        usually means a model or data problem.
    hard_factor : float
        Factor for method 'hard' (default 1e3, weight 1e-6).

    Returns
    -------
    sigma_out : ndarray (n_spectra, n_energies) or None
        If nothing is flagged, the input sigma unchanged (None if None), so
        the fit is identical to one without outlier handling.
    """
    try:
        n, m = result['shape']
        spectra = _np.asarray(result['spectra'], dtype=int)
        energies = _np.asarray(result['energies'], dtype=int)
        for key, size in (('spectrum_ratio', n), ('energy_ratio', m)):
            if _np.asarray(result[key], dtype=float).shape != (size,):
                raise ValueError(key)
    except (KeyError, TypeError, ValueError):
        raise TypeError('result must be the dict returned by '
                        'neighbour_outliers or residual_outliers')
    if method not in ('huber', 'inflate', 'hard'):
        raise ValueError("method must be 'huber', 'inflate' or 'hard'; got "
                         "{!r}".format(method))
    if not 0 <= max_fraction <= 1:
        raise ValueError('max_fraction must be in [0, 1]')
    if not (_np.isfinite(hard_factor) and hard_factor > 1):
        raise ValueError('hard_factor must be > 1')
    for name, idx, total in (('spectra', spectra, n),
                             ('energy points', energies, m)):
        if idx.size > max_fraction * total:
            raise ValueError(
                '{} of {} {} flagged (> max_fraction = {}). That many '
                'outliers usually indicates a model or data problem (e.g. '
                'too few components); inspect the result, or raise '
                'max_fraction deliberately.'.format(idx.size, total, name,
                                                    max_fraction))

    if spectra.size == 0 and energies.size == 0:
        return sigma

    f_s, f_e = _sigma_factors(result, method, hard_factor)
    if sigma is None:
        base = _np.ones((n, m))
    else:
        try:
            base = _np.broadcast_to(_np.asarray(sigma, dtype=float), (n, m))
        except ValueError:
            raise ValueError('sigma with shape {} cannot be broadcast to D '
                             'with shape {}'.format(_np.shape(sigma), (n, m)))
        if not _np.all(_np.isfinite(base)) or _np.any(base <= 0):
            raise ValueError('sigma must be finite and > 0')
    return base * f_s[:, None] * f_e[None, :]


def _sigma_factors(result, method='huber', hard_factor=1e3):
    """ Per-spectrum and per-energy sigma factors (f_s, f_e) of
    outlier_sigma; 1 for unflagged items """
    n, m = result['shape']

    def factors(idx, ratio, size):
        idx = _np.asarray(idx, dtype=int)
        f = _np.ones(size)
        rho = _np.maximum(_np.nan_to_num(_np.asarray(ratio)[idx], nan=1.0),
                          1.0)
        if method == 'huber':
            f[idx] = _np.sqrt(rho)
        elif method == 'inflate':
            f[idx] = rho
        else:
            f[idx] = hard_factor
        return f

    return (factors(result['spectra'], result['spectrum_ratio'], n),
            factors(result['energies'], result['energy_ratio'], m))


def _merge_ranges(ranges):
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def _combine(a, b):
    """ Union of two detection results (e.g. neighbour and residual): flags
    and suspects joined, ratios and z-scores the larger of the two """
    if a is None:
        return b
    if b is None:
        return a
    if tuple(a['shape']) != tuple(b['shape']):
        raise ValueError('results of different shapes')
    out = dict(b)
    out['spectra'] = _np.union1d(a['spectra'], b['spectra']).astype(int)
    out['energies'] = _np.union1d(a['energies'], b['energies']).astype(int)
    for key in ('spectrum_ratio', 'energy_ratio', 'spectrum_z', 'energy_z'):
        out[key] = _np.fmax(a[key], b[key])
    out['suspect_spectra'] = _merge_ranges(list(a['suspect_spectra']) +
                                           list(b['suspect_spectra']))
    out['suspect_energies'] = _merge_ranges(list(a['suspect_energies']) +
                                            list(b['suspect_energies']))
    out['method'] = '{}+{}'.format(a['method'], b['method'])
    return out
