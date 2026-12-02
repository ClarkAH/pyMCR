"""
Reading and writing spectra stored as columns.

Many instruments and programs (e.g. for XAS) write one spectrum per column:
the energy in the first column, then one column per spectrum, often with a
header line. pyMCR works with one spectrum per *row*, D of shape
(n_spectra, n_energies). These helpers do the conversion in one place:

>>> energy, D = load_columns('spectra.tsv')            # D: (n_spectra, n_energies)
>>> mcr.fit(D, ...)
>>> save_columns('components.tsv', energy, mcr.ST_opt_, labels=['A', 'B'])
>>> save_columns('fractions.tsv', time, mcr.C_opt_, x_label='t',
...              layout='columns', labels=['A', 'B'])
"""
import warnings as _warnings

import numpy as _np

__all__ = ['load_columns', 'save_columns']


def _is_number(token):
    try:
        float(token)
        return True
    except ValueError:
        return False


def _split(line, delimiter):
    parts = line.split(delimiter) if delimiter is not None else line.split()
    return [p.strip() for p in parts]


def load_columns(path, delimiter='auto', comments='#', return_labels=False):
    """
    Load a text file with an x axis (e.g. energy) in the first column and one
    spectrum per following column.

    Parameters
    ----------
    path : str or path-like
        Text file. An optional header line (e.g. ``E 0 1 2 ...``) is detected
        automatically: the first non-comment line is a header if any of its
        entries is not a number.
    delimiter : str or None
        Column separator. 'auto' (default): tab if the first data line
        contains a tab, else comma if it contains a comma, else any
        whitespace. None: any whitespace.
    comments : str or None
        Lines starting with this string are skipped. Default '#'.
    return_labels : bool
        Also return the header labels of the spectrum columns (None if the
        file has no header).

    Returns
    -------
    x : ndarray, shape (n_points,)
        First column (e.g. energy).
    D : ndarray, shape (n_spectra, n_points)
        The spectra, one per row: the layout McrAR.fit and the other pyMCR
        functions expect.
    labels : list of str or None
        Only with ``return_labels=True``.

    Notes
    -----
    A file of uncertainties in the same layout is loaded the same way and
    gives ``sigma`` with the shape of D. Check that its x column matches.
    """
    with open(path, 'r', encoding='utf-8-sig') as fh:
        lines = [ln.rstrip('\r\n') for ln in fh]
    lines = [ln for ln in lines
             if ln.strip() and not (comments and ln.lstrip().startswith(comments))]
    if not lines:
        raise ValueError('{}: no data'.format(path))

    first = lines[0]
    if delimiter == 'auto':
        probe = lines[1] if len(lines) > 1 else first
        delimiter = '\t' if '\t' in probe else (',' if ',' in probe else None)

    labels = None
    tokens = _split(first, delimiter)
    if not all(_is_number(t) for t in tokens if t != ''):
        labels = tokens[1:]
        lines = lines[1:]
    if not lines:
        raise ValueError('{}: header but no data'.format(path))

    try:
        data = _np.loadtxt(lines, delimiter=delimiter, ndmin=2, comments=None)
    except ValueError as exc:
        raise ValueError('{}: could not read the numbers ({})'.format(path, exc))
    ncol = data.shape[1]
    if ncol < 2:
        raise ValueError('{}: need an x column and at least one spectrum '
                         'column'.format(path))
    if labels is not None and len(labels) != ncol - 1:
        _warnings.warn('{}: header has {} labels for {} spectrum columns; '
                       'labels ignored'.format(path, len(labels), ncol - 1))
        labels = None

    x = data[:, 0]
    if not _np.all(_np.isfinite(x)):
        raise ValueError('{}: the first (x) column contains non-numbers'.format(
            path))
    if x.size > 1 and not (_np.all(_np.diff(x) > 0) or
                           _np.all(_np.diff(x) < 0)):
        _warnings.warn('{}: the first column is not strictly monotonic; is '
                       'it really the energy axis?'.format(path))
    D = _np.ascontiguousarray(data[:, 1:].T)
    return (x, D, labels) if return_labels else (x, D)


def save_columns(path, x, Y, labels=None, x_label='E', layout='rows',
                 delimiter='\t', fmt='%.8g'):
    """
    Write an x column followed by one column per curve, with a header line.

    Parameters
    ----------
    path : str or path-like
        Output file.
    x : array_like, shape (n_points,)
        First column, e.g. the energy (for spectra) or the time (for
        concentration profiles).
    Y : array_like
        The curves. With ``layout='rows'`` (default) each row of Y is written
        as one column: use this for D, sigma and ST_opt_, shape
        (n_curves, n_points). With ``layout='columns'`` each column of Y is
        written as one column: use this for C_opt_, shape
        (n_points, n_curves). A 1D Y is a single curve.
    labels : list of str, optional
        Header labels of the curves. Default 0, 1, 2, ...
    x_label : str
        Header label of the x column. Default 'E'.
    layout : {'rows', 'columns'}
        Which axis of Y holds the curves (see Y).
    delimiter : str
        Column separator. Default tab.
    fmt : str
        Number format. Default '%.8g'.
    """
    if layout not in ('rows', 'columns'):
        raise ValueError("layout must be 'rows' or 'columns'; got "
                         "{!r}".format(layout))
    x = _np.asarray(x, dtype=float).ravel()
    Y = _np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    elif Y.ndim != 2:
        raise ValueError('Y must be 1D or 2D; got shape {}'.format(Y.shape))
    elif layout == 'rows':
        Y = Y.T                                   # (n_points, n_curves)
    if Y.shape[0] != x.size:
        raise ValueError('x has {} points but the curves have {} (check '
                         'layout=)'.format(x.size, Y.shape[0]))
    n = Y.shape[1]
    labels = [str(i) for i in range(n)] if labels is None \
        else [str(s) for s in labels]
    if len(labels) != n:
        raise ValueError('{} labels for {} curves'.format(len(labels), n))
    header = delimiter.join([x_label] + labels)
    _np.savetxt(path, _np.column_stack([x, Y]), fmt=fmt, delimiter=delimiter,
                header=header, comments='')
