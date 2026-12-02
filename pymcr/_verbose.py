"""
Showing pyMCR's messages for ``verbose=True`` without configuring logging
globally.

pyMCR follows the Python recommendation for libraries: importing it does
not configure logging (the 'pymcr' logger only gets a NullHandler), so by
default nothing but warnings is shown. Functions with a ``verbose`` option
use ``with_verbose_output``: while such a call runs with verbose=True, a
temporary stdout handler at level INFO is attached to the 'pymcr' logger,
so the messages are printed as before. If logging has been configured (a
level or handler on the emitting logger or its 'pymcr' parents, or a root
handler that passes INFO), that configuration is used instead.
"""
import contextlib as _contextlib
import functools as _functools
import inspect as _inspect
import logging as _logging
import sys as _sys

_ROOT = 'pymcr'


def _configured(name):
    """ True if the user configured logging for logger `name` """
    lg = _logging.getLogger(name)
    while lg is not None and lg.name.startswith(_ROOT):
        if lg.level != _logging.NOTSET:
            return True
        if any(not isinstance(h, _logging.NullHandler) for h in lg.handlers):
            return True
        lg = lg.parent
    root = _logging.getLogger()
    return bool(root.handlers) and root.isEnabledFor(_logging.INFO)


@_contextlib.contextmanager
def verbose_output(enabled, name=_ROOT):
    """ Print INFO messages of logger `name` to stdout while active, unless
    disabled or logging is configured by the user """
    if not enabled or _configured(name):
        yield
        return
    lg = _logging.getLogger(_ROOT)
    handler = _logging.StreamHandler(stream=_sys.stdout)
    handler.setFormatter(_logging.Formatter('%(message)s'))
    old_level, old_propagate = lg.level, lg.propagate
    lg.addHandler(handler)
    lg.setLevel(_logging.INFO)
    lg.propagate = False          # no duplicates through root handlers
    try:
        yield
    finally:
        lg.removeHandler(handler)
        lg.setLevel(old_level)
        lg.propagate = old_propagate


def with_verbose_output(name):
    """ Decorator: run the function inside verbose_output(verbose, name),
    with `verbose` taken from the function's own argument """
    def deco(func):
        sig = _inspect.signature(func)
        default = sig.parameters['verbose'].default

        @_functools.wraps(func)
        def wrapper(*args, **kwargs):
            verbose = sig.bind(*args, **kwargs).arguments.get('verbose',
                                                              default)
            with verbose_output(verbose, name):
                return func(*args, **kwargs)
        return wrapper
    return deco
