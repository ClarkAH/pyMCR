""" pyMCR: Pythonic Multivariate Curve Resolution - Alternating Least Squares """
from . import mcr
from . import constraints
from . import metrics
from . import regressors
from . import condition

import logging as _logging

from ._version import __version__

__all__ = ['mcr', 'constraints', 'metrics', 'regressors', 'condition',
           'simplisma', '__version__']

# Libraries should not configure logging (level, handlers) on import: that is
# the application's choice. Only a NullHandler is added, so by default only
# warnings are shown. Functions with verbose=True print their messages
# themselves (pymcr._verbose); to see all messages, configure logging, e.g.
# logging.basicConfig(level=logging.INFO) or
# logging.getLogger('pymcr').setLevel(logging.INFO) plus a handler.
_logging.getLogger('pymcr').addHandler(_logging.NullHandler())


from . import simplisma