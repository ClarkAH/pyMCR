"""pyMCR does not configure logging on import; verbose=True prints."""
import logging

import numpy as np
import pytest

import pymcr
from pymcr.mcr import McrAR
from pymcr.simplisma import simplisma


@pytest.fixture
def data():
    rng = np.random.RandomState(0)
    return rng.rand(10, 8), rng.rand(2, 8)


@pytest.fixture
def clean_logger():
    """ The 'pymcr' logger as after import, restored afterwards """
    lg = logging.getLogger('pymcr')
    saved = lg.level, list(lg.handlers), lg.propagate
    lg.setLevel(logging.NOTSET)
    yield lg
    lg.setLevel(saved[0])
    lg.handlers[:] = saved[1]
    lg.propagate = saved[2]


def test_import_does_not_configure_logging():
    lg = logging.getLogger('pymcr')
    assert lg.level == logging.NOTSET
    assert all(isinstance(h, logging.NullHandler) for h in lg.handlers)
    assert not hasattr(pymcr, 'stdout_handler')


def test_quiet_by_default_and_verbose_prints(data, clean_logger, capsys):
    D, ST = data
    McrAR(max_iter=3).fit(D, ST=ST)
    assert capsys.readouterr().out == ''                 # exit message hidden
    McrAR(max_iter=3).fit(D, ST=ST, verbose=True)
    out = capsys.readouterr().out
    assert 'Iter: 1' in out and 'Max iterations reached' in out
    # logger state restored
    assert clean_logger.level == logging.NOTSET
    assert all(isinstance(h, logging.NullHandler)
               for h in clean_logger.handlers)
    assert clean_logger.propagate


def test_simplisma_pure_verbose_prints(data, clean_logger, capsys):
    D = np.abs(data[0]).T
    simplisma.pure(D, 2, 5, False, plot=False, verbose=False)
    assert capsys.readouterr().out == ''
    simplisma.pure(D, 2, 5, False, plot=False)           # verbose by default
    assert 'purest variable 1' in capsys.readouterr().out


def test_user_configuration_is_respected(data, clean_logger, capsys):
    D, ST = data
    records = []

    class Keep(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    h = Keep()
    clean_logger.addHandler(h)
    clean_logger.setLevel(logging.INFO)
    McrAR(max_iter=3).fit(D, ST=ST)                      # not verbose
    assert any('Max iterations reached' in r for r in records)
    records.clear()
    McrAR(max_iter=3).fit(D, ST=ST, verbose=True)
    assert any('Iter: 1' in r for r in records)
    assert capsys.readouterr().out == ''                 # no extra printing
    clean_logger.removeHandler(h)
    clean_logger.setLevel(logging.WARNING)               # silenced by user
    McrAR(max_iter=3).fit(D, ST=ST, verbose=True)
    assert capsys.readouterr().out == ''
