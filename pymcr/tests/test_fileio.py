"""Tests for pymcr.fileio (spectra stored as columns)."""
import os

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from pymcr.fileio import load_columns, save_columns

TUTORIAL_DATA = os.path.join(os.path.dirname(__file__), '..', '..', 'Examples',
                             'xas_tutorial', 'data')


@pytest.fixture
def spectra():
    rng = np.random.default_rng(0)
    energy = np.linspace(8800, 9500, 50)
    D = rng.random((7, 50))                 # 7 spectra, pyMCR layout
    return energy, D


def test_roundtrip_default_header(tmp_path, spectra):
    energy, D = spectra
    p = tmp_path / 'd.tsv'
    save_columns(p, energy, D)
    first = p.read_text().splitlines()[0]
    assert first == 'E\t' + '\t'.join(str(i) for i in range(7))
    x, D2, labels = load_columns(p, return_labels=True)
    assert_allclose(x, energy, rtol=1e-8)
    assert_allclose(D2, D, rtol=1e-7)
    assert D2.shape == (7, 50) and D2.flags['C_CONTIGUOUS']
    assert labels == [str(i) for i in range(7)]


def test_roundtrip_columns_layout_for_concentrations(tmp_path):
    t = np.arange(20.0)
    C = np.random.default_rng(1).random((20, 3))      # C_opt_ layout
    p = tmp_path / 'c.tsv'
    save_columns(p, t, C, labels=['A', 'B', 'C'], x_label='t',
                 layout='columns')
    assert p.read_text().splitlines()[0] == 't\tA\tB\tC'
    x, curves, labels = load_columns(p, return_labels=True)
    assert_allclose(x, t)
    assert_allclose(curves.T, C, rtol=1e-7)
    assert labels == ['A', 'B', 'C']


def test_no_header_whitespace_and_comments(tmp_path):
    p = tmp_path / 'd.dat'
    p.write_text('# measured 2026\n# E mu1 mu2\n'
                 '1.0  2.0 3.0\n2.0  4.0   5.0\n\n3.0 6.0 7.0\n')
    x, D, labels = load_columns(p, return_labels=True)
    assert labels is None
    assert_array_equal(x, [1, 2, 3])
    assert_array_equal(D, [[2, 4, 6], [3, 5, 7]])


def test_comma_separated_with_header(tmp_path):
    p = tmp_path / 'd.csv'
    p.write_text('energy,s1,s2\n1,2,3\n2,4,5\n')
    x, D, labels = load_columns(p, return_labels=True)
    assert labels == ['s1', 's2']
    assert_array_equal(D, [[2, 4], [3, 5]])


def test_explicit_delimiter_and_crlf_bom(tmp_path):
    p = tmp_path / 'd.txt'
    p.write_bytes('﻿E;a\r\n1;2\r\n2;3\r\n'.encode('utf-8'))
    x, D, labels = load_columns(p, delimiter=';', return_labels=True)
    assert labels == ['a']
    assert_array_equal(x, [1, 2])
    assert_array_equal(D, [[2, 3]])


def test_errors_and_warnings(tmp_path):
    p = tmp_path / 'bad.tsv'
    p.write_text('E\ta\n1\t2\n2\t3\t4\n')
    with pytest.raises(ValueError, match='could not read'):
        load_columns(p)
    p.write_text('1\n2\n')
    with pytest.raises(ValueError, match='at least one spectrum'):
        load_columns(p)
    p.write_text('# nothing\n')
    with pytest.raises(ValueError, match='no data'):
        load_columns(p)
    p.write_text('E\ta\tb\n1\t2\tx\n')
    with pytest.raises(ValueError, match='could not read'):
        load_columns(p)
    p.write_text('1\t2\n3\t4\n2\t5\n')
    with pytest.warns(UserWarning, match='monotonic'):
        load_columns(p)
    p.write_text('E\ta\n1\t2\t3\n2\t4\t5\n')     # header too short
    with pytest.warns(UserWarning, match='labels ignored'):
        _, _, labels = load_columns(p, return_labels=True)
    assert labels is None


def test_save_errors(tmp_path, spectra):
    energy, D = spectra
    p = tmp_path / 'x.tsv'
    with pytest.raises(ValueError, match='check layout'):
        save_columns(p, energy, D, layout='columns')
    with pytest.raises(ValueError, match='labels'):
        save_columns(p, energy, D, labels=['a'])
    with pytest.raises(ValueError, match="layout must be"):
        save_columns(p, energy, D, layout='cols')
    save_columns(p, energy, D[0])                   # 1D: one curve
    x, D1 = load_columns(p)
    assert D1.shape == (1, 50)


@pytest.mark.skipif(not os.path.exists(os.path.join(TUTORIAL_DATA,
                                                    'cu_tpr_spectra.tsv')),
                    reason='tutorial data not present')
def test_tutorial_file():
    x, D = load_columns(os.path.join(TUTORIAL_DATA, 'cu_tpr_spectra.tsv'))
    assert D.shape == (889, x.size) and x.size == 333
    assert np.all(np.diff(x) > 0)
