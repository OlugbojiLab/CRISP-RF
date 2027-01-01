"""Tests for the NumPy large-array overwrite check run at import."""

import platform

import numpy as np
import pytest

import crisprf


def test_check_numpy_passes_in_this_environment():
    crisprf._check_numpy()


def test_check_numpy_message_names_versions_and_install(monkeypatch):
    monkeypatch.setattr(crisprf, "_numpy_overwrite_fault", lambda n=0: True)
    with pytest.raises(ImportError) as excinfo:
        crisprf._check_numpy()
    message = str(excinfo.value)
    assert np.__version__ in message
    assert platform.python_version() in message
    assert "numpy>=2.3.2" in message
    assert "scipy>=1.16.1" in message
    assert "pip install" in message


def test_check_size_is_over_256_kb():
    assert crisprf._NUMPY_CHECK_SIZE * np.dtype(float).itemsize > 256 * 1024
