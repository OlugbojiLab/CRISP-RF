"""Test fixtures: make the in-repo ``src/`` importable and load the goldens.

The goldens in ``tests/data`` are MATLAB R2022a outputs made by the reference
code on fixed inputs (2026-12-27). Each holds the exact inputs it received
and the outputs it returned, so every test is a same-input comparison, not a
re-plot.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

DATA = Path(__file__).resolve().parent / "data"
EXAMPLES = ROOT / "examples" / "data"


def load(name):
    """Load a golden ``.mat`` and drop the MATLAB bookkeeping keys."""
    d = sio.loadmat(DATA / name)
    return {k: v for k, v in d.items() if not k.startswith("__")}


def relmax(a, b):
    """Relative max difference, ``max|a-b| / max|b|``."""
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(scope="session")
def data_dir():
    return DATA


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "network: hits a public FDSN service; skipped unless CRISPRF_NETWORK=1",
    )
