"""The user guide must agree with the package.

The option and function tables are compared with the code, and the first example
is run. Skipped when the tests run outside a clone of the repository.
"""

import runpy
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "guide"
pytestmark = pytest.mark.skipif(not GUIDE.is_dir(), reason="the guide source is not installed")


def test_tables_match_the_code():
    runpy.run_path(str(GUIDE / "make_tables.py"), run_name="guide_tables")["check"]()


def test_first_example_prints_the_documented_time(capsys):
    runpy.run_path(str(GUIDE / "quickstart.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "Ps trough at 7.83 s" in out
    assert "Ps trough at 7.83 s" in (GUIDE / "crisprf_guide.tex").read_text()
