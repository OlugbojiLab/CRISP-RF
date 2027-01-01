"""Single source of the package version.

``pyproject.toml`` reads this attribute at build time and
:mod:`crisprf` re-exports it, so the version is written in one place only.
"""

__version__ = "0.1.0rc1"
