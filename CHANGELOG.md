# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Propagate spin multiplicity to the TBLite (xTB) backend. FAMEX previously
  passed factory `mult` while `TBLitePotential` only read `multiplicity`, so
  open-shell systems were effectively treated as closed-shell.

## [0.5.0] - 2026-12-01

- Package version bumped to 0.5.0 (Development Status: Beta).
- Tighter publish gate: lint, mypy, tests, build, and twine check before PyPI upload.
- Version sync test between `pyproject.toml` and `famex.__version__`.
- Pre-commit Ruff aligned with CI (0.14.x).
