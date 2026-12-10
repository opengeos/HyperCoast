# AGENTS.md

HyperCoast is a Python package for reading, visualizing and analyzing
hyperspectral data (EMIT, PACE, AVIRIS, DESIS, EnMAP, NEON, PRISMA, Tanager,
Wyvern) in coastal regions. Source is in `hypercoast/`; a QGIS plugin lives in
`qgis_plugin/`.

## Development loop

- Install for development with
  `pip install -e ".[all]" -r requirements_dev.txt pre-commit`; the dev
  requirements carry pytest and `bump-my-version`.
- Run tests with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests qgis_plugin/qt6_tests`.
  The env var keeps third-party pytest plugins from breaking collection.
- Run `pre-commit run --all-files` before every push. It runs black, ruff
  (import sorting), codespell, nbstripout, `reuse` and bandit, so a commit
  that skips it fails the pre-commit.ci check.
- Work on a feature branch and land changes through a pull request; CI runs
  the tests on Linux for Python 3.11 to 3.14; the macOS and Windows jobs
  (Python 3.13) only install the package and check that it imports.
- Write Google-style docstrings for every new function and method.

## I/O backends

Readers go through `hypercoast/io_backend.py`, which picks between two
backends: `terrio` (pure Rust, the default when `terrio>=0.11.0` is
importable) and `legacy` (h5py, netCDF4, rasterio, rioxarray). Override with
`set_io_backend()`, a reader's `backend=` argument, or the
`HYPERCOAST_IO_BACKEND` env var. A reader change must keep both backends
working and producing the same result; `tests/test_terrio_parity.py` guards
that.

## Tests

Some existing suites (`tests/test_pace.py`, `tests/test_emit.py` and other
sensor tests) download a sample scene into `test_data/` in `setUpClass`, so a
first run needs network access. New tests build small synthetic files instead
(see `tests/test_tanager.py`) and mock search and download calls.

## Adding a module or sensor

- A new sensor reader follows the `read_<sensor>` / `<sensor>_to_image` /
  `extract_<sensor>` naming and is registered in `hypercoast/registry.py` so
  the CLI and workflows can find it.
- Re-export public functions from `hypercoast/hypercoast.py` (or
  `hypercoast/__init__.py`).
- Each module gets a docs page `docs/<module>.md` ending in
  `::: hypercoast.<module>`, plus a nav entry in `zensical.toml`.
- Files with an author other than the default carry their own SPDX header
  (`SPDX-FileCopyrightText` / `SPDX-License-Identifier`); third-party
  licenses are declared in `REUSE.toml`. The `reuse` hook fails on a file
  whose license it cannot resolve.

## Docs and notebooks

- Docs are built with Zensical, not MkDocs:
  `python scripts/convert_notebooks.py && zensical build`.
- Example notebooks live in `docs/examples/` and `docs/workshops/` and are
  committed without outputs: edit the `.ipynb`. `scripts/convert_notebooks.py`
  generates a `.md` beside each one; `.gitignore` covers only the top level of
  those folders, so keep generated `.md` from a nested notebook out of
  commits. A new notebook also needs a nav entry in `zensical.toml`.

## QGIS plugin

The plugin folder is renamed to `hypercoast` when installed, which shadows
the library. Import the library inside plugin code through
`qgis_plugin/hypercoast_qgis/_hypercoast_lib.py`, never with a bare
`import hypercoast`.

## Versioning

The version lives in both `pyproject.toml` and `hypercoast/__init__.py`;
bump them together with `bump-my-version` (configured in `pyproject.toml`).
