"""Diels–Alder bimolecular reaction with UMA using saved 3D XYZ fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from famex.core.explorer import Explorer
from famex.io.geometry import read_geometry
from tests.helpers import requires_backend

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "diels_alder"
REACTANT_XYZ = DATA_DIR / "reactant.xyz"
PRODUCT_XYZ = DATA_DIR / "product.xyz"
TS_XYZ = DATA_DIR / "ts.xyz"

requires_uma = requires_backend("uma")


@requires_uma
@pytest.mark.slow
@pytest.mark.integration
def test_diels_alder_from_xyz_fixtures():
    """Reload saved DA geometries and run a short UMA TS refine plus energy checks."""
    for path in (REACTANT_XYZ, PRODUCT_XYZ, TS_XYZ):
        assert path.is_file(), f"missing fixture {path}"

    reactant = read_geometry(REACTANT_XYZ)
    product = read_geometry(PRODUCT_XYZ)
    ts_guess = read_geometry(TS_XYZ)
    assert len(reactant) == len(product) == len(ts_guess) == 16
    assert list(reactant.get_chemical_symbols()) == list(product.get_chemical_symbols())
    assert list(reactant.get_chemical_symbols()) == list(ts_guess.get_chemical_symbols())

    explorer = Explorer(
        atoms=ts_guess,
        backend="uma",
        target="ts",
        strategy="local",
        device=None,
        verbose=0,
        symmetry=False,
    )
    result = explorer.run(fmax=0.1, steps=80, calculate_frequencies=True)
    assert result["converged"] is True
    ts_analysis = result["frequency_analysis"]["ts_analysis"]
    assert ts_analysis["n_imaginary_frequencies"] == 1
    ts = result["optimized_atoms"]
    assert len(ts) == 16

    reactant.calc = ts.calc
    product.calc = ts.calc
    e_r = float(reactant.get_potential_energy())
    e_p = float(product.get_potential_energy())
    e_ts = float(ts.get_potential_energy())
    assert e_p < e_r
    assert e_ts > e_r, f"TS should lie above the reactant: {e_ts} vs {e_r}"

    path_explorer = Explorer(
        atoms=[reactant, product],
        backend="uma",
        target="path",
        strategy="interpolate",
        device=None,
        verbose=0,
        symmetry=False,
    )
    path_result = path_explorer.run(npoints=9, method="geodesic")
    frames = path_result["optimized_atoms"]
    assert isinstance(frames, list)
    assert len(frames) == 9


@pytest.mark.integration
def test_diels_alder_cli_dry_run():
    """CLI accepts the 3D XYZ fixture pair in dry-run mode."""
    from click.testing import CliRunner

    from famex.cli import main

    res = CliRunner().invoke(
        main,
        [
            "ts",
            "--strategy",
            "interpolate",
            "--dry-run",
            "--backend",
            "uma",
            "--no-symmetry",
            str(REACTANT_XYZ),
            "--product",
            str(PRODUCT_XYZ),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Dry-run analysis" in res.output
    assert "Target: ts" in res.output
    assert "Strategy: interpolate" in res.output
