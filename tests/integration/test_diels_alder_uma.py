"""Diels–Alder bimolecular reaction with UMA: SMILES mapping and XYZ fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from famex.backends.availability import is_backend_available
from famex.core.explorer import Explorer
from famex.io.geometry import read_geometry
from famex.io.reaction import align_endpoints, load_complex, split_reaction_smiles

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "diels_alder"
REACTANT_XYZ = DATA_DIR / "reactant.xyz"
PRODUCT_XYZ = DATA_DIR / "product.xyz"
TS_XYZ = DATA_DIR / "ts.xyz"

# Butadiene + ethene → cyclohexene (unmapped; automatic bond-change docking).
DIELS_ALDER_RXN = "C=CC=C.C=C>>C1CCC=CC1"
# Same reaction with explicit maps (regression for the OpenSMILES path).
DIELS_ALDER_RXN_MAPPED = (
    "[CH2:1]=[CH:2][CH:3]=[CH2:4].[CH2:5]=[CH2:6]>>[CH2:1]1[CH2:6][CH2:5][CH2:4][CH:3]=[CH:2]1"
)

requires_uma = pytest.mark.skipif(
    not is_backend_available("uma"),
    reason="UMA backend not available",
)


def _opt_minima(atoms, *, fmax: float = 0.05, steps: int = 200):
    explorer = Explorer(
        atoms=atoms,
        backend="uma",
        target="minima",
        strategy="local",
        device=None,
        verbose=0,
        symmetry=False,
    )
    result = explorer.run(fmax=fmax, steps=steps)
    opt = result["optimized_atoms"]
    return opt, float(opt.get_potential_energy()), bool(result.get("converged"))


@requires_uma
@pytest.mark.slow
@pytest.mark.integration
def test_diels_alder_from_smiles_mapping_and_minima():
    """Assemble unmapped DA from SMILES, dock poses, and optimize both ends with UMA."""
    pytest.importorskip("pysmiles")
    left, right = split_reaction_smiles(DIELS_ALDER_RXN)
    assert left is not None and right is not None

    reactant = load_complex([left], charge=0, spin=1)
    product = load_complex([right], charge=0, spin=1)
    assert len(reactant) == len(product) == 16

    aligned = align_endpoints([reactant, product])
    assert list(aligned[0].get_chemical_symbols()) == list(aligned[1].get_chemical_symbols())
    assert "endpoint_map" in aligned[1].info

    explorer = Explorer.from_reaction(
        DIELS_ALDER_RXN,
        backend="uma",
        target="ts",
        strategy="interpolate",
        device=None,
        default_charge=0,
        default_spin=1,
        verbose=0,
        symmetry=False,
    )
    assert len(explorer.atoms_list) == 2
    assert list(explorer.atoms_list[0].symbols) == list(explorer.atoms_list[1].symbols)

    mapped = Explorer.from_reaction(
        DIELS_ALDER_RXN_MAPPED,
        backend="uma",
        target="ts",
        strategy="interpolate",
        device=None,
        default_charge=0,
        default_spin=1,
        verbose=0,
        symmetry=False,
    )
    assert len(mapped.atoms_list) == 2

    opt_r, e_r, conv_r = _opt_minima(aligned[0], fmax=0.1, steps=80)
    opt_p, e_p, conv_p = _opt_minima(aligned[1], fmax=0.05, steps=200)
    assert conv_r and conv_p
    assert e_p < e_r, f"cyclohexene should be below the complex: {e_p} vs {e_r}"
    assert len(opt_r) == len(opt_p) == 16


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
    result = explorer.run(fmax=0.1, steps=80)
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
    trajectory = path_result.get("trajectory") or path_result.get("optimized_atoms")
    assert trajectory is not None
    frames = trajectory if isinstance(trajectory, list) else [trajectory]
    assert len(frames) >= 2


@requires_uma
@pytest.mark.slow
@pytest.mark.integration
def test_diels_alder_cli_xyz_load():
    """CLI accepts the XYZ fixture pair without requiring pysmiles."""
    from click.testing import CliRunner

    from famex.cli import main

    runner = CliRunner()
    xyz = runner.invoke(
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
    assert xyz.exit_code == 0, xyz.output


@requires_uma
@pytest.mark.slow
@pytest.mark.integration
def test_diels_alder_cli_smiles_dry_run():
    """CLI accepts the reaction SMILES when pysmiles is available."""
    pytest.importorskip("pysmiles")
    from click.testing import CliRunner

    from famex.cli import main

    runner = CliRunner()
    smiles = runner.invoke(
        main,
        [
            "ts",
            "--strategy",
            "interpolate",
            "--dry-run",
            "--backend",
            "uma",
            "--no-symmetry",
            DIELS_ALDER_RXN,
        ],
    )
    assert smiles.exit_code == 0, smiles.output
