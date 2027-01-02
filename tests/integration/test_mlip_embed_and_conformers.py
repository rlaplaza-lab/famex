"""Kaggle-ready GPU integration tests for MLIP embedding and global conformer search.

Split into two tiers matching ``.github/workflows/kaggle-gpu.yml``:
- **Smoke tier** (``@pytest.mark.integration``, no ``slow`` mark): runs weekly in
  ``mode=smoke`` (``pytest tests/integration/ -m "not slow"``) across installed GPU
  suites (``aimnet2``, ``mace``, ``orb``, ``pet``, ``uma``).
- **Full tier** (``@pytest.mark.integration`` + ``@pytest.mark.slow``): runs in
  manual ``mode=full`` for 1,3-butadiene s-trans/s-cis conformer discovery,
  metal coordination discovery, and ethanolamine H-bond conformer ranking.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

import famex
from famex.backends.availability import is_backend_available
from famex.embed.conformers import ConformerConfig, generate_conformers
from famex.embed.mlip_embed import MLIPEmbedConfig, embed_with_mlip
from famex.embed.stereo import dihedral
from famex.io.reaction import get_bonds
from famex.utils.device import release_cuda_cache
from tests.helpers import h2_atoms, requires_backend, water_c2v_atoms

_KAGGLE_GPU_BACKENDS = ("aimnet2", "mace", "orb", "pet", "uma")
_CHARGE_AWARE_BACKENDS = ("aimnet2", "uma")
_BUTADIENE = "C=CC=C"


def _require_backend_or_skip(backend: str) -> Any:
    if not is_backend_available(backend):
        pytest.skip(f"{backend} backend not installed")
    return famex.create_calculator(backend=backend, device=None)


# ---------------------------------------------------------------------------
# Tier A: Fast Kaggle GPU Smoke Suite (runs weekly in mode=smoke: -m "not slow")
# ---------------------------------------------------------------------------


@pytest.mark.integration
@requires_backend("aimnet2")
def test_aimnet2_native_batch_matches_serial() -> None:
    """Verify native AIMNet2 dense + mixed-size calculate_batch matches serial evaluation."""
    calc = famex.create_calculator(backend="aimnet2", device=None)
    try:
        assert calc.supports_batch_evaluation
        h2o = water_c2v_atoms()
        h2 = h2_atoms()
        h2o_stretched = h2o.copy()
        h2o_stretched.positions[1, 1] += 0.05
        batch = [h2o, h2, h2o_stretched]

        batched = calc.calculate_batch(batch, properties=["energy", "forces"])
        assert len(batched) == 3
        for atoms, b_res in zip(batch, batched, strict=True):
            work = atoms.copy()
            work.calc = calc
            e_ser = float(work.get_potential_energy())
            f_ser = np.asarray(work.get_forces(), dtype=np.float64)
            assert b_res["energy"] == pytest.approx(e_ser, abs=1e-4)
            np.testing.assert_allclose(b_res["forces"], f_ser, atol=1e-3, rtol=1e-3)
    finally:
        release_cuda_cache()


@pytest.mark.integration
@pytest.mark.parametrize("backend", _KAGGLE_GPU_BACKENDS)
def test_mlip_gpu_embed_and_conformers_smoke(backend: str) -> None:
    """Fast GPU smoke across installed MLIP suites: DG-free embed and global conformers."""
    calc = _require_backend_or_skip(backend)
    try:
        eth = embed_with_mlip(
            "CCO",
            calculator=calc,
            n_conf=1,
            config=MLIPEmbedConfig(n_trials=4, polish_steps=60),
        )[0]
        assert eth.info["embedder"] == "mlip"
        assert eth.info["topology_preserved"] is True
        assert math.isfinite(float(eth.info["mlip_energy"]))

        ens = generate_conformers(
            "NCCO",
            calculator=calc,
            config=ConformerConfig(
                n_conf=4, n_init=8, seed_method="mlip", coarse_steps=40, tight_steps=40
            ),
        )
        assert len(ens.conformers) >= 2
        assert np.all(np.diff(ens.energies) >= -1e-6)
        assert float(np.sum(ens.boltzmann_weights)) == pytest.approx(1.0, abs=1e-5)
    finally:
        release_cuda_cache()


# ---------------------------------------------------------------------------
# Tier B: Full Chemistry Suite (mode=full / slow)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("backend", _CHARGE_AWARE_BACKENDS)
def test_butadiene_global_conformers_finds_strans_and_scis(backend: str) -> None:
    """Verify minima:global on 1,3-butadiene discovers both s-trans and s-cis conformers."""
    _require_backend_or_skip(backend)
    try:
        diene_exp = famex.Explorer.from_smiles(
            _BUTADIENE,
            backend=backend,
            embedder="mlip",
            embed_config=MLIPEmbedConfig(n_trials=4, polish_steps=60),
            target="minima",
            strategy="global",
            device=None,
            symmetry=False,
            verbose=0,
        )
        conf_res = diene_exp.run(n_conf=5, n_init=12, energy_window=0.35, rmsd_tol=0.15, steps=80)
        conformers = conf_res["conformers"]
        assert len(conformers) >= 2, "Expected both s-trans and s-cis conformers of 1,3-butadiene"

        c_indices = [i for i, sym in enumerate(conformers[0].get_chemical_symbols()) if sym == "C"]
        c_bonds = [(i, j) for i, j in get_bonds(conformers[0]) if i in c_indices and j in c_indices]
        deg = {c: sum(1 for i, j in c_bonds if c in (i, j)) for c in c_indices}
        ends = [c for c, d in deg.items() if d == 1]
        chain = [ends[0]]
        while len(chain) < 4:
            cur = chain[-1]
            nxt = next(
                j if i == cur else i
                for i, j in c_bonds
                if cur in (i, j) and (j if i == cur else i) not in chain
            )
            chain.append(nxt)
        dihedrals = [abs(math.degrees(dihedral(c.get_positions(), *chain))) for c in conformers]
        assert max(dihedrals) > 140.0, f"Expected s-trans conformer, got dihedrals {dihedrals}"
        assert min(dihedrals) < 60.0, f"Expected s-cis conformer, got dihedrals {dihedrals}"
        # s-trans should be lower in energy than s-cis.
        assert dihedrals[0] > 140.0, f"Expected s-trans global minimum, got dihedral {dihedrals[0]}"
    finally:
        release_cuda_cache()


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("uma")
def test_uma_dg_free_metal_coordination_geometry() -> None:
    """Verify DG-free MLIP embedding discovers square-planar Pd(II) vs tetrahedral Zn(II)."""
    calc = famex.create_calculator(backend="uma", device=None)
    try:
        pd_cl4 = embed_with_mlip(
            "[Pd-2](Cl)(Cl)(Cl)Cl", calculator=calc, n_conf=1, config=MLIPEmbedConfig(n_trials=6)
        )[0]
        zn_cl4 = embed_with_mlip(
            "[Zn-2](Cl)(Cl)(Cl)Cl", calculator=calc, n_conf=1, config=MLIPEmbedConfig(n_trials=6)
        )[0]

        def _cl_angles(atoms: famex.Geometry) -> list[float]:
            pos, syms = atoms.get_positions(), atoms.get_chemical_symbols()
            metal = next(i for i, s in enumerate(syms) if s != "Cl")
            vecs = [pos[i] - pos[metal] for i, s in enumerate(syms) if s == "Cl"]
            norms = [float(np.linalg.norm(v)) for v in vecs]
            return sorted(
                float(
                    np.degrees(
                        np.arccos(
                            np.clip(np.dot(vecs[i], vecs[j]) / (norms[i] * norms[j]), -1.0, 1.0)
                        )
                    )
                )
                for i in range(len(vecs))
                for j in range(i + 1, len(vecs))
            )

        pd_angles = _cl_angles(pd_cl4)
        zn_angles = _cl_angles(zn_cl4)
        assert pd_angles[-1] > 165.0
        assert max(abs(a - 109.5) for a in zn_angles) < 10.0
    finally:
        release_cuda_cache()


@pytest.mark.integration
@pytest.mark.slow
@requires_backend("aimnet2")
def test_aimnet2_ethanolamine_hbond_global_minimum() -> None:
    """Verify minima:global ranks the intramolecular H-bonded ethanolamine conformer lowest."""
    calc = famex.create_calculator(backend="aimnet2", device=None)
    try:
        ens = generate_conformers(
            "NCCO",
            calculator=calc,
            config=ConformerConfig(n_conf=5, n_init=16, seed_method="mlip", search_mode="funnel"),
        )
        assert len(ens.conformers) >= 2
        best = ens.conformers[0]
        syms, pos, bonds = best.get_chemical_symbols(), best.get_positions(), get_bonds(best)
        o_idx, n_idx = syms.index("O"), syms.index("N")

        def _h_of(idx: int) -> list[int]:
            return [
                j if i == idx else i
                for i, j in bonds
                if idx in (i, j) and syms[j if i == idx else i] == "H"
            ]

        hbond_dists = [
            *(float(np.linalg.norm(pos[n_idx] - pos[h])) for h in _h_of(o_idx)),
            *(float(np.linalg.norm(pos[o_idx] - pos[h])) for h in _h_of(n_idx)),
        ]
        assert min(hbond_dists) < 2.5, (
            f"Lowest conformer lacks intramolecular H-bond: {hbond_dists}"
        )
    finally:
        release_cuda_cache()
