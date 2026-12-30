"""Kaggle-ready GPU integration tests for MLIP embedding, global conformers, and SE(3) docking.

Split into two tiers matching ``.github/workflows/kaggle-gpu.yml``:
- **Smoke tier** (``@pytest.mark.integration``, no ``slow`` mark): runs weekly in
  ``mode=smoke`` (``pytest tests/integration/ -m "not slow"``) across installed GPU
  suites (``aimnet2``, ``mace``, ``orb``, ``pet``, ``uma``).
- **Full tier** (``@pytest.mark.integration`` + ``@pytest.mark.slow``): runs in
  manual ``mode=full`` for multi-approach pure-SMILES Diels-Alder TS comparisons,
  1,3-butadiene conformer->dock->TS workflows, metal coordination discovery, and
  ethanolamine H-bond conformer ranking.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest
from ase import Atoms

import famex
from famex.backends.availability import is_backend_available
from famex.dock.rigid_dock import RigidDockConfig, dock_reaction_mlip
from famex.embed.conformers import ConformerConfig, generate_conformers
from famex.embed.dgeom import _dihedral
from famex.embed.mlip_embed import MLIPEmbedConfig, embed_with_mlip
from famex.io.reaction import concatenate_fragments, get_bonds
from famex.io.reaction_align import align_endpoints
from famex.io.reaction_mapping import connected_components
from famex.utils.device import release_cuda_cache
from famex.utils.kabsch import kabsch_rmsd
from tests.helpers import h2_atoms, pairwise_distances, requires_backend, water_c2v_atoms

_KAGGLE_GPU_BACKENDS = ("aimnet2", "mace", "orb", "pet", "uma")
_CHARGE_AWARE_BACKENDS = ("aimnet2", "uma")

# Pure SMILES inputs (zero XYZ fixtures):
# Locked s-cis diene: cyclopentadiene + ethene -> norbornene
_CPD_DIENE = "C1=CC=CC1"
_ETHENE = "C=C"
_NORBORNENE = "C1=CC2CCC1C2"
# Flexible diene (s-trans global minimum, s-cis reactive conformer):
_BUTADIENE = "C=CC=C"
_CYCLOHEXENE = "C1CCC=CC1"


def _require_backend_or_skip(backend: str) -> Any:
    if not is_backend_available(backend):
        pytest.skip(f"{backend} backend not installed")
    return famex.create_calculator(backend=backend, device=None)


def _assert_diels_alder_ts(
    ts_atoms: Atoms,
    reactant_atoms: Atoms,
    product_atoms: Atoms,
    freq_analysis: dict[str, Any] | None,
    formed_bonds: Sequence[Sequence[int]],
) -> tuple[float, float]:
    """Assert concerted synchronous Diels-Alder TS geometry, barrier, and single imaginary mode."""
    assert len(formed_bonds) == 2, f"Expected 2 forming C-C bonds, got {formed_bonds}"
    pos = ts_atoms.get_positions()
    dists = [float(np.linalg.norm(pos[int(i)] - pos[int(j)])) for i, j in formed_bonds]
    for d in dists:
        assert 1.90 <= d <= 2.60, f"Forming C-C distance {d:.3f} Å outside concerted DA range"
    assert abs(dists[0] - dists[1]) < 0.25, f"Unexpectedly asymmetric DA forming bonds: {dists}"

    calc = ts_atoms.calc
    assert calc is not None
    r_eval, p_eval = reactant_atoms.copy(), product_atoms.copy()
    r_eval.calc = calc
    p_eval.calc = calc
    e_r = float(r_eval.get_potential_energy())
    e_p = float(p_eval.get_potential_energy())
    e_ts = float(ts_atoms.get_potential_energy())
    barrier = e_ts - e_r
    assert e_p < e_r, f"Product ({e_p:.4f} eV) should lie below reactant ({e_r:.4f} eV)"
    assert 0.35 < barrier < 2.0, f"Unexpected DA barrier {barrier:.3f} eV"

    assert freq_analysis is not None
    freqs = np.asarray(freq_analysis["frequencies"], dtype=float)
    imag = freqs[freqs < -50.0]
    assert len(imag) == 1, f"Expected 1 imaginary frequency, got {imag.tolist()}"
    assert -800.0 <= float(imag[0]) <= -180.0, f"Unexpected DA imaginary mode {imag[0]:.1f} cm^-1"
    return e_ts, barrier


def _heavy_kabsch_rmsd(a: Atoms, b: Atoms) -> float:
    heavy = [i for i, sym in enumerate(a.get_chemical_symbols()) if sym != "H"]
    return kabsch_rmsd(a.get_positions()[heavy], b.get_positions()[heavy])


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
def test_mlip_gpu_embed_conformers_and_dock_smoke(backend: str) -> None:
    """Fast GPU smoke across installed MLIP suites: DG-free embed, conformers, and rigid dock."""
    calc = _require_backend_or_skip(backend)
    try:
        # 1. DG-free MLIP 2D->3D embedding
        eth = embed_with_mlip(
            "CCO",
            calculator=calc,
            n_conf=1,
            config=MLIPEmbedConfig(n_trials=4, polish_steps=60),
        )[0]
        assert eth.info["embedder"] == "mlip"
        assert eth.info["topology_preserved"] is True
        assert math.isfinite(float(eth.info["mlip_energy"]))

        # 2. Global conformer search on ethanolamine
        ens = generate_conformers(
            "NCCO",
            calculator=calc,
            config=ConformerConfig(
                n_conf=4, n_init=8, seed_method="mlip", coarse_steps=40, tight_steps=40
            ),
        )
        assert len(ens.conformers) >= 1
        assert float(np.sum(ens.boltzmann_weights)) == pytest.approx(1.0, abs=1e-5)

        # 3. Rigid SE(3) reaction docking on cyclopentadiene + ethene -> norbornene
        r_g = concatenate_fragments(
            [
                embed_with_mlip(_CPD_DIENE, calculator=calc, config=MLIPEmbedConfig(n_trials=2))[0],
                embed_with_mlip(_ETHENE, calculator=calc, config=MLIPEmbedConfig(n_trials=2))[0],
            ]
        )
        p_g = embed_with_mlip(_NORBORNENE, calculator=calc, config=MLIPEmbedConfig(n_trials=2))[0]
        aligned = align_endpoints([r_g, p_g])
        orig_comps = connected_components(len(aligned[0]), get_bonds(aligned[0]))
        orig_dists = [pairwise_distances(aligned[0].get_positions()[list(c)]) for c in orig_comps]

        docked = dock_reaction_mlip(
            aligned[0],
            aligned[1],
            calculator=calc,
            config=RigidDockConfig(n_poses=10, n_refine=3, max_steps=40, polish_steps=15),
        )
        assert docked.best_atoms.info["dock_mode"] == "mlip"
        for comp, ref_d in zip(orig_comps, orig_dists, strict=True):
            np.testing.assert_allclose(
                pairwise_distances(docked.best_atoms.get_positions()[list(comp)]), ref_d, atol=1e-8
            )
    finally:
        release_cuda_cache()


@pytest.mark.integration
@pytest.mark.parametrize("backend", _CHARGE_AWARE_BACKENDS)
def test_mlip_gpu_bilateral_sn2_dock_smoke(backend: str) -> None:
    """Fast GPU smoke for bilateral A.B>>C.D rigid docking anchored on largest fragment."""
    calc = _require_backend_or_skip(backend)
    try:
        r_g = embed_with_mlip("[Cl-].CBr", calculator=calc, config=MLIPEmbedConfig(n_trials=2))[0]
        p_g = embed_with_mlip("CCl.[Br-]", calculator=calc, config=MLIPEmbedConfig(n_trials=2))[0]
        aligned = align_endpoints(
            [r_g, p_g],
            dock_mode="mlip",
            calculator=calc,
            dock_config=RigidDockConfig(n_poses=10, n_refine=3, max_steps=35, polish_steps=10),
        )
        r_d, p_d = aligned
        assert list(r_d.get_chemical_symbols()) == list(p_d.get_chemical_symbols())
        assert r_d.info["dock_mode"] == "mlip"
        assert p_d.info["dock_mode"] == "mlip"
        assert r_d.info["formed_bonds"]
        assert r_d.info["broken_bonds"]
    finally:
        release_cuda_cache()


@pytest.mark.integration
@pytest.mark.parametrize("backend", _CHARGE_AWARE_BACKENDS)
def test_diels_alder_pure_smiles_to_ts_smoke(backend: str) -> None:
    """End-to-end zero-XYZ Diels-Alder from diene/dienophile/product SMILES to verified TS."""
    _require_backend_or_skip(backend)
    try:
        exp = famex.Explorer.from_reaction(
            [_CPD_DIENE, _ETHENE],
            [_NORBORNENE],
            backend=backend,
            embedder="mlip",
            dock_mode="mlip",
            dock_config=RigidDockConfig(n_poses=12, n_refine=4, max_steps=40, polish_steps=15),
            embed_config=MLIPEmbedConfig(n_trials=4, polish_steps=60),
            target="ts",
            strategy="interpolate",
            device=None,
            default_charge=0,
            default_spin=1,
            symmetry=False,
            verbose=0,
        )
        res = exp.run(
            npoints=11, method="geodesic", fmax=0.05, steps=120, calculate_frequencies=True
        )
        assert res["converged"] is True
        assert exp.atoms_list[0].info.get("dock_mode") == "mlip"
        _assert_diels_alder_ts(
            res["optimized_atoms"],
            exp.atoms_list[0],
            exp.atoms_list[1],
            res.get("frequency_analysis"),
            exp.atoms_list[0].info.get("formed_bonds", []),
        )
    finally:
        release_cuda_cache()


# ---------------------------------------------------------------------------
# Tier B: Full Multi-Approach Diels-Alder & Deep Chemistry (mode=full / slow)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("backend", _CHARGE_AWARE_BACKENDS)
def test_diels_alder_pure_smiles_compare_approaches(backend: str) -> None:
    """Compare baseline DG+geometric vs MLIP+MLIP (interpolate & CI-NEB) from pure SMILES."""
    _require_backend_or_skip(backend)
    try:
        approaches = [
            ("pysmiles_geo_interp", "pysmiles", "geometric", "interpolate", {"npoints": 11}),
            ("mlip_dock_interp", "mlip", "mlip", "interpolate", {"npoints": 11}),
            ("mlip_dock_cineb", "mlip", "mlip", "cineb", {"npoints": 9}),
        ]
        ts_results: list[tuple[str, Atoms, float]] = []
        for label, embedder, dock_mode, strategy, extra_kw in approaches:
            exp = famex.Explorer.from_reaction(
                [_CPD_DIENE, _ETHENE],
                [_NORBORNENE],
                backend=backend,
                embedder=embedder,
                dock_mode=dock_mode,
                dock_config=RigidDockConfig(n_poses=12, n_refine=4, max_steps=40, polish_steps=15),
                embed_config=MLIPEmbedConfig(n_trials=4, polish_steps=60),
                target="ts",
                strategy=strategy,
                device=None,
                default_charge=0,
                default_spin=1,
                symmetry=False,
                verbose=0,
            )
            res = exp.run(
                fmax=0.05,
                steps=150,
                calculate_frequencies=True,
                **extra_kw,
            )
            assert res["converged"] is True, f"Approach {label} failed to converge"
            e_ts, _barrier = _assert_diels_alder_ts(
                res["optimized_atoms"],
                exp.atoms_list[0],
                exp.atoms_list[1],
                res.get("frequency_analysis"),
                exp.atoms_list[0].info.get("formed_bonds", []),
            )
            ts_results.append((label, res["optimized_atoms"], e_ts))

        # All approaches must converge to the same Diels-Alder transition state
        ref_label, ref_ts, ref_e = ts_results[0]
        for label, ts_atoms, e_ts in ts_results[1:]:
            assert abs(e_ts - ref_e) < 0.05, (
                f"{label} TS energy ({e_ts:.4f} eV) differs from {ref_label} ({ref_e:.4f} eV)"
            )
            assert _heavy_kabsch_rmsd(ref_ts, ts_atoms) < 0.25
    finally:
        release_cuda_cache()


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("backend", _CHARGE_AWARE_BACKENDS)
def test_butadiene_diels_alder_global_conformers_dock_to_ts(backend: str) -> None:
    """Full 3-feature pipeline on flexible 1,3-butadiene: minima:global -> minima:dock -> ts."""
    calc = _require_backend_or_skip(backend)
    try:
        # 1. Global conformer search on 1,3-butadiene discovers both s-trans and s-cis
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

        # Identify C=C-C=C backbone atoms and select the s-cis conformer (smallest |dihedral|)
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
        dihedrals = [abs(math.degrees(_dihedral(c.get_positions(), *chain))) for c in conformers]
        assert max(dihedrals) > 140.0, f"Expected s-trans conformer, got dihedrals {dihedrals}"
        assert min(dihedrals) < 60.0, f"Expected s-cis conformer, got dihedrals {dihedrals}"
        s_cis_diene = conformers[int(np.argmin(dihedrals))]

        # 2. Embed dienophile + product via MLIP and click s-cis diene + ethene via minima:dock
        ethene = embed_with_mlip(_ETHENE, calculator=calc, config=MLIPEmbedConfig(n_trials=2))[0]
        product = embed_with_mlip(
            _CYCLOHEXENE, calculator=calc, config=MLIPEmbedConfig(n_trials=4)
        )[0]
        aligned = align_endpoints([concatenate_fragments([s_cis_diene, ethene]), product])
        dock_exp = famex.Explorer(
            atoms=aligned,
            backend=backend,
            target="minima",
            strategy="dock",
            device=None,
            symmetry=False,
            verbose=0,
        )
        dock_res = dock_exp.run(n_poses=12, n_refine=4, steps=40, polish_steps=15)
        docked_pair = dock_res["docked_endpoints"]

        # 3. Full TS search + frequency validation from the docked s-cis pre-reactive complex
        ts_exp = famex.Explorer(
            atoms=docked_pair,
            backend=backend,
            target="ts",
            strategy="interpolate",
            device=None,
            symmetry=False,
            verbose=0,
        )
        ts_res = ts_exp.run(
            npoints=11, method="geodesic", fmax=0.05, steps=150, calculate_frequencies=True
        )
        assert ts_res["converged"] is True
        _assert_diels_alder_ts(
            ts_res["optimized_atoms"],
            docked_pair[0],
            docked_pair[1],
            ts_res.get("frequency_analysis"),
            docked_pair[0].info.get("formed_bonds", []),
        )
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
