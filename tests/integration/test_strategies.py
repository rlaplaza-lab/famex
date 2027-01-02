"""Real-PES integration tests covering all main FAMEX paths on CPU (TBLite/AIMNet2) and GPU MLIPs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read as ase_read
from click.testing import CliRunner

import famex
from famex.backends.availability import is_backend_available
from famex.cli import main
from famex.core.explorer import Explorer
from famex.embed.mlip_embed import MLIPEmbedConfig
from famex.utils.device import release_cuda_cache
from tests.helpers import h2_atoms, requires_backend, water_c2v_atoms

_MLIP_WORKFLOW_BACKENDS = ("aimnet2", "mace", "orb", "pet", "uma")


def _nh3_geometry(*, z_n: float = 0.38) -> Atoms:
    """Build C3v pyramidal (z_n != 0) or slightly perturbed planar (z_n ~ 0) NH3."""
    r_xy = 0.94
    angles = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    positions = [[0.0, 0.0, z_n]] + [[r_xy * math.cos(a), r_xy * math.sin(a), 0.0] for a in angles]
    return Atoms("NH3", positions=positions)


def _assert_valid_nh3_ts(result: dict) -> Atoms:
    assert result["converged"] is True
    freq = result["frequency_analysis"]
    assert freq["is_ts"] is True
    assert freq["ts_analysis"]["n_imaginary_frequencies"] == 1
    ts_atoms = result["optimized_atoms"]
    assert np.all(np.isfinite(ts_atoms.get_positions()))
    # Planar inversion TS: N sits close to the H3 plane.
    z_plane = float(np.mean(ts_atoms.positions[1:, 2]))
    assert abs(float(ts_atoms.positions[0, 2]) - z_plane) < 0.05
    return ts_atoms


@pytest.mark.integration
@requires_backend("tblite")
class TestTBLiteMainPaths:
    """Fast CPU real-PES integration coverage of all core FAMEX strategies and CLI on GFN2-xTB."""

    def test_minima_local_constraints_symmetry_frequencies_and_interpolate(self) -> None:
        water = water_c2v_atoms()
        water.positions[1, 0] += 0.08
        exp = Explorer(
            water,
            backend="tblite",
            target="minima",
            strategy="local",
            constraints="fix 0",
            symmetry=False,
            verbose=0,
        )
        res = exp.run(fmax=0.05, steps=50, calculate_frequencies=True)
        assert res["converged"] is True
        assert res["steps_taken"] >= 1
        assert np.isfinite(float(res["optimized_atoms"].get_potential_energy()))
        np.testing.assert_allclose(res["optimized_atoms"].positions[0], water.positions[0])
        freq = res["frequency_analysis"]
        assert freq["is_minimum"] is True
        assert float(freq["zero_point_energy"]) > 0.4
        thermo = freq["thermodynamic_properties"]
        assert np.isfinite(float(thermo["free_energy_correction"]))

        # Symmetry-enabled minima optimization on near-C2v water.
        sym_water = water_c2v_atoms()
        sym_water.positions[1, 2] += 0.02
        sym_water.positions[2, 2] += 0.02
        exp_sym = Explorer(
            sym_water, backend="tblite", target="minima", strategy="local", symmetry=True, verbose=0
        )
        res_sym = exp_sym.run(fmax=0.05, steps=40)
        assert res_sym["converged"] is True

        # minima:interpolate on H2 endpoints.
        r, p = h2_atoms(0.70), h2_atoms(1.20)
        exp_mi = Explorer(
            [r, p], backend="tblite", target="minima", strategy="interpolate", verbose=0
        )
        mi_res = exp_mi.run(npoints=3, fmax=0.05, steps=40)
        assert mi_res["converged"] == [True, True, True]
        assert len(mi_res["optimized_atoms"]) == 3

    def test_minima_global_conformer_search(self) -> None:
        exp = Explorer.from_smiles(
            "CCCC",
            backend="tblite",
            embedder="mlip",
            embed_config=MLIPEmbedConfig(
                n_trials=2, homotopy_steps_stage1=30, homotopy_steps_stage2=15, polish_steps=20
            ),
            target="minima",
            strategy="global",
            symmetry=False,
            verbose=0,
        )
        res = exp.run(n_conf=2, n_init=4, guard_steps=8, coarse_steps=20, steps=30, fmax=0.05)
        assert len(res["conformers"]) >= 1
        assert np.all(np.diff(res["energies"]) >= -1e-6)
        assert float(sum(res["boltzmann_weights"])) == pytest.approx(1.0, abs=1e-5)

    def test_ts_local_and_path_strategies_nh3_inversion(self) -> None:
        r_nh3 = _nh3_geometry(z_n=0.38)
        p_nh3 = _nh3_geometry(z_n=-0.38)
        ts_guess = _nh3_geometry(z_n=0.02)

        # Local TS optimization (RFO + require_ts)
        exp_ts = Explorer(
            ts_guess,
            backend="tblite",
            target="ts",
            strategy="local",
            symmetry=False,
            verbose=0,
        )
        ts_res = exp_ts.run(fmax=0.05, steps=60, calculate_frequencies=True, require_ts=True)
        ts_atoms = _assert_valid_nh3_ts(ts_res)

        # Path interpolation
        exp_pi = Explorer(
            [r_nh3.copy(), p_nh3.copy()],
            backend="tblite",
            target="path",
            strategy="interpolate",
            symmetry=False,
            verbose=0,
        )
        pi_res = exp_pi.run(npoints=5)
        frames = pi_res["optimized_atoms"]
        assert len(frames) == 5
        np.testing.assert_allclose(frames[0].get_positions(), r_nh3.get_positions(), atol=1e-6)
        np.testing.assert_allclose(frames[-1].get_positions(), p_nh3.get_positions(), atol=1e-6)

        # path:neb & path:cineb
        for strat in ("neb", "cineb"):
            exp_neb = Explorer(
                [r_nh3.copy(), p_nh3.copy()],
                backend="tblite",
                target="path",
                strategy=strat,
                symmetry=False,
                verbose=0,
            )
            neb_res = exp_neb.run(npoints=5, fmax=0.1, steps=40)
            neb_frames = neb_res["optimized_atoms"]
            assert len(neb_frames) == 5
            assert all(np.all(np.isfinite(img.get_positions())) for img in neb_frames)

        # path:irc from converged TS
        exp_irc = Explorer(
            ts_atoms.copy(),
            backend="tblite",
            target="path",
            strategy="irc",
            symmetry=False,
            verbose=0,
        )
        irc_res = exp_irc.run(direction="both", steps=25, step_size=0.1)
        irc_path = irc_res["optimized_atoms"]
        assert len(irc_path) > 2
        e_ts = float(ts_atoms.get_potential_energy())
        for end in (irc_path[0], irc_path[-1]):
            end_copy = end.copy()
            end_copy.calc = ts_atoms.calc
            assert float(end_copy.get_potential_energy()) < e_ts

    @pytest.mark.parametrize("ts_strategy", ("interpolate", "cineb", "dhs", "growing_string"))
    def test_two_ended_ts_strategies_nh3_inversion(self, ts_strategy: str) -> None:
        r_nh3 = _nh3_geometry(z_n=0.38)
        p_nh3 = _nh3_geometry(z_n=-0.38)
        exp = Explorer(
            [r_nh3, p_nh3],
            backend="tblite",
            target="ts",
            strategy=ts_strategy,
            symmetry=False,
            verbose=0,
        )
        extra: dict[str, object] = {"fmax": 0.05, "steps": 60, "calculate_frequencies": True}
        if ts_strategy in {"interpolate", "cineb", "growing_string"}:
            extra["npoints"] = 5
        res = exp.run(**extra)
        _assert_valid_nh3_ts(res)

    def test_cli_end_to_end_minima_ts_and_irc(self, tmp_path: Path) -> None:
        runner = CliRunner()
        w_xyz = tmp_path / "water.xyz"
        water_c2v_atoms().write(str(w_xyz))
        res_min = runner.invoke(
            main,
            [
                "minima",
                str(w_xyz),
                "--backend",
                "tblite",
                "--fmax",
                "0.05",
                "--steps",
                "40",
                "--freq",
                "--no-symmetry",
            ],
        )
        assert res_min.exit_code == 0, res_min.output
        min_json = json.loads(w_xyz.with_suffix(".minima.json").read_text(encoding="utf-8"))
        assert min_json["frequency_analysis"]["is_minimum"] is True

        ts_xyz = tmp_path / "nh3_ts.xyz"
        _nh3_geometry(z_n=0.02).write(str(ts_xyz))
        res_ts = runner.invoke(
            main,
            [
                "ts",
                str(ts_xyz),
                "--backend",
                "tblite",
                "--fmax",
                "0.05",
                "--steps",
                "50",
                "--require-ts",
                "--no-symmetry",
            ],
        )
        assert res_ts.exit_code == 0, res_ts.output
        opt_ts = ts_xyz.with_suffix(".ts.xyz")
        assert opt_ts.exists()

        res_irc = runner.invoke(
            main,
            [
                "path",
                "--strategy",
                "irc",
                str(opt_ts),
                "--backend",
                "tblite",
                "--steps",
                "20",
                "--direction",
                "both",
                "--allow-unconverged",
                "--no-symmetry",
            ],
        )
        assert res_irc.exit_code == 0, res_irc.output
        irc_frames = ase_read(str(opt_ts.with_suffix(".path.irc.xyz")), index=":")
        assert len(irc_frames) > 2


@pytest.mark.integration
@requires_backend("aimnet2")
def test_aimnet2_mlip_smiles_embedding_smoke() -> None:
    """Fast CPU/GPU check for default DG-free MLIP SMILES embedding on live AIMNet2."""
    geom = famex.smiles_to_atoms(
        "CCO",
        embedder="mlip",
        backend="aimnet2",
        embed_config=MLIPEmbedConfig(n_trials=3, polish_steps=40),
    )
    assert geom.info["embedder"] == "mlip"
    assert geom.info["topology_preserved"] is True
    assert math.isfinite(float(geom.info["mlip_energy"]))


@pytest.mark.integration
@pytest.mark.parametrize("backend", _MLIP_WORKFLOW_BACKENDS)
def test_mlip_end_to_end_minima_ts_neb_irc_smoke(backend: str) -> None:
    """Fast real-PES workflow smoke across all MLIP backends (CUDA on Kaggle GPU, CPU on CI)."""
    if not is_backend_available(backend):
        pytest.skip(f"{backend} backend not installed")
    try:
        r_nh3 = _nh3_geometry(z_n=0.38)
        p_nh3 = _nh3_geometry(z_n=-0.38)
        ts_guess = _nh3_geometry(z_n=0.02)

        # 1. minima:local with constraint + frequency verification
        perturbed = r_nh3.copy()
        perturbed.positions[1, 0] += 0.08
        min_exp = Explorer(
            perturbed,
            backend=backend,
            target="minima",
            strategy="local",
            constraints="fix 0",
            device=None,
            symmetry=False,
            verbose=0,
        )
        min_res = min_exp.run(fmax=0.05, steps=50, calculate_frequencies=True)
        assert min_res["converged"] is True
        np.testing.assert_allclose(min_res["optimized_atoms"].positions[0], perturbed.positions[0])
        assert min_res["frequency_analysis"]["is_minimum"] is True

        # 2. ts:local (RFO + analytical Hessian + require_ts)
        ts_exp = Explorer(
            ts_guess,
            backend=backend,
            target="ts",
            strategy="local",
            device=None,
            symmetry=False,
            verbose=0,
        )
        ts_res = ts_exp.run(fmax=0.05, steps=50, calculate_frequencies=True, require_ts=True)
        ts_atoms = _assert_valid_nh3_ts(ts_res)

        # 3. path:neb (5 images)
        neb_exp = Explorer(
            [r_nh3.copy(), p_nh3.copy()],
            backend=backend,
            target="path",
            strategy="neb",
            device=None,
            symmetry=False,
            verbose=0,
        )
        neb_res = neb_exp.run(npoints=5, fmax=0.1, steps=30)
        assert len(neb_res["optimized_atoms"]) == 5

        # 4. path:irc descending from TS
        irc_exp = Explorer(
            ts_atoms.copy(),
            backend=backend,
            target="path",
            strategy="irc",
            device=None,
            symmetry=False,
            verbose=0,
        )
        irc_res = irc_exp.run(direction="both", steps=20, step_size=0.1)
        irc_frames = irc_res["optimized_atoms"]
        assert len(irc_frames) > 2
        e_ts = float(ts_atoms.get_potential_energy())
        end_a = irc_frames[0].copy()
        end_a.calc = ts_atoms.calc
        assert float(end_a.get_potential_energy()) < e_ts
    finally:
        release_cuda_cache()
