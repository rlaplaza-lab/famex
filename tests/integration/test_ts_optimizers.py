"""Integration tests for RFO transition-state optimizer on BH28 benchmark systems."""

from __future__ import annotations

from pathlib import Path

import pytest
from ase.io import read

from famex.analysis.frequency import FrequencyAnalysis
from famex.backends.constants import DEFAULT_UMA_MODEL
from famex.backends.registry import create_calculator
from famex.optimizers import HessianOptimizerBase
from famex.optimizers.constants import max_atomic_force
from tests.constants import DEFAULT_FMAX
from tests.helpers import requires_backend

LONG_STEPS = 200

BH28_DATASET = Path(__file__).resolve().parents[2] / "examples" / "bh28_benchmark" / "bh28_dataset"
BH28_TS_SUBSET = ["BHDIV_3", "PXBH_3", "CADBH_2", "PXBH_2", "BHPERI_2"]


def _max_force(atoms) -> float:
    return max_atomic_force(atoms.get_forces())


def _load_bh28_ts(reaction: str):
    ts_file = BH28_DATASET / f"{reaction}_ts.xyz"
    atoms = read(str(ts_file))
    if isinstance(atoms, list):
        atoms = atoms[0]
    atoms.calc = create_calculator("uma", model_name=DEFAULT_UMA_MODEL)
    return atoms


@pytest.mark.slow
@pytest.mark.integration
class TestRFOTSOptimizer:
    @requires_backend("uma")
    def test_basic_functionality_with_uma(self):
        """Smoke-test RFO on BH28 CRBH_1, a clear first-order UMA saddle."""
        assert (BH28_DATASET / "CRBH_1_ts.xyz").exists(), "BH28 CRBH_1_ts.xyz missing from checkout"

        atoms_rfo = _load_bh28_ts("CRBH_1")
        initial_force = _max_force(atoms_rfo)
        initial_energy = float(atoms_rfo.get_potential_energy())
        assert initial_force > 1e-6, "Baseline geometry should not be stationary"

        rfo_opt = HessianOptimizerBase(
            atoms_rfo,
            method="rfo",
            hessian_update_freq=10,
            hessian_method="auto",
            trust_radius=0.02,
            max_trust_radius=0.06,
        )
        rfo_opt.run(fmax=DEFAULT_FMAX, steps=LONG_STEPS)
        rfo_force = _max_force(atoms_rfo)
        rfo_energy = float(atoms_rfo.get_potential_energy())

        assert rfo_force < DEFAULT_FMAX, (
            f"RFO should converge below {DEFAULT_FMAX} eV/Å. "
            f"Got {rfo_force:.6f} eV/Å (started at {initial_force:.6f} eV/Å)"
        )
        assert abs(rfo_energy - initial_energy) < 2.0

        freq = FrequencyAnalysis(atoms=atoms_rfo, calculator=atoms_rfo.calc, verbose=0)
        freq.calculate_hessian(method="auto")
        freq.diagonalize_hessian()
        ts_check = freq.is_transition_state()
        assert ts_check["is_transition_state"] is True
        assert ts_check["n_imaginary_frequencies"] == 1

    @requires_backend("uma")
    def test_bh28_subset_success_rate(self):
        """Verify RFO converges all remaining BH28 subset systems below DEFAULT_FMAX."""
        missing_files = [
            rxn for rxn in BH28_TS_SUBSET if not (BH28_DATASET / f"{rxn}_ts.xyz").exists()
        ]
        assert not missing_files, f"BH28 dataset files missing from checkout: {missing_files}"

        successes = 0
        results = {}
        for reaction in BH28_TS_SUBSET:
            atoms = _load_bh28_ts(reaction)
            initial_force = _max_force(atoms)

            optimizer = HessianOptimizerBase(
                atoms,
                method="rfo",
                hessian_update_freq=5,
                hessian_method="auto",
                trust_radius=0.02,
                max_trust_radius=0.1,
            )
            optimizer.run(fmax=DEFAULT_FMAX, steps=LONG_STEPS)

            final_force = _max_force(atoms)
            freq = FrequencyAnalysis(atoms=atoms, calculator=atoms.calc, verbose=0)
            freq.calculate_hessian(method="auto")
            freq.diagonalize_hessian()
            n_imag = freq.is_transition_state()["n_imaginary_frequencies"]
            results[reaction] = {
                "initial_force": initial_force,
                "final_force": final_force,
                "energy": float(atoms.get_potential_energy()),
                "n_imaginary": n_imag,
            }
            if (
                final_force < DEFAULT_FMAX
                and n_imag == 1
                and (initial_force < DEFAULT_FMAX or final_force <= 0.9 * initial_force)
            ):
                successes += 1

        assert successes == len(BH28_TS_SUBSET), (
            f"BH28 TS results: {results}. "
            f"Expected all {len(BH28_TS_SUBSET)} systems to converge to {DEFAULT_FMAX} eV/Å, "
            f"but only {successes} succeeded."
        )
