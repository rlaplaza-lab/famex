from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.vibrations import Vibrations
from ase.vibrations.data import VibrationsData

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.analysis.molecular_properties import determine_degrees_of_freedom
from famex.analysis.physics_constants import normalize_frequencies_cm1
from famex.optimizers.ts_step import build_translation_rotation_basis, project_hessian
from famex.potentials.mock_potential import MockCalculator
from tests.constants import TIGHT_TOL

ASE_COMPARISON_TOL = (5e-3, 5e-3)
FREQUENCY_COMPARE_TOL = (0.01, 5.0)


class TestFAMEXvsASEHessian:
    @pytest.mark.parametrize("delta", [0.01])
    def test_hessian_and_frequencies(self, tmp_path, delta):
        # Build a small molecule (water-like geometry)
        atoms = Atoms(
            symbols="H2O",
            positions=[
                [0.0000, 0.0000, 0.0000],
                [0.9572, 0.0000, 0.0000],
                [-0.2390, 0.9270, 0.0000],
            ],
        )
        atoms.calc = MockCalculator(force_constant=1.0)

        indices = list(range(len(atoms)))

        # FAMEX: numerical Hessian (central differences)
        famex_hess = HessianCalculator(
            atoms=atoms,
            calculator=atoms.calc,
            delta=delta,
            method="central",
            indices=indices,
            verbose=0,
        ).calculate_numerical_hessian()

        # ASE: Vibrations Hessian with same delta and indices
        vib = Vibrations(atoms, indices=indices, delta=delta, name=str(tmp_path / "vib"))
        vib.run()
        vib.read()
        ase_hessian = vib.H.copy()  # 2D Hessian array in eV/Å^2

        # Compare Hessians (allowing small numerical tolerance)
        assert famex_hess.shape == ase_hessian.shape == (3 * len(indices), 3 * len(indices))
        # Symmetry checks
        np.testing.assert_allclose(famex_hess, famex_hess.T, rtol=TIGHT_TOL[0], atol=TIGHT_TOL[1])
        np.testing.assert_allclose(ase_hessian, ase_hessian.T, rtol=TIGHT_TOL[0], atol=TIGHT_TOL[1])
        # Element-wise closeness
        np.testing.assert_allclose(
            famex_hess, ase_hessian, rtol=ASE_COMPARISON_TOL[0], atol=ASE_COMPARISON_TOL[1]
        )

        # FAMEX: frequencies via FrequencyAnalysis
        famex_freq = FrequencyAnalysis(
            atoms=atoms,
            calculator=atoms.calc,
            delta=delta,
            indices=indices,
            verbose=0,
        )
        famex_freq.calculate_hessian(method="finite_differences")
        famex_freq.diagonalize_hessian()
        fq_famex = famex_freq.get_frequencies(unit="cm-1")

        # ASE: project rigid modes in mass-weighted Eckart coordinates (same as FAMEX),
        # then diagonalize with VibrationsData for an apples-to-apples comparison.
        masses = atoms.get_masses()[indices]
        basis = build_translation_rotation_basis(
            atoms.get_positions()[indices],
            masses,
        )
        sqrt_m = np.repeat(np.sqrt(masses), 3)
        inv_sqrt_m = 1.0 / sqrt_m
        q, _ = np.linalg.qr(sqrt_m[:, None] * basis)
        mw_hess = (ase_hessian * inv_sqrt_m[:, None]) * inv_sqrt_m[None, :]
        mw_proj = project_hessian(mw_hess, q)
        ase_hess_proj = 0.5 * (
            (mw_proj * sqrt_m[:, None]) * sqrt_m[None, :]
            + ((mw_proj * sqrt_m[:, None]) * sqrt_m[None, :]).T
        )
        fq_ase_all = normalize_frequencies_cm1(
            VibrationsData.from_2d(atoms, ase_hess_proj, indices=indices).get_frequencies()
        )

        nfree = determine_degrees_of_freedom(atoms, indices)
        idx_sorted = np.argsort(np.abs(fq_ase_all))
        fq_ase = fq_ase_all[idx_sorted[nfree:]]

        assert fq_famex.shape == fq_ase.shape
        np.testing.assert_allclose(
            fq_famex, fq_ase, rtol=FREQUENCY_COMPARE_TOL[0], atol=FREQUENCY_COMPARE_TOL[1]
        )

        # Clean up ASE vibrations files
        vib.clean()
