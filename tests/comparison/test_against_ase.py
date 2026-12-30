from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.data import covalent_radii
from ase.vibrations import Vibrations

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.hessian import HessianCalculator
from famex.potentials.mock_potential import MockCalculator
from tests.constants import TIGHT_TOL

ASE_COMPARISON_TOL = (1e-10, 1e-10)


class TestFAMEXvsASEHessian:
    @pytest.mark.parametrize("delta", [0.005, 0.01])
    def test_hessian_and_frequencies(self, tmp_path, delta):
        # Exact stationary nonlinear OHH geometry for harmonic MockCalculator
        r_oh = float(covalent_radii[8] + covalent_radii[1])
        r_hh = float(2.0 * covalent_radii[1])
        y_o = float(np.sqrt(r_oh**2 - (0.5 * r_hh) ** 2))
        atoms = Atoms(
            symbols="OHH",
            positions=[
                [0.0, y_o, 0.0],
                [0.5 * r_hh, 0.0, 0.0],
                [-0.5 * r_hh, 0.0, 0.0],
            ],
        )
        atoms.calc = MockCalculator(force_constant=2.0, k_angle=0.0, use_nonbonded=False)
        assert float(np.max(np.abs(atoms.get_forces()))) < 1e-12

        indices = list(range(len(atoms)))

        # FAMEX's own central finite-difference Hessian engine (not delegating to ASE Vibrations)
        hc = HessianCalculator(
            atoms=atoms,
            calculator=atoms.calc,
            delta=delta,
            method="central",
            indices=indices,
            verbose=0,
        )
        famex_hess = hc.calculate_numerical_hessian()

        # Independent ASE Vibrations Hessian and frequencies
        vib = Vibrations(atoms, indices=indices, delta=delta, name=str(tmp_path / "vib"))
        try:
            vib.run()
            vib.read()
            ase_hessian = vib.H.copy()

            assert famex_hess.shape == ase_hessian.shape == (9, 9)
            np.testing.assert_allclose(
                famex_hess, famex_hess.T, rtol=TIGHT_TOL[0], atol=TIGHT_TOL[1]
            )
            np.testing.assert_allclose(
                ase_hessian, ase_hessian.T, rtol=TIGHT_TOL[0], atol=TIGHT_TOL[1]
            )
            np.testing.assert_allclose(
                famex_hess,
                ase_hessian,
                rtol=ASE_COMPARISON_TOL[0],
                atol=ASE_COMPARISON_TOL[1],
            )

            # FAMEX FrequencyAnalysis from FAMEX's own FD Hessian vs direct ASE frequencies
            famex_freq = FrequencyAnalysis(
                atoms=atoms,
                calculator=atoms.calc,
                delta=delta,
                indices=indices,
                verbose=0,
            )
            famex_freq.calculate_hessian(method="finite_differences")
            famex_freq.diagonalize_hessian()
            fq_famex = np.sort(famex_freq.get_frequencies(unit="cm-1"))
            fq_ase = np.sort(np.real(vib.get_frequencies())[-3:])

            assert fq_famex.shape == fq_ase.shape == (3,)
            assert np.all(fq_famex > 100.0)
            assert famex_freq.is_minimum()["is_minimum"] is True
            np.testing.assert_allclose(fq_famex, fq_ase, rtol=1e-6, atol=1e-6)
        finally:
            vib.clean()
