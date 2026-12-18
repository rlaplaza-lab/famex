from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

import famex
from famex.analysis.ase_integration import can_use_ase
from famex.analysis.frequency import (
    FrequencyAnalysis,
    HessianCalculator,
    select_vibrational_indices,
)
from famex.analysis.physics_constants import (
    IMAGINARY_MODE_THRESHOLD_CM,
    filter_positive_frequencies,
    normalize_frequencies_cm1,
)
from famex.analysis.quasiharmonic import harmonic_zero_point_energy_ev
from famex.analysis.validation import validate_hessian
from tests.constants import DEFAULT_DELTA
from tests.helpers import (
    BatchEMTCalculator,
    HarmonicCalculator,
    NoisyCalculator,
    QuadraticCalculator,
    StandardTestAssertions,
)


class TestFrequencyAnalysis:
    @pytest.mark.parametrize(
        ("expected_dof", "molecule_fixture"),
        [
            (5, "h2_equilibrium_molecule"),  # Linear molecule: 3N-5
            (6, "h2o_molecule"),  # Non-linear molecule: 3N-6
        ],
    )
    def test_molecule_degrees_of_freedom(
        self, request, expected_dof, molecule_fixture, mock_backend
    ):
        atoms = request.getfixturevalue(molecule_fixture)
        atoms.calc = mock_backend
        fa = FrequencyAnalysis(atoms, atoms.calc, delta=DEFAULT_DELTA)
        assert fa.nfree == expected_dof

    def test_hessian_and_modes(self, h2o_molecule_with_mock):
        fa = FrequencyAnalysis(
            h2o_molecule_with_mock, h2o_molecule_with_mock.calc, delta=DEFAULT_DELTA
        )
        hessian = fa.calculate_hessian(method="finite_differences")
        freqs, modes = fa.diagonalize_hessian()

        # Check dimensions
        expected_size = len(h2o_molecule_with_mock) * 3
        assert hessian.shape == (expected_size, expected_size)
        assert len(freqs) == expected_size
        assert modes.shape == (expected_size, expected_size)

        # Check that frequencies are reasonable
        StandardTestAssertions.assert_frequencies_valid(freqs)

    @pytest.mark.parametrize("unit", ["cm-1", "meV", "THz"])
    def test_frequency_units(self, h2o_molecule_with_mock, unit):
        fa = FrequencyAnalysis(h2o_molecule_with_mock, h2o_molecule_with_mock.calc)
        fa.calculate_hessian()
        fa.diagonalize_hessian()

        frequencies = fa.get_frequencies(unit)
        assert isinstance(frequencies, list | np.ndarray)
        assert len(frequencies) > 0
        StandardTestAssertions.assert_frequencies_valid(frequencies)

    def test_zero_point_energy(self, h2o_molecule_with_mock):
        fa = FrequencyAnalysis(h2o_molecule_with_mock, h2o_molecule_with_mock.calc)
        fa.calculate_hessian()
        fa.diagonalize_hessian()

        zpe = fa.get_zero_point_energy()
        positive = filter_positive_frequencies(np.asarray(fa.get_frequencies(), dtype=float))
        assert zpe == pytest.approx(harmonic_zero_point_energy_ev(positive))
        assert zpe > 0.0

    def test_atoms_not_modified_in_place(self, h2o_molecule, mock_backend):
        h2o_molecule.calc = mock_backend
        atoms = h2o_molecule.copy()
        atoms.calc = mock_backend
        original_positions = atoms.positions.copy()
        original_calc_id = id(atoms.calc)

        # Run frequency analysis
        fa = FrequencyAnalysis(atoms, atoms.calc)
        fa.calculate_hessian()
        fa.diagonalize_hessian()

        # Verify positions unchanged
        assert np.allclose(atoms.positions, original_positions), "Atoms positions were modified!"

        # Verify calculator unchanged (same object)
        assert id(atoms.calc) == original_calc_id, "Atoms calculator was replaced!"

        # Test with different calculator (create a new mock calculator instance)
        # Note: Intentionally creating a new instance (not using mock_backend fixture)
        # to test that FrequencyAnalysis can replace atoms.calc with a different calculator instance
        different_calc = famex.MockCalculator(backend="mock")
        FrequencyAnalysis(atoms, different_calc)

        # Calculator should be updated to different one
        assert id(atoms.calc) == id(different_calc), "Different calculator not applied!"

        # But positions should still be unchanged
        assert np.allclose(atoms.positions, original_positions), (
            "Positions modified with different calc!"
        )

    @pytest.mark.parametrize(
        ("indices", "expected_shape"),
        [
            (None, (9, 9)),  # All atoms
            ([0], (3, 3)),  # Single atom
            ([0, 1], (6, 6)),  # Two atoms
        ],
    )
    def test_hessian_dimensions(self, h2o_molecule_with_mock, indices, expected_shape):
        hc = HessianCalculator(h2o_molecule_with_mock, h2o_molecule_with_mock.calc, indices=indices)
        hessian = hc.calculate_numerical_hessian()
        StandardTestAssertions.assert_hessian_valid(hessian, expected_shape)

    def test_direct_frequencies_ensure_calculated_and_normal_modes_error(self, h2o_molecule):
        from famex.utils.validation import FAMEXError

        class _DirectFreqCalc:
            implemented_properties = ["frequencies"]

            def get_property(self, name, atoms=None):
                assert name == "frequencies"
                return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1595.0, 3657.0, 3756.0])

        atoms = h2o_molecule.copy()
        fa = FrequencyAnalysis(atoms, _DirectFreqCalc(), verbose=0)
        freqs = fa.get_frequencies()
        np.testing.assert_allclose(np.sort(freqs), [1595.0, 3657.0, 3756.0])

        with pytest.raises(FAMEXError, match="Normal modes are unavailable"):
            fa.get_normal_modes()

    def test_recalculating_hessian_invalidates_all_caches(self, h2o_molecule):
        class _SwitchableCalc:
            implemented_properties = ["hessian"]

            def __init__(self, scale: float) -> None:
                self.scale = scale

            def get_property(self, name, atoms=None):
                assert name == "hessian"
                return np.eye(9) * self.scale

        atoms = h2o_molecule.copy()
        calc = _SwitchableCalc(scale=1.0)
        fa = FrequencyAnalysis(atoms, calc, verbose=0)
        zpe_1 = fa.get_zero_point_energy()
        freqs_1 = fa.get_frequencies().copy()

        calc.scale = 4.0
        fa.calculate_hessian(method="direct")
        assert fa._frequencies is None
        assert fa._normal_modes is None
        assert fa._zero_point_energy is None
        assert fa._is_calculated is False

        freqs_2 = fa.get_frequencies()
        zpe_2 = fa.get_zero_point_energy()
        np.testing.assert_allclose(freqs_2, freqs_1 * 2.0, rtol=1e-6)
        assert zpe_2 == pytest.approx(zpe_1 * 2.0, rel=1e-6)

    def test_is_transition_state_and_is_minima_forward_threshold(self, h2o_molecule_with_mock):
        fa = FrequencyAnalysis(h2o_molecule_with_mock, h2o_molecule_with_mock.calc, verbose=0)
        # Contaminated rigid modes up to 40 cm-1 plus an imaginary mode at -30 cm-1
        fa._hessian = np.eye(9)
        fa._frequencies = np.array([40.0, 38.0, 36.0, 34.0, 32.0, 28.0, -30.0, 1500.0, 3500.0])
        fa._normal_modes = np.eye(9)
        fa._is_calculated = True

        # With threshold=20.0, -30.0 must be preserved by select_vibrational_indices
        ts_res = fa.is_transition_state(threshold=20.0)
        assert ts_res["is_transition_state"] is True
        assert ts_res["n_imaginary_frequencies"] == 1

        min_res = fa.is_minima(threshold=20.0)
        assert min_res["is_minimum"] is False
        assert min_res["n_significant_imaginary_frequencies"] == 1

        # get_normal_modes(imag_threshold=...) works without relying on _keep_indices side effect
        fa._keep_indices = None
        modes_20 = fa.get_normal_modes(imag_threshold=20.0)
        assert modes_20.shape == (9, 3)
        # Column corresponding to index 6 (-30 cm^-1) must be present
        assert np.any(np.isclose(modes_20[6, :], 1.0))

    def test_auto_method_skips_batch_when_richardson_enabled(self, h2o_molecule):
        class _CountingBatchEMT(BatchEMTCalculator):
            def __init__(self) -> None:
                super().__init__()
                self.batch_calls = 0

            def calculate_batch(self, atoms_list, properties=None):
                self.batch_calls += 1
                return super().calculate_batch(atoms_list, properties=properties)

        atoms = h2o_molecule.copy()
        calc = _CountingBatchEMT()
        fa = FrequencyAnalysis(atoms, calc, delta=0.01, richardson=True, verbose=0)
        hessian = fa.calculate_hessian(method="auto")
        assert hessian is not None
        assert hessian.shape == (9, 9)
        assert calc.batch_calls == 0

    def test_batch_hessian_requests_forces_only(self, h2o_molecule):
        seen_props: list[list[str] | None] = []

        class _BatchForcesOnly(BatchEMTCalculator):
            def calculate_batch(self, atoms_list, properties=None):
                seen_props.append(list(properties) if properties is not None else None)
                return super().calculate_batch(atoms_list, properties=properties)

        atoms = h2o_molecule.copy()
        fa = FrequencyAnalysis(atoms, _BatchForcesOnly(), delta=0.005, verbose=0)
        hessian = fa.calculate_hessian(method="batch")
        assert hessian is not None and hessian.shape == (9, 9)
        assert seen_props == [["forces"]]

    def test_autoselect_caps_energy_fd_above_20_atoms(self):
        positions = np.array([[i * 1.5, (i % 3) * 0.5, 0.0] for i in range(21)])
        atoms = Atoms("H" * 21, positions=positions)
        calc = NoisyCalculator(noise_level=0.01)
        atoms.calc = calc
        fa = FrequencyAnalysis(atoms, calc, delta=0.01, verbose=0)

        with (
            patch(
                "famex.analysis.hessian_energy.EnergyBasedHessianCalculator.calculate_energy_hessian",
                side_effect=AssertionError(
                    "EnergyBasedHessianCalculator should not run for >20 atoms"
                ),
            ),
            patch(
                "famex.analysis.hessian.HessianCalculator.calculate_numerical_hessian",
                return_value=np.eye(63),
            ) as mock_force_fd,
        ):
            hessian = fa.calculate_hessian(method="autoselect")
            assert hessian is not None and hessian.shape == (63, 63)
            mock_force_fd.assert_called_once()

    def test_unsorted_indices_match_sorted_frequencies_and_permuted_modes(self, water_c2v: Atoms):
        from ase.calculators.emt import EMT

        fa_sorted = FrequencyAnalysis(
            water_c2v.copy(), EMT(), delta=0.005, indices=[0, 2], verbose=0
        )
        h_sorted = fa_sorted.calculate_hessian(method="finite_differences")
        f_sorted, m_sorted = fa_sorted.diagonalize_hessian()

        fa_unsorted = FrequencyAnalysis(
            water_c2v.copy(), EMT(), delta=0.005, indices=[2, 0], verbose=0
        )
        h_unsorted = fa_unsorted.calculate_hessian(method="finite_differences")
        f_unsorted, m_unsorted = fa_unsorted.diagonalize_hessian()

        assert h_sorted is not None and h_unsorted is not None
        perm = [3, 4, 5, 0, 1, 2]
        np.testing.assert_allclose(h_unsorted, h_sorted[np.ix_(perm, perm)], atol=1e-8)
        np.testing.assert_allclose(f_unsorted, f_sorted, atol=1e-3)
        np.testing.assert_allclose(
            fa_unsorted.get_frequencies(), fa_sorted.get_frequencies(), atol=1e-6
        )
        for k in range(len(f_sorted)):
            if abs(f_sorted[k]) > 100.0:
                v_unsorted = m_unsorted[:, k]
                v_sorted = m_sorted[perm, k]
                cosine = abs(float(np.dot(v_unsorted, v_sorted))) / (
                    float(np.linalg.norm(v_unsorted)) * float(np.linalg.norm(v_sorted))
                )
                assert cosine == pytest.approx(1.0, abs=1e-6)
                np.testing.assert_allclose(
                    np.abs(v_unsorted), np.abs(v_sorted), atol=1e-6, rtol=1e-6
                )

    def test_direct_hessian_permutes_full_atom_indices_and_validates_in_order(
        self, water_c2v: Atoms
    ):
        from ase.calculators.emt import EMT

        canonical_hessian = HessianCalculator(
            water_c2v.copy(), EMT(), delta=0.005, verbose=0
        ).calculate_numerical_hessian()

        class _DirectCalc:
            implemented_properties = ["hessian"]

            def get_property(self, name, _atoms=None):
                assert name == "hessian"
                return canonical_hessian.copy()

        perm_atoms = [2, 0, 1]
        coord_perm = [3 * a + c for a in perm_atoms for c in range(3)]
        expected_perm = canonical_hessian[np.ix_(coord_perm, coord_perm)]

        fa = FrequencyAnalysis(water_c2v.copy(), _DirectCalc(), indices=perm_atoms, verbose=0)
        with patch(
            "famex.analysis.frequency.validate_hessian", wraps=validate_hessian
        ) as mock_validate:
            h_direct = fa.calculate_hessian(method="direct")

        assert h_direct is not None
        np.testing.assert_allclose(h_direct, expected_perm, atol=1e-12)
        _, val_kwargs = mock_validate.call_args
        np.testing.assert_allclose(val_kwargs["positions"], water_c2v.get_positions()[perm_atoms])
        np.testing.assert_allclose(val_kwargs["masses"], water_c2v.get_masses()[perm_atoms])

    def test_is_minima_reports_moderate_negative_frequencies_without_gap(
        self, h2o_molecule_with_mock
    ):
        fa = FrequencyAnalysis(h2o_molecule_with_mock, h2o_molecule_with_mock.calc, verbose=0)
        fa._hessian = np.eye(9)
        fa._frequencies = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -35.0, 1500.0, 3500.0])
        fa._normal_modes = np.eye(9)
        fa._is_calculated = True

        res = fa.is_minima(threshold=50.0, small_negative_cutoff=-10.0)
        assert res["is_minimum"] is True
        assert res["n_significant_imaginary_frequencies"] == 0
        assert res["n_moderate_negative_frequencies"] == 1
        assert res["moderate_negative_frequencies"] == [-35.0]
        assert res["n_small_negative_frequencies"] == 0
        assert res["assessment"] != "Minimum (no imaginary frequencies)"
        assert "moderate negative" in str(res["assessment"])

        # Boundary checks: -50.0 and -10.0 land in moderate_negative; -5.0 in small_negative
        fa._frequencies = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -5.0, -10.0, -50.0, -80.0])
        fa.nfree = 5
        res_all = fa.is_minima(threshold=50.0, small_negative_cutoff=-10.0)
        assert res_all["significant_imaginary_frequencies"] == [-80.0]
        assert sorted(res_all["moderate_negative_frequencies"]) == [-50.0, -10.0]
        assert res_all["small_negative_frequencies"] == [-5.0]

    def test_init_validates_atoms_delta_and_nfree(self, h2o_molecule_with_mock):
        from ase import Atoms

        with pytest.raises(ValueError, match="at least one atom"):
            FrequencyAnalysis(Atoms(), h2o_molecule_with_mock.calc)
        for bad_delta in (0.0, -0.01, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="delta"):
                FrequencyAnalysis(
                    h2o_molecule_with_mock, h2o_molecule_with_mock.calc, delta=bad_delta
                )
        for bad_nfree in (-1, True, 1.5):
            with pytest.raises(ValueError, match="nfree"):
                FrequencyAnalysis(
                    h2o_molecule_with_mock,
                    h2o_molecule_with_mock.calc,
                    nfree=bad_nfree,  # type: ignore[arg-type]
                )

    def test_can_use_ase_rejects_forward(self) -> None:
        assert can_use_ase("central", richardson=False, adaptive_delta=False)
        assert not can_use_ase("forward", richardson=False, adaptive_delta=False)

    def test_partial_hessian_keeps_all_3k_subspace_modes(self, water_c2v: Atoms) -> None:
        curvatures = np.array([4.0, 4.0, 4.0, 9.0, 9.0, 9.0, 16.0, 16.0, 16.0])
        calc = QuadraticCalculator(curvatures)
        fa = FrequencyAnalysis(water_c2v.copy(), calc, indices=[1, 2], verbose=0)
        fa.calculate_hessian(method="direct")
        vib_freqs = fa.get_frequencies()
        assert len(vib_freqs) == 6
        assert np.all(vib_freqs > 100.0)

    def test_ensure_calculated_does_not_overwrite_set_hessian(self, water_molecule) -> None:
        atoms = water_molecule.copy()
        atoms.calc = MagicMock()
        freq = FrequencyAnalysis(atoms=atoms, calculator=atoms.calc, verbose=0)
        custom = np.eye(3 * len(atoms), dtype=np.float64) * 2.5
        freq.set_hessian(custom)

        called = False
        original = freq.calculate_hessian

        def _guarded(*args, **kwargs):
            nonlocal called
            called = True
            return original(*args, **kwargs)

        freq.calculate_hessian = _guarded  # type: ignore[method-assign]
        freqs = freq.get_frequencies()
        assert called is False
        np.testing.assert_allclose(freq._hessian, custom)
        assert freqs.ndim == 1 and freqs.size > 0


class TestAutoAndAutoselectMethods:
    def test_auto_prefers_analytical_over_batch_and_respects_indices(self, harmonic_atoms) -> None:
        class _BatchAndAnalytical(HarmonicCalculator):
            implemented_properties = ["energy", "forces", "hessian"]
            supports_batch_evaluation = True
            batch_called = False

            def calculate_batch(self, atoms_list, properties=None):
                self.batch_called = True
                raise AssertionError("batch path should not be used when analytical Hessian exists")

        calc = _BatchAndAnalytical()
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms

        hessian = FrequencyAnalysis(atoms, calc, verbose=0).calculate_hessian(method="auto")
        np.testing.assert_allclose(hessian, np.eye(6))
        assert not calc.batch_called

        sub_h = FrequencyAnalysis(atoms, calc, indices=[0], verbose=0).calculate_hessian(
            method="direct"
        )
        np.testing.assert_allclose(sub_h, np.eye(3))

    def test_autoselect_analytical_and_noisy_fd(self, harmonic_atoms, water_molecule) -> None:
        calc = HarmonicCalculator()
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms

        freq_analysis = FrequencyAnalysis(atoms, calc, verbose=0)
        with patch(
            "famex.analysis.frequency.validate_hessian",
            wraps=validate_hessian,
        ) as mock_validate:
            hessian = freq_analysis.calculate_hessian(method="autoselect")
        mock_validate.assert_called_once()
        assert hessian.shape == (6, 6)

        noisy = NoisyCalculator(noise_level=1e-6)
        w = water_molecule.copy()
        w.calc = noisy
        noisy.atoms = w
        h_noisy = FrequencyAnalysis(w, noisy, delta=DEFAULT_DELTA, verbose=1).calculate_hessian(
            method="autoselect"
        )
        assert h_noisy.shape == (9, 9)


class TestNormalizeFrequenciesCm1:
    def test_pure_imaginary_and_real_modes(self) -> None:
        raw_imag = np.array([0 + 774.0j, 0 + 52.0j, 0 + 0.1j], dtype=np.complex128)
        np.testing.assert_allclose(normalize_frequencies_cm1(raw_imag), [-774.0, -52.0, -0.1])

        raw_real = np.array([17.3 + 0j, 3157.6, -5.0], dtype=np.complex128)
        np.testing.assert_allclose(normalize_frequencies_cm1(raw_real), [17.3, 3157.6, -5.0])
        np.testing.assert_allclose(
            normalize_frequencies_cm1(np.array([100.0, 200.0])), [100.0, 200.0]
        )

    @pytest.mark.parametrize(
        ("real", "imag", "expected"),
        [
            (10.0, 100.0, -100.0),
            (100.0, 10.0, 100.0),
            (50.0, 50.1, -50.1),
        ],
    )
    def test_mixed_complex_components(self, real: float, imag: float, expected: float) -> None:
        raw = np.array([real + imag * 1j], dtype=np.complex128)
        assert normalize_frequencies_cm1(raw)[0] == pytest.approx(expected)

    def test_imaginary_modes_survive_rigid_body_filtering(self) -> None:
        raw = np.array(
            [0.1j, 0.2j, 0.3j, 0.4j, 0.5j, 0.6j, 775.0j, 100.0, 200.0],
            dtype=np.complex128,
        )
        signed = normalize_frequencies_cm1(raw)
        vibrational = signed[select_vibrational_indices(signed, nfree=6)]
        assert any(freq < -IMAGINARY_MODE_THRESHOLD_CM for freq in vibrational)

        contaminated = np.array([60.0, 55.0, 50.0, 45.0, 40.0, 35.0, -80.0, 200.0, 300.0])
        vib_contam = contaminated[select_vibrational_indices(contaminated, nfree=6)]
        assert -80.0 in vib_contam and len(vib_contam) == 3
