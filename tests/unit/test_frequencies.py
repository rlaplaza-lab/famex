from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms, Hookean

from famex.analysis.frequency import (
    FrequencyAnalysis,
    select_vibrational_indices,
)
from famex.analysis.hessian import EnergyBasedHessianCalculator, HessianCalculator
from famex.analysis.physics_constants import (
    filter_positive_frequencies,
    normalize_frequencies_cm1,
)
from famex.analysis.quasiharmonic import calculate_qRRHO_entropy
from famex.analysis.utils import validate_hessian
from famex.constraints import HarmonicBondASEConstraint
from famex.core.exceptions import FAMEXError
from famex.potentials.mock_potential import MockCalculator
from famex.utils.hessian_ops import frequencies_from_hessian
from tests.constants import (
    DEFAULT_DELTA,
    IMAGINARY_MODE_THRESHOLD_CM,
    SI_ASE_EIG_TO_CM1,
)
from tests.constants import SI_AMU_KG as AMU_TO_KG
from tests.constants import SI_SPEED_OF_LIGHT_CM as SPEED_OF_LIGHT
from tests.helpers import (
    BatchEMTCalculator,
    CHDoubleWellCalculator,
    NoisyCalculator,
    QuadraticCalculator,
    StandardTestAssertions,
    h2_atoms,
    water_c2v_atoms,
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

        expected_size = len(h2o_molecule_with_mock) * 3
        StandardTestAssertions.assert_hessian_valid(hessian, (expected_size, expected_size))
        assert len(freqs) == expected_size
        assert modes.shape == (expected_size, expected_size)
        StandardTestAssertions.assert_frequencies_valid(
            freqs, expected_count=expected_size, expected_imaginary=0
        )
        vib = fa.get_frequencies()
        assert len(vib) == 3
        assert np.all(vib > 0.0)
        vib_modes = fa.get_normal_modes()
        assert vib_modes.shape == (expected_size, 3)
        assert np.all(np.linalg.norm(vib_modes, axis=0) > 0.0)

    @staticmethod
    def _direct_freq_calc(values: list[float] | np.ndarray, *, prop: str = "frequencies"):
        class _DirectFreqCalc:
            implemented_properties = [prop]

            def get_property(self, name, atoms=None):
                assert name == prop
                return np.array(values, copy=True)

        return _DirectFreqCalc()

    def test_respect_constraints_unconstrained_allows_direct_frequencies(
        self, h2_equilibrium_molecule
    ):
        fa = FrequencyAnalysis(
            h2_equilibrium_molecule,
            self._direct_freq_calc([4400.0]),
            respect_constraints=True,
            verbose=0,
        )
        assert fa.calculate_hessian(method="auto") is None
        assert fa.last_method_used == "direct_frequencies"
        np.testing.assert_allclose(fa.get_frequencies(), [4400.0])

    def test_zero_point_energy(self, h2o_molecule_with_mock):
        fa = FrequencyAnalysis(h2o_molecule_with_mock, h2o_molecule_with_mock.calc)
        fa.calculate_hessian()
        fa.diagonalize_hessian()

        zpe = fa.get_zero_point_energy()
        positive = filter_positive_frequencies(np.asarray(fa.get_frequencies(), dtype=float))
        expected_zpe = 0.5 * units._hplanck * SPEED_OF_LIGHT * float(np.sum(positive)) / units._e
        assert zpe == pytest.approx(expected_zpe, rel=1e-12)
        assert zpe > 0.0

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
        atoms = h2o_molecule.copy()
        fa = FrequencyAnalysis(
            atoms,
            self._direct_freq_calc([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1595.0, 3657.0, 3756.0]),
            verbose=0,
        )
        np.testing.assert_allclose(fa.get_frequencies(), [1595.0, 3657.0, 3756.0])

        with pytest.raises(FAMEXError, match="Normal modes are unavailable"):
            fa.get_normal_modes()

        # Exact expected_vib length direct frequencies are returned sorted ascending
        fa_short = FrequencyAnalysis(
            atoms, self._direct_freq_calc([3756.0, 1595.0, 3657.0]), verbose=0
        )
        np.testing.assert_allclose(fa_short.get_frequencies(), [1595.0, 3657.0, 3756.0])

    def test_get_normal_modes_rejects_non_finite_frequencies(self, h2o_molecule_with_mock):
        fa = FrequencyAnalysis(h2o_molecule_with_mock, h2o_molecule_with_mock.calc, verbose=0)
        fa._hessian = np.eye(9)
        fa._frequencies = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan, 1500.0, 3500.0])
        fa._normal_modes = np.eye(9)
        fa._is_calculated = True
        with pytest.raises(FAMEXError, match="non-finite frequencies"):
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
                "famex.analysis.hessian.EnergyBasedHessianCalculator.calculate_energy_hessian",
                side_effect=AssertionError(
                    "EnergyBasedHessianCalculator should not run for >20 atoms"
                ),
            ),
            patch(
                "famex.analysis.hessian.HessianCalculator.calculate_numerical_hessian",
                return_value=np.eye(63),
            ) as mock_force_fd,
        ):
            fa.calculate_hessian(method="autoselect")
            mock_force_fd.assert_called_once()

    def test_unsorted_indices_match_sorted_frequencies_and_permuted_modes(self, water_c2v: Atoms):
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
        canonical_hessian = HessianCalculator(
            water_c2v.copy(), EMT(), delta=0.005, verbose=0
        ).calculate_numerical_hessian()

        perm_atoms = [2, 0, 1]
        coord_perm = [3 * a + c for a in perm_atoms for c in range(3)]
        expected_perm = canonical_hessian[np.ix_(coord_perm, coord_perm)]

        fa = FrequencyAnalysis(
            water_c2v.copy(),
            self._direct_freq_calc(canonical_hessian, prop="hessian"),
            indices=perm_atoms,
            verbose=0,
        )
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

        # Singular grammar for 1 small negative frequency and validation of cutoff
        fa._frequencies = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0, 1500.0, 3500.0])
        fa.nfree = 6
        res_small = fa.is_minima(threshold=50.0, small_negative_cutoff=-10.0)
        assert "1 small negative frequency likely numerical noise" in str(res_small["assessment"])
        with pytest.raises(ValueError, match="small_negative_cutoff"):
            fa.is_minima(small_negative_cutoff="bad")  # type: ignore[arg-type]

    def test_init_validates_atoms_delta_and_nfree(self, h2o_molecule_with_mock):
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
        class _BatchAndAnalytical(QuadraticCalculator):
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
        calc = QuadraticCalculator()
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
        np.testing.assert_allclose(hessian, np.eye(6), atol=1e-12)

        noisy = NoisyCalculator(noise_level=1e-6)
        w = water_molecule.copy()
        w.calc = noisy
        noisy.atoms = w
        h_noisy = FrequencyAnalysis(w, noisy, delta=DEFAULT_DELTA, verbose=1).calculate_hessian(
            method="autoselect"
        )
        np.testing.assert_allclose(h_noisy, np.eye(9), atol=1e-3)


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


def test_select_vibrational_indices_sorts_imaginary_first() -> None:
    freqs = np.array([300.0, -50.0, 100.0, -400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    indices = select_vibrational_indices(freqs, nfree=6)
    assert freqs[indices].tolist() == [-400.0, -50.0, 100.0, 300.0]


def test_direct_frequencies_calculator_works_with_diagonalize_and_validate_ts() -> None:
    from ase.calculators.calculator import Calculator

    from famex.core.explorer import Explorer
    from famex.strategies.helpers import validate_ts_structure

    class _DirectFreqCalc(Calculator):
        implemented_properties = ["energy", "forces", "frequencies"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties or ["energy"], system_changes)
            self.results = {
                "energy": -1.0,
                "forces": np.zeros((len(self.atoms), 3)),
                "frequencies": np.array([-350.0, 1200.0, 1500.0]),
            }

    atoms = water_c2v_atoms()
    atoms.calc = _DirectFreqCalc()
    exp = Explorer(atoms, backend="mock", symmetry=False)
    ts_info = validate_ts_structure(atoms, exp)
    assert isinstance(ts_info, dict) and ts_info["is_transition_state"] is True


def test_frequency_analysis_forwards_noise_estimate_into_validate_hessian() -> None:
    h2 = h2_atoms()
    fa = FrequencyAnalysis(h2, calculator=MockCalculator(), verbose=0)

    seen_kwargs: dict[str, object] = {}

    def _spy_validate(hessian: np.ndarray, **kwargs):
        seen_kwargs.update(kwargs)
        return {
            "is_valid": True,
            "is_symmetric": True,
            "is_well_conditioned": True,
            "warnings": [],
        }

    seen_allow_batch: list[bool] = []

    def _fake_num_hessian(self_hc, *, allow_batch: bool = True):
        seen_allow_batch.append(allow_batch)
        self_hc.last_estimated_noise = 1.23e-4
        self_hc.last_raw_asymmetry = 2.5e-6
        return np.eye(6)

    with (
        patch.object(HessianCalculator, "calculate_numerical_hessian", _fake_num_hessian),
        patch("famex.analysis.frequency.validate_hessian", side_effect=_spy_validate),
    ):
        fa.calculate_hessian(method="finite_differences")

    assert seen_allow_batch == [False]
    assert seen_kwargs["estimated_noise"] == pytest.approx(1.23e-4)
    assert seen_kwargs["pre_symmetrization_asymmetry"] == pytest.approx(2.5e-6)

    # Regression: invalid delta2 when richardson=True rejected upfront; scalar direct_frequencies normalized;
    # direct_frequencies rejects all-fixed atoms.
    with pytest.raises(ValueError, match="delta2"):
        FrequencyAnalysis(h2, calculator=MockCalculator(), delta=0.01, richardson=True, delta2=0.02)
    scalar_calc = MagicMock()
    scalar_calc.implemented_properties = ["frequencies"]
    scalar_calc.get_property.return_value = np.float64(1500.0)
    fa_dir = FrequencyAnalysis(h2, calculator=scalar_calc, nfree=0, verbose=0)
    np.testing.assert_allclose(fa_dir.get_frequencies(), [1500.0])
    h2_fixed = h2.copy()
    h2_fixed.set_constraint(FixAtoms(indices=[0, 1]))
    with pytest.raises(ValueError, match="direct_frequencies"):
        FrequencyAnalysis(
            h2_fixed, calculator=scalar_calc, respect_constraints=True, verbose=0
        ).calculate_hessian(method="direct_frequencies")


def test_frequency_analysis_nfree_zero_skips_tr_projection() -> None:
    from famex.analysis.frequency import select_vibrational_indices

    atoms = h2_atoms()
    k_vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    fa = FrequencyAnalysis(atoms, calculator=None, nfree=0, verbose=0)
    fa.set_hessian(np.diag(k_vals))
    freqs, modes = fa.diagonalize_hessian()
    expected = np.sqrt(k_vals / atoms.get_masses()[0]) * SI_ASE_EIG_TO_CM1
    np.testing.assert_allclose(freqs, expected, rtol=1e-6)
    assert modes.shape == (6, 6)

    # Regression: select_vibrational_indices rescues largest-magnitude imaginary modes first.
    raw = np.array([-200.0, -150.0, -80.0, -60.0, 0.0, 0.0, 0.0, 0.0, 90.0])
    kept = raw[select_vibrational_indices(raw, nfree=6, imag_threshold=50.0)]
    np.testing.assert_allclose(kept, [-200.0, -150.0, -80.0])

    # Regression: fixed-delta Richardson FD populates last_estimated_noise.
    hc = HessianCalculator(
        atoms, MockCalculator(), delta=0.02, method="central", richardson=True, verbose=0
    )
    hc.calculate_numerical_hessian()
    assert hc.last_estimated_noise is not None and np.isfinite(hc.last_estimated_noise)
    assert 0.0 <= hc.last_estimated_noise < 1e-3

    # Regression: near-linear CO2 preserves DOF conservation (nfree=6 -> nonlinear thermo).
    bent_co2 = Atoms(
        "CO2",
        positions=[[0.0, 0.0, 0.005], [0.0, 0.0, -1.16], [0.0, 0.0, 1.16]],
    )
    bent_co2.positions[0, 1] = 0.005
    fa_bent = FrequencyAnalysis(bent_co2, calculator=None, verbose=0)
    assert fa_bent.nfree == 6
    fa_bent.set_hessian(np.eye(9))
    thermo = fa_bent.get_thermodynamic_properties(
        temperature=298.15, symmetry_tolerance=0.05, energy=-10.0
    )
    assert len(fa_bent.get_frequencies()) == 3
    assert thermo["enthalpy_rot"] == pytest.approx(1.5 * units.kB * 298.15, rel=1e-6)


def test_richardson_accepts_small_delta_below_default_isclose_atol() -> None:
    water = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.24, 0.93, 0.0]])
    hc = HessianCalculator(water, MockCalculator(), delta=1e-8, richardson=True, verbose=0)
    assert hc.delta2 == pytest.approx(5e-9)


def test_frequency_analysis_honors_fix_atoms_and_soft_constraints() -> None:
    water = water_c2v_atoms()
    orig_pos = water.get_positions().copy()
    orig_calc, other_calc = QuadraticCalculator(k=1.0), QuadraticCalculator(k=4.0)
    water.calc = orig_calc
    water.set_constraint(FixAtoms(indices=[0]))

    fa = FrequencyAnalysis(water, other_calc, verbose=0, respect_constraints=True)
    assert water.calc is orig_calc and fa.atoms.calc is other_calc
    np.testing.assert_allclose(water.get_positions(), orig_pos, atol=1e-15)
    assert fa.indices == [1, 2] and fa.nfree == 0
    assert fa.require_hessian(method="direct").shape == (6, 6)
    assert len(fa.get_frequencies()) == 6

    h2 = h2_atoms()
    h2.set_constraint(HarmonicBondASEConstraint(indices=[0, 1], r0=0.74, k=10.0))
    fa_off = FrequencyAnalysis(h2, orig_calc, verbose=0, include_soft_constraints=False)
    fa_on = FrequencyAnalysis(h2, orig_calc, verbose=0, include_soft_constraints=True)
    assert fa_on.require_hessian(method="direct")[0, 0] - fa_off.require_hessian(method="direct")[
        0, 0
    ] == pytest.approx(10.0, rel=1e-6)
    assert fa_on.get_frequencies()[0] > 2.5 * fa_off.get_frequencies()[0]

    water_teth = water_c2v_atoms()
    water_teth.set_constraint(Hookean(a1=0, a2=(0.0, 0.0, 0.0), k=5.0, rt=0.0))
    fa_teth = FrequencyAnalysis(
        water_teth, QuadraticCalculator(k=2.0), verbose=0, respect_constraints=True
    )
    assert fa_teth.nfree == 0 and len(fa_teth.get_frequencies()) == 9

    water_strip = water_c2v_atoms()
    water_strip.set_constraint(
        [FixAtoms(indices=[0]), HarmonicBondASEConstraint([1, 2], r0=1.5, k=5.0)]
    )
    fa_strip = FrequencyAnalysis(
        water_strip, MockCalculator(), respect_constraints=True, include_soft_constraints=False
    )
    assert [type(c) for c in fa_strip.atoms.constraints] == [FixAtoms]


def test_frequency_analysis_residual_rotations_and_all_fixed() -> None:
    ch_min = Atoms("CH", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    ch_min.set_constraint(FixAtoms(indices=[0]))
    fa_ch = FrequencyAnalysis(
        ch_min,
        CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0),
        verbose=0,
        respect_constraints=True,
    )
    assert len(fa_ch.get_frequencies()) == 1

    mock_calc = MockCalculator()
    # Exact stationary H2O geometry for MockCalculator (fmax < 1e-10, zero opt steps).
    water_min = Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.3533831599, -0.8681167367],
            [0.0, -0.3533831599, -0.8681167367],
        ],
    )
    water_min.set_constraint(FixAtoms(indices=[0]))
    assert (
        len(
            FrequencyAnalysis(
                water_min, mock_calc, verbose=0, respect_constraints=True
            ).get_frequencies()
        )
        == 3
    )

    water_all = water_c2v_atoms()
    water_all.set_constraint(FixAtoms(indices=[0, 1, 2]))
    assert (
        len(
            FrequencyAnalysis(
                water_all, mock_calc, verbose=0, respect_constraints=True
            ).get_frequencies()
        )
        == 0
    )


def test_frequency_analysis_rejects_pbc_and_invalid_masses() -> None:
    mock_calc = MockCalculator()
    water_pbc = water_c2v_atoms()
    water_pbc.set_cell([10.0, 10.0, 10.0])
    water_pbc.set_pbc(True)
    with pytest.raises(ValueError, match="non-periodic"):
        FrequencyAnalysis(water_pbc, mock_calc, verbose=0)

    h2 = h2_atoms()
    eb = EnergyBasedHessianCalculator(h2, mock_calc, delta=0.01)
    eb.calculate_energy_hessian()
    assert eb.last_raw_asymmetry is None

    h2.set_masses([0.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        frequencies_from_hessian(np.eye(6), h2, [0, 1], project_tr=False)
    assert np.all(np.isnan(calculate_qRRHO_entropy(np.array([float("nan")]), 298.15, 100.0)))


def test_exact_heteronuclear_diatomic_frequency_units_and_isotope_ratio() -> None:
    """Verify exact closed-form diatomic frequency across cm-1/meV/THz and D/H mass scaling."""
    k_bond = 12.0  # eV / Å^2
    r0 = 1.10

    class _HarmonicBondCalc(Calculator):
        implemented_properties = ["energy", "forces", "hessian"]

        def calculate(
            self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
        ):
            super().calculate(atoms, list(properties), system_changes)
            assert self.atoms is not None
            d = self.atoms.positions[1] - self.atoms.positions[0]
            r = float(np.linalg.norm(d))
            u = d / r
            f = k_bond * (r - r0) * u
            k_blk = k_bond * np.outer(u, u)
            hess = np.block([[k_blk, -k_blk], [-k_blk, k_blk]])
            self.results = {
                "energy": 0.5 * k_bond * (r - r0) ** 2,
                "forces": np.vstack([f, -f]),
                "hessian": hess,
            }

        def get_hessian(self, atoms=None):
            self.calculate(atoms, properties=["hessian"])
            return self.results["hessian"]

    ch = Atoms("CH", positions=[[0.0, 0.0, 0.0], [r0, 0.0, 0.0]])
    cd = ch.copy()
    cd.set_masses([ch.get_masses()[0], 2.01410178])

    calc = _HarmonicBondCalc()
    fa_h = FrequencyAnalysis(ch, calc, verbose=0)
    fa_d = FrequencyAnalysis(cd, calc, verbose=0)

    freq_cm1 = float(fa_h.get_frequencies(unit="cm-1")[0])
    freq_mev = float(fa_h.get_frequencies(unit="meV")[0])
    freq_thz = float(fa_h.get_frequencies(unit="THz")[0])

    m_c, m_h = ch.get_masses()
    mu_h = (m_c * m_h) / (m_c + m_h)
    k_si = k_bond * units._e / (1e-10**2)
    expected_cm1 = float(np.sqrt(k_si / (mu_h * AMU_TO_KG)) / (2.0 * np.pi * SPEED_OF_LIGHT))
    assert freq_cm1 == pytest.approx(expected_cm1, rel=1e-6)
    assert freq_mev == pytest.approx(freq_cm1 * units.invcm * 1e3, rel=1e-12)
    assert freq_thz == pytest.approx(freq_cm1 * SPEED_OF_LIGHT * 1e-12, rel=1e-12)

    m_d = float(cd.get_masses()[1])
    mu_d = (m_c * m_d) / (m_c + m_d)
    freq_d_cm1 = float(fa_d.get_frequencies(unit="cm-1")[0])
    assert (freq_cm1 / freq_d_cm1) == pytest.approx(float(np.sqrt(mu_d / mu_h)), rel=1e-6)


def test_production_physics_constants_pinned_to_si2019() -> None:
    """Pin production physical constants against independent SI-2019 literal references (#16)."""
    import famex.analysis.physics_constants as pc
    from famex.utils.hessian_ops import _ASE_EIG_TO_CM1
    from tests.constants import (
        SI_AMU_KG,
        SI_AVOGADRO_NA,
        SI_BOLTZMANN_KB,
        SI_GAS_CONSTANT,
        SI_J_PER_MOL_TO_EV,
        SI_PLANCK_H,
        SI_SPEED_OF_LIGHT_CM,
    )

    for prod, ref in (
        (pc.PLANCK_CONSTANT, SI_PLANCK_H),
        (pc.BOLTZMANN_CONSTANT, SI_BOLTZMANN_KB),
        (pc.AVOGADRO_CONSTANT, SI_AVOGADRO_NA),
        (pc.SPEED_OF_LIGHT, SI_SPEED_OF_LIGHT_CM),
        (pc.AMU_TO_KG, SI_AMU_KG),
        (pc.GAS_CONSTANT, SI_GAS_CONSTANT),
        (pc.J_PER_MOL_TO_EV, SI_J_PER_MOL_TO_EV),
        (_ASE_EIG_TO_CM1, SI_ASE_EIG_TO_CM1),
        (pc.IMAGINARY_MODE_THRESHOLD_CM, IMAGINARY_MODE_THRESHOLD_CM),
    ):
        assert prod == pytest.approx(ref, rel=1e-6)


def test_is_transition_state_moderate_negative_and_uncovered_fallbacks() -> None:
    """Cover TS moderate-negative reporting (#5), energy FD fallback, sym-Richardson, isotope fallback (#54)."""
    from famex.analysis.physics_constants import isotope_mass_amu
    from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
    from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper

    # #5: shallow -30 cm^-1 mode must surface moderate_negative and consistent assessment.
    fa = FrequencyAnalysis(water_c2v_atoms(), calculator=None, verbose=0)
    fa._hessian = np.eye(9)
    fa._frequencies = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -30.0, 1600.0, 3600.0])
    fa._normal_modes = np.eye(9)
    fa._keep_indices = np.array([6, 7, 8])
    fa._is_calculated = True
    ts_res = fa.is_transition_state()
    min_res = fa.is_minima()
    assert ts_res["is_transition_state"] is False
    assert ts_res["n_moderate_negative_frequencies"] == 1
    assert ts_res["moderate_negative_frequencies"] == [-30.0]
    assert "moderate negative" in str(ts_res["assessment"])
    assert ts_res["assessment"] == min_res["assessment"]

    # #54: energy-based FD fallback in autoselect when force noise > 1e-4 and N <= 20.
    h2 = h2_atoms()
    noisy_calc = NoisyCalculator(noise_level=5e-3, seed=7)
    fa_auto = FrequencyAnalysis(h2, calculator=noisy_calc, delta=0.01, verbose=0)
    h_auto = fa_auto.calculate_hessian(method="autoselect")
    assert h_auto is not None and h_auto.shape == (6, 6)
    assert fa_auto.last_method_used == "energy_finite_differences"

    # #54 + #93: symmetry-reduced Richardson extrapolation measures exact extrapolated asymmetry.
    w = water_c2v_atoms()
    sym = MolecularSymmetry(MolecularSymmetryPolicy(enabled=True), atoms_list=[w], is_path=False)
    sym_calc = SymmetryCalculatorWrapper(MockCalculator(), sym)
    hc_sym = HessianCalculator(
        w, sym_calc, delta=0.02, delta2=0.01, method="central", richardson=True, verbose=0
    )
    h_sym = hc_sym.calculate_numerical_hessian(allow_batch=False)
    assert h_sym.shape == (9, 9)
    assert hc_sym.last_estimated_noise is not None and np.isfinite(hc_sym.last_estimated_noise)
    assert hc_sym.last_raw_asymmetry is not None and np.isfinite(hc_sym.last_raw_asymmetry)

    # #54: isotope_mass_amu RDKit path and ImportError integer fallback.
    with patch.dict("sys.modules", {"rdkit": None, "rdkit.Chem": None}):
        assert isotope_mass_amu("Fe", 56) == 56.0
    fake_pt = MagicMock()
    fake_pt.GetAtomicNumber.return_value = 26
    fake_pt.GetMassForIsotope.return_value = 55.934937
    fake_chem = MagicMock()
    fake_chem.GetPeriodicTable.return_value = fake_pt
    with patch.dict("sys.modules", {"rdkit": MagicMock(Chem=fake_chem), "rdkit.Chem": fake_chem}):
        assert isotope_mass_amu("Fe", 56) == pytest.approx(55.934937)


def test_unit_suite_si2019_analytical_h2_frequency_anchor_and_s1_alias() -> None:
    """Fast (<10 ms) unit-suite absolute cm^-1 anchor from SI-2019 literals (N19) and S1==Cs (N12)."""
    import math

    from ase.calculators.calculator import Calculator, all_changes

    from famex.analysis.symmetry import get_point_group_symmetry_number
    from tests.constants import SI_AMU_KG, SI_ELEMENTARY_CHARGE, SI_SPEED_OF_LIGHT_CM

    assert get_point_group_symmetry_number("S1") == 1

    # Exact harmonic H2 stretch: V(r) = 0.5 * k * (r - r0)^2 with k = 36.0 eV/A^2 (H2-like ~4400 cm^-1).
    k_ev_a2 = 36.0
    r0 = 0.74
    m_h_amu = 1.00782503223

    class _HarmonicH2Calc(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(
            self, atoms=None, properties=("energy", "forces"), system_changes=all_changes
        ):
            super().calculate(atoms, list(properties), system_changes)
            pos = self.atoms.get_positions()
            vec = pos[1] - pos[0]
            dist = float(np.linalg.norm(vec))
            u = vec / dist
            dr = dist - r0
            f1 = -k_ev_a2 * dr * u
            self.results = {"energy": 0.5 * k_ev_a2 * dr * dr, "forces": np.array([-f1, f1])}

    h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [r0, 0.0, 0.0]])
    h2.set_masses([m_h_amu, m_h_amu])
    fa = FrequencyAnalysis(h2, _HarmonicH2Calc(), delta=0.002, verbose=0)
    fa.calculate_hessian(method="finite_differences")
    fa.diagonalize_hessian()
    freqs = fa.get_frequencies()
    assert len(freqs) == 1

    # Independent SI-2019 analytical formula: nu = (1 / (2 pi c)) * sqrt(2 k / m_H)
    k_si = k_ev_a2 * SI_ELEMENTARY_CHARGE / 1e-20  # N/m
    mu_si = 0.5 * m_h_amu * SI_AMU_KG  # kg
    expected_cm1 = math.sqrt(k_si / mu_si) / (2.0 * math.pi * SI_SPEED_OF_LIGHT_CM)
    assert freqs[0] == pytest.approx(expected_cm1, rel=1e-5)
