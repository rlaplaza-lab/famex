from __future__ import annotations

from types import SimpleNamespace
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
from famex.analysis.thermodynamics import calculate_qRRHO_entropy
from famex.analysis.utils import validate_hessian
from famex.constraints import HarmonicBondASEConstraint
from famex.core.exceptions import FAMEXError
from famex.potentials.mock_potential import MockCalculator
from famex.utils.hessian_ops import build_translation_rotation_basis, frequencies_from_hessian
from tests.constants import (
    DEFAULT_DELTA,
    IMAGINARY_MODE_THRESHOLD_CM,
    SI_ASE_EIG_TO_CM1,
    SI_ELEMENTARY_CHARGE,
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


def _prop_calc(values: list[float] | np.ndarray, *, prop: str = "frequencies") -> SimpleNamespace:
    def _get(name: str, _atoms: object = None) -> np.ndarray:
        assert name == prop
        return np.array(values, copy=True)

    return SimpleNamespace(implemented_properties=[prop], get_property=_get)


def _fake_fa(atoms: Atoms, freqs: list[float], *, nfree: int | None = None) -> FrequencyAnalysis:
    fa = FrequencyAnalysis(atoms, calculator=None, nfree=nfree, verbose=0)
    n = 3 * len(atoms)
    fa._hessian, fa._normal_modes = np.eye(n), np.eye(n)
    fa._frequencies, fa._is_calculated = np.array(freqs, dtype=float), True
    return fa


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

    def test_respect_constraints_unconstrained_allows_direct_frequencies(
        self, h2_equilibrium_molecule
    ):
        fa = FrequencyAnalysis(
            h2_equilibrium_molecule,
            _prop_calc([4400.0]),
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
            _prop_calc([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1595.0, 3657.0, 3756.0]),
            verbose=0,
        )
        np.testing.assert_allclose(fa.get_frequencies(), [1595.0, 3657.0, 3756.0])
        with pytest.raises(FAMEXError, match="Normal modes are unavailable"):
            fa.get_normal_modes()

        # Exact expected_vib length direct frequencies are returned sorted ascending
        fa_short = FrequencyAnalysis(atoms, _prop_calc([3756.0, 1595.0, 3657.0]), verbose=0)
        np.testing.assert_allclose(fa_short.get_frequencies(), [1595.0, 3657.0, 3756.0])

    def test_get_normal_modes_rejects_non_finite_frequencies(self, h2o_molecule_with_mock):
        fa = _fake_fa(
            h2o_molecule_with_mock, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan, 1500.0, 3500.0]
        )
        with pytest.raises(FAMEXError, match="non-finite frequencies"):
            fa.get_normal_modes()

    def test_recalculating_hessian_invalidates_all_caches(self, h2o_molecule):
        scale = [1.0]
        calc = SimpleNamespace(
            implemented_properties=["hessian"],
            get_property=lambda name, atoms=None: np.eye(9) * scale[0],
        )
        fa = FrequencyAnalysis(h2o_molecule.copy(), calc, verbose=0)
        zpe_1, freqs_1 = fa.get_zero_point_energy(), fa.get_frequencies().copy()

        scale[0] = 4.0
        fa.calculate_hessian(method="direct")
        assert fa._frequencies is None
        assert fa._normal_modes is None
        assert fa._zero_point_energy is None
        assert fa._is_calculated is False
        np.testing.assert_allclose(fa.get_frequencies(), freqs_1 * 2.0, rtol=1e-6)
        assert fa.get_zero_point_energy() == pytest.approx(zpe_1 * 2.0, rel=1e-6)

    def test_is_transition_state_and_is_minimum_forward_threshold(self, h2o_molecule_with_mock):
        # Contaminated rigid modes up to 40 cm-1 plus an imaginary mode at -30 cm-1
        fa = _fake_fa(
            h2o_molecule_with_mock, [40.0, 38.0, 36.0, 34.0, 32.0, 28.0, -30.0, 1500.0, 3500.0]
        )
        # With threshold=20.0, -30.0 must be preserved by select_vibrational_indices
        ts_res = fa.is_transition_state(threshold=20.0)
        assert ts_res["is_transition_state"] is True
        assert ts_res["n_imaginary_frequencies"] == 1

        min_res = fa.is_minimum(threshold=20.0)
        assert min_res["is_minimum"] is False
        assert min_res["n_significant_imaginary_frequencies"] == 1

        # get_normal_modes(imag_threshold=...) works without relying on _keep_indices side effect
        modes_20 = fa.get_normal_modes(imag_threshold=20.0)
        assert modes_20.shape == (9, 3)
        assert np.any(np.isclose(modes_20[6, :], 1.0))

    def test_auto_method_uses_batch_when_richardson_enabled(self, h2o_molecule):
        calc = BatchEMTCalculator()
        fa = FrequencyAnalysis(h2o_molecule.copy(), calc, delta=0.01, richardson=True, verbose=0)
        hessian = fa.calculate_hessian(method="auto")
        assert hessian is not None
        assert hessian.shape == (9, 9)
        assert fa.last_method_used == "batch"
        assert calc.batch_calls == 1

    def test_batch_hessian_requests_forces_only(self, h2o_molecule):
        calc = BatchEMTCalculator()
        fa = FrequencyAnalysis(h2o_molecule.copy(), calc, delta=0.005, verbose=0)
        hessian = fa.calculate_hessian(method="batch")
        assert hessian is not None
        assert hessian.shape == (9, 9)
        assert calc.seen_properties == [("forces",)]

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

        assert h_sorted is not None
        assert h_unsorted is not None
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
            _prop_calc(canonical_hessian, prop="hessian"),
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
        expected_basis = build_translation_rotation_basis(
            water_c2v.get_positions()[perm_atoms], water_c2v.get_masses()[perm_atoms]
        )
        np.testing.assert_allclose(val_kwargs["null_basis"], expected_basis)

    def test_is_minimum_cutoff_boundaries(self, h2o_molecule_with_mock):
        # fmt: off
        cases = (
            ([0.0] * 6 + [-35.0, 1500.0, 3500.0], 6, 50.0, -10.0, True, [], [-35.0], [], "moderate negative"),
            ([0.0] * 5 + [-5.0, -10.0, -50.0, -80.0], 5, 50.0, -10.0, False, [-80.0], [-50.0, -10.0], [-5.0], "transition state"),
            ([0.0] * 5 + [-5.0, -15.0, -35.0, -60.0], 5, 20.0, -50.0, False, [-60.0, -35.0], [], [-15.0, -5.0], "saddle point"),
            ([0.0] * 6 + [-5.0, 1500.0, 3500.0], 6, 50.0, -10.0, True, [], [], [-5.0], "1 small negative frequency likely numerical noise"),
        )
        # fmt: on
        for freqs, nfree, thresh, cutoff, is_min, sig, mod, small, substr in cases:
            fa = _fake_fa(h2o_molecule_with_mock, freqs, nfree=nfree)
            res = fa.is_minimum(threshold=thresh, small_negative_cutoff=cutoff)
            assert res["is_minimum"] is is_min
            assert sorted(res["significant_imaginary_frequencies"]) == sig
            assert sorted(res["moderate_negative_frequencies"]) == mod
            assert sorted(res["small_negative_frequencies"]) == small
            assert (
                res["n_significant_imaginary_frequencies"],
                res["n_moderate_negative_frequencies"],
                res["n_small_negative_frequencies"],
            ) == (len(sig), len(mod), len(small))
            assert substr in str(res["assessment"]).lower()
            if mod:
                assert res["assessment"] != "Minimum (no imaginary frequencies)"
        with pytest.raises(ValueError, match="small_negative_cutoff"):
            fa.is_minimum(small_negative_cutoff="bad")  # type: ignore[arg-type]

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


class TestAutoAndAutoselectMethods:
    def test_auto_prefers_analytical_over_batch_and_respects_indices(self, harmonic_atoms) -> None:
        calc = QuadraticCalculator()
        calc.supports_batch_evaluation = True  # type: ignore[attr-defined]
        calc.calculate_batch = MagicMock(  # type: ignore[attr-defined]
            side_effect=AssertionError(
                "batch path should not be used when analytical Hessian exists"
            )
        )
        atoms = harmonic_atoms.copy()
        atoms.calc = calc
        calc.atoms = atoms

        hessian = FrequencyAnalysis(atoms, calc, verbose=0).calculate_hessian(method="auto")
        np.testing.assert_allclose(hessian, np.eye(6))
        calc.calculate_batch.assert_not_called()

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
        assert -80.0 in vib_contam
        assert len(vib_contam) == 3


def test_select_vibrational_indices_sorts_imaginary_first() -> None:
    freqs = np.array([300.0, -50.0, 100.0, -400.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    indices = select_vibrational_indices(freqs, nfree=6)
    assert freqs[indices].tolist() == [-400.0, -50.0, 100.0, 300.0]


def test_direct_frequencies_calculator_works_with_diagonalize_and_validate_ts() -> None:
    from famex.core.explorer import Explorer
    from famex.strategies.helpers import validate_ts_structure

    atoms = water_c2v_atoms()
    atoms.calc = _prop_calc([-350.0, 1200.0, 1500.0])
    exp = Explorer(atoms, backend="mock", symmetry=False)
    ts_info = validate_ts_structure(atoms, exp)
    assert isinstance(ts_info, dict)
    assert ts_info["is_transition_state"] is True
    assert ts_info["n_imaginary_frequencies"] == 1
    assert ts_info["imaginary_frequencies"] == pytest.approx([-350.0])


def test_frequency_analysis_forwards_noise_estimate_into_validate_hessian() -> None:
    h2 = h2_atoms()
    fa = FrequencyAnalysis(h2, calculator=MockCalculator(), verbose=0)
    seen_kwargs: dict[str, object] = {}
    seen_allow_batch: list[bool] = []

    def _spy_validate(_h: np.ndarray, **kw):
        seen_kwargs.update(kw)
        return {"is_valid": True, "is_symmetric": True, "is_well_conditioned": True, "warnings": []}

    def _fake_num_hessian(self_hc, *, allow_batch: bool = True):
        seen_allow_batch.append(allow_batch)
        self_hc.last_estimated_noise, self_hc.last_raw_asymmetry = 1.23e-4, 2.5e-6
        return np.eye(6)

    with (
        patch.object(HessianCalculator, "calculate_numerical_hessian", _fake_num_hessian),
        patch("famex.analysis.frequency.validate_hessian", side_effect=_spy_validate),
    ):
        fa.calculate_hessian(method="finite_differences")

    assert seen_allow_batch == [False]
    assert seen_kwargs["estimated_noise"] == pytest.approx(1.23e-4)
    assert seen_kwargs["pre_symmetrization_asymmetry"] == pytest.approx(2.5e-6)

    with pytest.raises(ValueError, match="delta2"):
        FrequencyAnalysis(h2, calculator=MockCalculator(), delta=0.01, richardson=True, delta2=0.02)
    scalar_calc = SimpleNamespace(
        implemented_properties=["frequencies"], get_property=lambda _n, _a=None: np.float64(1500.0)
    )
    np.testing.assert_allclose(
        FrequencyAnalysis(h2, calculator=scalar_calc, nfree=0, verbose=0).get_frequencies(),
        [1500.0],
    )
    h2_fixed = h2.copy()
    h2_fixed.set_constraint(FixAtoms(indices=[0, 1]))
    with pytest.raises(ValueError, match="direct_frequencies"):
        FrequencyAnalysis(
            h2_fixed, calculator=scalar_calc, respect_constraints=True, verbose=0
        ).calculate_hessian(method="direct_frequencies")


def test_frequency_analysis_nfree_zero_skips_tr_projection() -> None:
    atoms = h2_atoms()
    k_vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    fa = FrequencyAnalysis(atoms, _prop_calc(np.diag(k_vals), prop="hessian"), nfree=0, verbose=0)
    fa.calculate_hessian(method="direct")
    freqs, modes = fa.diagonalize_hessian()
    np.testing.assert_allclose(
        freqs, np.sqrt(k_vals / atoms.get_masses()[0]) * SI_ASE_EIG_TO_CM1, rtol=1e-6
    )
    assert modes.shape == (6, 6)

    # Regression: select_vibrational_indices rescues largest-magnitude imaginary modes first.
    raw = np.array([-200.0, -150.0, -80.0, -60.0, 0.0, 0.0, 0.0, 0.0, 90.0])
    np.testing.assert_allclose(
        raw[select_vibrational_indices(raw, nfree=6, imag_threshold=50.0)], [-200.0, -150.0, -80.0]
    )

    # Regression: fixed-delta Richardson FD populates last_estimated_noise; tiny delta accepted.
    hc = HessianCalculator(
        atoms, MockCalculator(), delta=0.02, method="central", richardson=True, verbose=0
    )
    hc.calculate_numerical_hessian()
    assert hc.last_estimated_noise is not None
    assert 0.0 <= hc.last_estimated_noise < 1e-3
    assert HessianCalculator(
        water_c2v_atoms(), MockCalculator(), delta=1e-8, richardson=True, verbose=0
    ).delta2 == pytest.approx(5e-9)

    # Regression: near-linear CO2 (Θ_A ~ 1.1e5 K >> T) freezes the axial rotor in K=0
    # without the unphysical classical asymmetric-top entropy cliff, while genuinely bent
    # CO2 (Θ_A << T) recovers the classical 3/2 RT rotational enthalpy.
    bent_co2 = Atoms("CO2", positions=[[0.0, 0.005, 0.005], [0.0, 0.0, -1.16], [0.0, 0.0, 1.16]])
    fa_bent = FrequencyAnalysis(bent_co2, _prop_calc(np.eye(9), prop="hessian"), verbose=0)
    assert fa_bent.nfree == 6
    assert len(fa_bent.get_frequencies()) == 3
    thermo = fa_bent.get_thermodynamic_properties(
        temperature=298.15, symmetry_tolerance=0.05, energy=-10.0
    )
    assert thermo["enthalpy_rot"] == pytest.approx(1.0 * units.kB * 298.15, rel=1e-6)
    linear_co2 = Atoms("CO2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.16], [0.0, 0.0, 1.16]])
    fa_lin = FrequencyAnalysis(linear_co2, _prop_calc(np.eye(9), prop="hessian"), verbose=0)
    thermo_lin = fa_lin.get_thermodynamic_properties(
        temperature=298.15, symmetry_tolerance=0.05, energy=-10.0
    )
    assert thermo["entropy_rot"] == pytest.approx(thermo_lin["entropy_rot"], rel=1e-3)

    wide_bent_co2 = Atoms("CO2", positions=[[0.0, 0.4, 0.0], [0.0, 0.0, -1.16], [0.0, 0.0, 1.16]])
    fa_wide = FrequencyAnalysis(wide_bent_co2, _prop_calc(np.eye(9), prop="hessian"), verbose=0)
    thermo_wide = fa_wide.get_thermodynamic_properties(
        temperature=298.15, symmetry_tolerance=0.05, energy=-10.0
    )
    assert thermo_wide["enthalpy_rot"] == pytest.approx(1.5 * units.kB * 298.15, rel=1e-6)


def test_frequency_analysis_honors_fix_atoms_and_soft_constraints() -> None:
    water = water_c2v_atoms()
    orig_pos = water.get_positions().copy()
    orig_calc, other_calc = QuadraticCalculator(k=1.0), QuadraticCalculator(k=4.0)
    water.calc = orig_calc
    water.set_constraint(FixAtoms(indices=[0]))

    fa = FrequencyAnalysis(water, other_calc, verbose=0, respect_constraints=True)
    assert water.calc is orig_calc
    assert fa.atoms.calc is other_calc
    np.testing.assert_allclose(water.get_positions(), orig_pos, atol=1e-15)
    assert fa.indices == [1, 2]
    assert fa.nfree == 0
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
    assert fa_teth.nfree == 0
    assert len(fa_teth.get_frequencies()) == 9

    water_strip = water_c2v_atoms()
    water_strip.set_constraint(
        [FixAtoms(indices=[0]), HarmonicBondASEConstraint([1, 2], r0=1.5, k=5.0)]
    )
    fa_strip = FrequencyAnalysis(
        water_strip, MockCalculator(), respect_constraints=True, include_soft_constraints=False
    )
    assert [type(c) for c in fa_strip.atoms.constraints] == [FixAtoms]


def test_frequency_analysis_residual_rotations_and_all_fixed() -> None:
    def _nfreq(atoms: Atoms, calc: object) -> int:
        return len(
            FrequencyAnalysis(atoms, calc, verbose=0, respect_constraints=True).get_frequencies()
        )

    ch_min = Atoms("CH", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    ch_min.set_constraint(FixAtoms(indices=[0]))
    assert _nfreq(ch_min, CHDoubleWellCalculator(r_ts=1.5, k=4.0, beta=16.0)) == 1

    mock_calc = MockCalculator()
    water_min = Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, 0.3533831599, -0.8681167367],
            [0.0, -0.3533831599, -0.8681167367],
        ],
    )
    water_min.set_constraint(FixAtoms(indices=[0]))
    assert _nfreq(water_min, mock_calc) == 3

    water_all = water_c2v_atoms()
    water_all.set_constraint(FixAtoms(indices=[0, 1, 2]))
    assert _nfreq(water_all, mock_calc) == 0


def test_frequency_analysis_rejects_pbc_and_invalid_masses() -> None:
    mock_calc = MockCalculator()
    water_pbc = water_c2v_atoms()
    water_pbc.set_cell([10.0, 10.0, 10.0])
    water_pbc.set_pbc(True)
    with pytest.raises(ValueError, match="non-periodic"):
        FrequencyAnalysis(water_pbc, mock_calc, verbose=0)

    h2 = h2_atoms()
    eb = EnergyBasedHessianCalculator(h2, mock_calc, delta=0.01)
    assert eb.calculate_energy_hessian().shape == (6, 6)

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
    k_si = k_bond * SI_ELEMENTARY_CHARGE / (1e-10**2)
    expected_cm1 = float(np.sqrt(k_si / (mu_h * AMU_TO_KG)) / (2.0 * np.pi * SPEED_OF_LIGHT))
    assert freq_cm1 == pytest.approx(expected_cm1, rel=1e-6)
    assert freq_mev == pytest.approx(freq_cm1 * units.invcm * 1e3, rel=1e-12)
    assert freq_thz == pytest.approx(freq_cm1 * SPEED_OF_LIGHT * 1e-12, rel=1e-12)

    fa_fd = FrequencyAnalysis(ch, calc, delta=0.002, verbose=0)
    fa_fd.calculate_hessian(method="finite_differences")
    assert float(fa_fd.get_frequencies(unit="cm-1")[0]) == pytest.approx(expected_cm1, rel=1e-5)

    m_d = float(cd.get_masses()[1])
    mu_d = (m_c * m_d) / (m_c + m_d)
    freq_d_cm1 = float(fa_d.get_frequencies(unit="cm-1")[0])
    assert (freq_cm1 / freq_d_cm1) == pytest.approx(float(np.sqrt(mu_d / mu_h)), rel=1e-6)


def test_production_physics_constants_pinned_to_si2019() -> None:
    """Pin production physical constants against independent SI-2019 literal references (#16)."""
    import famex.analysis.physics_constants as pc
    import tests.constants as tc
    from famex.utils.hessian_ops import _ASE_EIG_TO_CM1

    for prod, ref in (
        (pc.PLANCK_CONSTANT, tc.SI_PLANCK_H),
        (pc.BOLTZMANN_CONSTANT, tc.SI_BOLTZMANN_KB),
        (pc.AVOGADRO_CONSTANT, tc.SI_AVOGADRO_NA),
        (pc.SPEED_OF_LIGHT, tc.SI_SPEED_OF_LIGHT_CM),
        (pc.AMU_TO_KG, tc.SI_AMU_KG),
        (pc.GAS_CONSTANT, tc.SI_GAS_CONSTANT),
        (pc.J_PER_MOL_TO_EV, tc.SI_J_PER_MOL_TO_EV),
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
    fa = _fake_fa(water_c2v_atoms(), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -30.0, 1600.0, 3600.0])
    ts_res = fa.is_transition_state()
    min_res = fa.is_minimum()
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
    assert h_auto is not None
    assert h_auto.shape == (6, 6)
    assert fa_auto.last_method_used == "energy_finite_differences"
    assert fa_auto._last_raw_asymmetry is None

    # #54 + #93: symmetry-reduced Richardson extrapolation measures exact extrapolated asymmetry.
    w = water_c2v_atoms()
    sym = MolecularSymmetry(MolecularSymmetryPolicy(enabled=True), atoms_list=[w], is_path=False)
    sym_calc = SymmetryCalculatorWrapper(MockCalculator(), sym)
    hc_sym = HessianCalculator(
        w, sym_calc, delta=0.02, delta2=0.01, method="central", richardson=True, verbose=0
    )
    h_sym = hc_sym.calculate_numerical_hessian(allow_batch=False)
    assert h_sym.shape == (9, 9)
    assert hc_sym.last_estimated_noise is not None
    assert np.isfinite(hc_sym.last_estimated_noise)
    assert hc_sym.last_raw_asymmetry is not None
    assert np.isfinite(hc_sym.last_raw_asymmetry)

    # #54: isotope_mass_amu RDKit path and ImportError integer fallback.
    with patch.dict("sys.modules", {"rdkit": None, "rdkit.Chem": None}):
        assert isotope_mass_amu("Fe", 56) == 56.0
    fake_pt = SimpleNamespace(
        GetAtomicNumber=lambda _sym: 26, GetMassForIsotope=lambda _z, _a: 55.934937
    )
    fake_chem = SimpleNamespace(GetPeriodicTable=lambda: fake_pt)
    with patch.dict(
        "sys.modules", {"rdkit": SimpleNamespace(Chem=fake_chem), "rdkit.Chem": fake_chem}
    ):
        assert isotope_mass_amu("Fe", 56) == pytest.approx(55.934937)


@pytest.mark.parametrize(
    "atoms",
    [
        Atoms("OCO", positions=[[-1.162, 0.0, 0.0], [0.0, 0.0, 0.0], [1.162, 0.0, 0.0]]),
        h2_atoms(0.74),
    ],
    ids=["CO2", "H2"],
)
def test_linear_molecules_default_thermodynamic_properties(atoms: Atoms) -> None:
    """FrequencyAnalysis with linear=None yields nfree=5, H_rot=RT, and analytical linear S_rot."""
    import math

    from tests.constants import (
        SI_BOLTZMANN_KB,
        SI_GAS_CONSTANT,
        SI_J_PER_MOL_TO_EV,
        SI_PLANCK_H,
    )

    dim = 3 * len(atoms)
    calc = SimpleNamespace(
        implemented_properties=["hessian"],
        get_property=lambda name, _a=None: np.eye(dim),
        get_potential_energy=lambda *_a, **_kw: -1.0,
    )
    fa = FrequencyAnalysis(atoms.copy(), calculator=calc, verbose=0)
    assert fa.nfree == 5

    temperature = 298.15
    thermo = fa.get_thermodynamic_properties(temperature=temperature, linear=None)
    assert thermo["symmetry_number"] == 2
    assert thermo["point_group"] == "Dinfh"
    assert thermo["enthalpy_rot"] == pytest.approx(
        SI_GAS_CONSTANT * temperature * SI_J_PER_MOL_TO_EV, rel=1e-6
    )

    masses = atoms.get_masses()
    pos = atoms.get_positions()
    com = np.sum(pos * masses[:, None], axis=0) / float(np.sum(masses))
    rel = pos - com
    inertia_amu_ang2 = float(np.sum(masses * np.sum(rel * rel, axis=1)))
    inertia_kg_m2 = inertia_amu_ang2 * AMU_TO_KG * 1e-20
    theta_rot = (SI_PLANCK_H**2) / (8.0 * math.pi**2 * inertia_kg_m2 * SI_BOLTZMANN_KB)
    expected_s_rot = (
        SI_GAS_CONSTANT * (math.log((temperature / theta_rot) / 2.0) + 1.0) * SI_J_PER_MOL_TO_EV
    )
    assert thermo["entropy_rot"] == pytest.approx(expected_s_rot, rel=1e-6)

    # Regression: require_hessian(method="auto") on direct_frequencies calc builds an actual Hessian.
    direct_freq_calc = SimpleNamespace(
        implemented_properties=["energy", "forces", "frequencies"],
        get_frequencies=lambda _a: (np.array([4400.0]), np.eye(6)[:, :1]),
        get_forces=lambda a: -a.get_positions(),
        get_potential_energy=lambda a: 0.5 * float(np.sum(a.get_positions() ** 2)),
    )
    fa_df = FrequencyAnalysis(h2_atoms(0.74), calculator=direct_freq_calc, verbose=0)
    h_req = fa_df.require_hessian(method="auto")
    assert h_req.shape == (6, 6)
    np.testing.assert_allclose(h_req, np.eye(6), atol=1e-5)
