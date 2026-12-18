from __future__ import annotations

import math

import numpy as np
import pytest
from ase import Atoms, units

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.molecular_properties import rotational_temperatures_from_atoms
from famex.analysis.physics_constants import (
    AMU_TO_KG,
    AVOGADRO_CONSTANT,
    BOLTZMANN_CONSTANT,
    GAS_CONSTANT,
    J_PER_MOL_TO_EV,
    PLANCK_CONSTANT,
    SPEED_OF_LIGHT,
    STANDARD_TEMPERATURE_K,
    gas_phase_concentration_1atm,
    ideal_gas_concentration,
)
from famex.analysis.quasiharmonic import (
    QuasiHarmonicHandler,
    calculate_damping_function,
    calculate_rrho_energy,
    calculate_rrho_entropy,
)
from famex.analysis.solvation import SolvationHandler, get_free_space
from famex.analysis.statistical_thermo import (
    StatisticalThermodynamics,
    calculate_electronic_entropy,
    calculate_rotational_energy,
    calculate_rotational_entropy,
    calculate_translational_energy,
    calculate_translational_entropy,
)
from famex.analysis.symmetry import (
    SymmetryHandler,
    detect_symmetry_from_atoms,
    get_point_group_symmetry_number,
)
from famex.analysis.thermodynamics import ThermodynamicProperties, read_free_energy_correction

_TEMPERATURE = STANDARD_TEMPERATURE_K


def _thermal_factor(frequency_cm: float, temperature: float = _TEMPERATURE) -> float:
    return PLANCK_CONSTANT * frequency_cm * SPEED_OF_LIGHT / (BOLTZMANN_CONSTANT * temperature)


def _rrho_entropy(frequency_cm: float, temperature: float = _TEMPERATURE) -> float:
    x = _thermal_factor(frequency_cm, temperature)
    return GAS_CONSTANT * (x / math.expm1(x) - math.log(-math.expm1(-x)))


def _rrho_energy(frequency_cm: float, temperature: float = _TEMPERATURE) -> float:
    x = _thermal_factor(frequency_cm, temperature)
    return GAS_CONSTANT * temperature * (0.5 * x + x / math.expm1(x))


def _sackur_tetrode(
    mass_amu: float,
    temperature: float,
    concentration: float,
    free_space_ml_per_l: float = 1000.0,
) -> float:
    mass_kg = mass_amu * AMU_TO_KG
    inverse_wavelength_cubed = (
        2.0 * math.pi * mass_kg * BOLTZMANN_CONSTANT * temperature / PLANCK_CONSTANT**2
    ) ** 1.5
    number_density = concentration * 1000.0 * AVOGADRO_CONSTANT / (free_space_ml_per_l / 1000.0)
    return GAS_CONSTANT * (math.log(inverse_wavelength_cubed / number_density) + 2.5)


def _free_rotor_entropy(
    frequency_cm: float,
    temperature: float = _TEMPERATURE,
    average_moment: float = 1.0e-44,
) -> float:
    mu = PLANCK_CONSTANT / (8.0 * math.pi**2 * frequency_cm * SPEED_OF_LIGHT)
    mu_primed = mu * average_moment / (mu + average_moment)
    factor = 8.0 * math.pi**3 * mu_primed * BOLTZMANN_CONSTANT * temperature / PLANCK_CONSTANT**2
    return (0.5 + math.log(math.sqrt(factor))) * GAS_CONSTANT


def _damping(frequency_cm: float, cutoff: float, alpha: float = 4.0) -> float:
    return 1.0 / (1.0 + (cutoff / frequency_cm) ** alpha)


def _h2() -> Atoms:
    return Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])


def _h2_rotational_temperature(atoms: Atoms) -> float:
    mass_kg = float(atoms.get_masses()[0]) * AMU_TO_KG
    inertia = 0.5 * mass_kg * (0.74e-10) ** 2
    return (PLANCK_CONSTANT**2) / (8.0 * math.pi**2 * inertia * BOLTZMANN_CONSTANT)


def _fixed_frequency_thermo_report(
    atoms: Atoms,
    frequencies: np.ndarray,
    *,
    method: str,
) -> dict:
    class _EnergyCalc:
        def get_potential_energy(self, *_args: object, **_kwargs: object) -> float:
            return -1.0

    class _FixedFrequencies(FrequencyAnalysis):
        def get_frequencies(
            self,
            unit: str = "cm-1",
            imag_threshold: float = 50.0,
        ) -> np.ndarray:
            return frequencies

    atoms = atoms.copy()
    atoms.calc = _EnergyCalc()
    return _FixedFrequencies(atoms, calculator=atoms.calc, nfree=0).get_thermodynamic_properties(
        temperature=_TEMPERATURE,
        method=method,
        symmetry_number=2,
        linear=True,
    )


@pytest.fixture
def simple_molecule():
    return Atoms("H2O", positions=[[0, 0, 0], [0, 0, 0.96], [0.82, 0, -0.26]])


@pytest.fixture
def water_c2v():
    return Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.1173],
            [0.0, 0.7572, -0.4692],
            [0.0, -0.7572, -0.4692],
        ],
    )


class TestQuasiHarmonic:
    def test_rrho_entropy_matches_partition_function(self):
        frequencies = np.array([100.0, 500.0, 1000.0])
        entropy = calculate_rrho_entropy(frequencies, _TEMPERATURE)

        expected = np.array([_rrho_entropy(freq) for freq in frequencies])
        assert entropy == pytest.approx(expected, rel=1e-12)
        assert entropy[2] < entropy[1] < entropy[0]

    def test_rrho_energy_matches_zero_point_plus_thermal(self):
        energy = calculate_rrho_energy(np.array([1000.0]), _TEMPERATURE)
        assert energy[0] == pytest.approx(_rrho_energy(1000.0), rel=1e-12)

    def test_qrrho_energy_is_harmonic_energy(self):
        frequencies = np.array([50.0, 1000.0, 10000.0])
        energy = calculate_rrho_energy(frequencies, _TEMPERATURE)
        expected = np.array([_rrho_energy(freq) for freq in frequencies])
        assert energy == pytest.approx(expected, rel=1e-12)

    def test_high_frequency_entropy_is_finite_and_vanishes(self):
        entropy = calculate_rrho_entropy(np.array([1.0e6]), _TEMPERATURE)
        energy = calculate_rrho_energy(np.array([1.0e6]), _TEMPERATURE)
        zpe = 0.5 * PLANCK_CONSTANT * 1.0e6 * SPEED_OF_LIGHT * AVOGADRO_CONSTANT
        assert np.isfinite(entropy[0])
        assert entropy[0] == pytest.approx(0.0, abs=1e-12)
        assert energy[0] == pytest.approx(zpe, rel=1e-12)

    def test_damping_is_half_at_the_cutoff(self):
        damp = calculate_damping_function(np.array([50.0, 100.0, 500.0, 1000.0]), 100.0)
        assert damp[1] == pytest.approx(0.5)
        assert damp[3] > damp[2] > damp[1] > damp[0]
        assert np.all((damp >= 0.0) & (damp <= 1.0))

    def test_truhlar_raises_low_frequency_entropy_only(self):
        low = np.array([50.0])
        cutoff = 100.0
        handler = QuasiHarmonicHandler(method="truhlar", freq_cutoff=cutoff)
        entropy, _ = handler.vibrational_entropy(low, _TEMPERATURE)
        _, per_mode = handler.vibrational_energy(low, _TEMPERATURE)

        assert entropy == pytest.approx(_rrho_entropy(cutoff))
        assert per_mode[0] == pytest.approx(_rrho_energy(50.0))

    def test_scale_factor_is_applied_before_the_truhlar_cutoff(self):
        handler = QuasiHarmonicHandler(method="truhlar", freq_cutoff=100.0, freq_scale_factor=0.5)
        entropy, _ = handler.vibrational_entropy(np.array([150.0]), _TEMPERATURE)
        assert entropy == pytest.approx(_rrho_entropy(100.0))

    def test_grimme_damping_uses_scaled_frequencies(self):
        cutoff = 100.0
        scaled_frequency = 150.0 * 0.5
        weight = _damping(scaled_frequency, cutoff)
        expected_entropy = weight * _rrho_entropy(scaled_frequency) + (
            1.0 - weight
        ) * _free_rotor_entropy(scaled_frequency)
        expected_energy = (
            weight * _rrho_energy(scaled_frequency)
            + (1.0 - weight) * 0.5 * GAS_CONSTANT * _TEMPERATURE
        )
        handler = QuasiHarmonicHandler(
            method="grimme",
            freq_cutoff=cutoff,
            freq_scale_factor=0.5,
        )
        entropy, _ = handler.vibrational_entropy(np.array([150.0]), _TEMPERATURE)
        energy, _ = handler.vibrational_energy(np.array([150.0]), _TEMPERATURE)
        assert entropy == pytest.approx(expected_entropy, rel=1e-12)
        assert energy == pytest.approx(expected_energy, rel=1e-12)

    def test_quasiharmonic_functions_handle_nonpositive_frequencies_cleanly(self):
        import warnings

        from famex.analysis.quasiharmonic import (
            calculate_free_rotor_entropy,
            calculate_qRRHO_entropy,
        )

        mixed = np.array([-200.0, -0.5, 0.0, 50.0, 1000.0])
        positive = np.array([50.0, 1000.0])

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            s_rrho = calculate_rrho_entropy(mixed, _TEMPERATURE)
            e_rrho = calculate_rrho_energy(mixed, _TEMPERATURE)
            s_free = calculate_free_rotor_entropy(mixed, _TEMPERATURE)
            s_qrrho = calculate_qRRHO_entropy(mixed, _TEMPERATURE, freq_cutoff=100.0)
            s_qrrho_zero = calculate_qRRHO_entropy(mixed, _TEMPERATURE, freq_cutoff=0.0)

        for arr in (s_rrho, e_rrho, s_free, s_qrrho, s_qrrho_zero):
            assert np.all(np.isfinite(arr))
            np.testing.assert_array_equal(arr[:3], np.zeros(3))

        np.testing.assert_allclose(s_rrho[3:], calculate_rrho_entropy(positive, _TEMPERATURE))
        np.testing.assert_allclose(e_rrho[3:], calculate_rrho_energy(positive, _TEMPERATURE))
        np.testing.assert_allclose(s_free[3:], calculate_free_rotor_entropy(positive, _TEMPERATURE))
        np.testing.assert_allclose(
            s_qrrho[3:], calculate_qRRHO_entropy(positive, _TEMPERATURE, freq_cutoff=100.0)
        )
        np.testing.assert_allclose(
            s_qrrho_zero[3:], calculate_qRRHO_entropy(positive, _TEMPERATURE, freq_cutoff=0.0)
        )


class TestStatisticalThermodynamics:
    def test_translational_energy(self):
        energy = calculate_translational_energy(_TEMPERATURE)
        assert energy == pytest.approx(1.5 * GAS_CONSTANT * _TEMPERATURE)

    def test_translational_entropy_matches_sackur_tetrode(self):
        concentration = gas_phase_concentration_1atm(_TEMPERATURE)
        entropy = calculate_translational_entropy(18.0, _TEMPERATURE, concentration)
        assert entropy == pytest.approx(_sackur_tetrode(18.0, _TEMPERATURE, concentration))

    def test_rotational_energy(self):
        assert calculate_rotational_energy(_TEMPERATURE, linear=True) == pytest.approx(
            GAS_CONSTANT * _TEMPERATURE
        )
        assert calculate_rotational_energy(_TEMPERATURE, linear=False) == pytest.approx(
            1.5 * GAS_CONSTANT * _TEMPERATURE
        )
        assert calculate_rotational_energy(_TEMPERATURE, is_atom=True) == pytest.approx(0.0)

    def test_rotational_entropy_linear_pair_matches_unique_temperature(self):
        theta = 10.0
        one = calculate_rotational_entropy([theta], 2, _TEMPERATURE, linear=True)
        pair = calculate_rotational_entropy([theta, theta], 2, _TEMPERATURE, linear=True)
        with_axis = calculate_rotational_entropy([0.0, theta, theta], 2, _TEMPERATURE, linear=True)
        near_axis = calculate_rotational_entropy(
            [1.0e-4, theta, theta], 2, _TEMPERATURE, linear=True
        )
        huge_axis = calculate_rotational_entropy(
            [theta, theta, 1.0e6], 2, _TEMPERATURE, linear=True
        )
        expected = GAS_CONSTANT * (math.log((_TEMPERATURE / theta) / 2) + 1.0)
        assert one == pytest.approx(expected)
        assert pair == pytest.approx(one)
        assert with_axis == pytest.approx(one)
        assert near_axis == pytest.approx(one)
        assert huge_axis == pytest.approx(one)

    def test_nonlinear_rotational_entropy_requires_three_temperatures(self):
        temps = np.array([10.0, 20.0, 30.0])
        entropy = calculate_rotational_entropy(temps, 1, _TEMPERATURE, linear=False)
        q_rot = math.sqrt(math.pi * _TEMPERATURE**3 / float(np.prod(temps)))
        assert entropy == pytest.approx(GAS_CONSTANT * (math.log(q_rot) + 1.5))
        with pytest.raises(ValueError, match="3 positive"):
            calculate_rotational_entropy([10.0, 10.0], 1, _TEMPERATURE, linear=False)

    def test_atom_rotational_entropy_is_zero(self):
        entropy = calculate_rotational_entropy(
            np.array([0.0, 0.0, 0.0]), 1, _TEMPERATURE, is_atom=True
        )
        assert entropy == pytest.approx(0.0)

    def test_electronic_entropy(self):
        assert calculate_electronic_entropy(1) == pytest.approx(0.0)
        assert calculate_electronic_entropy(3) == pytest.approx(GAS_CONSTANT * math.log(3))

    def test_rotational_constants_use_exact_gigahertz_conversion(self):
        atoms = _h2()
        stat = StatisticalThermodynamics(atoms, rotational_constants=[100.0], linear=True)
        wavenumber = 100.0 * 1e9 / SPEED_OF_LIGHT
        expected = PLANCK_CONSTANT * SPEED_OF_LIGHT * wavenumber / BOLTZMANN_CONSTANT
        assert stat.rotational_temperatures[0] == pytest.approx(expected)


class TestSolvation:
    def test_get_free_space(self):
        assert get_free_space("none") == pytest.approx(1000.0)
        assert get_free_space("H2O") == pytest.approx(0.084334, rel=1e-3)
        for solvent in ("toluene", "DMF", "AcOH", "chloroform"):
            assert get_free_space(solvent) > 0.0
        with pytest.raises(ValueError, match="Unknown solvent"):
            get_free_space("unknown_solvent")

    def test_default_concentration_and_pressure(self):
        gas = SolvationHandler(solvent="none", temperature=_TEMPERATURE)
        assert gas.concentration == pytest.approx(ideal_gas_concentration(_TEMPERATURE, 101325.0))
        pressurized = SolvationHandler(solvent="none", temperature=_TEMPERATURE, pressure=1.0e6)
        assert pressurized.concentration == pytest.approx(
            ideal_gas_concentration(_TEMPERATURE, 1.0e6)
        )
        explicit = SolvationHandler(
            solvent="none",
            concentration=1.0,
            temperature=_TEMPERATURE,
            pressure=1.0e6,
        )
        assert explicit.concentration == pytest.approx(1.0)
        assert SolvationHandler(solvent="H2O", pressure=1.0e6).concentration == pytest.approx(1.0)


class TestSymmetry:
    def test_get_point_group_symmetry_number(self):
        assert get_point_group_symmetry_number("C1") == 1
        assert get_point_group_symmetry_number("C2v") == 2
        assert get_point_group_symmetry_number("S4") == 2
        assert get_point_group_symmetry_number("S6") == 3
        assert get_point_group_symmetry_number("S8") == 4
        assert get_point_group_symmetry_number("T") == 12
        assert get_point_group_symmetry_number("Td") == 12
        assert get_point_group_symmetry_number("O") == 24
        assert get_point_group_symmetry_number("Oh") == 24
        assert get_point_group_symmetry_number("I") == 60
        assert get_point_group_symmetry_number("Ih") == 60

        with pytest.raises(ValueError):
            get_point_group_symmetry_number("unknown")

    def test_symmetry_handler_default(self, famex_caplog):
        import logging

        from famex.analysis.symmetry import logger as symmetry_logger

        with famex_caplog.at_level(logging.WARNING, logger=symmetry_logger.name):
            handler = SymmetryHandler()
        assert "C1 symmetry" in famex_caplog.text
        assert handler.symmetry_number == 1
        assert handler.point_group == "C1"

    def test_symmetry_handler_explicit(self):
        handler = SymmetryHandler(symmetry_number=12)
        assert handler.symmetry_number == 12

    def test_symmetry_handler_point_group(self):
        handler = SymmetryHandler(point_group="C2v")
        assert handler.symmetry_number == 2
        assert handler.point_group == "C2v"

    def test_point_group_linear_symmetry_numbers(self):
        assert get_point_group_symmetry_number("Cinfv") == 1
        assert get_point_group_symmetry_number("Dinfh") == 2
        assert SymmetryHandler(point_group="Dinfh").symmetry_number == 2

    def test_molsymm_detects_water_c2v(self, water_c2v):
        sigma, point_group = detect_symmetry_from_atoms(water_c2v)
        assert sigma == 2
        assert point_group == "C2v"
        handler = SymmetryHandler(atoms=water_c2v)
        assert handler.symmetry_number == 2
        assert handler.point_group == "C2v"


class TestCompleteThermodynamics:
    def test_h2_rotational_temperature_and_thermochemistry(self):
        atoms = _h2()
        theta = _h2_rotational_temperature(atoms)
        assert rotational_temperatures_from_atoms(atoms, linear=True)[0] == pytest.approx(theta)

        frequencies = np.array([4401.0])
        results = ThermodynamicProperties(
            frequencies,
            atoms,
            temperature=_TEMPERATURE,
            symmetry_number=2,
            linear=True,
        ).calculate_complete_thermodynamics(energy=0.0)

        assert results["enthalpy_rot"] == pytest.approx(
            GAS_CONSTANT * _TEMPERATURE * J_PER_MOL_TO_EV
        )
        expected_s_rot = GAS_CONSTANT * (math.log((_TEMPERATURE / theta) / 2.0) + 1.0)
        assert results["entropy_rot"] == pytest.approx(expected_s_rot * J_PER_MOL_TO_EV)

        mass = float(np.sum(atoms.get_masses()))
        concentration = ideal_gas_concentration(_TEMPERATURE, 101325.0)
        u_vib = _rrho_energy(frequencies[0])
        enthalpy = (
            1.5 * GAS_CONSTANT * _TEMPERATURE
            + GAS_CONSTANT * _TEMPERATURE
            + u_vib
            + GAS_CONSTANT * _TEMPERATURE
        )
        entropy = (
            _sackur_tetrode(mass, _TEMPERATURE, concentration)
            + expected_s_rot
            + _rrho_entropy(frequencies[0])
        )
        assert results["enthalpy_total"] == pytest.approx(enthalpy * J_PER_MOL_TO_EV, rel=1e-12)
        assert results["entropy_total"] == pytest.approx(entropy * J_PER_MOL_TO_EV, rel=1e-12)
        assert results["gibbs_free_energy"] == pytest.approx(
            (enthalpy - _TEMPERATURE * entropy) * J_PER_MOL_TO_EV,
            rel=1e-12,
        )

    def test_symmetry_number_changes_free_energy_by_rt_log_sigma(self, water_c2v):
        frequencies = np.array([1595.0, 3657.0, 3756.0])
        common = {
            "temperature": _TEMPERATURE,
            "method": "rrho",
            "linear": False,
        }
        g_sigma1 = ThermodynamicProperties(
            frequencies, water_c2v, symmetry_number=1, **common
        ).calculate_complete_thermodynamics(energy=0.0)["gibbs_free_energy"]
        g_sigma2 = ThermodynamicProperties(
            frequencies, water_c2v, symmetry_number=2, **common
        ).calculate_complete_thermodynamics(energy=0.0)["gibbs_free_energy"]
        delta = GAS_CONSTANT * _TEMPERATURE * math.log(2.0) * J_PER_MOL_TO_EV
        assert g_sigma2 - g_sigma1 == pytest.approx(delta, rel=1e-10)

    def test_pressure_changes_gas_phase_free_energy(self, water_c2v):
        frequencies = np.array([1595.0, 3657.0, 3756.0])
        low = ThermodynamicProperties(
            frequencies,
            water_c2v,
            temperature=_TEMPERATURE,
            pressure=101325.0,
            symmetry_number=2,
        ).calculate_complete_thermodynamics(energy=0.0)
        high = ThermodynamicProperties(
            frequencies,
            water_c2v,
            temperature=_TEMPERATURE,
            pressure=1013250.0,
            symmetry_number=2,
        ).calculate_complete_thermodynamics(energy=0.0)
        delta = GAS_CONSTANT * _TEMPERATURE * math.log(10.0) * J_PER_MOL_TO_EV
        assert high["concentration"] == pytest.approx(10.0 * low["concentration"])
        assert high["gibbs_free_energy"] - low["gibbs_free_energy"] == pytest.approx(delta)

        fixed = ThermodynamicProperties(
            frequencies,
            water_c2v,
            temperature=_TEMPERATURE,
            pressure=1013250.0,
            concentration=1.0,
            symmetry_number=2,
        ).calculate_complete_thermodynamics(energy=0.0)
        reference = ThermodynamicProperties(
            frequencies,
            water_c2v,
            temperature=_TEMPERATURE,
            pressure=101325.0,
            concentration=1.0,
            symmetry_number=2,
        ).calculate_complete_thermodynamics(energy=0.0)
        assert fixed["gibbs_free_energy"] == pytest.approx(reference["gibbs_free_energy"])

        solution_low = ThermodynamicProperties(
            frequencies, water_c2v, solvent="H2O", pressure=101325.0, symmetry_number=2
        ).calculate_complete_thermodynamics(energy=0.0)
        solution_high = ThermodynamicProperties(
            frequencies, water_c2v, solvent="H2O", pressure=1.0e6, symmetry_number=2
        ).calculate_complete_thermodynamics(energy=0.0)
        assert solution_low["concentration"] == pytest.approx(1.0)
        assert solution_high["gibbs_free_energy"] == pytest.approx(
            solution_low["gibbs_free_energy"]
        )

    def test_imaginary_modes_are_excluded_and_scale_factor_scales_zpe(self, simple_molecule):
        real = np.array([1000.0])
        with_imaginary = np.array([1000.0, -200.0, 0.0, 0.0 + 250.0j])
        baseline = ThermodynamicProperties(real, simple_molecule, symmetry_number=1)
        contaminated = ThermodynamicProperties(with_imaginary, simple_molecule, symmetry_number=1)
        assert contaminated.calculate_zero_point_energy() == pytest.approx(
            baseline.calculate_zero_point_energy()
        )
        s_cont, _ = contaminated.qh_handler.vibrational_entropy(
            contaminated.frequencies, contaminated.temperature
        )
        s_base, _ = baseline.qh_handler.vibrational_entropy(
            baseline.frequencies, baseline.temperature
        )
        assert s_cont == pytest.approx(s_base)
        assert contaminated.heat_capacity_vibrational() == pytest.approx(
            baseline.heat_capacity_vibrational()
        )

        scaled = ThermodynamicProperties(
            real, simple_molecule, symmetry_number=1, freq_scale_factor=0.96
        )
        scaled_frequency = 1000.0 * 0.96
        x_scaled = _thermal_factor(scaled_frequency)
        assert scaled.calculate_zero_point_energy() == pytest.approx(
            0.96 * baseline.calculate_zero_point_energy()
        )
        s_scaled, _ = scaled.qh_handler.vibrational_entropy(scaled.frequencies, scaled.temperature)
        assert s_scaled == pytest.approx(_rrho_entropy(scaled_frequency))
        assert scaled.heat_capacity_vibrational() == pytest.approx(
            units.kB * x_scaled**2 * math.exp(x_scaled) / math.expm1(x_scaled) ** 2
        )

    def test_vibrational_breakdown_reconstructs_enthalpy(self, simple_molecule):
        frequencies = np.array([50.0, 100.0, 500.0, 1000.0, 1650.0, 3650.0])
        for method in ("rrho", "truhlar", "grimme"):
            thermo = ThermodynamicProperties(
                frequencies,
                simple_molecule,
                temperature=_TEMPERATURE,
                method=method,
                symmetry_number=1,
            )
            results = thermo.calculate_complete_thermodynamics(energy=0.0)
            u_vib, _ = thermo.qh_handler.vibrational_energy(frequencies, _TEMPERATURE)
            assert results["zpe"] + results["enthalpy_vib"] == pytest.approx(
                u_vib * J_PER_MOL_TO_EV, rel=1e-12
            )
            assert results["contributions"]["zero_point"] == pytest.approx(results["zpe"])
            if method == "grimme":
                assert results["zpe"] == pytest.approx(0.0)
                assert thermo.calculate_zero_point_energy() > 0.0
            else:
                assert results["zpe"] == pytest.approx(thermo.calculate_zero_point_energy())

    def test_heat_capacity_matches_harmonic_oscillator(self, simple_molecule):
        frequency = 1000.0
        thermo = ThermodynamicProperties(
            np.array([frequency]), simple_molecule, temperature=_TEMPERATURE, symmetry_number=1
        )
        x = _thermal_factor(frequency)
        expected = units.kB * x**2 * math.exp(x) / math.expm1(x) ** 2
        assert thermo.heat_capacity_vibrational() == pytest.approx(expected, rel=1e-12)

    def test_atom_has_no_rotational_contribution(self):
        atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        results = ThermodynamicProperties(
            np.array([]),
            atom,
            temperature=_TEMPERATURE,
            symmetry_number=1,
            linear=True,
        ).calculate_complete_thermodynamics(energy=0.0)
        assert results["enthalpy_rot"] == pytest.approx(0.0)
        assert results["entropy_rot"] == pytest.approx(0.0)
        assert results["zpe"] == pytest.approx(0.0)

    def test_frequency_report_keeps_harmonic_zpe_for_grimme(self):
        atoms = _h2()
        frequencies = np.array([4401.0])
        reported = _fixed_frequency_thermo_report(atoms, frequencies, method="grimme")
        thermo = ThermodynamicProperties(
            frequencies,
            atoms,
            temperature=_TEMPERATURE,
            method="grimme",
            symmetry_number=2,
            linear=True,
        )
        assert reported["zero_point_energy"] == pytest.approx(thermo.calculate_zero_point_energy())
        assert reported["zero_point_energy"] > 0.0
        assert thermo.calculate_complete_thermodynamics(energy=0.0)["zpe"] == pytest.approx(0.0)

    def test_get_thermodynamic_properties_exposes_component_fields(self):
        reported = _fixed_frequency_thermo_report(_h2(), np.array([4401.0]), method="rrho")
        for key in (
            "method",
            "freq_cutoff",
            "freq_scale_factor",
            "energy",
            "enthalpy_trans",
            "enthalpy_rot",
            "enthalpy_vib",
            "entropy_trans",
            "entropy_rot",
            "entropy_vib",
            "entropy_elec",
            "gibbs_free_energy",
            "free_energy_correction",
            "contributions",
        ):
            assert key in reported
        assert reported["method"] == "rrho"
        assert reported["freq_cutoff"] == pytest.approx(100.0)
        assert reported["freq_scale_factor"] == pytest.approx(1.0)

    def test_missing_energy_raises(self, simple_molecule):
        thermo = ThermodynamicProperties(
            np.array([1000.0]),
            simple_molecule,
            temperature=_TEMPERATURE,
            symmetry_number=1,
        )
        simple_molecule.calc = None
        with pytest.raises(ValueError, match="Electronic energy is required"):
            thermo.calculate_complete_thermodynamics(energy=None)

    def test_read_free_energy_correction(self):
        assert read_free_energy_correction(None) is None
        assert read_free_energy_correction(
            {"thermodynamic_properties": {"free_energy_correction": 0.25}}
        ) == pytest.approx(0.25)

    def test_complete_thermodynamics_reads_equilibrium_energy_on_fresh_and_reused_calc(
        self, water_c2v
    ):
        """Regression: must pass self.atoms to get_potential_energy() (not stale/no-atoms)."""
        from ase.calculators.emt import EMT

        atoms = water_c2v.copy()
        calc = EMT()
        atoms.calc = calc
        # Fresh calculator (calc.atoms is None) must not crash
        thermo = ThermodynamicProperties(
            np.array([1595.0, 3657.0, 3756.0]),
            atoms,
            temperature=_TEMPERATURE,
            symmetry_number=2,
        )
        res_fresh = thermo.calculate_complete_thermodynamics(energy=None)
        expected_e = float(atoms.get_potential_energy())
        assert res_fresh["energy"] == pytest.approx(expected_e)

        # Evaluate a displaced geometry on the same calculator; thermochemistry
        # must still report equilibrium energy of self.atoms, not the displaced one!
        displaced = atoms.copy()
        displaced.positions[0, 0] += 0.3
        displaced.calc = calc
        displaced_e = float(displaced.get_potential_energy())
        assert displaced_e != pytest.approx(expected_e)

        res_after_disp = thermo.calculate_complete_thermodynamics(energy=None)
        assert res_after_disp["energy"] == pytest.approx(expected_e)

    def test_positive_physical_parameter_validation(self, simple_molecule):
        from famex.analysis.quasiharmonic import (
            calculate_free_rotor_entropy,
            calculate_qRRHO_entropy,
        )

        freqs = np.array([1000.0])
        with pytest.raises(ValueError, match="temperature"):
            ThermodynamicProperties(freqs, simple_molecule, temperature=0.0)
        with pytest.raises(ValueError, match="temperature"):
            ThermodynamicProperties(freqs, simple_molecule, temperature=-10.0)
        with pytest.raises(ValueError, match="pressure"):
            ThermodynamicProperties(freqs, simple_molecule, pressure=0.0)
        with pytest.raises(ValueError, match="concentration"):
            ThermodynamicProperties(freqs, simple_molecule, concentration=0.0)
        with pytest.raises(ValueError, match="symmetry_number"):
            ThermodynamicProperties(freqs, simple_molecule, symmetry_number=0)
        with pytest.raises(ValueError, match="freq_scale_factor"):
            ThermodynamicProperties(freqs, simple_molecule, freq_scale_factor=0.0)
        with pytest.raises(ValueError, match="freq_cutoff"):
            ThermodynamicProperties(freqs, simple_molecule, freq_cutoff=-1.0)
        with pytest.raises(ValueError, match="average_moment_of_inertia"):
            QuasiHarmonicHandler(average_moment_of_inertia=0.0)
        with pytest.raises(ValueError, match="average_moment_of_inertia"):
            calculate_free_rotor_entropy(freqs, _TEMPERATURE, average_moment_of_inertia=-1.0)
        with pytest.raises(ValueError, match="temperature"):
            calculate_translational_energy(0.0)
        with pytest.raises(ValueError, match="concentration"):
            calculate_translational_entropy(18.0, _TEMPERATURE, concentration=0.0)
        with pytest.raises(ValueError, match="symmetry_number"):
            calculate_rotational_entropy([10.0], 0, _TEMPERATURE, linear=True)

        # Scalar cutoff entropy works for empty arrays and zero cutoff
        assert calculate_qRRHO_entropy(np.array([]), _TEMPERATURE, 100.0).size == 0
        s_zero = calculate_qRRHO_entropy(freqs, _TEMPERATURE, 0.0)
        assert s_zero == pytest.approx(calculate_rrho_entropy(freqs, _TEMPERATURE))
