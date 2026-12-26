from __future__ import annotations

import logging
import math
import warnings

import numpy as np
import pytest
from ase import Atoms, units
from ase.calculators.emt import EMT

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import (
    AMU_TO_KG,
    AVOGADRO_CONSTANT,
    BOLTZMANN_CONSTANT,
    GAS_CONSTANT,
    J_PER_MOL_TO_EV,
    PLANCK_CONSTANT,
    ROTATIONAL_TEMPERATURE_FLOOR,
    SPEED_OF_LIGHT,
    STANDARD_TEMPERATURE_K,
    filter_positive_frequencies,
    ideal_gas_concentration,
)
from famex.analysis.quasiharmonic import (
    QuasiHarmonicHandler,
    calculate_damping_function,
    calculate_free_rotor_entropy,
    calculate_qRRHO_entropy,
    calculate_rrho_energy,
    calculate_rrho_entropy,
)
from famex.analysis.statistical_thermo import (
    StatisticalThermodynamics,
    calculate_electronic_entropy,
    calculate_rotational_energy,
    calculate_rotational_entropy,
    calculate_translational_energy,
    calculate_translational_entropy,
    rotational_temperatures_from_atoms,
)
from famex.analysis.symmetry import (
    SymmetryHandler,
    detect_symmetry_from_atoms,
    get_point_group_symmetry_number,
    resolve_point_group_and_symmetry_number,
)
from famex.analysis.symmetry import (
    logger as symmetry_logger,
)
from famex.analysis.thermodynamics import (
    SolvationHandler,
    ThermodynamicProperties,
    get_free_space,
    read_free_energy_correction,
)
from famex.core.explorer import Explorer
from tests.helpers import h2_atoms as _h2
from tests.helpers import water_c2v_atoms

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


class TestQuasiHarmonic:
    def test_rrho_truhlar_grimme_and_high_frequency_limits(self):
        freqs = np.array([100.0, 500.0, 1000.0])
        entropy = calculate_rrho_entropy(freqs, _TEMPERATURE)
        assert entropy == pytest.approx([_rrho_entropy(f) for f in freqs], rel=1e-12)
        assert entropy[2] < entropy[1] < entropy[0]
        assert calculate_rrho_energy(np.array([1000.0]), _TEMPERATURE)[0] == pytest.approx(
            _rrho_energy(1000.0), rel=1e-12
        )

        # Truhlar energy matches harmonic; low-freq entropy clamped at cutoff (after scale factor).
        f_truhlar = np.array([50.0, 1000.0, 10000.0])
        _, per_mode = QuasiHarmonicHandler(method="truhlar").vibrational_energy(
            f_truhlar, _TEMPERATURE
        )
        assert per_mode == pytest.approx([_rrho_energy(f) for f in f_truhlar], rel=1e-12)
        s_low, _ = QuasiHarmonicHandler(method="truhlar", freq_cutoff=100.0).vibrational_entropy(
            np.array([50.0]), _TEMPERATURE
        )
        assert s_low == pytest.approx(_rrho_entropy(100.0))
        s_scaled, _ = QuasiHarmonicHandler(
            method="truhlar", freq_cutoff=100.0, freq_scale_factor=0.5
        ).vibrational_entropy(np.array([150.0]), _TEMPERATURE)
        assert s_scaled == pytest.approx(_rrho_entropy(100.0))

        # High-frequency limit vanishes cleanly; damping is 0.5 at cutoff.
        s_hi = calculate_rrho_entropy(np.array([1.0e6]), _TEMPERATURE)
        e_hi = calculate_rrho_energy(np.array([1.0e6]), _TEMPERATURE)
        zpe_hi = 0.5 * PLANCK_CONSTANT * 1.0e6 * SPEED_OF_LIGHT * AVOGADRO_CONSTANT
        assert np.isfinite(s_hi[0]) and s_hi[0] == pytest.approx(0.0, abs=1e-12)
        assert e_hi[0] == pytest.approx(zpe_hi, rel=1e-12)

        damp = calculate_damping_function(np.array([50.0, 100.0, 500.0, 1000.0]), 100.0)
        assert damp[1] == pytest.approx(0.5) and damp[3] > damp[2] > damp[1] > damp[0]
        assert np.all((damp >= 0.0) & (damp <= 1.0))

        # Grimme damping uses scaled frequencies.
        w = _damping(75.0, 100.0)
        gh = QuasiHarmonicHandler(method="grimme", freq_cutoff=100.0, freq_scale_factor=0.5)
        gs, _ = gh.vibrational_entropy(np.array([150.0]), _TEMPERATURE)
        ge, _ = gh.vibrational_energy(np.array([150.0]), _TEMPERATURE)
        assert gs == pytest.approx(
            w * _rrho_entropy(75.0) + (1.0 - w) * _free_rotor_entropy(75.0), rel=1e-12
        )
        assert ge == pytest.approx(
            w * _rrho_energy(75.0) + (1.0 - w) * 0.5 * GAS_CONSTANT * _TEMPERATURE, rel=1e-12
        )

    def test_quasiharmonic_functions_handle_nonpositive_frequencies_cleanly(self):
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
        concentration = ideal_gas_concentration(_TEMPERATURE)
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

    def test_monoatomic_and_no_rotation_reject_zero_mass(self):
        atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        atom.set_masses([0.0])
        with pytest.raises(ValueError, match="positive total mass"):
            StatisticalThermodynamics(atom)
        with pytest.raises(ValueError, match="positive total mass"):
            StatisticalThermodynamics(atom, include_rotation=False)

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
    def test_point_group_symmetry_numbers_and_handler(self, caplog, water_c2v):
        expected = {
            "C1": 1,
            "C2v": 2,
            "S4": 2,
            "S6": 3,
            "S8": 4,
            "T": 12,
            "Td": 12,
            "O": 24,
            "Oh": 24,
            "I": 60,
            "Ih": 60,
            "Cinfv": 1,
            "Dinfh": 2,
        }
        for pg, sigma in expected.items():
            assert get_point_group_symmetry_number(pg) == sigma
        with pytest.raises(ValueError):
            get_point_group_symmetry_number("unknown")

        with caplog.at_level(logging.WARNING, logger=symmetry_logger.name):
            default_h = SymmetryHandler()
        assert "C1 symmetry" in caplog.text
        assert (default_h.symmetry_number, default_h.point_group) == (1, "C1")
        assert SymmetryHandler(symmetry_number=12).symmetry_number == 12
        assert (
            SymmetryHandler(point_group="C2v").symmetry_number,
            SymmetryHandler(point_group="Dinfh").symmetry_number,
        ) == (2, 2)

        assert detect_symmetry_from_atoms(water_c2v) == (2, "C2v")
        water_h = SymmetryHandler(atoms=water_c2v)
        assert (water_h.symmetry_number, water_h.point_group) == (2, "C2v")

        # Regression: include_rotation=False classifies linear molecules & zeros rotational E/S.
        from famex.analysis.quasiharmonic import harmonic_heat_capacity_factor

        co2 = Atoms("CO2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.16], [0.0, 0.0, 1.16]])
        st = StatisticalThermodynamics(
            co2, rotational_temperatures=np.array([1.0]), include_rotation=False
        )
        assert st.linear is True
        assert st.rotational_energy(_TEMPERATURE) == 0.0
        assert st.rotational_entropy(_TEMPERATURE) == 0.0
        assert harmonic_heat_capacity_factor(np.array([1e-200]))[0] == pytest.approx(1.0)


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

    def test_missing_or_non_callable_energy_raises(self, simple_molecule):
        thermo = ThermodynamicProperties(
            np.array([1000.0]),
            simple_molecule,
            temperature=_TEMPERATURE,
            symmetry_number=1,
        )
        simple_molecule.calc = None
        with pytest.raises(ValueError, match="Electronic energy is required"):
            thermo.calculate_complete_thermodynamics(energy=None)

        class _NonCallableEnergy:
            get_potential_energy = 123

        simple_molecule.calc = _NonCallableEnergy()
        with pytest.raises(ValueError, match="does not provide an electronic energy"):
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

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"temperature": 0.0}, "temperature"),
            ({"temperature": -10.0}, "temperature"),
            ({"pressure": 0.0}, "pressure"),
            ({"concentration": 0.0}, "concentration"),
            ({"symmetry_number": 0}, "symmetry_number"),
            ({"freq_scale_factor": 0.0}, "freq_scale_factor"),
            ({"freq_cutoff": -1.0}, "freq_cutoff"),
        ],
    )
    def test_positive_physical_parameter_validation(self, simple_molecule, kwargs, match):
        with pytest.raises(ValueError, match=match):
            ThermodynamicProperties(np.array([1000.0]), simple_molecule, **kwargs)

    def test_helper_parameter_validation_and_qrrho_edge_cases(self):
        freqs = np.array([1000.0])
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

        assert calculate_qRRHO_entropy(np.array([]), _TEMPERATURE, 100.0).size == 0
        assert calculate_qRRHO_entropy(freqs, _TEMPERATURE, 0.0) == pytest.approx(
            calculate_rrho_entropy(freqs, _TEMPERATURE)
        )

    def test_audit_phase2_thermochemistry_regressions(self, water_c2v):
        with pytest.raises(ValueError, match="finite"):
            filter_positive_frequencies(np.array([100.0, float("inf")]))
        with pytest.raises(ValueError, match="finite"):
            filter_positive_frequencies(np.array([100.0, float("nan")]))

        with pytest.raises(ValueError, match="at most one"):
            StatisticalThermodynamics(
                water_c2v,
                rotational_temperatures=[10.0, 20.0, 30.0],
                rotational_constants=[100.0, 200.0, 300.0],
            )

        assert resolve_point_group_and_symmetry_number("c2v") == (2, "C2v")
        assert resolve_point_group_and_symmetry_number("d∞h") == (2, "Dinfh")

        freqs = np.array([1600.0, 3600.0, 3700.0])
        gas = ThermodynamicProperties(
            freqs, water_c2v, temperature=_TEMPERATURE, symmetry_number=2, solvent="none"
        ).calculate_complete_thermodynamics(energy=-10.0)
        assert gas["enthalpy_total"] == pytest.approx(
            gas["energy"]
            + gas["zpe"]
            + gas["enthalpy_trans"]
            + gas["enthalpy_rot"]
            + gas["enthalpy_vib"],
            abs=1e-12,
        )

        sol = ThermodynamicProperties(
            freqs, water_c2v, temperature=_TEMPERATURE, symmetry_number=2, solvent="H2O"
        ).calculate_complete_thermodynamics(energy=-10.0)
        assert sol["enthalpy_total"] == pytest.approx(
            sol["energy"]
            + sol["zpe"]
            + sol["enthalpy_trans"]
            + sol["enthalpy_rot"]
            + sol["enthalpy_vib"],
            abs=1e-12,
        )
        # Solution phase omits the gas-phase pV = RT work term
        assert gas["enthalpy_trans"] - sol["enthalpy_trans"] == pytest.approx(
            GAS_CONSTANT * _TEMPERATURE * J_PER_MOL_TO_EV, abs=1e-12
        )


def test_rotational_entropy_uses_consistent_floor_for_nonlinear() -> None:
    tiny = ROTATIONAL_TEMPERATURE_FLOOR * 0.1
    with pytest.raises(ValueError, match="3 positive rotational temperatures"):
        calculate_rotational_entropy(
            [tiny, 5.0, 5.0], temperature=298.15, symmetry_number=1, linear=False
        )

    s_lin = calculate_rotational_entropy(
        [tiny, 5.0, 5.0], temperature=298.15, symmetry_number=1, linear=True
    )
    expected_s_lin = GAS_CONSTANT * (math.log(298.15 / 5.0) + 1.0)
    assert s_lin == pytest.approx(expected_s_lin, rel=1e-12)


def test_explorer_symmetry_false_still_uses_c2v_sigma_and_rejects_spin_zero() -> None:
    """Explorer(symmetry=False) still detects C2v sigma=2 for thermo and rejects spin=0 on mock."""
    water = water_c2v_atoms()
    res_sym_off = Explorer(
        water.copy(), backend="mock", device="cpu", symmetry=False, verbose=0
    ).calculate_frequencies()
    thermo_off = res_sym_off["thermodynamic_properties"]
    ref_sigma2 = ThermodynamicProperties(
        np.asarray(thermo_off["frequencies_cm_1"], dtype=np.float64),
        water,
        temperature=res_sym_off["temperature"],
        symmetry_number=2,
    ).calculate_complete_thermodynamics(energy=thermo_off["energy"])
    ref_sigma1 = ThermodynamicProperties(
        np.asarray(thermo_off["frequencies_cm_1"], dtype=np.float64),
        water,
        temperature=res_sym_off["temperature"],
        symmetry_number=1,
    ).calculate_complete_thermodynamics(energy=thermo_off["energy"])

    assert thermo_off["entropy_rot"] == pytest.approx(ref_sigma2["entropy_rot"], rel=1e-12)
    expected_delta_s_rot = GAS_CONSTANT * J_PER_MOL_TO_EV * float(np.log(2.0))
    assert ref_sigma1["entropy_rot"] - thermo_off["entropy_rot"] == pytest.approx(
        expected_delta_s_rot, rel=1e-12
    )

    water_spin0 = water.copy()
    water_spin0.info["spin"] = 0
    with pytest.raises(ValueError, match="Spin multiplicity must be >= 1"):
        Explorer(
            water_spin0, backend="mock", device="cpu", symmetry=False, verbose=0
        ).calculate_frequencies()
    res_spin1 = ThermodynamicProperties(
        np.asarray(thermo_off["frequencies_cm_1"], dtype=np.float64),
        water,
        temperature=res_sym_off["temperature"],
        multiplicity=1,
    ).calculate_complete_thermodynamics(energy=thermo_off["energy"])
    assert res_spin1["entropy_elec"] == pytest.approx(0.0, abs=1e-15)
