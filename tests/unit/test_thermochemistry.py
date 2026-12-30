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
from tests.constants import (
    ROTATIONAL_TEMPERATURE_FLOOR,
    STANDARD_TEMPERATURE_K,
)
from tests.constants import SI_AMU_KG as AMU_TO_KG
from tests.constants import SI_AVOGADRO_NA as AVOGADRO_CONSTANT
from tests.constants import SI_BOLTZMANN_KB as BOLTZMANN_CONSTANT
from tests.constants import SI_GAS_CONSTANT as GAS_CONSTANT
from tests.constants import SI_J_PER_MOL_TO_EV as J_PER_MOL_TO_EV
from tests.constants import SI_PLANCK_H as PLANCK_CONSTANT
from tests.constants import SI_SPEED_OF_LIGHT_CM as SPEED_OF_LIGHT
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
    **kwargs: object,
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
    opts: dict[str, object] = {"temperature": _TEMPERATURE, "method": method, "symmetry_number": 2}
    opts.update(kwargs)
    return _FixedFrequencies(atoms, calculator=atoms.calc, nfree=0).get_thermodynamic_properties(
        **opts
    )


@pytest.fixture
def simple_molecule():
    return Atoms("H2O", positions=[[0, 0, 0], [0, 0, 0.96], [0.82, 0, -0.26]])


class TestQuasiHarmonic:
    def test_rrho_truhlar_grimme_and_high_frequency_limits(self):
        freqs = np.array([100.0, 500.0, 1000.0])
        entropy = calculate_rrho_entropy(freqs, _TEMPERATURE)
        assert entropy == pytest.approx([_rrho_entropy(f) for f in freqs], rel=1e-5)
        assert entropy[2] < entropy[1] < entropy[0]
        assert calculate_rrho_energy(np.array([1000.0]), _TEMPERATURE)[0] == pytest.approx(
            _rrho_energy(1000.0), rel=1e-5
        )

        # Truhlar energy matches harmonic; low-freq entropy clamped at cutoff (after scale factor).
        f_truhlar = np.array([50.0, 1000.0, 10000.0])
        _, per_mode = QuasiHarmonicHandler(method="truhlar").vibrational_energy(
            f_truhlar, _TEMPERATURE
        )
        assert per_mode == pytest.approx([_rrho_energy(f) for f in f_truhlar], rel=1e-5)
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
        assert e_hi[0] == pytest.approx(zpe_hi, rel=1e-5)

        damp = calculate_damping_function(np.array([50.0, 100.0, 500.0, 1000.0]), 100.0)
        assert damp[1] == pytest.approx(0.5) and damp[3] > damp[2] > damp[1] > damp[0]
        assert np.all((damp >= 0.0) & (damp <= 1.0))

        # Grimme damping uses scaled frequencies.
        w = _damping(75.0, 100.0)
        gh = QuasiHarmonicHandler(method="grimme", freq_cutoff=100.0, freq_scale_factor=0.5)
        gs, _ = gh.vibrational_entropy(np.array([150.0]), _TEMPERATURE)
        ge, _ = gh.vibrational_energy(np.array([150.0]), _TEMPERATURE)
        assert gs == pytest.approx(
            w * _rrho_entropy(75.0) + (1.0 - w) * _free_rotor_entropy(75.0), rel=1e-5
        )
        assert ge == pytest.approx(
            w * _rrho_energy(75.0) + (1.0 - w) * 0.5 * GAS_CONSTANT * _TEMPERATURE, rel=1e-5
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
    def test_translational_rotational_and_electronic_contributions(self):
        assert calculate_translational_energy(_TEMPERATURE) == pytest.approx(
            1.5 * GAS_CONSTANT * _TEMPERATURE
        )
        conc = ideal_gas_concentration(_TEMPERATURE)
        assert calculate_translational_entropy(18.0, _TEMPERATURE, conc) == pytest.approx(
            _sackur_tetrode(18.0, _TEMPERATURE, conc)
        )
        assert calculate_rotational_energy(_TEMPERATURE, linear=True) == pytest.approx(
            GAS_CONSTANT * _TEMPERATURE
        )
        assert calculate_rotational_energy(_TEMPERATURE, linear=False) == pytest.approx(
            1.5 * GAS_CONSTANT * _TEMPERATURE
        )
        assert calculate_rotational_energy(_TEMPERATURE, is_atom=True) == pytest.approx(0.0)
        assert calculate_rotational_entropy(
            np.array([0.0, 0.0, 0.0]), 1, _TEMPERATURE, is_atom=True
        ) == pytest.approx(0.0)
        assert calculate_electronic_entropy(1) == pytest.approx(0.0)
        assert calculate_electronic_entropy(3) == pytest.approx(GAS_CONSTANT * math.log(3))

    def test_rotational_entropy_linear_nonlinear_floor_and_constants(self):
        theta = 10.0
        expected_lin = GAS_CONSTANT * (math.log((_TEMPERATURE / theta) / 2) + 1.0)
        for temps in (
            [theta],
            [theta, theta],
            [0.0, theta, theta],
            [1.0e-4, theta, theta],
            [theta, theta, 1.0e6],
        ):
            assert calculate_rotational_entropy(temps, 2, _TEMPERATURE, linear=True) == (
                pytest.approx(expected_lin)
            )

        nl_temps = np.array([10.0, 20.0, 30.0])
        q_rot = math.sqrt(math.pi * _TEMPERATURE**3 / float(np.prod(nl_temps)))
        assert calculate_rotational_entropy(nl_temps, 1, _TEMPERATURE, linear=False) == (
            pytest.approx(GAS_CONSTANT * (math.log(q_rot) + 1.5))
        )
        with pytest.raises(ValueError, match="3 positive"):
            calculate_rotational_entropy([10.0, 10.0], 1, _TEMPERATURE, linear=False)

        tiny = ROTATIONAL_TEMPERATURE_FLOOR * 0.1
        with pytest.raises(ValueError, match="3 positive rotational temperatures"):
            calculate_rotational_entropy(
                [tiny, 5.0, 5.0], temperature=298.15, symmetry_number=1, linear=False
            )
        assert calculate_rotational_entropy(
            [tiny, 5.0, 5.0], temperature=298.15, symmetry_number=1, linear=True
        ) == pytest.approx(GAS_CONSTANT * (math.log(298.15 / 5.0) + 1.0), rel=1e-5)

        atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        atom.set_masses([0.0])
        for kw in ({}, {"include_rotation": False}):
            with pytest.raises(ValueError, match="positive total mass"):
                StatisticalThermodynamics(atom, **kw)

        stat = StatisticalThermodynamics(_h2(), rotational_constants_ghz=[100.0], linear=True)
        wavenumber = 100.0 * 1e9 / SPEED_OF_LIGHT
        assert stat.rotational_temperatures[0] == pytest.approx(
            PLANCK_CONSTANT * SPEED_OF_LIGHT * wavenumber / BOLTZMANN_CONSTANT
        )


class TestSolvation:
    def test_get_free_space(self):
        assert get_free_space("none") == pytest.approx(1000.0)
        expected_free_space = {
            "H2O": 0.084334296478,
            "toluene": 1.332380441193,
            "DMF": 30.261555489421,
            "AcOH": 0.306839796983,
            "chloroform": 7.883575675929,
        }
        for solvent, expected_val in expected_free_space.items():
            assert get_free_space(solvent) == pytest.approx(expected_val, rel=1e-5)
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
            "Cs": 1,
            "Ci": 1,
            "C2v": 2,
            "C3": 3,
            "C3v": 3,
            "C6v": 6,
            "C2h": 2,
            "C4h": 4,
            "D2": 4,
            "D3": 6,
            "D2h": 4,
            "D3h": 6,
            "D6h": 12,
            "D3d": 6,
            "D6d": 12,
            "S4": 2,
            "S6": 3,
            "S8": 4,
            "T": 12,
            "Th": 12,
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
        with pytest.raises(ValueError, match="Unknown point group"):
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
        assert results["enthalpy_total"] == pytest.approx(enthalpy * J_PER_MOL_TO_EV, rel=1e-5)
        assert results["entropy_total"] == pytest.approx(entropy * J_PER_MOL_TO_EV, rel=1e-5)
        assert results["gibbs_free_energy"] == pytest.approx(
            (enthalpy - _TEMPERATURE * entropy) * J_PER_MOL_TO_EV,
            rel=1e-5,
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
        assert g_sigma2 - g_sigma1 == pytest.approx(delta, rel=1e-5)

    def test_pressure_changes_gas_phase_free_energy(self, water_c2v):
        frequencies = np.array([1595.0, 3657.0, 3756.0])

        def _thermo(**kw: object) -> dict:
            return ThermodynamicProperties(
                frequencies, water_c2v, temperature=_TEMPERATURE, symmetry_number=2, **kw
            ).calculate_complete_thermodynamics(energy=0.0)

        low, high = _thermo(pressure=101325.0), _thermo(pressure=1013250.0)
        delta = GAS_CONSTANT * _TEMPERATURE * math.log(10.0) * J_PER_MOL_TO_EV
        assert high["concentration"] == pytest.approx(10.0 * low["concentration"])
        assert high["gibbs_free_energy"] - low["gibbs_free_energy"] == pytest.approx(delta)

        assert _thermo(pressure=1013250.0, concentration=1.0)["gibbs_free_energy"] == pytest.approx(
            _thermo(pressure=101325.0, concentration=1.0)["gibbs_free_energy"]
        )
        sol_low = _thermo(solvent="H2O", pressure=101325.0)
        sol_high = _thermo(solvent="H2O", pressure=1.0e6)
        assert sol_low["concentration"] == pytest.approx(1.0)
        assert sol_high["gibbs_free_energy"] == pytest.approx(sol_low["gibbs_free_energy"])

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
        assert s_scaled == pytest.approx(_rrho_entropy(scaled_frequency), rel=1e-5)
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
                u_vib * J_PER_MOL_TO_EV, rel=1e-5
            )
            assert results["contributions"]["zero_point"] == pytest.approx(results["zpe"])
            if method == "grimme":
                assert results["zpe"] == pytest.approx(0.0)
                assert thermo.calculate_zero_point_energy() > 0.0
            else:
                assert results["zpe"] == pytest.approx(thermo.calculate_zero_point_energy())

    def test_nist_janaf_1bar_standard_molar_entropies(self):
        """Pin absolute standard molar entropies (298.15 K, 1 bar = 1e5 Pa) against NIST-JANAF."""
        # NIST-JANAF 1-bar standard molar entropies S° (J/(mol·K)) at 298.15 K:
        # Ar: 154.845, CO2: 213.79, CH4: 186.25, H2O: 188.84 (small negative RRHO offsets on CH4/H2O
        # reflect anharmonicity and centrifugal distortion absent from rigid-rotor harmonic model).
        ar = Atoms("Ar", positions=[[0.0, 0.0, 0.0]])
        co2 = Atoms("CO2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.162], [0.0, 0.0, 1.162]])
        ch4_r = 1.087
        ch4_c = ch4_r / math.sqrt(3.0)
        ch4 = Atoms(
            "CH4",
            positions=[
                [0.0, 0.0, 0.0],
                [ch4_c, ch4_c, ch4_c],
                [ch4_c, -ch4_c, -ch4_c],
                [-ch4_c, ch4_c, -ch4_c],
                [-ch4_c, -ch4_c, ch4_c],
            ],
        )
        half_ang = math.radians(104.52 / 2.0)
        oh = 0.9572
        h2o = Atoms(
            "OHH",
            positions=[
                [0.0, 0.0, 0.0],
                [0.0, oh * math.sin(half_ang), oh * math.cos(half_ang)],
                [0.0, -oh * math.sin(half_ang), oh * math.cos(half_ang)],
            ],
        )

        cases = [
            (ar, np.array([]), 1, False, 154.845, 0.01),
            (co2, np.array([667.4, 667.4, 1333.0, 2349.2]), 2, True, 213.79, 0.05),
            (
                ch4,
                np.array([1306.0, 1306.0, 1306.0, 1534.0, 1534.0, 2917.0, 3019.0, 3019.0, 3019.0]),
                12,
                False,
                186.25,
                0.15,
            ),
            (h2o, np.array([1594.7, 3657.1, 3755.9]), 2, False, 188.84, 0.25),
        ]
        for atoms, freqs, sigma, is_linear, lit_s_j_mol_k, tol in cases:
            res = ThermodynamicProperties(
                freqs,
                atoms,
                temperature=298.15,
                pressure=1.0e5,
                symmetry_number=sigma,
                linear=is_linear,
            ).calculate_complete_thermodynamics(energy=0.0)
            s_j_mol_k = res["entropy_total"] / J_PER_MOL_TO_EV
            assert s_j_mol_k == pytest.approx(lit_s_j_mol_k, abs=tol)

        # linear=False on a 2-axis linear geometry names the 1e-4 amu·Å² tolerance.
        with pytest.raises(ValueError, match=r"(?:1e-0?4|0\.0001) amu·Å²"):
            ThermodynamicProperties(
                np.array([667.4, 667.4, 1333.0, 2349.2]),
                co2,
                temperature=298.15,
                symmetry_number=2,
                linear=False,
            ).calculate_complete_thermodynamics(energy=0.0)

    def test_heat_capacity_monoatomic_and_frequency_report_fields(self, simple_molecule, water_c2v):
        # Independent reference at 1000 cm^-1, 298.15 K: x = hc*nu/(kT) = 4.82560, Cv = 1.57826 J/(mol·K)
        thermo_cv = ThermodynamicProperties(
            np.array([1000.0]), simple_molecule, temperature=_TEMPERATURE, symmetry_number=1
        )
        assert thermo_cv.heat_capacity_vibrational() / J_PER_MOL_TO_EV == pytest.approx(
            1.57826, rel=1e-4
        )

        atom_res = ThermodynamicProperties(
            np.array([]),
            Atoms("H", positions=[[0.0, 0.0, 0.0]]),
            temperature=_TEMPERATURE,
            symmetry_number=1,
            linear=True,
        ).calculate_complete_thermodynamics(energy=0.0)
        assert (atom_res["enthalpy_rot"], atom_res["entropy_rot"], atom_res["zpe"]) == (
            pytest.approx(0.0),
            pytest.approx(0.0),
            pytest.approx(0.0),
        )

        atoms, freqs = _h2(), np.array([4401.0])
        grimme_rep = _fixed_frequency_thermo_report(atoms, freqs, method="grimme", linear=True)
        tp_grimme = ThermodynamicProperties(
            freqs, atoms, temperature=_TEMPERATURE, method="grimme", symmetry_number=2, linear=True
        )
        assert grimme_rep["zero_point_energy"] == pytest.approx(
            tp_grimme.calculate_zero_point_energy()
        )
        assert grimme_rep["zero_point_energy"] > 0.0
        assert tp_grimme.calculate_complete_thermodynamics(energy=0.0)["zpe"] == pytest.approx(0.0)

        rrho_rep = _fixed_frequency_thermo_report(atoms, freqs, method="rrho", linear=True)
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
            assert key in rrho_rep
        assert rrho_rep["method"] == "rrho"
        assert rrho_rep["freq_cutoff"] == pytest.approx(100.0)
        assert rrho_rep["freq_scale_factor"] == pytest.approx(1.0)

        no_tr = _fixed_frequency_thermo_report(
            water_c2v,
            np.array([1595.0, 3657.0, 3756.0]),
            method="grimme",
            freq_cutoff=75.0,
            include_translation=False,
            include_rotation=False,
        )
        for key in ("enthalpy_trans", "entropy_trans", "enthalpy_rot", "entropy_rot"):
            assert no_tr[key] == pytest.approx(0.0)
        assert no_tr["method"] == "grimme" and no_tr["freq_cutoff"] == pytest.approx(75.0)
        assert read_free_energy_correction(None) is None
        assert read_free_energy_correction(
            {"thermodynamic_properties": {"free_energy_correction": 0.25}}
        ) == pytest.approx(0.25)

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
        for bad_freq in (float("nan"), float("-inf")):
            with pytest.raises(ValueError, match="finite"):
                ThermodynamicProperties(np.array([1000.0, bad_freq]), water_c2v)

        with pytest.raises(ValueError, match="at most one"):
            StatisticalThermodynamics(
                water_c2v,
                rotational_temperatures=[10.0, 20.0, 30.0],
                rotational_constants_ghz=[100.0, 200.0, 300.0],
            )

        assert resolve_point_group_and_symmetry_number("c2v") == (2, "C2v")
        assert resolve_point_group_and_symmetry_number("d∞h") == (2, "Dinfh")

        freqs = np.array([1600.0, 3600.0, 3700.0])
        tp_gas = ThermodynamicProperties(
            freqs, water_c2v, temperature=_TEMPERATURE, symmetry_number=2, solvent="none"
        )
        gas = tp_gas.calculate_complete_thermodynamics(energy=-10.0)
        gas_large_e = tp_gas.calculate_complete_thermodynamics(energy=-1.0e6)
        assert gas_large_e["free_energy_correction"] == pytest.approx(
            gas["free_energy_correction"], abs=1e-10
        )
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
            GAS_CONSTANT * _TEMPERATURE * J_PER_MOL_TO_EV, rel=1e-5
        )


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
        expected_delta_s_rot, rel=1e-5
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


def test_nist_ground_truth_and_ase_ideal_gas_crosscheck(caplog):
    """Pin RRHO water S° to NIST-JANAF (188.84 J/mol·K) & ASE IdealGasThermo, plus audit regressions."""
    from ase.thermochemistry import IdealGasThermo

    # Experimental H2O geometry (r_OH = 0.9572 Å, angle = 104.52°) & NIST frequencies (cm^-1)
    r, half = 0.9572, np.radians(104.52 / 2.0)
    water = Atoms(
        "OH2",
        positions=[
            [0.0, 0.0, 0.0],
            [r * np.sin(half), r * np.cos(half), 0.0],
            [-r * np.sin(half), r * np.cos(half), 0.0],
        ],
    )
    freqs_cm1 = np.array([1594.7, 3657.1, 3755.9])
    thermo = ThermodynamicProperties(
        freqs_cm1, water, temperature=298.15, pressure=100_000.0, symmetry_number=2, method="rrho"
    )
    res = thermo.calculate_complete_thermodynamics(energy=0.0)
    s_j_mol_k = res["entropy_total"] / J_PER_MOL_TO_EV
    # NIST-JANAF S°(H2O, g, 298.15 K, 1 bar) = 188.84 J/(mol·K)
    assert s_j_mol_k == pytest.approx(188.84, abs=0.25)

    # Cross-check against ASE IdealGasThermo at 1 atm
    from ase import units as ase_units

    res_atm = ThermodynamicProperties(
        freqs_cm1, water, temperature=298.15, pressure=101_325.0, symmetry_number=2, method="rrho"
    ).calculate_complete_thermodynamics(energy=0.0)
    vib_e_ev = freqs_cm1 * ase_units.invcm
    ase_ig = IdealGasThermo(
        vib_energies=vib_e_ev,
        potentialenergy=0.0,
        atoms=water,
        geometry="nonlinear",
        symmetrynumber=2,
        spin=0,
    )
    assert res_atm["gibbs_free_energy"] == pytest.approx(
        ase_ig.get_gibbs_energy(298.15, 101_325.0, verbose=False), abs=1e-4
    )

    # Opt-in free-volume correction: default False matches 1 M without Shakhnovich-Whitesides penalty.
    sol_no_fv = ThermodynamicProperties(
        freqs_cm1, water, temperature=298.15, solvent="H2O"
    ).calculate_complete_thermodynamics(energy=0.0)
    sol_fv = ThermodynamicProperties(
        freqs_cm1, water, temperature=298.15, solvent="H2O", use_free_volume=True
    ).calculate_complete_thermodynamics(energy=0.0)
    assert sol_no_fv["use_free_volume"] is False
    assert sol_no_fv["free_space_ml_per_l"] == pytest.approx(1000.0)
    assert sol_fv["free_space_ml_per_l"] == pytest.approx(0.084334, rel=1e-3)
    assert sol_fv["gibbs_free_energy"] - sol_no_fv["gibbs_free_energy"] == pytest.approx(
        GAS_CONSTANT * 298.15 * J_PER_MOL_TO_EV * np.log(1000.0 / 0.084334), rel=1e-2
    )

    # Grimme Cv matches numerical dU_vib/dT for low-frequency modes.
    low_freqs = np.array([25.0, 80.0, 1500.0])
    t0, dt = 298.15, 0.5
    tp_g = ThermodynamicProperties(low_freqs, water, temperature=t0, method="grimme")
    u_plus, _ = tp_g.qh_handler.vibrational_energy(low_freqs, t0 + dt)
    u_minus, _ = tp_g.qh_handler.vibrational_energy(low_freqs, t0 - dt)
    du_dt_ev = ((u_plus - u_minus) / (2.0 * dt)) * J_PER_MOL_TO_EV
    assert tp_g.heat_capacity_vibrational() == pytest.approx(du_dt_ev, rel=1e-4)

    # Imaginary modes emit a warning and are counted in the result dict.
    with caplog.at_level("WARNING"):
        tp_imag = ThermodynamicProperties(np.array([-520.0, 400.0, 1600.0]), water)
    assert tp_imag.n_imaginary_frequencies == 1
    assert tp_imag.calculate_complete_thermodynamics(energy=0.0)["n_imaginary_frequencies"] == 1
    assert any("imaginary frequency" in rec.message.lower() for rec in caplog.records)

    # Explorer.calculate_frequencies accepts explicit linear= override.
    co2_slightly_bent = Atoms(
        "OCO", positions=[[-1.16, 0.0, 0.0], [0.0, 0.005, 0.0], [1.16, 0.0, 0.0]]
    )
    res_lin = Explorer(
        co2_slightly_bent.copy(), backend="mock", device="cpu", symmetry=False, verbose=0
    ).calculate_frequencies(linear=True)
    assert res_lin["thermodynamic_properties"]["enthalpy_rot"] == pytest.approx(
        GAS_CONSTANT * res_lin["temperature"] * J_PER_MOL_TO_EV, rel=1e-6
    )


def test_frequency_analysis_thermochemistry_signature_parity():
    import inspect

    from famex.analysis.thermodynamics import ThermochemistryOptions

    tp_params = set(inspect.signature(ThermodynamicProperties.__init__).parameters) - {
        "self",
        "frequencies",
        "atoms",
    }
    fa_explicit = {
        k
        for k, p in inspect.signature(
            FrequencyAnalysis.get_thermodynamic_properties
        ).parameters.items()
        if k not in {"self", "energy"} and p.kind != inspect.Parameter.VAR_KEYWORD
    }
    option_keys = set(ThermochemistryOptions.__annotations__)
    assert not (fa_explicit & option_keys) and (fa_explicit | option_keys) == tp_params
