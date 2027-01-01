from __future__ import annotations

import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms, units
from ase.calculators.emt import EMT

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import (
    ROTATIONAL_TEMPERATURE_FLOOR,
    filter_positive_frequencies,
    ideal_gas_concentration,
)
from famex.analysis.thermodynamics import (
    ThermodynamicProperties,
    calculate_damping_function,
    calculate_electronic_entropy,
    calculate_free_rotor_entropy,
    calculate_qRRHO_entropy,
    calculate_rotational_energy,
    calculate_rotational_entropy,
    calculate_translational_energy,
    calculate_translational_entropy,
    get_free_space,
    harmonic_heat_capacity_factor,
    harmonic_zero_point_energy_ev,
    read_free_energy_correction,
    rotational_temperatures_from_atoms,
    vibrational_energy,
    vibrational_entropy,
    vibrational_heat_capacity,
)
from famex.core.explorer import Explorer
from tests.constants import (
    SI_AMU_KG,
    SI_AVOGADRO_NA,
    SI_BOLTZMANN_KB,
    SI_GAS_CONSTANT,
    SI_J_PER_MOL_TO_EV,
    SI_PLANCK_H,
    SI_SPEED_OF_LIGHT_CM,
    STANDARD_TEMPERATURE_K,
)
from tests.helpers import h2_atoms as _h2
from tests.helpers import water_c2v_atoms

AMU_TO_KG, AVOGADRO_CONSTANT, BOLTZMANN_CONSTANT = SI_AMU_KG, SI_AVOGADRO_NA, SI_BOLTZMANN_KB
GAS_CONSTANT, J_PER_MOL_TO_EV = SI_GAS_CONSTANT, SI_J_PER_MOL_TO_EV
PLANCK_CONSTANT, SPEED_OF_LIGHT = SI_PLANCK_H, SI_SPEED_OF_LIGHT_CM

_TEMPERATURE = STANDARD_TEMPERATURE_K


def _harmonic_helmholtz_free_energy(frequency_cm: float, temperature: float) -> float:
    """Quantum harmonic oscillator Helmholtz free energy A = -R T ln q (J/mol)."""
    x = PLANCK_CONSTANT * frequency_cm * SPEED_OF_LIGHT / (BOLTZMANN_CONSTANT * temperature)
    return GAS_CONSTANT * temperature * (0.5 * x + math.log(-math.expm1(-x)))


def _h2_rotational_temperature(atoms: Atoms) -> float:
    mass_kg = float(atoms.get_masses()[0]) * AMU_TO_KG
    inertia = 0.5 * mass_kg * (0.74e-10) ** 2
    return (PLANCK_CONSTANT**2) / (8.0 * math.pi**2 * inertia * BOLTZMANN_CONSTANT)


def _experimental_h2o() -> Atoms:
    half_ang = math.radians(104.52 / 2.0)
    oh = 0.9572
    return Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.0],
            [0.0, oh * math.sin(half_ang), oh * math.cos(half_ang)],
            [0.0, -oh * math.sin(half_ang), oh * math.cos(half_ang)],
        ],
    )


def _fixed_frequency_thermo_report(
    atoms: Atoms,
    frequencies: np.ndarray,
    *,
    method: str,
    **kwargs: object,
) -> dict:
    class _FixedFrequencies(FrequencyAnalysis):
        def get_frequencies(self, unit: str = "cm-1", imag_threshold: float = 50.0) -> np.ndarray:
            return frequencies

    atoms = atoms.copy()
    atoms.calc = SimpleNamespace(get_potential_energy=lambda *_a, **_kw: -1.0)
    opts: dict[str, object] = {"temperature": _TEMPERATURE, "method": method, "symmetry_number": 2}
    opts.update(kwargs)
    return _FixedFrequencies(atoms, calculator=atoms.calc, nfree=0).get_thermodynamic_properties(
        **opts
    )


class TestQuasiHarmonic:
    def test_rrho_thermodynamic_identities_and_high_frequency_limit(self):
        # Independent thermodynamic identities on RRHO: S_vib = -dA_vib/dT and U_vib = A_vib + T*S_vib.
        freqs = np.array([100.0, 500.0, 1000.0])
        _, s_vib = vibrational_entropy(freqs, _TEMPERATURE, method="rrho")
        _, u_vib = vibrational_energy(freqs, _TEMPERATURE, method="rrho")
        dt = 1e-3
        for idx, freq in enumerate(freqs):
            a_t = _harmonic_helmholtz_free_energy(float(freq), _TEMPERATURE)
            a_plus = _harmonic_helmholtz_free_energy(float(freq), _TEMPERATURE + dt)
            a_minus = _harmonic_helmholtz_free_energy(float(freq), _TEMPERATURE - dt)
            s_fd = -(a_plus - a_minus) / (2.0 * dt)
            assert s_vib[idx] == pytest.approx(s_fd, rel=1e-5)
            assert u_vib[idx] == pytest.approx(a_t + _TEMPERATURE * s_vib[idx], rel=1e-5)
        assert s_vib[2] < s_vib[1] < s_vib[0]
        assert harmonic_zero_point_energy_ev(freqs) == pytest.approx(
            0.5 * float(np.sum(freqs)) * units.invcm
        )

        # High-frequency limit vanishes cleanly for S and approaches exact ZPE for U.
        _, s_hi = vibrational_entropy(np.array([1.0e6]), _TEMPERATURE, method="rrho")
        _, e_hi = vibrational_energy(np.array([1.0e6]), _TEMPERATURE, method="rrho")
        zpe_hi = 0.5 * PLANCK_CONSTANT * 1.0e6 * SPEED_OF_LIGHT * AVOGADRO_CONSTANT
        assert np.isfinite(s_hi[0])
        assert s_hi[0] == pytest.approx(0.0, abs=1e-12)
        assert e_hi[0] == pytest.approx(zpe_hi, rel=1e-5)

    def test_grimme_and_truhlar_literature_references_scaling_and_asymptotics(self):
        # Literature-pinned GoodVibes / Grimme (2012) / Truhlar (2011) reference values at
        # 50, 100, 200 cm^-1, T = 298.15 K, freq_cutoff = 100 cm^-1, B_av = 1e-44 kg*m^2.
        ref_freqs = np.array([50.0, 100.0, 200.0])
        _, s_rrho_ref = vibrational_entropy(ref_freqs, _TEMPERATURE, method="rrho")
        _, u_rrho_ref = vibrational_energy(ref_freqs, _TEMPERATURE, method="rrho")
        _, s_truhlar_ref = vibrational_entropy(
            ref_freqs, _TEMPERATURE, method="truhlar", freq_cutoff=100.0
        )
        _, u_truhlar_ref = vibrational_energy(
            ref_freqs, _TEMPERATURE, method="truhlar", freq_cutoff=100.0
        )
        _, s_grimme_ref = vibrational_entropy(
            ref_freqs, _TEMPERATURE, method="grimme", freq_cutoff=100.0
        )
        _, u_grimme_ref = vibrational_energy(
            ref_freqs, _TEMPERATURE, method="grimme", freq_cutoff=100.0
        )

        assert s_rrho_ref == pytest.approx([20.155932, 14.452857, 8.924871], rel=1e-5)
        assert u_rrho_ref == pytest.approx([2490.9712, 2526.8772, 2668.4602], rel=1e-5)
        assert s_truhlar_ref == pytest.approx([14.452857, 14.452857, 8.924871], rel=1e-5)
        assert u_truhlar_ref == pytest.approx(u_rrho_ref, rel=1e-10)
        assert s_grimme_ref == pytest.approx([15.138090, 13.198461, 8.933001], rel=1e-5)
        assert u_grimme_ref == pytest.approx([1313.0953, 1883.1776, 2584.4024], rel=1e-5)

        # Frequency scaling applies before Truhlar clamping and Grimme damping.
        s_truhlar_scaled, _ = vibrational_entropy(
            np.array([150.0]),
            _TEMPERATURE,
            method="truhlar",
            freq_cutoff=100.0,
            freq_scale_factor=0.5,
        )
        assert s_truhlar_scaled == pytest.approx(14.452857, rel=1e-5)

        grimme_scaled_kw = {"method": "grimme", "freq_cutoff": 100.0, "freq_scale_factor": 0.5}
        gs_scaled, _ = vibrational_entropy(np.array([200.0]), _TEMPERATURE, **grimme_scaled_kw)
        ge_scaled, _ = vibrational_energy(np.array([200.0]), _TEMPERATURE, **grimme_scaled_kw)
        assert gs_scaled == pytest.approx(13.198461, rel=1e-5)
        assert ge_scaled == pytest.approx(1883.1776, rel=1e-5)

        # Exact damping boundary w(cutoff) == 0.5 and Grimme asymptotics (nu -> 0, nu -> inf).
        damp = calculate_damping_function(np.array([50.0, 100.0, 500.0, 1000.0]), 100.0)
        assert damp[1] == pytest.approx(0.5)
        assert damp[3] > damp[2] > damp[1] > damp[0]
        assert np.all(damp >= 0.0)
        assert np.all(damp <= 1.0)

        s_grimme_low, _ = vibrational_entropy(
            np.array([1.0]), _TEMPERATURE, method="grimme", freq_cutoff=100.0
        )
        s_free_low = float(calculate_free_rotor_entropy(np.array([1.0]), _TEMPERATURE)[0])
        assert s_grimme_low == pytest.approx(s_free_low, rel=1e-6)

        s_grimme_high, _ = vibrational_entropy(
            np.array([2000.0]), _TEMPERATURE, method="grimme", freq_cutoff=100.0
        )
        s_rrho_high, _ = vibrational_entropy(np.array([2000.0]), _TEMPERATURE, method="rrho")
        assert s_grimme_high == pytest.approx(s_rrho_high, rel=1e-3)

    def test_quasiharmonic_functions_handle_nonpositive_frequencies_cleanly(self):
        mixed = np.array([-200.0, -0.5, 0.0, 50.0, 1000.0])
        positive = np.array([50.0, 1000.0])

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            s_rrho_tot, s_rrho = vibrational_entropy(mixed, _TEMPERATURE, method="rrho")
            e_rrho_tot, e_rrho = vibrational_energy(mixed, _TEMPERATURE, method="rrho")
            s_free = calculate_free_rotor_entropy(mixed, _TEMPERATURE)
            s_qrrho = calculate_qRRHO_entropy(mixed, _TEMPERATURE, freq_cutoff=100.0)
            s_qrrho_zero = calculate_qRRHO_entropy(mixed, _TEMPERATURE, freq_cutoff=0.0)

        for arr in (s_free, s_qrrho, s_qrrho_zero):
            assert np.all(np.isfinite(arr))
            np.testing.assert_array_equal(arr[:3], np.zeros(3))

        s_pos_tot, s_pos = vibrational_entropy(positive, _TEMPERATURE, method="rrho")
        e_pos_tot, e_pos = vibrational_energy(positive, _TEMPERATURE, method="rrho")
        assert s_rrho_tot == pytest.approx(s_pos_tot)
        assert e_rrho_tot == pytest.approx(e_pos_tot)
        np.testing.assert_allclose(s_rrho, s_pos)
        np.testing.assert_allclose(e_rrho, e_pos)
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
        # Independent Sackur-Tetrode thermodynamic scaling derivatives:
        # dS/d(ln V)_T = R, dS/d(ln m)_{T,V} = 1.5 R, dS/d(ln T)_P = 2.5 R.
        conc = ideal_gas_concentration(_TEMPERATURE)
        s_base = calculate_translational_entropy(18.0, _TEMPERATURE, conc)
        s_double_vol = calculate_translational_entropy(18.0, _TEMPERATURE, conc / 2.0)
        assert (s_double_vol - s_base) / math.log(2.0) == pytest.approx(GAS_CONSTANT, rel=1e-5)

        s_double_mass = calculate_translational_entropy(36.0, _TEMPERATURE, conc)
        assert (s_double_mass - s_base) / math.log(2.0) == pytest.approx(
            1.5 * GAS_CONSTANT, rel=1e-5
        )

        s_double_temp_const_p = calculate_translational_entropy(
            18.0, 2.0 * _TEMPERATURE, ideal_gas_concentration(2.0 * _TEMPERATURE)
        )
        assert (s_double_temp_const_p - s_base) / math.log(2.0) == pytest.approx(
            2.5 * GAS_CONSTANT, rel=1e-5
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

        # Both sides of the 1e-8 K ROTATIONAL_TEMPERATURE_FLOOR boundary.
        assert float(ROTATIONAL_TEMPERATURE_FLOOR) == pytest.approx(1e-8)
        below_floor = 0.5 * ROTATIONAL_TEMPERATURE_FLOOR
        above_floor = 2.0 * ROTATIONAL_TEMPERATURE_FLOOR
        with pytest.raises(ValueError, match="3 positive rotational temperatures"):
            calculate_rotational_entropy(
                [below_floor, 5.0, 5.0], temperature=298.15, symmetry_number=1, linear=False
            )
        s_above = calculate_rotational_entropy(
            [above_floor, 5.0, 5.0], temperature=298.15, symmetry_number=1, linear=False
        )
        assert math.isfinite(s_above)
        assert s_above > 0.0
        assert calculate_rotational_entropy(
            [below_floor, 5.0, 5.0], temperature=298.15, symmetry_number=1, linear=True
        ) == pytest.approx(GAS_CONSTANT * (math.log(298.15 / 5.0) + 1.0), rel=1e-5)

        atom = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        atom.set_masses([0.0])
        for kw in ({}, {"include_rotation": False}):
            with pytest.raises(ValueError, match="positive total mass"):
                ThermodynamicProperties(np.array([]), atom, **kw)

        tp_ghz = ThermodynamicProperties(
            np.array([]), _h2(), rotational_constants_ghz=np.array([100.0]), linear=True
        )
        wavenumber = 100.0 * 1e9 / SPEED_OF_LIGHT
        assert tp_ghz.rotational_temperatures[0] == pytest.approx(
            PLANCK_CONSTANT * SPEED_OF_LIGHT * wavenumber / BOLTZMANN_CONSTANT
        )


class TestSolvation:
    def test_get_free_space_and_default_concentration(self, water_c2v):
        expected_free_space = {
            "none": 1000.0,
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

        def _conc(**kw: object) -> float:
            return ThermodynamicProperties(
                np.array([]), water_c2v, temperature=_TEMPERATURE, symmetry_number=2, **kw
            ).concentration

        assert _conc(solvent="none") == pytest.approx(
            ideal_gas_concentration(_TEMPERATURE, 101325.0)
        )
        assert _conc(solvent="none", pressure=1.0e6) == pytest.approx(
            ideal_gas_concentration(_TEMPERATURE, 1.0e6)
        )
        assert _conc(solvent="none", concentration=1.0, pressure=1.0e6) == pytest.approx(1.0)
        assert _conc(solvent="H2O", pressure=1.0e6) == pytest.approx(1.0)


def test_include_rotation_false_classifies_linear_and_zeros_rotational_terms():
    co2 = Atoms("CO2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.16], [0.0, 0.0, 1.16]])
    tp = ThermodynamicProperties(
        np.array([]), co2, rotational_temperatures=np.array([1.0]), include_rotation=False
    )
    res = tp.calculate_complete_thermodynamics(energy=0.0)
    assert tp.linear is True
    assert res["enthalpy_rot"] == 0.0
    assert res["entropy_rot"] == 0.0


def test_harmonic_heat_capacity_factor_small_x_limit():
    assert harmonic_heat_capacity_factor(np.array([1e-200]))[0] == pytest.approx(1.0)


def _thermo_dict(
    freqs: np.ndarray, atoms: Atoms, *, energy: float | None = 0.0, **kw: object
) -> dict:
    kw.setdefault("temperature", _TEMPERATURE)
    return ThermodynamicProperties(freqs, atoms, **kw).calculate_complete_thermodynamics(
        energy=energy
    )


class TestCompleteThermodynamics:
    def test_h2_rotational_temperature_and_thermochemistry(self):
        atoms = _h2()
        theta = _h2_rotational_temperature(atoms)
        assert rotational_temperatures_from_atoms(atoms, linear=True)[0] == pytest.approx(theta)

        frequencies = np.array([4401.0])
        results = _thermo_dict(frequencies, atoms, symmetry_number=2, linear=True)

        assert results["enthalpy_trans"] == pytest.approx(
            2.5 * GAS_CONSTANT * _TEMPERATURE * J_PER_MOL_TO_EV
        )
        assert results["enthalpy_rot"] == pytest.approx(
            GAS_CONSTANT * _TEMPERATURE * J_PER_MOL_TO_EV
        )
        expected_s_rot = GAS_CONSTANT * (math.log((_TEMPERATURE / theta) / 2.0) + 1.0)
        assert results["entropy_rot"] == pytest.approx(expected_s_rot * J_PER_MOL_TO_EV)
        assert results["enthalpy_total"] == pytest.approx(
            results["enthalpy_trans"]
            + results["enthalpy_rot"]
            + results["zpe"]
            + results["enthalpy_vib"],
            rel=1e-12,
        )
        assert results["entropy_total"] == pytest.approx(
            results["entropy_trans"]
            + results["entropy_rot"]
            + results["entropy_vib"]
            + results["entropy_elec"],
            rel=1e-12,
        )
        assert results["gibbs_free_energy"] == pytest.approx(
            results["enthalpy_total"] - _TEMPERATURE * results["entropy_total"], rel=1e-12
        )
        # NIST-JANAF 1-bar standard molar entropy of H2 at 298.15 K is 130.680 J/(mol·K)
        # (classical high-T rigid rotor differs by ~0.37 J/(mol·K) due to Theta_rot ~ 88 K).
        res_1bar = _thermo_dict(frequencies, atoms, pressure=1.0e5, symmetry_number=2, linear=True)
        assert res_1bar["entropy_total"] / J_PER_MOL_TO_EV == pytest.approx(130.680, abs=0.5)

    def test_symmetry_number_changes_free_energy_by_rt_log_sigma(self, water_c2v):
        frequencies = np.array([1595.0, 3657.0, 3756.0])
        g1 = _thermo_dict(frequencies, water_c2v, symmetry_number=1, method="rrho", linear=False)[
            "gibbs_free_energy"
        ]
        g2 = _thermo_dict(frequencies, water_c2v, symmetry_number=2, method="rrho", linear=False)[
            "gibbs_free_energy"
        ]
        assert g2 - g1 == pytest.approx(
            GAS_CONSTANT * _TEMPERATURE * math.log(2.0) * J_PER_MOL_TO_EV, rel=1e-5
        )

    def test_pressure_changes_gas_phase_free_energy(self, water_c2v):
        frequencies = np.array([1595.0, 3657.0, 3756.0])
        low = _thermo_dict(frequencies, water_c2v, symmetry_number=2, pressure=101325.0)
        high = _thermo_dict(frequencies, water_c2v, symmetry_number=2, pressure=1013250.0)
        delta = GAS_CONSTANT * _TEMPERATURE * math.log(10.0) * J_PER_MOL_TO_EV
        assert high["concentration"] == pytest.approx(10.0 * low["concentration"])
        assert high["gibbs_free_energy"] - low["gibbs_free_energy"] == pytest.approx(delta)

        assert _thermo_dict(
            frequencies, water_c2v, symmetry_number=2, pressure=1013250.0, concentration=1.0
        )["gibbs_free_energy"] == pytest.approx(
            _thermo_dict(
                frequencies, water_c2v, symmetry_number=2, pressure=101325.0, concentration=1.0
            )["gibbs_free_energy"]
        )
        sol_low = _thermo_dict(
            frequencies, water_c2v, symmetry_number=2, solvent="H2O", pressure=101325.0
        )
        sol_high = _thermo_dict(
            frequencies, water_c2v, symmetry_number=2, solvent="H2O", pressure=1.0e6
        )
        assert sol_low["concentration"] == pytest.approx(1.0)
        assert sol_high["gibbs_free_energy"] == pytest.approx(sol_low["gibbs_free_energy"])

    def test_imaginary_modes_are_excluded_and_scale_factor_scales_zpe(self, water_c2v):
        real = np.array([1000.0])
        with_imaginary = np.array([1000.0, -200.0, 0.0, 0.0 + 250.0j])
        baseline = ThermodynamicProperties(real, water_c2v, symmetry_number=1)
        contaminated = ThermodynamicProperties(with_imaginary, water_c2v, symmetry_number=1)
        assert contaminated.calculate_zero_point_energy() == pytest.approx(
            baseline.calculate_zero_point_energy()
        )
        s_cont, _ = vibrational_entropy(contaminated.frequencies, contaminated.temperature)
        s_base, _ = vibrational_entropy(baseline.frequencies, baseline.temperature)
        assert s_cont == pytest.approx(s_base)
        assert contaminated.heat_capacity_vibrational() == pytest.approx(
            baseline.heat_capacity_vibrational()
        )

        scaled = ThermodynamicProperties(real, water_c2v, symmetry_number=1, freq_scale_factor=0.96)
        unscaled_ref = ThermodynamicProperties(
            np.array([960.0]), water_c2v, symmetry_number=1, freq_scale_factor=1.0
        )
        assert scaled.calculate_zero_point_energy() == pytest.approx(
            0.96 * baseline.calculate_zero_point_energy()
        )
        s_scaled, _ = vibrational_entropy(
            scaled.frequencies, scaled.temperature, freq_scale_factor=scaled.freq_scale_factor
        )
        s_ref, _ = vibrational_entropy(unscaled_ref.frequencies, unscaled_ref.temperature)
        assert s_scaled == pytest.approx(s_ref, rel=1e-12)
        assert scaled.heat_capacity_vibrational() == pytest.approx(
            unscaled_ref.heat_capacity_vibrational(), rel=1e-12
        )

    def test_vibrational_breakdown_reconstructs_enthalpy(self, water_c2v):
        frequencies = np.array([50.0, 100.0, 500.0, 1000.0, 1650.0, 3650.0])
        for method in ("rrho", "truhlar", "grimme"):
            thermo = ThermodynamicProperties(
                frequencies,
                water_c2v,
                temperature=_TEMPERATURE,
                method=method,
                symmetry_number=1,
            )
            results = thermo.calculate_complete_thermodynamics(energy=0.0)
            u_vib, _ = vibrational_energy(frequencies, _TEMPERATURE, method=method)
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
        # NIST-JANAF 1-bar standard molar entropies S° (J/(mol·K)) at 298.15 K
        ar = Atoms("Ar", positions=[[0.0, 0.0, 0.0]])
        co2 = Atoms("CO2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, -1.162], [0.0, 0.0, 1.162]])
        c = 1.087 / math.sqrt(3.0)
        ch4 = Atoms("CH4", positions=[[0, 0, 0], [c, c, c], [c, -c, -c], [-c, c, -c], [-c, -c, c]])
        cases = [
            (ar, np.array([]), 1, False, 154.845, 0.01),
            (co2, np.array([667.4, 667.4, 1333.0, 2349.2]), 2, True, 213.79, 0.05),
            (
                ch4,
                np.array([1306.0] * 3 + [1534.0] * 2 + [2917.0] + [3019.0] * 3),
                12,
                False,
                186.25,
                0.15,
            ),
            (_experimental_h2o(), np.array([1594.7, 3657.1, 3755.9]), 2, False, 188.84, 0.25),
        ]
        for atoms, freqs, sigma, is_linear, lit_s_j_mol_k, tol in cases:
            res = _thermo_dict(
                freqs,
                atoms,
                temperature=298.15,
                pressure=1.0e5,
                symmetry_number=sigma,
                linear=is_linear,
            )
            assert res["entropy_total"] / J_PER_MOL_TO_EV == pytest.approx(lit_s_j_mol_k, abs=tol)

        # linear=False on a 2-axis linear geometry names the 1e-4 amu·Å² tolerance.
        with pytest.raises(ValueError, match=r"(?:1e-0?4|0\.0001) amu·Å²"):
            _thermo_dict(
                np.array([667.4, 667.4, 1333.0, 2349.2]),
                co2,
                temperature=298.15,
                symmetry_number=2,
                linear=False,
            )

    def test_heat_capacity_monoatomic_and_frequency_report_fields(self, water_c2v):
        # Independent reference at 1000 cm^-1, 298.15 K: x = hc*nu/(kT) = 4.82560, Cv = 1.57826 J/(mol·K)
        thermo_cv = ThermodynamicProperties(
            np.array([1000.0]), water_c2v, temperature=_TEMPERATURE, symmetry_number=1
        )
        assert thermo_cv.heat_capacity_vibrational() / J_PER_MOL_TO_EV == pytest.approx(
            1.57826, rel=1e-4
        )
        assert vibrational_heat_capacity(np.array([1000.0]), _TEMPERATURE)[0] == pytest.approx(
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
        # fmt: off
        required_keys = (
            "method", "freq_cutoff", "freq_scale_factor", "energy", "enthalpy_trans",
            "enthalpy_rot", "enthalpy_vib", "entropy_trans", "entropy_rot", "entropy_vib",
            "entropy_elec", "gibbs_free_energy", "free_energy_correction", "contributions",
        )
        # fmt: on
        assert all(key in rrho_rep for key in required_keys)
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
        assert no_tr["method"] == "grimme"
        assert no_tr["freq_cutoff"] == pytest.approx(75.0)
        assert read_free_energy_correction(None) is None
        assert read_free_energy_correction(
            {"thermodynamic_properties": {"free_energy_correction": 0.25}}
        ) == pytest.approx(0.25)

    def test_missing_or_non_callable_energy_raises(self, water_c2v):
        atoms = water_c2v.copy()
        thermo = ThermodynamicProperties(
            np.array([1000.0]), atoms, temperature=_TEMPERATURE, symmetry_number=1
        )
        atoms.calc = None
        with pytest.raises(ValueError, match="Electronic energy is required"):
            thermo.calculate_complete_thermodynamics(energy=None)

        atoms.calc = SimpleNamespace(get_potential_energy=123)
        with pytest.raises(ValueError, match="does not provide an electronic energy"):
            thermo.calculate_complete_thermodynamics(energy=None)

    def test_complete_thermodynamics_reads_equilibrium_energy_on_fresh_and_reused_calc(
        self, water_c2v
    ):
        """Regression: must pass self.atoms to get_potential_energy() (not stale/no-atoms)."""
        atoms, calc = water_c2v.copy(), EMT()
        atoms.calc = calc
        thermo = ThermodynamicProperties(
            np.array([1595.0, 3657.0, 3756.0]), atoms, temperature=_TEMPERATURE, symmetry_number=2
        )
        res_fresh = thermo.calculate_complete_thermodynamics(energy=None)
        expected_e = float(atoms.get_potential_energy())
        assert res_fresh["energy"] == pytest.approx(expected_e)

        displaced = atoms.copy()
        displaced.positions[0, 0] += 0.3
        displaced.calc = calc
        assert float(displaced.get_potential_energy()) != pytest.approx(expected_e)
        assert thermo.calculate_complete_thermodynamics(energy=None)["energy"] == pytest.approx(
            expected_e
        )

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
    def test_positive_physical_parameter_validation(self, water_c2v, kwargs, match):
        with pytest.raises(ValueError, match=match):
            ThermodynamicProperties(np.array([1000.0]), water_c2v, **kwargs)

    def test_helper_parameter_validation_and_qrrho_edge_cases(self):
        freqs = np.array([1000.0])
        # fmt: off
        cases = (
            (vibrational_entropy, (freqs, _TEMPERATURE), {"average_moment_of_inertia": 0.0}, "average_moment_of_inertia"),
            (calculate_free_rotor_entropy, (freqs, _TEMPERATURE), {"average_moment_of_inertia": -1.0}, "average_moment_of_inertia"),
            (calculate_translational_energy, (0.0,), {}, "temperature"),
            (calculate_translational_entropy, (18.0, _TEMPERATURE), {"concentration": 0.0}, "concentration"),
            (calculate_rotational_entropy, ([10.0], 0, _TEMPERATURE), {"linear": True}, "symmetry_number"),
        )
        # fmt: on
        for fn, args, kw, match in cases:
            with pytest.raises(ValueError, match=match):
                fn(*args, **kw)

        assert calculate_qRRHO_entropy(np.array([]), _TEMPERATURE, 100.0).size == 0
        assert calculate_qRRHO_entropy(freqs, _TEMPERATURE, 0.0) == pytest.approx(
            vibrational_entropy(freqs, _TEMPERATURE, method="rrho")[1]
        )

    def test_audit_phase2_thermochemistry_regressions(self, water_c2v):
        for bad in (float("inf"), float("nan")):
            with pytest.raises(ValueError, match="finite"):
                filter_positive_frequencies(np.array([100.0, bad]))
        for bad_freq in (float("nan"), float("-inf")):
            with pytest.raises(ValueError, match="finite"):
                ThermodynamicProperties(np.array([1000.0, bad_freq]), water_c2v)
        with pytest.raises(ValueError, match="at most one"):
            ThermodynamicProperties(
                np.array([1000.0]),
                water_c2v,
                rotational_temperatures=np.array([10.0, 20.0, 30.0]),
                rotational_constants_ghz=np.array([100.0, 200.0, 300.0]),
            )

        freqs = np.array([1600.0, 3600.0, 3700.0])
        tp_gas = ThermodynamicProperties(
            freqs, water_c2v, temperature=_TEMPERATURE, symmetry_number=2, solvent="none"
        )
        gas = tp_gas.calculate_complete_thermodynamics(energy=-10.0)
        sol = ThermodynamicProperties(
            freqs, water_c2v, temperature=_TEMPERATURE, symmetry_number=2, solvent="H2O"
        ).calculate_complete_thermodynamics(energy=-10.0)
        assert tp_gas.calculate_complete_thermodynamics(energy=-1.0e6)[
            "free_energy_correction"
        ] == pytest.approx(gas["free_energy_correction"], abs=1e-10)
        for rep in (gas, sol):
            assert rep["enthalpy_total"] == pytest.approx(
                rep["energy"]
                + rep["zpe"]
                + rep["enthalpy_trans"]
                + rep["enthalpy_rot"]
                + rep["enthalpy_vib"],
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
    freqs = np.asarray(thermo_off["frequencies_cm_1"], dtype=np.float64)

    def _ref(**kw: object) -> dict:
        return ThermodynamicProperties(
            freqs, water, temperature=res_sym_off["temperature"], **kw
        ).calculate_complete_thermodynamics(energy=thermo_off["energy"])

    assert thermo_off["entropy_rot"] == pytest.approx(
        _ref(symmetry_number=2)["entropy_rot"], rel=1e-12
    )
    assert _ref(symmetry_number=1)["entropy_rot"] - thermo_off["entropy_rot"] == pytest.approx(
        GAS_CONSTANT * J_PER_MOL_TO_EV * float(np.log(2.0)), rel=1e-5
    )
    assert _ref(multiplicity=1)["entropy_elec"] == pytest.approx(0.0, abs=1e-15)

    water_spin0 = water.copy()
    water_spin0.info["spin"] = 0
    with pytest.raises(ValueError, match="Spin multiplicity must be >= 1"):
        Explorer(
            water_spin0, backend="mock", device="cpu", symmetry=False, verbose=0
        ).calculate_frequencies()


def test_ase_ideal_gas_crosscheck_and_audit_regressions(caplog):
    """Cross-check RRHO water against ASE IdealGasThermo plus free-volume, Grimme Cv, and audit regressions."""
    from ase import units as ase_units
    from ase.thermochemistry import IdealGasThermo

    water = _experimental_h2o()
    freqs_cm1 = np.array([1594.7, 3657.1, 3755.9])

    res_atm = ThermodynamicProperties(
        freqs_cm1, water, temperature=298.15, pressure=101_325.0, symmetry_number=2, method="rrho"
    ).calculate_complete_thermodynamics(energy=0.0)
    ase_ig = IdealGasThermo(
        vib_energies=freqs_cm1 * ase_units.invcm,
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
    u_plus, _ = vibrational_energy(low_freqs, t0 + dt, method="grimme")
    u_minus, _ = vibrational_energy(low_freqs, t0 - dt, method="grimme")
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
    assert not (fa_explicit & option_keys)
    assert (fa_explicit | option_keys) == tp_params


def test_near_linear_co2_no_rotational_entropy_cliff() -> None:
    """Near-linear CO2 bends (0..2 deg) stay smooth and finite without a classical entropy cliff."""
    freqs = np.array([667.4, 667.4, 1333.0, 2349.2])
    bl = 1.162
    expected_h_rot = GAS_CONSTANT * _TEMPERATURE * J_PER_MOL_TO_EV

    def _co2_at_bend(deg: float) -> Atoms:
        half = math.radians(deg) / 2.0
        return Atoms(
            "OCO",
            positions=[
                [0.0, bl * math.sin(half), -bl * math.cos(half)],
                [0.0, 0.0, 0.0],
                [0.0, bl * math.sin(half), bl * math.cos(half)],
            ],
        )

    s_linear = (
        ThermodynamicProperties(
            freqs, _co2_at_bend(0.0), temperature=_TEMPERATURE, symmetry_number=2
        ).calculate_complete_thermodynamics(energy=0.0)["entropy_rot"]
        / J_PER_MOL_TO_EV
    )
    assert math.isfinite(s_linear)
    assert s_linear == pytest.approx(54.7242, abs=0.01)

    for tol in (0.05, 1e-6):
        for deg in (0.0, 0.3, 0.5, 1.0, 2.0):
            tp = ThermodynamicProperties(
                freqs,
                _co2_at_bend(deg),
                temperature=_TEMPERATURE,
                symmetry_number=2,
                symmetry_tolerance=tol,
            )
            res = tp.calculate_complete_thermodynamics(energy=0.0)
            s_rot_j = res["entropy_rot"] / J_PER_MOL_TO_EV
            assert math.isfinite(s_rot_j)
            assert math.isfinite(res["enthalpy_rot"])
            assert s_rot_j == pytest.approx(s_linear, abs=0.05)
            assert res["enthalpy_rot"] == pytest.approx(expected_h_rot, rel=1e-4)
            if tol == 1e-6 and deg >= 1.0:
                assert tp.linear is False


def test_thermochemistry_symmetry_tolerance_and_noisy_methane() -> None:
    """Noisy CH4 gets Td under default 0.05 A tolerance; water tolerance changes S_rot by R ln 2."""
    c = 1.087 / math.sqrt(3.0)
    noisy_ch4 = Atoms(
        "CH4",
        positions=[
            [0.0, 0.0, 0.0],
            [c, c, c],
            [c, -c, -c],
            [-c, c, -c],
            [-c, -c, c],
        ],
    )
    rng = np.random.default_rng(42)
    noisy_ch4.positions += rng.normal(scale=1e-3, size=noisy_ch4.positions.shape)
    tp_ch4 = ThermodynamicProperties(np.array([1306.0]), noisy_ch4, temperature=_TEMPERATURE)
    assert tp_ch4.point_group == "Td"
    assert tp_ch4.symmetry_number == 12

    # Asymmetric 0.003 A perturbation breaks C2v (leaves coplanar Cs, sigma=1) at tight tolerance.
    perturbed_water = Atoms(
        "OHH",
        positions=[
            [0.0, 0.0, 0.1173],
            [0.001, 0.7602, -0.4692],
            [-0.001, -0.7572, -0.4692],
        ],
    )
    freqs = np.array([1595.0, 3657.0, 3756.0])
    tp_tight = ThermodynamicProperties(
        freqs, perturbed_water, temperature=_TEMPERATURE, symmetry_tolerance=1e-5
    )
    tp_loose = ThermodynamicProperties(
        freqs, perturbed_water, temperature=_TEMPERATURE, symmetry_tolerance=1e-2
    )
    assert tp_tight.point_group == "Cs"
    assert tp_tight.symmetry_number == 1
    assert tp_loose.point_group == "C2v"
    assert tp_loose.symmetry_number == 2

    res_tight = tp_tight.calculate_complete_thermodynamics(energy=0.0)
    res_loose = tp_loose.calculate_complete_thermodynamics(energy=0.0)
    assert res_tight["entropy_rot"] - res_loose["entropy_rot"] == pytest.approx(
        GAS_CONSTANT * math.log(2.0) * J_PER_MOL_TO_EV, rel=1e-5
    )
