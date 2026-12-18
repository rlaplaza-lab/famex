from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator

from famex.potentials import MockCalculator
from famex.potentials.base_potential import BasePotential
from famex.potentials.pet_potential import PETPotential
from famex.potentials.so3lr_potential import SO3LRPotential


class TestBasePotential:
    """Test BasePotential class."""

    def test_init_implemented_properties_from_kwargs(self):
        """Test initialization with implemented_properties from kwargs when not hasattr (line 83)."""
        potential = BasePotential(implemented_properties=["energy", "forces"])
        assert potential.implemented_properties == ["energy", "forces"]

    def test_calculate_with_none_atoms(self):
        """Test calculate() method with atoms=None (lines 102-105)."""
        potential = BasePotential()
        # Should not raise error
        potential.calculate(atoms=None)
        assert potential.atoms is None

    def test_calculate_with_none_properties(self):
        """Test calculate() method with properties=None."""
        potential = BasePotential(implemented_properties=["energy"])
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        potential.calculate(atoms=atoms, properties=None)
        # Should use implemented_properties
        assert potential.atoms == atoms

    def test_ensure_loaded_with_load_calculator(self):
        """Test ensure_loaded() with _load_calculator method (lines 148-151)."""
        potential = BasePotential()
        # Create a mock potential with _load_calculator
        potential._calc = None
        call_count = 0

        def mock_load():
            nonlocal call_count
            call_count += 1
            potential._calc = "mock_calculator"

        potential._load_calculator = mock_load
        result = potential.ensure_loaded()
        assert result == "mock_calculator"
        assert call_count == 1

    def test_ensure_loaded_without_load_calculator(self):
        """BasePotential._load_calculator must be overridden by subclasses."""
        potential = BasePotential()
        potential._calc = None
        with pytest.raises(NotImplementedError, match="_load_calculator"):
            potential.ensure_loaded()

    def test_ensure_loaded_already_loaded(self):
        """Test ensure_loaded() when calculator is already loaded."""
        potential = BasePotential()
        potential._calc = "existing_calculator"
        result = potential.ensure_loaded()
        assert result == "existing_calculator"


class TestPotentialsInitBasic:
    def test_base_potential_export(self):
        from famex.potentials import BasePotential as ExportedBase

        assert ExportedBase is BasePotential

    def test_mock_calculator_export(self):
        from famex.potentials import MockCalculator as ExportedMock

        assert ExportedMock is MockCalculator
        assert issubclass(MockCalculator, Calculator)

    @pytest.mark.parametrize(
        "factory_name",
        [
            "get_uma_calculator",
            "get_so3lr_calculator",
            "get_aimnet2_calculator",
            "get_mace_calculator",
            "get_orb_calculator",
            "get_pet_calculator",
            "get_tblite_calculator",
            "get_pyscf_calculator",
        ],
    )
    def test_calculator_factory_functions_exist(self, factory_name):
        module = __import__("famex.potentials", fromlist=[factory_name])
        factory_func = getattr(module, factory_name)
        assert callable(factory_func)

    @pytest.mark.parametrize(
        "backend",
        ["definitely_unavailable_backend_xyz", "unknown_backend_not_in_mapping"],
    )
    def test_get_calculator_generic_with_invalid_backend(self, backend):
        from famex.potentials import _get_calculator_generic

        with pytest.raises(ImportError):
            _get_calculator_generic(backend)

    def test_get_calculator_generic_non_callable_keeps_diagnostic(self, monkeypatch):
        import famex.backends.registry as registry_mod
        import famex.potentials as potentials_mod
        from famex.backends.constants import BACKEND_MOCK
        from famex.potentials import _get_calculator_generic

        monkeypatch.setitem(
            registry_mod.BACKEND_CLASSES,
            BACKEND_MOCK,
            ("famex.potentials.mock_potential", "NOT_A_REAL_EXPORT"),
        )
        monkeypatch.setattr(potentials_mod, "is_backend_available", lambda _backend: True)

        class _Module:
            NOT_A_REAL_EXPORT = 123

        monkeypatch.setattr(
            registry_mod.importlib,
            "import_module",
            lambda _name: _Module(),
        )

        with pytest.raises(TypeError, match="Expected callable"):
            _get_calculator_generic(BACKEND_MOCK)


class TestPETPotentialParsing:
    @pytest.mark.parametrize(
        ("model_name", "expected_model", "expected_version"),
        [
            (None, "pet-mad-s", "latest"),
            ("pet-mad-s", "pet-mad-s", "latest"),
            ("pet-mad-s@1.5.0", "pet-mad-s", "1.5.0"),
            ("pet-oam-xl@1.0.0", "pet-oam-xl", "1.0.0"),
        ],
    )
    def test_parse_pet_model_name(self, model_name, expected_model, expected_version):
        from famex.potentials.pet_potential import parse_pet_model_name

        model, version = parse_pet_model_name(model_name)
        assert model == expected_model
        assert version == expected_version

    def test_pet_potential_parses_version_suffix(self):
        from famex.potentials.pet_potential import PETPotential

        potential = PETPotential(model_name="pet-mad-s@1.5.0")
        assert potential.pet_model == "pet-mad-s"
        assert potential.pet_version == "1.5.0"

    def test_pet_load_calculator_uses_model_and_version(self):
        import sys
        from unittest.mock import MagicMock

        from famex.potentials.pet_potential import PETPotential

        mock_upet_calc = MagicMock()
        mock_calculator_module = MagicMock()
        mock_calculator_module.UPETCalculator = mock_upet_calc
        mock_upet_module = MagicMock()
        mock_upet_module.ase = mock_calculator_module

        with (
            patch("famex.potentials.pet_potential.deps") as mock_deps,
            patch.dict(sys.modules, {"upet": mock_upet_module, "upet.ase": mock_calculator_module}),
        ):
            mock_deps.has.return_value = True
            potential = PETPotential(model_name="pet-mad-s@1.5.0", device="cpu")
            potential._load_calculator()

        mock_upet_calc.assert_called_once_with(
            model="pet-mad-s",
            version="1.5.0",
            device="cpu",
        )

    def test_pet_load_calculator_uses_checkpoint_path(self):
        import sys
        from unittest.mock import MagicMock

        from famex.potentials.pet_potential import PETPotential

        mock_upet_calc = MagicMock()
        mock_calculator_module = MagicMock()
        mock_calculator_module.UPETCalculator = mock_upet_calc
        mock_upet_module = MagicMock()
        mock_upet_module.calculator = mock_calculator_module

        with (
            patch("famex.potentials.pet_potential.deps") as mock_deps,
            patch.dict(
                sys.modules,
                {
                    "upet": mock_upet_module,
                    "upet.ase": None,
                    "upet.calculator": mock_calculator_module,
                },
            ),
        ):
            mock_deps.has.return_value = True
            potential = PETPotential(model_path="/path/to/model.ckpt", device="cpu")
            potential._load_calculator()

        mock_upet_calc.assert_called_once_with(
            checkpoint_path="/path/to/model.ckpt",
            device="cpu",
        )

    def test_pet_model_name_path_sets_model_path(self, tmp_path):
        from famex.potentials.pet_potential import PETPotential

        ckpt = tmp_path / "pet-omol-s-v1.0.0.ckpt"
        ckpt.write_text("placeholder")
        potential = PETPotential(model_name=str(ckpt), device="cpu")
        assert potential.model_path == str(ckpt)


class TestOrbPotentialLoaders:
    def test_resolve_orb_loader_known_alias(self):
        from types import SimpleNamespace

        from famex.potentials.orb_potential import _resolve_orb_loader

        sentinel = object()
        pretrained = SimpleNamespace(orb_v3_conservative_omol=sentinel)
        loader, name = _resolve_orb_loader(pretrained, "omol")
        assert loader is sentinel
        assert name == "omol"

    def test_resolve_orb_loader_orbmol_v2_missing_raises(self):
        from types import SimpleNamespace

        from famex.potentials.orb_potential import _resolve_orb_loader

        pretrained = SimpleNamespace(orb_v3_conservative_omol=object())
        with pytest.raises(ImportError, match="orb-models>=0.7.0"):
            _resolve_orb_loader(pretrained, "orbmol-v2")

    def test_resolve_orb_loader_unknown_raises_value_error(self):
        from types import SimpleNamespace

        from famex.potentials.orb_potential import _resolve_orb_loader

        sentinel = object()
        pretrained = SimpleNamespace(orb_v3_conservative_omol=sentinel)
        with pytest.raises(ValueError, match="Unknown Orb model"):
            _resolve_orb_loader(pretrained, "not-a-real-model")


class TestGetForcesNoRecursion:
    @pytest.mark.parametrize("backend_name", ["pet", "uma"])
    def test_get_forces_delegates_to_backend_once(self, backend_name):
        if backend_name == "pet":
            potential_cls = PETPotential
        else:
            # uma_potential imports torch at module scope; keep collection torch-free.
            pytest.importorskip("torch")
            from famex.potentials.uma_potential import UMAPotential

            potential_cls = UMAPotential

        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        expected = np.zeros((2, 3))
        backend = MagicMock()
        backend.get_forces.return_value = expected

        potential = potential_cls(device="cpu")
        potential._calc = backend

        np.testing.assert_array_equal(potential.get_forces(atoms), expected)
        backend.get_forces.assert_called_once()

        backend.get_forces.return_value = None
        with pytest.raises(RuntimeError, match="did not return forces"):
            potential.get_forces(atoms)


class TestHessianPropertyAdvertising:
    def test_pet_and_so3lr_advertise_hessian(self):
        assert "hessian" in PETPotential.implemented_properties
        assert "hessian" in SO3LRPotential.implemented_properties

    def test_tblite_does_not_advertise_analytical_hessian(self):
        from famex.potentials.tblite_potential import TBLitePotential

        assert "hessian" not in TBLitePotential.implemented_properties
        assert "energies" not in TBLitePotential.implemented_properties
        assert not hasattr(TBLitePotential, "get_hessian")


class TestTBLiteChargeMultiplicity:
    def test_factory_mult_propagates_to_tblite(self):
        import sys
        from unittest.mock import MagicMock

        from famex.backends.registry import create_calculator
        from famex.potentials.tblite_potential import TBLitePotential

        mock_tblite_cls = MagicMock()
        mock_ase_module = MagicMock()
        mock_ase_module.TBLite = mock_tblite_cls
        mock_tblite_module = MagicMock()
        mock_tblite_module.ase = mock_ase_module

        with (
            patch("famex.potentials.tblite_potential.deps") as mock_deps,
            patch.dict(
                sys.modules,
                {"tblite": mock_tblite_module, "tblite.ase": mock_ase_module},
            ),
        ):
            mock_deps.has.return_value = True
            calc = create_calculator(
                backend="tblite",
                model_name="GFN2-xTB",
                model_path=None,
                device="cpu",
                default_charge=0,
                default_spin=1,
                charge=-1,
                mult=2,
                use_cache=False,
                verbose=0,
            )
            assert isinstance(calc, TBLitePotential)
            assert calc.charge == -1
            assert calc.mult == 2
            calc._load_calculator()

        mock_tblite_cls.assert_called_once()
        kwargs = mock_tblite_cls.call_args.kwargs
        assert kwargs["charge"] == -1
        assert kwargs["multiplicity"] == 2

    def test_multiplicity_alias_and_atoms_info_fallback(self):
        from famex.potentials.tblite_potential import TBLitePotential

        pot = TBLitePotential(multiplicity=3, default_charge=0, default_spin=1)
        assert pot.mult == 3
        charge, mult = pot._resolve_charge_mult(None)
        assert charge == 0
        assert mult == 3

        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        atoms.info["charge"] = 1
        atoms.info["spin"] = 2
        pot_defaults = TBLitePotential()
        charge, mult = pot_defaults._resolve_charge_mult(atoms)
        assert charge == 1
        assert mult == 2

    def test_conflicting_mult_and_multiplicity_raises(self):
        from famex.potentials.tblite_potential import TBLitePotential

        with pytest.raises(ValueError, match="Conflicting spin values"):
            TBLitePotential(mult=2, multiplicity=3)

    def test_tblite_energy_forces_set_charge_mult_and_respect_allow_calculation(self):
        from famex.potentials.tblite_potential import TBLitePotential

        pot = TBLitePotential(charge=-1, mult=2)
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        mock_calc = MagicMock()
        mock_calc.get_potential_energy.return_value = -2.5
        mock_calc.get_forces.return_value = np.zeros((2, 3))
        pot._calc = mock_calc

        assert pot.get_potential_energy(atoms) == pytest.approx(-2.5)
        mock_calc.set.assert_called_with(charge=-1, multiplicity=2)

        assert pot.get_property("energy", atoms, allow_calculation=False) == pytest.approx(-2.5)
        other = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
        assert pot.get_property("energy", other, allow_calculation=False) is None
        assert pot.get_property("charges", atoms, allow_calculation=False) is None


class TestPotentialRegressionFixes:
    def test_load_backend_calculator_preserves_dependency_error_and_attribute_error(self):
        from famex.core.exceptions import DependencyError
        from famex.potentials._load_utils import load_backend_calculator

        with (
            pytest.raises(DependencyError, match="Missing dependency"),
            load_backend_calculator("uma", "uma-s-1p2", quiet=False),
        ):
            raise DependencyError("fairchem", "UMA", "pip install fairchem-core")

        # AttributeError must NOT be remapped to ValueError("invalid model configuration")
        with (
            pytest.raises(AttributeError, match="missing attr"),
            load_backend_calculator("uma", "uma-s-1p2", quiet=False),
        ):
            raise AttributeError("missing attr")

    def test_base_potential_clears_results_and_guards_stale_allow_calculation(self):
        atoms1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        atoms2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]])
        pot = BasePotential()
        pot.results = {"energy": -1.0, "stale": 42}
        pot.calculate(atoms1)
        assert pot.results == {}

        pot.results["energy"] = -1.0
        assert pot.get_property("energy", atoms1, allow_calculation=False) == -1.0
        assert pot.get_property("energy", atoms2, allow_calculation=False) is None
        # Mutating atoms1 in place invalidates cached results
        atoms1.positions[1, 0] += 0.5
        assert pot.get_property("energy", atoms1, allow_calculation=False) is None

    def test_orb_potential_preserves_atoms_info_unless_explicit(self):
        from famex.potentials.orb_potential import OrbPotential

        with patch("famex.potentials.orb_potential.deps") as mock_deps:
            mock_deps.require.return_value = MagicMock()
            pot = OrbPotential(default_charge=0, default_spin=1, device="cpu")
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms.info["charge"] = 2
        atoms.info["spin"] = 3
        pot.atoms = atoms
        pot._apply_charge_spin()
        assert atoms.info["charge"] == 2
        assert atoms.info["spin"] == 3

        with patch("famex.potentials.orb_potential.deps") as mock_deps:
            mock_deps.require.return_value = MagicMock()
            pot_explicit = OrbPotential(charge=-1, mult=2, device="cpu")
        pot_explicit.atoms = atoms
        pot_explicit._apply_charge_spin()
        assert atoms.info["charge"] == -1
        assert atoms.info["spin"] == 2

    def test_mace_model_parsing_ensemble_guard_and_get_forces_e3nn(self):
        from famex.potentials.mace_potential import MACEPotential, parse_mace_model_name

        assert parse_mace_model_name("mace-mp-0") == ("mp", "medium")
        assert parse_mace_model_name("mace-mp-small") == ("mp", "small")
        assert parse_mace_model_name("mace-off23") == ("off", "medium")
        assert parse_mace_model_name("mace-off23-large") == ("off", "large")
        assert parse_mace_model_name("mace-omol-0") == ("omol", None)
        with pytest.raises(ValueError, match="Unknown MACE model"):
            parse_mace_model_name("not-a-valid-mace-model")

        pot = MACEPotential(model_name="mace-omol-0", device="cpu")
        pot._calc = MagicMock()
        pot._calc.models = [MagicMock(), MagicMock()]
        assert pot._torchsim_batch_allowed() is False
        assert pot.get_torchsim_model() is None

        pot._calc.get_forces.side_effect = RuntimeError("e3nn _compiled_main mismatch")
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        with pytest.raises(ImportError, match="MACE compatibility issue"):
            pot.get_forces(atoms)

    def test_pet_rejects_unsafe_paths_and_invalid_model_split(self):
        from famex.utils.path_security import PathSecurityError

        with pytest.raises(PathSecurityError):
            PETPotential(model_path="../evil.ckpt", device="cpu")
        with pytest.raises(PathSecurityError):
            PETPotential(model_name="../evil.ckpt", device="cpu")

        pot = PETPotential(model_name="petmodelnodash", device="cpu")
        import sys

        mock_upet_models = MagicMock()
        with (
            patch.dict(sys.modules, {"upet._models": mock_upet_models}),
            pytest.raises(ValueError, match="Cannot infer PET model family"),
        ):
            pot._load_exported_atomistic_model()

    def test_so3lr_calculate_none_atoms_and_charge_spin(self):
        pot = SO3LRPotential(device="cpu", charge=-1, mult=2)
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        pot.atoms = atoms
        mock_calc = MagicMock()
        mock_calc.results = {"energy": -3.0, "forces": np.zeros((2, 3))}
        pot._calc = mock_calc

        pot.calculate(atoms=None, properties=None)
        assert atoms.info["charge"] == -1
        assert atoms.info["spin"] == 2
        assert pot.results["energy"] == -3.0

    def test_mock_calculator_calls_super_calculate(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        calc = MockCalculator()
        calc.calculate(atoms)
        assert calc.atoms is not None
        assert len(calc.atoms) == 2
        assert "energy" in calc.results
        assert "forces" in calc.results

    def test_record_results_clears_stale_properties_on_geometry_change(self):
        atoms1 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        atoms2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.20, 0.0, 0.0]])

        pot = BasePotential()
        backend = MagicMock()
        backend.get_potential_energy.return_value = -1.0
        backend.get_forces.return_value = np.zeros((2, 3))
        pot._calc = backend

        assert pot.get_potential_energy(atoms1) == pytest.approx(-1.0)
        assert pot.get_property("energy", atoms1, allow_calculation=False) == pytest.approx(-1.0)

        # Computing forces for a new geometry must clear stale energy from atoms1.
        pot.get_forces(atoms2)
        assert pot.get_property("forces", atoms2, allow_calculation=False) is not None
        assert pot.get_property("energy", atoms2, allow_calculation=False) is None

        # Computing energy for the same atoms2 keeps forces alongside energy.
        pot.get_potential_energy(atoms2)
        assert pot.get_property("energy", atoms2, allow_calculation=False) == pytest.approx(-1.0)
        assert pot.get_property("forces", atoms2, allow_calculation=False) is not None

    def test_mace_charge_spin_propagation_and_deps_require(self):
        from famex.backends.constants import BACKEND_MACE
        from famex.core.exceptions import DependencyError
        from famex.potentials.mace_potential import MACEPotential

        pot = MACEPotential(device="cpu", charge=-1, mult=2, default_charge=0, default_spin=1)
        mock_calc = MagicMock()
        mock_calc.results = {"energy": -2.0, "forces": np.zeros((2, 3))}
        mock_calc.get_potential_energy.return_value = -2.0
        mock_calc.get_forces.return_value = np.zeros((2, 3))
        mock_calc.get_hessian.return_value = np.eye(6)
        pot._calc = mock_calc

        a1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        pot.calculate(a1)
        assert a1.info["charge"] == -1
        assert a1.info["spin"] == 2
        # Default properties and non-None system_changes must be forwarded.
        call_args = mock_calc.calculate.call_args.args
        assert call_args[1] == ["energy", "forces"]
        assert call_args[2] is not None

        a2 = Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]])
        pot.get_potential_energy(a2)
        assert a2.info["charge"] == -1 and a2.info["spin"] == 2

        a3 = Atoms("H2", positions=[[0, 0, 0], [0.85, 0, 0]])
        pot.get_forces(a3)
        assert a3.info["charge"] == -1 and a3.info["spin"] == 2

        a4 = Atoms("H2", positions=[[0, 0, 0], [0.90, 0, 0]])
        pot.get_hessian(a4)
        assert a4.info["charge"] == -1 and a4.info["spin"] == 2

        a5 = Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]])
        pot._prepare_batch_atoms([a5])
        assert a5.info["charge"] == -1 and a5.info["spin"] == 2

        # _load_calculator must call deps.require(BACKEND_MACE, ...)
        pot_unloaded = MACEPotential(device="cpu")
        required: list[str] = []

        def _fake_require(name: str, purpose: str = "") -> object:
            required.append(name)
            if name == BACKEND_MACE:
                raise DependencyError(BACKEND_MACE, purpose, "pip install mace-torch")
            return MagicMock()

        with (
            patch("famex.potentials.mace_potential.deps.require", side_effect=_fake_require),
            pytest.raises(DependencyError),
        ):
            pot_unloaded._load_calculator()
        assert BACKEND_MACE in required

    def test_orb_non_conservative_fd_hessian_records_results_and_uses_backend_orb_dep(self):
        from famex.backends.constants import BACKEND_ORB
        from famex.potentials.orb_potential import OrbPotential

        with patch("famex.potentials.orb_potential.deps") as mock_deps:
            mock_deps.require.return_value = MagicMock()
            pot = OrbPotential(device="cpu")
            req_names = [call.args[0] for call in mock_deps.require.call_args_list]
            assert BACKEND_ORB in req_names
            assert not hasattr(pot, "spin")

        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        mock_calc = MagicMock()
        mock_calc.conservative = False
        pot._calc = mock_calc
        fd = np.eye(6, dtype=np.float64)
        with patch.object(OrbPotential, "_hessian_via_finite_differences", return_value=fd):
            hess = pot.get_hessian(atoms)
        np.testing.assert_allclose(hess, fd)
        assert "hessian" in pot.results
        assert pot.get_property("hessian", atoms, allow_calculation=False) is not None

    def test_tblite_unknown_property_raises_without_loading_and_backend_props_record_results(self):
        from famex.potentials.tblite_potential import TBLitePotential

        pot = TBLitePotential()
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        with (
            patch.object(TBLitePotential, "_load_calculator") as mock_load,
            pytest.raises(KeyError, match="hessian"),
        ):
            pot.get_property("hessian", atoms)
        mock_load.assert_not_called()

        mock_calc = MagicMock()
        mock_calc.get_charges.return_value = np.array([0.0, 0.0])
        pot._calc = mock_calc
        charges = pot.get_charges(atoms)
        np.testing.assert_array_equal(charges, np.array([0.0, 0.0]))
        assert pot.get_property("charges", atoms, allow_calculation=False) is not None

    def test_fairchem_install_spec_uses_version_pin(self):
        from famex.backends.constants import (
            BACKEND_UMA,
            FAIRCHEM_INSTALL,
            format_install_command,
            install_package_spec,
        )

        assert FAIRCHEM_INSTALL in install_package_spec(BACKEND_UMA)
        assert FAIRCHEM_INSTALL in install_package_spec("fairchem")
        assert FAIRCHEM_INSTALL in format_install_command(BACKEND_UMA)


class TestOrbSO3LRTBLiteCoverage:
    def test_orb_load_calculate_forces_energy_and_analytical_hessian(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import sys
        from types import SimpleNamespace

        pytest.importorskip("torch")
        import torch

        from famex.potentials.orb_potential import OrbPotential

        mock_orbff = MagicMock()
        mock_calc_instance = MagicMock()
        mock_calc_instance.conservative = True
        mock_calc_instance.results = {"energy": -4.2, "forces": np.zeros((2, 3))}
        mock_calc_instance.get_potential_energy.return_value = -4.2
        mock_calc_instance.get_forces.return_value = np.zeros((2, 3))
        mock_calc_cls = MagicMock(return_value=mock_calc_instance)
        pretrained_mod = SimpleNamespace(
            orb_v3_conservative_omol=MagicMock(return_value=mock_orbff)
        )
        ase_calc_mod = SimpleNamespace(ORBCalculator=mock_calc_cls)
        inference_mod = SimpleNamespace(calculator=ase_calc_mod)
        reg_mod = SimpleNamespace(compute_gradient_forces_and_stress=lambda *a, **kw: (a, kw))
        models_pkg = SimpleNamespace(conservative_regressor=reg_mod)
        ff_init_mod = SimpleNamespace(
            pretrained=pretrained_mod,
            inference=inference_mod,
            models=models_pkg,
        )
        orb_pkg = SimpleNamespace(forcefield=ff_init_mod)
        for mod_name, mod_obj in {
            "orb_models": orb_pkg,
            "orb_models.forcefield": ff_init_mod,
            "orb_models.forcefield.pretrained": pretrained_mod,
            "orb_models.forcefield.inference": inference_mod,
            "orb_models.forcefield.inference.calculator": ase_calc_mod,
            "orb_models.forcefield.models": models_pkg,
            "orb_models.forcefield.models.conservative_regressor": reg_mod,
        }.items():
            monkeypatch.setitem(sys.modules, mod_name, mod_obj)

        with patch("famex.potentials.orb_potential.deps") as mock_deps:
            mock_deps.require.return_value = MagicMock()
            mock_deps.has.return_value = True
            pot = OrbPotential(model_name="omol", device="cpu", charge=0, mult=1)
            atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
            assert pot.get_potential_energy(atoms) == pytest.approx(-4.2)
            assert pot.get_forces(atoms).shape == (2, 3)
            pot.calculate(atoms, properties=["energy", "forces"])
            assert pot.get_property("energy", atoms, allow_calculation=False) == pytest.approx(-4.2)

            # Analytical Hessian via autograd through mocked conservative Orb regressor
            class _FakeBatch:
                def __init__(self) -> None:
                    self.node_features = {
                        "positions": torch.tensor(
                            [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
                            dtype=torch.float32,
                            requires_grad=True,
                        )
                    }

            class _FakeConservativeModel:
                training = False
                grad_forces_name = "grad_forces"

                def eval(self) -> None:
                    self.training = False

                def train(self, mode: bool = True) -> None:
                    self.training = mode

                def __call__(self, batch: Any) -> dict[str, Any]:
                    pos = batch.node_features["positions"]
                    energy = 0.5 * (pos**2).sum()
                    (grad,) = torch.autograd.grad(energy, pos, create_graph=True)
                    return {"grad_forces": -grad}

            pot._compile_model = False
            pot._calc.model = _FakeConservativeModel()
            pot._calc.adapter = SimpleNamespace(from_ase_atoms=lambda **_kw: _FakeBatch())
            pot._calc.max_num_neighbors = 20
            pot._calc.edge_method = "knn"
            pot._calc.half_supercell = False
            pot._calc.device = "cpu"
            hess = pot.get_hessian(atoms)
            np.testing.assert_allclose(hess, np.eye(6), atol=1e-5)

    def test_so3lr_load_energy_forces_hessian_and_custom_model_path(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        import sys
        from types import SimpleNamespace

        from famex.potentials.so3lr_potential import SO3LRPotential

        mock_inner = MagicMock()
        mock_inner.results = {
            "energy": -5.5,
            "forces": np.ones((2, 3)),
            "hessian": np.eye(6).reshape(2, 3, 2, 3),
        }
        mock_inner.get_potential_energy.return_value = -5.5
        mock_inner.get_forces.return_value = np.ones((2, 3))
        mock_cls = MagicMock(return_value=mock_inner)

        so3lr_mod = SimpleNamespace(So3lrCalculator=mock_cls)
        monkeypatch.setitem(sys.modules, "so3lr", so3lr_mod)
        with patch("famex.potentials.so3lr_potential.deps") as mock_deps:
            mock_deps.has.return_value = True
            mock_deps.require.return_value = so3lr_mod
            pot = SO3LRPotential(device="cpu", charge=0, mult=1)
            atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
            assert pot.get_potential_energy(atoms) == pytest.approx(-5.5)
            np.testing.assert_allclose(pot.get_forces(atoms), np.ones((2, 3)))
            hess = pot.get_hessian(atoms)
            np.testing.assert_allclose(hess, np.eye(6))
            assert pot.get_property("hessian", atoms, allow_calculation=False) is not None

            mock_cls.reset_mock()
            pot_custom = SO3LRPotential(model_path="custom_so3lr.params", device="cpu")
            pot_custom._load_calculator()
            mock_cls.assert_called_once_with(
                calculate_stress=False,
                calculate_hessian=False,
                lr_cutoff=1000.0,
                dtype=np.float32,
            )
            assert pot_custom._calc is mock_inner

    def test_tblite_full_properties_and_calculate(self):
        from famex.potentials.tblite_potential import TBLitePotential

        pot = TBLitePotential(model_name="GFN2-xTB", charge=0, mult=1)
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        mock_calc = MagicMock()
        mock_calc.results = {"energy": -1.1, "forces": np.zeros((2, 3))}
        mock_calc.get_potential_energy.return_value = -1.1
        mock_calc.get_forces.return_value = np.zeros((2, 3))
        mock_calc.get_dipole_moment.return_value = np.array([0.0, 0.0, 0.5])
        mock_calc.get_charges.return_value = np.array([-0.1, 0.1])
        mock_calc.get_stress.return_value = np.zeros(6)
        pot._calc = mock_calc

        pot.calculate(atoms, properties=["energy", "forces"])
        assert pot.results["energy"] == pytest.approx(-1.1)
        np.testing.assert_allclose(pot.get_property("dipole", atoms), [0.0, 0.0, 0.5])
        np.testing.assert_allclose(pot.get_property("charges", atoms), [-0.1, 0.1])
        np.testing.assert_allclose(pot.get_property("stress", atoms), np.zeros(6))
        assert pot.get_property("energy", atoms) == pytest.approx(-1.1)
        assert pot.get_property("forces", atoms).shape == (2, 3)

    def test_mock_rejects_none_atoms_and_base_potential_state_guards(self):
        from famex.core.charge_spin import (
            ensure_atoms_charge_spin,
            extract_charge_spin_from_atoms,
        )
        from famex.potentials.base_potential import BasePotential
        from famex.potentials.mock_potential import MockCalculator

        with pytest.raises(ValueError, match="atoms cannot be None"):
            MockCalculator().calculate(atoms=None, properties=["energy"])

        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        atoms.info = {"charge": 0, "spin": 0}
        pot = BasePotential()
        assert pot._resolve_charge_mult(atoms) == (0, 1)

        atoms.info = {"charge": 0, "spin": 1}
        pot._record_results(atoms, energy=-1.0)
        assert pot.get_property("energy", atoms, allow_calculation=False) == pytest.approx(-1.0)
        atoms.info["charge"] = 1
        assert pot.get_property("energy", atoms, allow_calculation=False) is None

        h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        h2.info = {"charge": None, "spin": None, "mult": 3}
        charge, spin = extract_charge_spin_from_atoms(h2, default_charge=0, default_spin=1)
        assert (charge, spin) == (0, 3)
        ensure_atoms_charge_spin(h2, charge, spin, overwrite=False)
        assert h2.info["charge"] == 0 and h2.info["spin"] == 3
