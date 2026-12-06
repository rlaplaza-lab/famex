from __future__ import annotations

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
        import famex.potentials as potentials_mod
        from famex.backends.constants import BACKEND_MOCK
        from famex.potentials import _get_calculator_generic

        monkeypatch.setitem(
            potentials_mod._BACKEND_MODULES,
            BACKEND_MOCK,
            ("famex.potentials.mock_potential", "NOT_A_REAL_EXPORT"),
        )
        monkeypatch.setattr(potentials_mod, "is_backend_available", lambda _backend: True)

        class _Module:
            NOT_A_REAL_EXPORT = 123

        monkeypatch.setattr(
            potentials_mod.importlib,
            "import_module",
            lambda _name: _Module(),
        )

        with pytest.raises(ValueError, match="Expected callable"):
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
        mock_upet_module.calculator = mock_calculator_module

        with (
            patch("famex.potentials.pet_potential.deps") as mock_deps,
            patch.dict(
                sys.modules, {"upet": mock_upet_module, "upet.calculator": mock_calculator_module}
            ),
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
                sys.modules, {"upet": mock_upet_module, "upet.calculator": mock_calculator_module}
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

    def test_resolve_orb_loader_unknown_falls_back(self):
        from types import SimpleNamespace

        from famex.potentials.orb_potential import _resolve_orb_loader

        sentinel = object()
        pretrained = SimpleNamespace(orb_v3_conservative_omol=sentinel)
        loader, name = _resolve_orb_loader(pretrained, "not-a-real-model")
        assert loader is sentinel
        assert name == "orb-v3-conservative-omol"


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
