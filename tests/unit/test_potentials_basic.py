"""Unit tests for BasePotential, MockCalculator, and ML/QM potential wrappers."""

from __future__ import annotations

import contextlib
import logging
import sys
import types
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
from ase.constraints import Hookean
from ase.units import Bohr, Hartree

from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.backends.constants import (
    BACKEND_MACE,
    BACKEND_ORB,
    BACKEND_UMA,
    DEFAULT_SO3LR_MODEL,
    FAIRCHEM_INSTALL,
    format_install_command,
    install_package_spec,
)
from famex.backends.model_names import parse_mace_model_name, parse_pet_model_name
from famex.backends.registry import create_calculator
from famex.core.charge_spin import ensure_atoms_charge_spin, extract_charge_spin_from_atoms
from famex.core.exceptions import ConfigurationError, DependencyError
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.potentials import BasePotential, MockCalculator
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.mace_potential import MACEPotential
from famex.potentials.orb_potential import OrbPotential, _resolve_orb_loader
from famex.potentials.pet_potential import PETPotential, _math_attention_context
from famex.potentials.pyscf_potential import (
    PySCFPotential,
    parse_pyscf_model_name,
    xc_needs_dispersion,
)
from famex.potentials.so3lr_potential import SO3LRPotential
from famex.potentials.tblite_potential import TBLitePotential
from famex.potentials.torchsim_batch import (
    _BatchChargeSpinConfig,
    _resolve_calculator_batch_defaults,
    torchsim_force_stress_kwargs,
)
from famex.potentials.uma_potential import UMAPotential
from famex.utils.device import jax_device_context
from famex.utils.path_security import PathSecurityError
from tests.helpers import (
    FakeTensor,
    QuadraticCalculator,
    ResettableBackendStub,
    StatefulDummyBasePotential,
    water_c2v_atoms,
)
from tests.helpers import (
    h2_atoms as _h2,
)

H2_POS = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]


class TestBasePotentialAndMock:
    def test_base_potential_init_load_and_state_invalidation(self) -> None:
        pot = BasePotential(implemented_properties=["energy", "forces"])
        assert pot.implemented_properties == ["energy", "forces"]
        pot.calculate(atoms=None)
        assert pot.atoms is None

        with pytest.raises(NotImplementedError, match="_load_calculator"):
            pot.ensure_loaded()

        calls = {"n": 0}

        def _load() -> None:
            calls["n"] += 1
            pot._calc = "loaded_calc"

        pot._load_calculator = _load  # type: ignore[method-assign]
        assert pot.ensure_loaded() == "loaded_calc" and pot.ensure_loaded() == "loaded_calc"
        assert calls["n"] == 1

        # Stale clearing, mutation invalidation, and None-result non-poisoning
        a1, a2 = _h2(0.74), _h2(1.20)
        pot.results = {"energy": -1.0, "stale": 42}
        pot.calculate(a1)
        assert pot.results == {}

        pot._record_requested_results(
            a1, {"energy": None, "forces": np.zeros((2, 3))}, ("energy", "forces")
        )
        assert "energy" not in pot.results
        assert pot.calculation_required(a1, ["energy"]) is True
        assert pot.calculation_required(a1, ["forces"]) is False

        pot._record_results(a1, energy=-1.0)
        assert pot.get_property("energy", a1, allow_calculation=False) == pytest.approx(-1.0)
        assert pot.get_property("energy", a2, allow_calculation=False) is None
        a1.positions[1, 0] += 0.5
        assert pot.get_property("energy", a1, allow_calculation=False) is None

        # Charge/spin change invalidation and zero-spin rejection
        a3 = _h2()
        a3.info = {"charge": 0, "spin": 0}
        with pytest.raises(ValueError, match="Spin multiplicity must be >= 1"):
            pot._resolve_charge_mult(a3)
        a3.info = {"charge": 0, "spin": 1}
        pot._record_results(a3, energy=-1.0)
        a3.info["charge"] = 1
        assert pot.get_property("energy", a3, allow_calculation=False) is None

        # Geometry change on get_forces clears stale energy; get_property enforces implemented_properties
        pot2 = BasePotential(implemented_properties=["energy", "forces"])
        backend = MagicMock()
        backend.get_potential_energy.return_value = -1.0
        backend.get_forces.return_value = np.zeros((2, 3))
        pot2._calc = backend
        assert pot2.get_potential_energy(_h2(0.74)) == pytest.approx(-1.0)
        a_new = _h2(1.20)
        pot2.get_forces(a_new)
        assert pot2.get_property("energy", a_new, allow_calculation=False) is None
        assert pot2.get_property("forces", a_new, allow_calculation=False) is not None
        prev_atoms = pot2.atoms
        with pytest.raises(PropertyNotImplementedError, match="stress"):
            pot2.get_property("stress", _h2(1.5), allow_calculation=True)
        assert pot2.atoms is prev_atoms
        with pytest.raises(PropertyNotImplementedError, match="energy"):
            BasePotential().get_property("energy", a_new, allow_calculation=False)
        with pytest.raises(ValueError, match="charge must be an integer"):
            MockCalculator(charge=True)

        # free_energy cache hit avoids redundant backend evaluations.
        pot_fe = BasePotential(implemented_properties=["energy", "free_energy"])
        fe_backend = MagicMock()
        fe_backend.get_potential_energy.return_value = -3.25
        pot_fe._calc = fe_backend
        a_fe = _h2()
        assert pot_fe.get_property("free_energy", a_fe) == pytest.approx(-3.25)
        assert pot_fe.get_property("free_energy", a_fe) == pytest.approx(-3.25)
        fe_backend.get_potential_energy.assert_called_once()

        # Regression: direct _prepare_hessian_request records _backend_charge_mult even before finalize.
        pot_cm = StatefulDummyBasePotential()
        pot_cm._calc = ResettableBackendStub()
        h2_c = _h2()
        h2_c.info = {"charge": 1, "spin": 2}
        pot_cm._prepare_hessian_request(h2_c)
        assert pot_cm._backend_charge_mult == (1, 2)
        h2_n = _h2()
        h2_n.info = {"charge": 0, "spin": 1}
        pot_cm._prepare_hessian_request(h2_n)
        assert pot_cm._calc.reset_calls == 1 and pot_cm._backend_charge_mult == (0, 1)

        h2_alias = _h2()
        h2_alias.info = {"charge": None, "spin": None, "mult": 3}
        charge, spin = extract_charge_spin_from_atoms(h2_alias, default_charge=0, default_spin=1)
        assert (charge, spin) == (0, 3)
        ensure_atoms_charge_spin(h2_alias, charge, spin, overwrite=False)
        assert h2_alias.info["charge"] == 0 and h2_alias.info["spin"] == 3

    def test_get_forces_returns_defensive_copy_and_preserves_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class _DummyPot(BasePotential):
            _default_backend = "mock"
            implemented_properties = ["energy", "forces", "hessian"]

            def _load_calculator(self) -> None:
                return None

            def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=()):
                self.atoms = atoms.copy() if atoms is not None else None
                self.results = {
                    "energy": -1.0,
                    "forces": np.array([[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]], dtype=float),
                }

        atoms = _h2(1.2)
        with caplog.at_level(logging.WARNING):
            calc = _DummyPot(model_name="dummy", device="cpu", bogus_kwarg=123)
        assert any("bogus_kwarg" in rec.getMessage() for rec in caplog.records)
        atoms.calc = calc
        unconstrained = atoms.get_forces().copy()
        atoms.set_constraint(Hookean(a1=0, a2=1, rt=0.74, k=10.0))
        assert not np.allclose(atoms.get_forces(), unconstrained)
        np.testing.assert_allclose(calc.results["forces"], unconstrained)

        # _preserve_non_hessian_results never copies across geometries; FAMEXError propagates
        a1, a2 = _h2(0.74), _h2(1.10)
        calc._record_results(a1, energy=-1.23)
        with calc._preserve_non_hessian_results(a2):
            calc.results = {}
        assert "energy" not in calc.results

        with pytest.raises(DependencyError, match="upet"):
            calc._compute_hessian_with_fd_fallback(
                a1,
                lambda: (_ for _ in ()).throw(DependencyError("upet", "PET", "pip install upet")),
                backend_label="PET",
                extra_exceptions=(ImportError,),
            )

        # FD Hessian fallback catches AttributeError/KeyError/TypeError.
        for err_cls in (AttributeError, KeyError, TypeError):
            with patch.object(
                calc, "_hessian_via_finite_differences", return_value=np.eye(6)
            ) as mfd:
                h = calc._compute_hessian_with_fd_fallback(
                    a1,
                    lambda _e=err_cls: (_ for _ in ()).throw(_e("api drift")),
                    backend_label="Dummy",
                )
                assert h.shape == (6, 6) and mfd.call_count == 1

        calc._record_results(a1, energy=-1.23)
        calc._begin_calculate(a2)
        assert calc._results_atoms_copy is None and calc._results_charge_mult is None
        assert calc.check_state(a2)

    def test_state_reset_hessian_cache_and_delegated_fd_fallback(
        self, h2_equilibrium_molecule: Atoms
    ) -> None:
        assert issubclass(BasePotential, Calculator) and issubclass(MockCalculator, Calculator)
        water = water_c2v_atoms()
        pot = StatefulDummyBasePotential()
        energy = pot.get_potential_energy(water)
        forces = pot.get_forces(water)
        assert pot.calculation_required(water, ["energy", "forces"]) is False
        assert pot.calculation_required(water, ["hessian"]) is True
        pot.calculate(water, properties=["hessian"])
        assert pot.calculation_required(water, ["energy", "forces", "hessian"]) is False
        assert pot.results["energy"] == pytest.approx(energy)
        np.testing.assert_allclose(pot.results["forces"], forces)

        mol_sym = MolecularSymmetry(
            MolecularSymmetryPolicy(enabled=True, point_group="C2v"), atoms_list=[water]
        )
        wrapped = SymmetryCalculatorWrapper(pot, mol_sym)
        _ = wrapped.get_forces(water)
        assert pot._calc is not None
        reset_before = pot._calc.reset_calls
        wrapped.reset()
        assert wrapped.results == {} and pot.results == {}
        assert pot._calc.reset_calls == reset_before + 1

        h2 = h2_equilibrium_molecule.copy()
        pot2 = StatefulDummyBasePotential()
        e_neutral = pot2.get_potential_energy(h2)
        assert pot2._calc is not None and pot2._calc.reset_calls == 0
        h2.info.update({"charge": 1, "spin": 2})
        e_cation = pot2.get_potential_energy(h2)
        assert e_cation - e_neutral == pytest.approx(0.25) and pot2._calc.reset_calls == 1
        assert (
            pot2.get_potential_energy(h2) == pytest.approx(e_cation) and pot2._calc.reset_calls == 1
        )
        h2.info.update({"charge": 0, "spin": 1})
        pot2.calculate(h2, properties=["energy"])
        assert pot2._calc.reset_calls == 2

        so3lr = SO3LRPotential(device="cpu")
        so3lr._calc, so3lr._hessian_calc = ResettableBackendStub(), ResettableBackendStub()
        so3lr._reset_backend_calculators()
        assert so3lr._calc.reset_calls == 1 and so3lr._hessian_calc.reset_calls == 1

        uma = UMAPotential(device="cpu")
        uma._calc = ResettableBackendStub()
        uma._fairchem_calc = ResettableBackendStub()
        uma._d3_only_calc = ResettableBackendStub()
        uma._reset_backend_calculators()
        assert all(s.reset_calls == 1 for s in (uma._calc, uma._fairchem_calc, uma._d3_only_calc))

        class _FallbackPot(BasePotential):
            implemented_properties = ["energy", "forces", "hessian"]
            _use_delegated_calculate = True

            def __init__(self) -> None:
                super().__init__(model_name="test-model", device="cpu")
                self._inner = QuadraticCalculator(k=1.0, fail_hessian=True)

            def _load_calculator(self) -> None:
                self._calc = self._inner

            def get_hessian(self, atoms=None) -> np.ndarray:
                target = atoms if atoms is not None else self._require_atoms()
                return self._compute_hessian_with_fd_fallback(
                    target, lambda: self._inner.get_hessian(target), backend_label="test"
                )

        fp = _FallbackPot()
        fp.calculate(h2_equilibrium_molecule, properties=["energy", "forces", "hessian"])
        assert {"energy", "forces", "hessian"}.issubset(fp.results)
        np.testing.assert_allclose(fp.results["hessian"], np.eye(6), atol=1e-4)

    def test_mock_calculator_validation_and_load_utils(self) -> None:
        assert create_calculator("mock", use_cache=False).backend == "mock"
        calc = MockCalculator(charge="-2")
        assert calc.charge == -2 and isinstance(calc.charge, int)
        assert calc.copy().charge == -2
        water = water_c2v_atoms()
        calc.calculate(water)
        assert calc.atoms is not None and {"energy", "forces"}.issubset(calc.results)
        # Non-bonded LJ interaction (atoms > bond cutoff apart, within lj_cutoff)
        far_pair = Atoms("He2", positions=[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        calc.calculate(far_pair)
        assert np.isfinite(calc.results["energy"]) and calc.results["forces"].shape == (2, 3)
        with pytest.raises(PropertyNotImplementedError, match="hessian"):
            calc.calculate(water, properties=["hessian"])
        with pytest.raises(ValueError, match="atoms cannot be None"):
            MockCalculator().calculate(atoms=None, properties=["energy"])

        with (
            pytest.raises(DependencyError, match="Missing dependency"),
            load_backend_calculator("uma", "uma-s-1p2", quiet=False),
        ):
            raise DependencyError("fairchem", "UMA", "pip install fairchem-core")
        with (
            pytest.raises(AttributeError, match="missing attr"),
            load_backend_calculator("uma", "uma-s-1p2", quiet=False),
        ):
            raise AttributeError("missing attr")

        assert FAIRCHEM_INSTALL in install_package_spec(BACKEND_UMA)
        assert FAIRCHEM_INSTALL in install_package_spec("fairchem")
        assert FAIRCHEM_INSTALL in format_install_command(BACKEND_UMA)

    @pytest.mark.parametrize("potential_cls", [PETPotential, UMAPotential])
    def test_get_forces_delegates_once_caches_and_rejects_none(
        self, potential_cls: type[BasePotential]
    ) -> None:
        atoms = _h2()
        expected = np.zeros((2, 3))
        backend = MagicMock()
        backend.get_forces.return_value = expected
        pot = potential_cls(device="cpu")
        pot._calc = backend

        np.testing.assert_array_equal(pot.get_forces(atoms), expected)
        np.testing.assert_array_equal(pot.get_forces(atoms), expected)
        backend.get_forces.assert_called_once()

        pot.reset()
        backend.get_forces.return_value = None
        with pytest.raises(RuntimeError, match="did not return forces"):
            pot.get_forces(atoms)

        # Regression: get_property("charges"|"dipole") must raise PropertyNotImplementedError, not RecursionError.
        for unsupported in ("charges", "dipole"):
            with pytest.raises(PropertyNotImplementedError, match=unsupported):
                BasePotential(device="cpu").get_property(unsupported, atoms)

        # Regression: BasePotential.__init__ validates charge eagerly.
        with pytest.raises(ValueError, match="Invalid charge"):
            BasePotential(device="cpu", charge="bad")  # type: ignore[arg-type]

        # Regression: _get_delegated_property clears stale results on failure & respects allow_cache=False.
        fail_backend = MagicMock()
        fail_backend.results = {"energy": -2.0, "forces": np.ones((2, 3))}
        fail_backend.calculation_required.return_value = False
        fail_backend.get_potential_energy.return_value = -2.0
        pot2 = BasePotential(device="cpu", implemented_properties=["energy", "forces"])
        pot2._calc = fail_backend
        assert pot2.get_potential_energy(atoms, force_consistent=True) == pytest.approx(-2.0)
        assert "forces" not in pot2.results
        pot2.get_potential_energy(atoms)
        fail_backend.get_forces.side_effect = RuntimeError("scf failed")
        with pytest.raises(RuntimeError, match="scf failed"):
            pot2.get_forces(_h2(1.4))
        assert pot2.results == {}


class TestPETPotential:
    def test_init_security_and_checkpoint_path(self, tmp_path) -> None:
        for model_name, expected in (
            (None, ("pet-mad-s", "latest")),
            ("pet-mad-s", ("pet-mad-s", "latest")),
            ("pet-mad-s@1.5.0", ("pet-mad-s", "1.5.0")),
            ("pet-oam-xl@1.0.0", ("pet-oam-xl", "1.0.0")),
        ):
            assert parse_pet_model_name(model_name) == expected

        assert "hessian" in PETPotential.implemented_properties
        pot = PETPotential(model_name="pet-mad-s@1.5.0", device="cpu")
        assert (pot.pet_model, pot.pet_version) == ("pet-mad-s", "1.5.0")

        ckpt = tmp_path / "pet-omol-s-v1.0.0.ckpt"
        ckpt.write_text("placeholder")
        assert PETPotential(model_name=str(ckpt), device="cpu").model_path == str(ckpt)

        with pytest.raises(PathSecurityError, match="Unsafe model path"):
            PETPotential(model_path="../evil.ckpt", device="cpu")
        with pytest.raises(PathSecurityError, match="Unsafe model path"):
            PETPotential(model_name="../evil.ckpt", device="cpu")

    def test_load_exported_model_torchsim_hessian_and_release(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_bytes(b"fake")
        created_calls: list[dict[str, Any]] = []
        exported_calls: list[dict[str, Any]] = []

        class _FakeModel:
            def __init__(self) -> None:
                self.param = SimpleNamespace(
                    grad_flag=True, requires_grad_=lambda f: setattr(self.param, "grad_flag", f)
                )
                self.eval_called = False

            def parameters(self):
                return [self.param]

            def eval(self):
                self.eval_called = True
                return self

        fake_model = _FakeModel()

        class _FakeUPETCalc:
            def __init__(self, **kw: Any) -> None:
                created_calls.append(kw)
                self._model = fake_model

        for name, mod in {
            "upet.ase": SimpleNamespace(UPETCalculator=_FakeUPETCalc),
            "upet.calculator": SimpleNamespace(UPETCalculator=_FakeUPETCalc),
            "upet._models": SimpleNamespace(
                _get_upet_exported_atomistic_model=lambda **kw: (
                    exported_calls.append(kw) or _FakeModel()
                )
            ),
            "metatomic_ase": SimpleNamespace(MetatomicCalculator=lambda m, **kw: ("mc", m, kw)),
            "metatomic_torchsim": SimpleNamespace(MetatomicModel=lambda m, **kw: ("ts", m, kw)),
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr("famex.potentials.pet_potential.deps.require", lambda *_a, **_k: None)

        pot_ver = PETPotential(model_name="pet-mad-s@1.5.0", device="cpu")
        pot_ver._load_calculator()
        assert created_calls[-1] == {"model": "pet-mad-s", "version": "1.5.0", "device": "cpu"}

        # Fallback import via upet.calculator when upet.ase is None
        monkeypatch.setitem(sys.modules, "upet.ase", None)
        pot_ckpt = PETPotential(model_path=str(ckpt), device="cpu")
        pot_ckpt._load_calculator()
        assert created_calls[-1] == {"checkpoint_path": str(ckpt.resolve()), "device": "cpu"}

        exported = pot_ckpt._load_exported_atomistic_model()
        assert exported is fake_model and not fake_model.param.grad_flag and fake_model.eval_called
        assert pot_ckpt._build_torchsim_model()[0] == "ts"
        assert pot_ckpt._ensure_hessian_calculator()[0] == "mc"

        pot_ckpt._release_for_reload()
        assert pot_ckpt._calc is None
        assert pot_ckpt._hessian_calc is None
        assert pot_ckpt._exported_atomistic_model is None

        # Named export variants & no-dash validation
        PETPotential(model_name="pet-mad-s@1.0", device="cpu")._load_exported_atomistic_model()
        assert exported_calls[-1] == {"model": "pet-mad", "size": "s", "version": "1.0"}
        PETPotential(model_name="pet-custom-foo", device="cpu")._load_exported_atomistic_model()
        assert exported_calls[-1] == {"model": "pet-custom-foo", "version": "latest"}
        with pytest.raises(ValueError, match="Cannot infer PET model family"):
            PETPotential(model_name="nodash", device="cpu")._load_exported_atomistic_model()

    def test_math_attention_autograd_second_derivative(self) -> None:
        torch = pytest.importorskip("torch")
        q = torch.tensor([[[[1.0, 0.5], [0.2, -0.3]]]], dtype=torch.float64, requires_grad=True)
        k = torch.tensor([[[[0.4, -0.1], [0.7, 0.2]]]], dtype=torch.float64)
        v = torch.tensor([[[[1.5, -0.5], [0.3, 0.8]]]], dtype=torch.float64)
        with _math_attention_context():
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            (g1,) = torch.autograd.grad((out**2).sum(), q, create_graph=True)
            (g2,) = torch.autograd.grad(g1.sum(), q)
        assert torch.all(torch.isfinite(g1)) and torch.all(torch.isfinite(g2))
        assert float(g2.abs().max()) > 0.0

    def test_hessian_fd_fallback_and_oom_cache_release(self) -> None:
        pot = PETPotential(model_name="pet-mad-s", device="cpu")
        pot._calc = MagicMock()
        atoms = _h2()
        fd = np.eye(6, dtype=np.float64) * 2.5
        with (
            patch.object(
                PETPotential,
                "_compute_analytical_hessian",
                side_effect=RuntimeError("CUDA out of memory"),
            ) as mock_an,
            patch.object(
                PETPotential, "_hessian_via_finite_differences", return_value=fd
            ) as mock_fd,
            patch("famex.potentials._load_utils.release_cuda_cache") as mock_release,
            patch("famex.potentials.pet_potential.logger") as mock_logger,
        ):
            res = pot.get_hessian(atoms)
            cached = pot.get_hessian(atoms)
        mock_logger.warning.assert_called_once()
        mock_an.assert_called_once()
        mock_fd.assert_called_once()
        mock_release.assert_called_once_with(run_gc=True)
        np.testing.assert_allclose(res, fd)
        np.testing.assert_allclose(cached, fd)


class TestMACEOrbSO3LRTBLitePySCF:
    def test_mace_parsing_charge_spin_deps_and_hessian_symmetrization(self) -> None:
        assert parse_mace_model_name("mace-mp-0") == ("mp", "medium")
        assert parse_mace_model_name("mace-mp-small") == ("mp", "small")
        assert parse_mace_model_name("mace-off23") == ("off", "medium")
        assert parse_mace_model_name("mace-off23-large") == ("off", "large")
        assert parse_mace_model_name("mace-omol-0") == ("omol", None)
        with pytest.raises(ValueError, match="Unknown MACE model"):
            parse_mace_model_name("not-a-valid-mace-model")

        pot = MACEPotential(device="cpu", charge=-1, mult=2)
        mock_calc = MagicMock()
        mock_calc.results = {"energy": -2.0, "forces": np.zeros((2, 3))}
        mock_calc.get_potential_energy.return_value = -2.0
        mock_calc.get_forces.return_value = np.zeros((2, 3))
        mock_calc.get_hessian.return_value = np.eye(6)
        mock_calc.models = [MagicMock(), MagicMock()]
        pot._calc = mock_calc
        assert pot._torchsim_batch_allowed() is False and pot.get_torchsim_model() is None
        assert _resolve_calculator_batch_defaults(pot) == _BatchChargeSpinConfig(0, 1, -1, 2, False)

        for idx, fn in enumerate(
            (
                lambda a: pot.calculate(a),
                pot.get_potential_energy,
                pot.get_forces,
                pot.get_hessian,
            )
        ):
            a = _h2(0.74 + 0.05 * idx)
            fn(a)
            assert a.info["charge"] == -1 and a.info["spin"] == 2

        # Symmetrization, 3D reshape, ensemble list, FakeTensor, and FD fallback
        water = water_c2v_atoms()
        raw = np.arange(81, dtype=np.float64).reshape(9, 9)
        for payload, expected in (
            (raw, 0.5 * (raw + raw.T)),
            (raw.reshape(9, 3, 3), 0.5 * (raw + raw.T)),
            ([np.eye(9) * 2.0, np.eye(9) * 6.0], np.eye(9) * 4.0),
            (FakeTensor(np.eye(9) * 2.0), np.eye(9) * 2.0),
        ):
            p = MACEPotential(device="cpu")
            p._calc = MagicMock()
            p._calc.get_hessian = MagicMock(return_value=payload)
            h = p.get_hessian(water)
            np.testing.assert_allclose(h, expected)
            np.testing.assert_allclose(p.get_hessian(water), expected)
            assert p._calc.get_hessian.call_count == 1

        fd_pot = MACEPotential(device="cpu")
        fd_pot._calc = MockCalculator()
        fd_pot._torchsim_probe_failed = True
        hess_fd = fd_pot.get_hessian(_h2())
        assert hess_fd.shape == (6, 6) and np.all(np.isfinite(hess_fd))

        # _load_calculator routes mp/off/omol + _build_torchsim_model + deps.require
        mace_calcs = SimpleNamespace(
            mace_mp=MagicMock(
                return_value=SimpleNamespace(
                    models=[object()], default_dtype="float64", head="omol"
                )
            ),
            mace_off=MagicMock(return_value=SimpleNamespace(models=[object()])),
            mace_omol=MagicMock(return_value=SimpleNamespace(models=[object()])),
        )
        ts_mace = SimpleNamespace(MaceModel=MagicMock(return_value="ts_mace_model"))
        fake_torch = SimpleNamespace(device=lambda d: d, float32="float32", float64="float64")
        with (
            patch("famex.potentials.mace_potential.deps.require", return_value=MagicMock()),
            patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "mace": SimpleNamespace(calculators=mace_calcs),
                    "mace.calculators": mace_calcs,
                    "torch_sim.models.mace": ts_mace,
                },
            ),
        ):
            p_mp = MACEPotential(model_name="mace-mp-small", device="cpu")
            p_mp._load_calculator()
            mace_calcs.mace_mp.assert_called_once_with(model="small", device="cpu")
            assert p_mp._build_torchsim_model() == "ts_mace_model"
            MACEPotential(model_name="mace-off23", device="cpu")._load_calculator()
            mace_calcs.mace_off.assert_called_once_with(model="medium", device="cpu")
            MACEPotential(model_name="mace-omol-0", device="cpu")._load_calculator()
            mace_calcs.mace_omol.assert_called_once_with(device="cpu")

        required: list[str] = []

        def _fake_require(name: str, purpose: str = "") -> object:
            required.append(name)
            if name == BACKEND_MACE:
                raise DependencyError(BACKEND_MACE, purpose, "pip install mace-torch")
            return MagicMock()

        with (
            patch("famex.potentials.mace_potential.deps.require", side_effect=_fake_require),
            pytest.raises(DependencyError, match="mace"),
        ):
            MACEPotential(device="cpu")._load_calculator()
        assert BACKEND_MACE in required

    def test_orb_loaders_lazy_deps_charge_spin_and_fd_fallback(self) -> None:
        sentinel = object()
        pretrained = SimpleNamespace(orb_v3_conservative_omol=sentinel)
        assert _resolve_orb_loader(pretrained, "omol") == (sentinel, "orb-v3-conservative-omol")
        with pytest.raises(DependencyError, match=r"orb-models>=0\.7\.0"):
            _resolve_orb_loader(pretrained, "orbmol-v2")
        with pytest.raises(ValueError, match="Unknown Orb model"):
            _resolve_orb_loader(pretrained, "not-a-real-model")

        # Lazy deps.require in _load_calculator (not in __init__)
        with patch("famex.potentials.orb_potential.deps.require") as mock_req:
            pot = OrbPotential(model_name="omol", device="cpu", default_charge=0, default_spin=1)
            mock_req.assert_not_called()
        assert pot.needs_hessian is True and not hasattr(pot, "spin")

        # Preserves atoms.info unless explicit charge/mult set
        atoms = water_c2v_atoms()
        atoms.info.update({"charge": 2, "spin": 3})
        pot._prepare_atoms_charge_spin(atoms)
        assert atoms.info["charge"] == 2 and atoms.info["spin"] == 3
        OrbPotential(charge=-1, mult=2, device="cpu")._prepare_atoms_charge_spin(atoms)
        assert atoms.info["charge"] == -1 and atoms.info["spin"] == 2

        # Non-conservative & D3 models use FD Hessian without tearing down compiled model
        orb_fd = OrbPotential(device="cpu", compile_model=True, needs_hessian=False)
        orb_fd._calc = SimpleNamespace(conservative=False, model=object())
        orb_fd._torchsim_probe_failed = True
        with (
            patch.object(orb_fd, "_release_for_reload") as mock_rel,
            patch.object(orb_fd, "_hessian_via_finite_differences", return_value=np.eye(6)) as mfd,
        ):
            h_fd = orb_fd.get_hessian(_h2())
        mock_rel.assert_not_called()
        mfd.assert_called_once()
        assert orb_fd._compile_model is True and h_fd.shape == (6, 6)
        assert orb_fd._requires_fd_hessian(
            SimpleNamespace(conservative=True, model=SimpleNamespace(d3_model=object()))
        )

        # Regression: unloaded compiled orb-v2 stays compiled; pre-uncompiled conservative evicts cache.
        for model_name, expect_compiled, expect_evict in (
            ("orb-v2", True, False),
            ("omol", False, True),
        ):
            orb = OrbPotential(model_name=model_name, device="cpu", compile_model=True)
            orb._torchsim_probe_failed = True
            with (
                patch.object(
                    orb,
                    "_require_calc",
                    return_value=SimpleNamespace(conservative=False, model=object()),
                ),
                patch.object(orb, "_hessian_via_finite_differences", return_value=np.eye(6)),
                patch("famex.backends.cache.evict_cached_calculator") as mock_evict,
            ):
                orb.get_hessian(_h2())
            assert orb._compile_model is expect_compiled
            if expect_evict:
                mock_evict.assert_called_once_with(orb, release_cuda=False)
            else:
                mock_evict.assert_not_called()

    def test_orb_autograd_hessian_and_torchsim(self, monkeypatch: pytest.MonkeyPatch) -> None:
        torch = pytest.importorskip("torch")
        # Full load + conservative autograd Hessian + TorchSim wrapper
        mock_calc_inst = MagicMock(
            conservative=True,
            results={"energy": -4.2, "forces": np.zeros((2, 3))},
        )
        mock_calc_inst.get_potential_energy.return_value = -4.2
        mock_calc_inst.get_forces.return_value = np.zeros((2, 3))
        reg_mod = SimpleNamespace(compute_gradient_forces_and_stress=lambda *a, **kw: (a, kw))
        pretrained_mod = SimpleNamespace(
            orb_v3_conservative_omol=MagicMock(return_value=(MagicMock(), "fake_adapter"))
        )
        calc_mod = SimpleNamespace(ORBCalculator=MagicMock(return_value=mock_calc_inst))
        ff_mod = SimpleNamespace(
            pretrained=pretrained_mod,
            inference=SimpleNamespace(calculator=calc_mod),
            models=SimpleNamespace(conservative_regressor=reg_mod),
        )
        captured_ts: dict[str, Any] = {}

        def _fake_orb_model(
            model: Any,
            device: Any,
            atoms_adapter: Any = None,
            compute_forces: bool = False,
            compute_stress: bool = True,
        ) -> str:
            captured_ts.update(
                model=model,
                atoms_adapter=atoms_adapter,
                compute_forces=compute_forces,
                compute_stress=compute_stress,
            )
            return "ts_orb_model"

        ts_orb_mod = SimpleNamespace(OrbModel=_fake_orb_model)
        for k, v in {
            "orb_models": SimpleNamespace(forcefield=ff_mod),
            "orb_models.forcefield": ff_mod,
            "orb_models.forcefield.pretrained": pretrained_mod,
            "orb_models.forcefield.inference": ff_mod.inference,
            "orb_models.forcefield.inference.calculator": calc_mod,
            "orb_models.forcefield.models": ff_mod.models,
            "orb_models.forcefield.models.conservative_regressor": reg_mod,
            "torch_sim.models.orb": ts_orb_mod,
        }.items():
            monkeypatch.setitem(sys.modules, k, v)

        with patch("famex.potentials.orb_potential.deps.require") as mock_req:
            pot_full = OrbPotential(model_name="omol", device="cpu", charge=0, mult=1)
            h2 = _h2()
            assert pot_full.get_potential_energy(h2) == pytest.approx(-4.2)
            assert BACKEND_ORB in [c.args[0] for c in mock_req.call_args_list]
            assert pot_full.get_forces(h2).shape == (2, 3)

            class _FakeConservativeModel:
                training, grad_forces_name = False, "grad_forces"

                def eval(self) -> None:
                    self.training = False

                def train(self, mode: bool = True) -> None:
                    self.training = mode

                def __call__(self, batch: Any) -> dict[str, Any]:
                    pos = batch.node_features["positions"]
                    (grad,) = torch.autograd.grad(0.5 * (pos**2).sum(), pos, create_graph=True)
                    return {"grad_forces": -grad}

            pot_full._calc.model = _FakeConservativeModel()
            pot_full._calc.adapter = SimpleNamespace(
                from_ase_atoms=lambda **_kw: SimpleNamespace(
                    node_features={
                        "positions": torch.tensor(H2_POS, dtype=torch.float32, requires_grad=True)
                    }
                )
            )
            pot_full._calc.max_num_neighbors, pot_full._calc.edge_method = 20, "knn"
            pot_full._calc.half_supercell, pot_full._calc.device = False, "cpu"
            np.testing.assert_allclose(pot_full.get_hessian(h2), np.eye(6), atol=1e-5)

            pot_full._calc.adapter = "fake_adapter"
            assert pot_full._build_torchsim_model() == "ts_orb_model"
            assert captured_ts["compute_forces"] is True
            assert captured_ts["compute_stress"] is False
            assert captured_ts["atoms_adapter"] == "fake_adapter"

    def test_torchsim_force_stress_kwargs_direct_and_uma_builder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for fn, expected in (
            (
                lambda m, compute_forces=False, compute_stress=True: None,
                {"compute_forces": True, "compute_stress": False},
            ),
            (lambda m, compute_forces=False: None, {"compute_forces": True}),
            (lambda m, compute_stress=True: None, {"compute_stress": False}),
            (lambda m: None, {}),
        ):
            assert torchsim_force_stress_kwargs(fn) == expected

        captured_uma: dict[str, Any] = {}

        def _fake_fairchem_model(
            model: Any,
            device: Any,
            dtype: Any,
            task_name: str,
            compute_forces: bool = False,
            compute_stress: bool = True,
        ) -> str:
            captured_uma.update(compute_forces=compute_forces, compute_stress=compute_stress)
            return "ts_uma_model"

        fake_torch = SimpleNamespace(float32="float32", float64="float64", device=lambda d: d)
        for name, mod in {
            "torch": fake_torch,
            "torch_sim": SimpleNamespace(),
            "torch_sim.models": SimpleNamespace(),
            "torch_sim.models.fairchem": SimpleNamespace(FairChemModel=_fake_fairchem_model),
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

        uma = UMAPotential(device="cpu", task_name="omol")
        uma._calc = MagicMock(name="loaded_calc")
        uma.predictor = SimpleNamespace(model=None)
        assert uma._build_torchsim_model() == "ts_uma_model"
        assert captured_uma == {"compute_forces": True, "compute_stress": False}

    def test_so3lr_load_hessian_jax_context_warnings_and_release(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert "hessian" in SO3LRPotential.implemented_properties
        assert "stress" not in SO3LRPotential.implemented_properties

        # Blank or case-insensitive default model_name does not warn; custom name warns
        with caplog.at_level(logging.WARNING, logger="famex.potentials.so3lr_potential"):
            SO3LRPotential(model_name="   ", device="cpu")
            SO3LRPotential(model_name=DEFAULT_SO3LR_MODEL.upper(), device="cpu")
            assert caplog.records == []
            SO3LRPotential(model_name="custom-ignored", device="cpu")
            assert "custom-ignored" in caplog.text

        # JAX device context checks
        entered: list[str] = []
        fake_jax = types.ModuleType("jax")
        fake_jax.devices = lambda backend: ["cpu0"] if backend == "cpu" else []  # type: ignore[attr-defined]

        @contextlib.contextmanager
        def _default_dev(dev: str):
            entered.append(dev)
            yield

        fake_jax.default_device = _default_dev  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jax", fake_jax)
        monkeypatch.setattr(
            "famex.backends.dependencies.deps.get",
            lambda name: fake_jax if name == "jax" else None,
        )
        with jax_device_context("cpu"):
            pass
        assert entered == ["cpu0"]
        with (
            pytest.raises(ConfigurationError, match="no JAX GPU devices"),
            jax_device_context("cuda:0"),
        ):
            pass
        fake_jax.devices = lambda backend: ["gpu0"]  # type: ignore[attr-defined]
        with pytest.raises(ConfigurationError, match="only 1 GPU"), jax_device_context("cuda:3"):
            pass

        # Load, E/F/H, periodic rejection, open-shell warning, and _release_for_reload
        mock_inner = MagicMock()
        mock_inner.results = {
            "energy": -5.5,
            "forces": np.ones((2, 3)),
            "hessian": np.eye(6).reshape(2, 3, 2, 3),
        }
        mock_inner.get_potential_energy.return_value = -5.5
        mock_inner.get_forces.return_value = np.ones((2, 3))
        so3lr_mod = SimpleNamespace(So3lrCalculator=MagicMock(return_value=mock_inner))
        monkeypatch.setitem(sys.modules, "so3lr", so3lr_mod)
        with patch("famex.potentials.so3lr_potential.deps.require", return_value=so3lr_mod):
            pot = SO3LRPotential(device="cpu", charge=-1, mult=2)
            h2 = _h2()
            pot.atoms = h2
            pot.calculate(atoms=None, properties=None)
            assert h2.info["charge"] == -1 and h2.info["spin"] == 2
            assert "open_shell" in pot._warned_keys
            assert pot.get_potential_energy(h2) == pytest.approx(-5.5)
            np.testing.assert_allclose(pot.get_forces(h2), np.ones((2, 3)))
            np.testing.assert_allclose(pot.get_hessian(h2), np.eye(6))
            assert pot.get_property("hessian", h2, allow_calculation=False) is not None

            periodic = Atoms("H2", positions=H2_POS, cell=[10, 10, 10], pbc=True)
            with pytest.raises(ValueError, match="non-periodic"):
                pot.get_potential_energy(periodic)

            pot._release_for_reload()
            assert pot._calc is None and pot._hessian_calc is None

            sentinel = object()
            pot._hessian_calc = sentinel
            assert pot.ensure_loaded() is sentinel

    def test_tblite_factory_properties_and_charge_mult(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert "hessian" not in TBLitePotential.implemented_properties
        assert not hasattr(TBLitePotential, "get_hessian")
        with caplog.at_level(logging.WARNING):
            TBLitePotential(solvation=None)
        assert not any("Ignoring unknown" in rec.getMessage() for rec in caplog.records)

        mock_tblite_cls = MagicMock()
        mock_ase_mod = SimpleNamespace(TBLite=mock_tblite_cls)
        with (
            patch("famex.potentials.tblite_potential.deps.require", return_value=mock_ase_mod),
            patch.dict(
                sys.modules,
                {"tblite": SimpleNamespace(ase=mock_ase_mod), "tblite.ase": mock_ase_mod},
            ),
        ):
            calc = create_calculator(
                backend="tblite", device="cpu", charge=-1, mult=2, use_cache=False, verbose=0
            )
            assert isinstance(calc, TBLitePotential) and (calc.charge, calc.mult) == (-1, 2)
            calc._load_calculator()
        assert mock_tblite_cls.call_args.kwargs["charge"] == -1
        assert mock_tblite_cls.call_args.kwargs["multiplicity"] == 2

        with pytest.raises(ValueError, match="Conflicting spin values"):
            TBLitePotential(mult=2, multiplicity=3)
        assert TBLitePotential(multiplicity=3)._resolve_charge_mult(None) == (0, 3)

        pot = TBLitePotential(charge=-1, mult=2)
        h2 = _h2()
        with (
            patch.object(TBLitePotential, "_load_calculator") as mock_load,
            pytest.raises(PropertyNotImplementedError, match="hessian"),
        ):
            pot.get_property("hessian", h2)
        mock_load.assert_not_called()

        mock_calc = MagicMock()
        mock_calc.results = {"energy": -1.1, "forces": np.zeros((2, 3))}
        mock_calc.get_potential_energy.return_value = -1.1
        mock_calc.get_forces.return_value = np.zeros((2, 3))
        mock_calc.get_dipole_moment.return_value = np.array([0.0, 0.0, 0.5])
        mock_calc.get_charges.return_value = np.array([-0.1, 0.1])
        pot._calc = mock_calc

        assert pot.get_potential_energy(h2) == pytest.approx(-1.1)
        mock_calc.set.assert_called_with(charge=-1, multiplicity=2)
        assert pot.get_property("energy", h2, allow_calculation=False) == pytest.approx(-1.1)
        assert pot.get_property("energy", _h2(1.5), allow_calculation=False) is None
        np.testing.assert_allclose(pot.get_property("dipole", h2), [0.0, 0.0, 0.5])
        np.testing.assert_allclose(pot.get_property("charges", h2), [-0.1, 0.1])
        assert pot.get_property("charges", h2, allow_calculation=False) is not None

    def test_pyscf_scf_evaluation(self) -> None:
        for model_name, expected in (
            (None, ("b3lyp-d3bj", "def2-svp")),
            ("pbe0-d3bj/def2-tzvp", ("pbe0-d3bj", "def2-tzvp")),
            ("wb97x-d3bj", ("wb97x-d3bj", "def2-svp")),
        ):
            assert parse_pyscf_model_name(model_name) == expected
        assert xc_needs_dispersion("b3lyp-d3bj") and not xc_needs_dispersion("b3lyp")

        atoms = _h2()
        calc = PySCFPotential(model_name="b3lyp/sto-3g", density_fit=False, verbose=0)
        energy_ha = -1.174474
        raw_grad = np.array([[0.12, -0.05, 0.03], [-0.12, 0.05, -0.03]], dtype=float)
        # Physically symmetric (6x6) Hessian with distinct diagonal blocks and an
        # asymmetric off-diagonal 3x3 block (H[1,0] = H[0,1].T) to pin (A,B,i,j)->(3A+i,3B+j).
        h00 = np.array([[0.41, 0.02, -0.03], [0.02, 0.52, 0.04], [-0.03, 0.04, 0.63]])
        h11 = np.array([[0.74, -0.05, 0.06], [-0.05, 0.85, -0.07], [0.06, -0.07, 0.96]])
        h01 = np.array([[0.11, 0.12, 0.13], [0.21, 0.22, 0.23], [0.31, 0.32, 0.33]])
        raw_hess = np.zeros((2, 2, 3, 3), dtype=float)
        raw_hess[0, 0] = h00
        raw_hess[1, 1] = h11
        raw_hess[0, 1] = h01
        raw_hess[1, 0] = h01.T

        mock_mf = MagicMock(converged=True, e_tot=energy_ha)
        mock_mf.kernel.return_value = energy_ha
        mock_mf.nuc_grad_method.return_value = MagicMock(kernel=MagicMock(return_value=raw_grad))
        mock_mf.Hessian.return_value = MagicMock(kernel=MagicMock(return_value=raw_hess))
        mock_dft = MagicMock(RKS=MagicMock(return_value=mock_mf))
        calc._calc = calc._pyscf_dft = mock_dft
        calc._pyscf_gto = MagicMock()

        with pytest.raises(PropertyNotImplementedError, match="stress"):
            calc.calculate(atoms, properties=["stress"])

        calc.calculate(atoms, properties=["energy"])
        assert calc.results["energy"] == pytest.approx(energy_ha * Hartree, rel=1e-12)
        assert "forces" not in calc.results
        mock_mf.nuc_grad_method.assert_not_called()

        # Regression: calculate(["energy", "hessian"]) reuses cached Hessian on unchanged geometry.
        calc.calculate(atoms, properties=["energy", "hessian"])
        calc.calculate(atoms, properties=["energy", "hessian"])
        assert mock_mf.Hessian.call_count == 1

        # Regression: force_consistent=True (allow_cache=False) still resets backend on spin change.
        pot_fc = StatefulDummyBasePotential()
        h2_fc = _h2()
        h2_fc.info = {"charge": 0, "spin": 1}
        pot_fc.get_potential_energy(h2_fc, force_consistent=True)
        h2_fc.info = {"charge": 0, "spin": 3}
        pot_fc.get_potential_energy(h2_fc)
        assert pot_fc._calc.reset_calls >= 1

        expected_forces = -raw_grad * (Hartree / Bohr)
        calc.calculate(atoms, properties=["forces"])
        assert mock_mf.kernel.call_count == 1 and mock_mf.nuc_grad_method.call_count == 1
        calc.results["forces"][:] = 999.0
        calc.calculate(atoms, properties=["forces"])
        assert mock_mf.nuc_grad_method.call_count == 1
        np.testing.assert_allclose(calc.results["forces"], expected_forces, rtol=1e-12, atol=1e-12)

        got_hess = calc.get_hessian(atoms)
        scale = Hartree / (Bohr**2)
        for a in range(2):
            for b in range(2):
                for i in range(3):
                    for j in range(3):
                        assert got_hess[3 * a + i, 3 * b + j] == pytest.approx(
                            raw_hess[a, b, i, j] * scale, rel=1e-12, abs=1e-12
                        )

        # Reset clears SCF cache; UKS + density_fit + non-convergence error + lazy _load_calculator
        calc.reset()
        assert calc._last_mf is None and calc._last_scf_key is None
        calc_df = PySCFPotential(model_name="b3lyp-d3bj/sto-3g", density_fit=True, charge=1, mult=2)
        bad_mf = MagicMock(converged=False, kernel=MagicMock(return_value=-1.0))
        bad_mf.density_fit.return_value = bad_mf
        fake_pyscf = SimpleNamespace(
            gto=MagicMock(), dft=MagicMock(UKS=MagicMock(return_value=bad_mf))
        )
        with (
            patch("famex.potentials.pyscf_potential.deps.require", return_value=MagicMock()),
            patch.dict(sys.modules, {"pyscf": fake_pyscf}),
            pytest.raises(RuntimeError, match="did not converge"),
        ):
            calc_df.calculate(atoms, properties=["energy"])


def test_potentials_defensive_copy_charge_spin_capability_mock_and_free_energy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regressions for #1 (tensor copy/detach), #2 (charge/spin capability), #26 (Mock), #28 (SO3LR), #93 (free_energy)."""
    from famex.potentials.pet_potential import PETPotential

    # #1: grad-tracking / float64 tensor forces are detached and defensively copied
    raw_storage = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], dtype=np.float64)

    class _GradTensor(FakeTensor):
        def detach(self) -> _GradTensor:
            return self

        def cpu(self) -> _GradTensor:
            return self

        def numpy(self) -> np.ndarray:
            return raw_storage  # view of backend storage

    pot_copy = StatefulDummyBasePotential()
    pot_copy.ensure_loaded()
    pot_copy._calc.get_forces = lambda _a=None: _GradTensor(raw_storage)
    got_f = pot_copy.get_forces(_h2())
    got_f[0, 0] = 999.0
    assert raw_storage[0, 0] == pytest.approx(1.0)

    # #93: free_energy is accepted by calculate() on delegated BasePotential subclasses
    pot_fe = MACEPotential(device="cpu")
    pot_fe._calc = MockCalculator()
    pot_fe.calculate(_h2(), properties=["free_energy"])
    assert "free_energy" in pot_fe.results and pot_fe.results["free_energy"] == pytest.approx(
        pot_fe.results["energy"]
    )

    # #2: capability flags & warn-once + batch forwarding + CalculatorManager + PET model_path
    from famex.core.calculator_manager import CalculatorManager

    mace_mp = MACEPotential(model_name="mace-mp-0", device="cpu")
    mace_omol = MACEPotential(model_name="mace-omol-0", device="cpu")
    pet = PETPotential(device="cpu")
    pet_local_mad = PETPotential(model_path="local_pet_mad.pt", device="cpu")
    pet_local_omol = PETPotential(model_path="local_pet_omol.pth", device="cpu")
    orb_v2 = OrbPotential(model_name="orb-v2", device="cpu")
    orb_omol = OrbPotential(model_name="omol", device="cpu")
    assert mace_mp.supports_charge_spin is False
    assert mace_omol.supports_charge_spin is True
    assert pet.supports_charge_spin is False
    assert pet_local_mad.supports_charge_spin is False
    assert pet_local_omol.supports_charge_spin is True
    assert orb_v2.supports_charge_spin is False
    assert orb_omol.supports_charge_spin is True
    assert _resolve_calculator_batch_defaults(mace_mp).forward_charge_spin is False
    assert _resolve_calculator_batch_defaults(mace_omol).forward_charge_spin is True
    assert _resolve_calculator_batch_defaults(pet).forward_charge_spin is False
    assert _resolve_calculator_batch_defaults(orb_v2).forward_charge_spin is False
    assert _resolve_calculator_batch_defaults(orb_omol).forward_charge_spin is True

    charged = _h2()
    charged.info = {"charge": 1, "spin": 2}
    with caplog.at_level(logging.WARNING, logger="famex.potentials"):
        mace_mp._prepare_evaluation_atoms(charged)
        mace_mp._prepare_evaluation_atoms(charged)
    cs_warnings = [r for r in caplog.records if "does not model net charge" in r.message.lower()]
    assert len(cs_warnings) == 1

    # CalculatorManager.validate_electronic_state also warns once for non-OMol models (#2)
    caplog.clear()
    cm_mp = CalculatorManager(backend="mace", model_name="mace-mp-0", device="cpu")
    with caplog.at_level(logging.WARNING, logger="famex.core.calculator_manager"):
        cm_mp.validate_electronic_state(charged)
        cm_mp.validate_electronic_state(charged)
    cm_warns = [r for r in caplog.records if "does not model net charge" in r.message.lower()]
    assert len(cm_warns) == 1

    # #26: MockCalculator subclasses BasePotential, accepts default_spin=0, copies forces
    assert isinstance(MockCalculator(), BasePotential)
    assert MockCalculator(default_spin=0).default_spin == 0
    mc = MockCalculator()
    h2_m = _h2()
    f1 = mc.get_forces(h2_m)
    f1[0, 0] = 12345.0
    assert mc.get_forces(h2_m)[0, 0] != 12345.0
    h2_m.info = {"charge": 1, "spin": 2}
    assert "info" in mc.check_state(h2_m)

    # #27: PySCFPotential degrades default model when pyscf_dispersion is missing
    caplog.clear()
    with (
        patch("famex.potentials.pyscf_potential.deps.has", return_value=False),
        caplog.at_level(logging.WARNING, logger="famex.potentials.pyscf_potential"),
    ):
        pyscf_fb = PySCFPotential(model_name=None, verbose=0)
    assert pyscf_fb.xc == "b3lyp" and pyscf_fb.basis == "def2-svp"
    assert "pyscf-dispersion is not installed" in caplog.text

    # #28: documented SO3LR class string produces no warning
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="famex.potentials.so3lr_potential"):
        SO3LRPotential(model_name="so3lr.So3lrCalculator", device="cpu")
    assert caplog.records == []
