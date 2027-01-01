"""Unit tests for BasePotential, MockCalculator, and ML/QM potential wrappers."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.constraints import Hookean
from ase.units import Bohr, Hartree

from famex.analysis.symmetry import MolecularSymmetry, MolecularSymmetryPolicy
from famex.backends.constants import BACKEND_MACE, BACKEND_ORB, DEFAULT_SO3LR_MODEL
from famex.backends.model_names import (
    canonicalize_aimnet_model_name,
    format_unsupported_charge_spin_warning,
    parse_mace_model_name,
    parse_pet_model_name,
    parse_pyscf_model_name,
)
from famex.backends.registry import create_calculator
from famex.core.exceptions import DependencyError
from famex.optimizers.ase_wrappers import SymmetryCalculatorWrapper
from famex.potentials import BasePotential, MockCalculator
from famex.potentials._load_utils import load_backend_calculator
from famex.potentials.aimnet2_potential import is_aimnet2_rxn_model, is_closed_shell_aimnet2_model
from famex.potentials.mace_potential import MACEPotential
from famex.potentials.orb_potential import OrbPotential, _resolve_orb_loader
from famex.potentials.pet_potential import PETPotential
from famex.potentials.pyscf_potential import PySCFPotential, xc_needs_dispersion
from famex.potentials.so3lr_potential import SO3LRPotential
from famex.potentials.tblite_potential import TBLitePotential
from famex.potentials.torchsim_batch import _BatchChargeSpinConfig, _resolve_torchsim_context
from famex.potentials.uma_potential import UMAPotential
from tests.helpers import (
    FakeTensor,
    QuadraticCalculator,
    ResettableBackendStub,
    StatefulDummyBasePotential,
    water_c2v_atoms,
)
from tests.helpers import h2_atoms as _h2

H2_POS = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]


def _mock_ase_calc(
    *,
    energy: float = -1.0,
    forces: np.ndarray | None = None,
    hessian: Any = None,
    **extra: Any,
) -> MagicMock:
    f = np.zeros((2, 3)) if forces is None else forces
    calc = MagicMock()
    calc.results = {"energy": energy, "forces": f}
    calc.get_potential_energy.return_value = energy
    calc.get_forces.return_value = f
    if hessian is not None:
        calc.results["hessian"] = hessian
        calc.get_hessian.return_value = hessian
    for k, v in extra.items():
        setattr(calc, k, v)
    return calc


class TestBasePotentialAndMock:
    def test_base_potential_init_and_lazy_load(self) -> None:
        pot = BasePotential(implemented_properties=["energy", "forces"])
        assert pot.implemented_properties == ["energy", "forces"]
        with pytest.raises(ValueError, match="No atoms provided"):
            pot.calculate(atoms=None)
        assert pot.atoms is None
        with pytest.raises(NotImplementedError, match="_load_calculator"):
            pot.ensure_loaded()

        calls = {"n": 0}

        def _load() -> None:
            calls["n"] += 1
            pot._calc = "loaded_calc"

        pot._load_calculator = _load  # type: ignore[method-assign]
        assert pot.ensure_loaded() == "loaded_calc"
        assert pot.ensure_loaded() == "loaded_calc"
        assert calls["n"] == 1

    def test_base_potential_state_invalidation_and_none_non_poisoning(self) -> None:
        pot = BasePotential(implemented_properties=["energy", "forces"])
        a1, a2 = _h2(0.74), _h2(1.20)
        pot.results = {"energy": -1.0, "stale": 42}
        pot._begin_calculate(a1)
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

    def test_base_potential_charge_spin_validation_and_invalidation(self) -> None:
        pot = BasePotential(implemented_properties=["energy", "forces"])
        a3 = _h2()
        a3.info = {"charge": 0, "spin": 0}
        with pytest.raises(ValueError, match="Spin multiplicity must be >= 1"):
            pot._resolve_charge_mult(a3)
        a3.info = {"charge": 0, "spin": 1}
        pot._record_results(a3, energy=-1.0)
        a3.info["charge"] = 1
        assert pot.get_property("energy", a3, allow_calculation=False) is None
        for bad_kwargs, match in (
            ({"charge": True}, "charge must be an integer"),
            ({"device": "cpu", "charge": "bad"}, "Invalid charge"),
        ):
            with pytest.raises(ValueError, match=match):
                BasePotential(**bad_kwargs)  # type: ignore[arg-type]

    def test_base_potential_geometry_change_and_implemented_properties(self) -> None:
        pot2 = BasePotential(implemented_properties=["energy", "forces"])
        pot2._calc = _mock_ase_calc(energy=-1.0)
        assert pot2.get_potential_energy(_h2(0.74)) == pytest.approx(-1.0)
        a_new = _h2(1.20)
        pot2.get_forces(a_new)
        assert pot2.get_property("energy", a_new, allow_calculation=False) is None
        assert pot2.get_property("forces", a_new, allow_calculation=False) is not None
        prev_atoms = pot2.atoms
        with pytest.raises(PropertyNotImplementedError, match="stress"):
            pot2.get_property("stress", _h2(1.5), allow_calculation=True)
        assert pot2.atoms is prev_atoms
        for unsupported in ("energy", "charges", "dipole"):
            with pytest.raises(PropertyNotImplementedError, match=unsupported):
                BasePotential(device="cpu").get_property(
                    unsupported, a_new, allow_calculation=(unsupported != "energy")
                )

    def test_base_potential_charges_and_dipole_delegation(self) -> None:
        a_fe = _h2()
        pot_cd = BasePotential(
            device="cpu", implemented_properties=["energy", "forces", "charges", "dipole"]
        )
        cd_backend = _mock_ase_calc()
        cd_backend.get_charges.return_value = np.array([-0.2, 0.2])
        cd_backend.get_dipole_moment.return_value = np.array([0.0, 0.0, 0.5])
        pot_cd._calc = cd_backend
        np.testing.assert_allclose(pot_cd.get_charges(a_fe), [-0.2, 0.2])
        np.testing.assert_allclose(pot_cd.get_dipole_moment(a_fe), [0.0, 0.0, 0.5])
        np.testing.assert_allclose(pot_cd.get_property("charges", a_fe), [-0.2, 0.2])
        np.testing.assert_allclose(pot_cd.get_property("dipole", a_fe), [0.0, 0.0, 0.5])
        cd_backend.get_charges.assert_called_once()
        cd_backend.get_dipole_moment.assert_called_once()

    def test_prepare_hessian_request_tracks_electronic_state_changes(self) -> None:
        pot_cm = StatefulDummyBasePotential()
        pot_cm._calc = ResettableBackendStub()
        for cm, resets in (((1, 2), 0), ((0, 1), 1)):
            h2_cm = _h2()
            h2_cm.info = {"charge": cm[0], "spin": cm[1]}
            pot_cm._prepare_hessian_request(h2_cm)
            assert pot_cm._calc.reset_calls == resets
            assert pot_cm._backend_charge_mult == cm

    def test_force_consistent_free_energy_cache_and_error_clearing(self) -> None:
        a_fe = _h2()
        mc_fc = MockCalculator()
        e_fc = mc_fc.get_potential_energy(a_fe, force_consistent=True)
        assert mc_fc.results["free_energy"] == pytest.approx(e_fc)
        assert mc_fc.results["energy"] == pytest.approx(e_fc)
        assert "forces" in mc_fc.results
        with patch.object(mc_fc, "calculate", wraps=mc_fc.calculate) as spy_mc:
            assert mc_fc.get_potential_energy(a_fe, force_consistent=True) == pytest.approx(e_fc)
        spy_mc.assert_not_called()

        pot_fc = StatefulDummyBasePotential()
        h2_fc = _h2()
        h2_fc.info = {"charge": 0, "spin": 1}
        pot_fc.get_potential_energy(h2_fc, force_consistent=True)
        h2_fc.info = {"charge": 0, "spin": 3}
        pot_fc.get_potential_energy(h2_fc)
        assert pot_fc._calc is not None
        assert pot_fc._calc.reset_calls >= 1

        fail_backend = _mock_ase_calc(energy=-2.0, forces=np.ones((2, 3)))
        fail_backend.calculation_required.return_value = False
        pot_err = BasePotential(device="cpu", implemented_properties=["energy", "forces"])
        pot_err._calc = fail_backend
        assert pot_err.get_property("free_energy", a_fe) == pytest.approx(-2.0)
        assert pot_err.get_potential_energy(a_fe, force_consistent=True) == pytest.approx(-2.0)
        fail_backend.get_potential_energy.assert_called_once()
        assert "forces" in pot_err.results

        # Real ASE Calculator without "free_energy" in implemented_properties must not raise PropertyNotImplementedError.
        from ase.calculators.calculator import Calculator as ASECalc

        class _NoFreeEnergyASECalc(ASECalc):
            implemented_properties = ["energy", "forces"]

            def calculate(self, atoms=None, properties=("energy",), system_changes=()):
                super().calculate(atoms, properties, system_changes)
                self.results = {"energy": -3.5, "forces": np.zeros((len(self.atoms), 3))}

        pot_real = BasePotential(device="cpu", implemented_properties=["energy", "forces"])
        pot_real._calc = _NoFreeEnergyASECalc()
        assert pot_real.get_potential_energy(_h2(), force_consistent=True) == pytest.approx(-3.5)
        assert pot_real.get_property("free_energy", _h2()) == pytest.approx(-3.5)

        fail_backend.get_forces.side_effect = RuntimeError("scf failed")
        with pytest.raises(RuntimeError, match="scf failed"):
            pot_err.get_forces(_h2(1.4))
        assert pot_err.results == {}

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

        for err_cls in (AttributeError, KeyError, TypeError, NotImplementedError):
            with patch.object(
                calc, "_hessian_via_finite_differences", return_value=np.eye(6)
            ) as mfd:
                h = calc._compute_hessian_with_fd_fallback(
                    a1,
                    lambda _e=err_cls: (_ for _ in ()).throw(_e("api drift")),
                    backend_label="Dummy",
                )
                assert h.shape == (6, 6)
                assert mfd.call_count == 1

        calc._record_results(a1, energy=-1.23)
        calc._begin_calculate(a2)
        assert calc._results_atoms_copy is None
        assert calc._results_charge_mult is None
        assert calc.check_state(a2)

    def test_state_reset_hessian_cache_and_delegated_fd_fallback(
        self, h2_equilibrium_molecule: Atoms
    ) -> None:
        water = water_c2v_atoms()
        pot = StatefulDummyBasePotential()
        energy, forces = pot.get_potential_energy(water), pot.get_forces(water)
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
        assert wrapped.results == {}
        assert pot.results == {}
        assert pot._calc.reset_calls == reset_before + 1

        h2 = h2_equilibrium_molecule.copy()
        pot2 = StatefulDummyBasePotential()
        e_neutral = pot2.get_potential_energy(h2)
        assert pot2._calc is not None
        assert pot2._calc.reset_calls == 0
        h2.info.update({"charge": 1, "spin": 2})
        e_cation = pot2.get_potential_energy(h2)
        assert e_cation - e_neutral == pytest.approx(0.25)
        assert pot2._calc.reset_calls == 1
        assert pot2.get_potential_energy(h2) == pytest.approx(e_cation)
        assert pot2._calc.reset_calls == 1
        h2.info.update({"charge": 0, "spin": 1})
        pot2.calculate(h2, properties=["energy"])
        assert pot2._calc.reset_calls == 2

        so3lr = SO3LRPotential(device="cpu")
        so3lr._calc, so3lr._hessian_calc = ResettableBackendStub(), ResettableBackendStub()
        so3lr._reset_backend_calculators()
        assert so3lr._calc.reset_calls == 1
        assert so3lr._hessian_calc.reset_calls == 1

        uma = UMAPotential(device="cpu")
        uma._calc = ResettableBackendStub()
        uma._fairchem_calc = ResettableBackendStub()
        uma._d3_only_calc = ResettableBackendStub()
        uma._reset_backend_calculators()
        assert all(s.reset_calls == 1 for s in (uma._calc, uma._fairchem_calc, uma._d3_only_calc))

        class _FallbackPot(BasePotential):
            implemented_properties = ["energy", "forces", "hessian"]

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
        assert calc.charge == -2
        assert isinstance(calc.charge, int)
        assert calc.copy().charge == -2
        water = water_c2v_atoms()
        calc.calculate(water)
        assert calc.atoms is not None
        assert {"energy", "forces"}.issubset(calc.results)
        far_pair = Atoms("He2", positions=[[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
        calc.calculate(far_pair)
        assert np.isfinite(calc.results["energy"])
        assert calc.results["forces"].shape == (2, 3)
        with pytest.raises(PropertyNotImplementedError, match="hessian"):
            calc.calculate(water, properties=["hessian"])
        with pytest.raises(ValueError, match="atoms cannot be None"):
            MockCalculator().calculate(atoms=None, properties=["energy"])

        for exc, match in (
            (DependencyError("fairchem", "UMA", "pip install fairchem-core"), "Missing dependency"),
            (AttributeError("missing attr"), "missing attr"),
        ):
            with (
                pytest.raises(type(exc), match=match),
                load_backend_calculator("uma", "uma-s-1p2", quiet=False),
            ):
                raise exc

    @pytest.mark.parametrize("potential_cls", [PETPotential, UMAPotential])
    def test_get_forces_delegates_once_caches_and_rejects_none(
        self, potential_cls: type[BasePotential]
    ) -> None:
        atoms = _h2()
        expected = np.zeros((2, 3))
        backend = _mock_ase_calc(forces=expected)
        pot = potential_cls(device="cpu")
        pot._calc = backend

        np.testing.assert_array_equal(pot.get_forces(atoms), expected)
        np.testing.assert_array_equal(pot.get_forces(atoms), expected)
        backend.get_forces.assert_called_once()

        pot.reset()
        backend.get_forces.return_value = None
        with pytest.raises(RuntimeError, match="did not return forces"):
            pot.get_forces(atoms)


class TestPETPotential:
    def test_init_and_checkpoint_path(self, tmp_path) -> None:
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

    def test_load_exported_model_torchsim_hessian_and_release(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ckpt = tmp_path / "model.ckpt"
        ckpt.write_bytes(b"fake")
        created_calls: list[dict[str, Any]] = []
        param = SimpleNamespace(grad_flag=True)
        param.requires_grad_ = lambda f: setattr(param, "grad_flag", f)
        fake_model = SimpleNamespace(
            eval_called=False,
            parameters=lambda: [param],
            eval=lambda: setattr(fake_model, "eval_called", True) or fake_model,
        )

        def _make_upet(**kw: Any) -> SimpleNamespace:
            created_calls.append(kw)
            return SimpleNamespace(_model=fake_model)

        for name, mod in {
            "upet.ase": SimpleNamespace(UPETCalculator=_make_upet),
            "metatomic_ase": SimpleNamespace(MetatomicCalculator=lambda m, **kw: ("mc", m, kw)),
            "metatomic_torchsim": SimpleNamespace(MetatomicModel=lambda m, **kw: ("ts", m, kw)),
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr("famex.potentials.pet_potential.deps.require", lambda *_a, **_k: None)

        pot_ver = PETPotential(model_name="pet-mad-s@1.5.0", device="cpu")
        pot_ver._load_calculator()
        assert created_calls[-1] == {"model": "pet-mad-s", "version": "1.5.0", "device": "cpu"}

        pot_ckpt = PETPotential(model_path=str(ckpt), device="cpu")
        pot_ckpt._load_calculator()
        assert created_calls[-1] == {"checkpoint_path": str(ckpt.resolve()), "device": "cpu"}

        exported = pot_ckpt._load_exported_atomistic_model()
        assert exported is fake_model
        assert not param.grad_flag
        assert fake_model.eval_called
        assert pot_ckpt._build_torchsim_model()[0] == "ts"
        assert pot_ckpt._ensure_hessian_calculator()[0] == "mc"

        pot_ckpt._release_for_reload()
        assert pot_ckpt._calc is None
        assert pot_ckpt._hessian_calc is None
        assert pot_ckpt._exported_atomistic_model is None

        pot_missing = PETPotential(device="cpu")
        pot_missing._calc = SimpleNamespace(_model=None)
        with pytest.raises(RuntimeError, match="exported atomistic '_model'"):
            pot_missing._load_exported_atomistic_model()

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
    def test_mace_model_name_parsing_and_charge_spin_propagation(self) -> None:
        for name, expected in (
            ("mace-mp-0", ("mp", "medium")),
            ("mace-mp-small", ("mp", "small")),
            ("mace-off23", ("off", "medium")),
            ("mace-off23-large", ("off", "large")),
            ("mace-omol-0", ("omol", None)),
        ):
            assert parse_mace_model_name(name) == expected
        with pytest.raises(ValueError, match="Unknown MACE model"):
            parse_mace_model_name("not-a-valid-mace-model")

        pot = MACEPotential(device="cpu", charge=-1, mult=2)
        pot._calc = _mock_ase_calc(
            energy=-2.0, hessian=np.eye(6), models=[MagicMock(), MagicMock()]
        )
        assert pot._torchsim_batch_allowed() is False
        assert pot.get_torchsim_model() is None
        assert _resolve_torchsim_context(pot)[1] == _BatchChargeSpinConfig(0, 1, -1, 2, False)

        for idx, fn in enumerate(
            (lambda a: pot.calculate(a), pot.get_potential_energy, pot.get_forces, pot.get_hessian)
        ):
            a = _h2(0.74 + 0.05 * idx)
            fn(a)
            assert a.info["charge"] == -1
            assert a.info["spin"] == 2

    def test_mace_hessian_symmetrization_and_fd_fallback(self) -> None:
        water = water_c2v_atoms()
        raw = np.arange(81, dtype=np.float64).reshape(9, 9)
        for payload, expected in (
            (raw, 0.5 * (raw + raw.T)),
            (raw.reshape(9, 3, 3), 0.5 * (raw + raw.T)),
            ([np.eye(9) * 2.0, np.eye(9) * 6.0], np.eye(9) * 4.0),
            (FakeTensor(np.eye(9) * 2.0), np.eye(9) * 2.0),
        ):
            p = MACEPotential(device="cpu")
            p._calc = _mock_ase_calc(hessian=payload)
            np.testing.assert_allclose(p.get_hessian(water), expected)
            np.testing.assert_allclose(p.get_hessian(water), expected)
            assert p._calc.get_hessian.call_count == 1

        fd_pot = MACEPotential(device="cpu")
        fd_pot._calc = MockCalculator()
        fd_pot._torchsim_probe_failed = True
        hess_fd = fd_pot.get_hessian(_h2())
        assert hess_fd.shape == (6, 6)
        assert np.all(np.isfinite(hess_fd))

    def test_mace_loader_dispatch_torchsim_builder_and_missing_dep(self) -> None:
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

        with patch("famex.potentials.orb_potential.deps.require") as mock_req:
            pot = OrbPotential(model_name="omol", device="cpu", default_charge=0, default_spin=1)
            mock_req.assert_not_called()
        assert pot.needs_hessian is True
        assert not hasattr(pot, "spin")

        atoms = water_c2v_atoms()
        atoms.info.update({"charge": 2, "spin": 3})
        pot._prepare_atoms_charge_spin(atoms)
        assert atoms.info["charge"] == 2
        assert atoms.info["spin"] == 3
        OrbPotential(charge=-1, mult=2, device="cpu")._prepare_atoms_charge_spin(atoms)
        assert atoms.info["charge"] == -1
        assert atoms.info["spin"] == 2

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
        assert orb_fd._compile_model is True
        assert h_fd.shape == (6, 6)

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
                mock_evict.assert_called_once_with(orb)
            else:
                mock_evict.assert_not_called()

    def test_orb_load_and_torchsim_builder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_torch = SimpleNamespace(float32="float32", float64="float64", device=lambda d: d)
        mock_calc_inst = _mock_ase_calc(energy=-4.2, conservative=True)
        mock_calc_inst.model = MagicMock()
        mock_calc_inst.adapter = "fake_adapter"
        pretrained_mod = SimpleNamespace(
            orb_v3_conservative_omol=MagicMock(return_value=(MagicMock(), "fake_adapter"))
        )
        calc_mod = SimpleNamespace(ORBCalculator=MagicMock(return_value=mock_calc_inst))
        ff_mod = SimpleNamespace(
            pretrained=pretrained_mod,
            inference=SimpleNamespace(calculator=calc_mod),
        )
        captured_ts: dict[str, Any] = {}
        ts_orb_mod = SimpleNamespace(OrbModel=lambda **kw: captured_ts.update(kw) or "ts_orb_model")
        for k, v in {
            "torch": fake_torch,
            "orb_models": SimpleNamespace(forcefield=ff_mod),
            "orb_models.forcefield": ff_mod,
            "orb_models.forcefield.pretrained": pretrained_mod,
            "orb_models.forcefield.inference": ff_mod.inference,
            "orb_models.forcefield.inference.calculator": calc_mod,
            "torch_sim.models.orb": ts_orb_mod,
        }.items():
            monkeypatch.setitem(sys.modules, k, v)

        with patch("famex.potentials.orb_potential.deps.require") as mock_req:
            pot = OrbPotential(model_name="omol", device="cpu", charge=0, mult=1)
            h2 = _h2()
            assert pot.get_potential_energy(h2) == pytest.approx(-4.2)
            assert BACKEND_ORB in [c.args[0] for c in mock_req.call_args_list]
            assert pot.get_forces(h2).shape == (2, 3)

            assert pot._build_torchsim_model() == "ts_orb_model"
            assert captured_ts["compute_forces"] is True
            assert captured_ts["compute_stress"] is False
            assert captured_ts["atoms_adapter"] == "fake_adapter"

    def test_orb_autograd_hessian(self, monkeypatch: pytest.MonkeyPatch) -> None:
        torch = pytest.importorskip("torch")
        reg_mod = SimpleNamespace(compute_gradient_forces_and_stress=lambda *a, **kw: (a, kw))
        ff_mod = SimpleNamespace(models=SimpleNamespace(conservative_regressor=reg_mod))
        for k, v in {
            "orb_models": SimpleNamespace(forcefield=ff_mod),
            "orb_models.forcefield": ff_mod,
            "orb_models.forcefield.models": ff_mod.models,
            "orb_models.forcefield.models.conservative_regressor": reg_mod,
        }.items():
            monkeypatch.setitem(sys.modules, k, v)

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

        pot = OrbPotential(model_name="omol", device="cpu", charge=0, mult=1)
        pot._calc = _mock_ase_calc(energy=-4.2, conservative=True)
        pot._calc.model = _FakeConservativeModel()
        pot._calc.adapter = SimpleNamespace(
            from_ase_atoms=lambda **_kw: SimpleNamespace(
                node_features={
                    "positions": torch.tensor(H2_POS, dtype=torch.float32, requires_grad=True)
                }
            )
        )
        pot._calc.max_num_neighbors = 20
        pot._calc.edge_method = "knn"
        pot._calc.half_supercell = False
        pot._calc.device = "cpu"
        np.testing.assert_allclose(pot.get_hessian(_h2()), np.eye(6), atol=1e-5)

    def test_uma_torchsim_builder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured_uma: dict[str, Any] = {}
        fake_torch = SimpleNamespace(float32="float32", float64="float64", device=lambda d: d)
        for name, mod in {
            "torch": fake_torch,
            "torch_sim": SimpleNamespace(),
            "torch_sim.models": SimpleNamespace(),
            "torch_sim.models.fairchem": SimpleNamespace(
                FairChemModel=lambda **kw: captured_uma.update(kw) or "ts_uma_model"
            ),
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)

        uma = UMAPotential(device="cpu", task_name="omol")
        uma._calc = MagicMock(name="loaded_calc")
        uma.predictor = SimpleNamespace(model=None)
        assert uma._build_torchsim_model() == "ts_uma_model"
        assert (captured_uma["compute_forces"], captured_uma["compute_stress"]) == (True, False)

    def test_so3lr_load_hessian_warnings_and_release(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert "hessian" in SO3LRPotential.implemented_properties
        assert "stress" not in SO3LRPotential.implemented_properties

        with caplog.at_level(logging.WARNING, logger="famex.potentials.so3lr_potential"):
            for name in ("   ", "so3lr", DEFAULT_SO3LR_MODEL.upper()):
                SO3LRPotential(model_name=name, device="cpu")
            assert caplog.records == []
            SO3LRPotential(model_name="custom-ignored", device="cpu")
            assert "custom-ignored" in caplog.text

        mock_inner = _mock_ase_calc(
            energy=-5.5, forces=np.ones((2, 3)), hessian=np.eye(6).reshape(2, 3, 2, 3)
        )
        so3lr_mod = SimpleNamespace(So3lrCalculator=MagicMock(return_value=mock_inner))
        monkeypatch.setitem(sys.modules, "so3lr", so3lr_mod)
        with patch("famex.potentials.so3lr_potential.deps.require", return_value=so3lr_mod):
            pot = SO3LRPotential(device="cpu", charge=-1, mult=2)
            h2 = _h2()
            pot.atoms = h2
            pot.calculate(atoms=None, properties=None)
            assert h2.info["charge"] == -1
            assert h2.info["spin"] == 2
            assert "open_shell" in pot._warned_keys
            assert pot.get_potential_energy(h2) == pytest.approx(-5.5)
            np.testing.assert_allclose(pot.get_forces(h2), np.ones((2, 3)))
            np.testing.assert_allclose(pot.get_hessian(h2), np.eye(6))
            assert pot.get_property("hessian", h2, allow_calculation=False) is not None

            periodic = Atoms("H2", positions=H2_POS, cell=[10, 10, 10], pbc=True)
            with pytest.raises(ValueError, match="non-periodic"):
                pot.get_potential_energy(periodic)

            pot._release_for_reload()
            assert pot._calc is None
            assert pot._hessian_calc is None
            sentinel = object()
            pot._hessian_calc = sentinel
            assert pot._get_so3lr(hessian=True) is sentinel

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
            assert isinstance(calc, TBLitePotential)
            assert (calc.charge, calc.mult) == (-1, 2)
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

        mock_calc = _mock_ase_calc(energy=-1.1)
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
        assert xc_needs_dispersion("b3lyp-d3bj")
        assert not xc_needs_dispersion("b3lyp")

        atoms = _h2()
        calc = PySCFPotential(model_name="b3lyp/sto-3g", density_fit=False, verbose=0)
        energy_ha = -1.174474
        raw_grad = np.array([[0.12, -0.05, 0.03], [-0.12, 0.05, -0.03]], dtype=float)
        h00 = np.array([[0.41, 0.02, -0.03], [0.02, 0.52, 0.04], [-0.03, 0.04, 0.63]])
        h11 = np.array([[0.74, -0.05, 0.06], [-0.05, 0.85, -0.07], [0.06, -0.07, 0.96]])
        h01 = np.array([[0.11, 0.12, 0.13], [0.21, 0.22, 0.23], [0.31, 0.32, 0.33]])
        raw_hess = np.zeros((2, 2, 3, 3), dtype=float)
        raw_hess[0, 0], raw_hess[1, 1], raw_hess[0, 1], raw_hess[1, 0] = h00, h11, h01, h01.T

        mock_mf = MagicMock(converged=True, e_tot=energy_ha)
        mock_mf.kernel.return_value = energy_ha
        mock_mf.nuc_grad_method.return_value = MagicMock(kernel=MagicMock(return_value=raw_grad))
        mock_mf.Hessian.return_value = MagicMock(kernel=MagicMock(return_value=raw_hess))
        calc._calc = calc._pyscf_dft = MagicMock(RKS=MagicMock(return_value=mock_mf))
        calc._pyscf_gto = MagicMock()

        with pytest.raises(PropertyNotImplementedError, match="stress"):
            calc.calculate(atoms, properties=["stress"])

        calc.calculate(atoms, properties=["energy"])
        assert calc.results["energy"] == pytest.approx(energy_ha * Hartree, rel=1e-12)
        assert "forces" not in calc.results
        mock_mf.nuc_grad_method.assert_not_called()

        calc.calculate(atoms, properties=["energy", "hessian"])
        calc.calculate(atoms, properties=["energy", "hessian"])
        assert mock_mf.Hessian.call_count == 1

        expected_forces = -raw_grad * (Hartree / Bohr)
        calc.calculate(atoms, properties=["forces"])
        assert mock_mf.kernel.call_count == 1
        assert mock_mf.nuc_grad_method.call_count == 1
        calc.results["forces"][:] = 999.0
        calc.calculate(atoms, properties=["forces"])
        assert mock_mf.nuc_grad_method.call_count == 1
        np.testing.assert_allclose(calc.results["forces"], expected_forces, rtol=1e-12, atol=1e-12)

        np.testing.assert_allclose(
            calc.get_hessian(atoms),
            raw_hess.transpose(0, 2, 1, 3).reshape(6, 6) * (Hartree / (Bohr**2)),
            rtol=1e-12,
            atol=1e-12,
        )

        calc.reset()
        assert calc._last_mf is None
        assert calc._last_scf_key is None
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

    def test_pyscf_get_hessian_cache_hit_updates_atoms_and_rejects_periodic(self) -> None:
        calc = PySCFPotential(model_name="b3lyp/sto-3g", density_fit=False, verbose=0)
        raw_hess = np.zeros((2, 2, 3, 3), dtype=float)
        raw_hess[0, 0] = np.eye(3) * 0.5
        raw_hess[1, 1] = np.eye(3) * 0.5
        mock_mf = MagicMock(converged=True, e_tot=-1.1)
        mock_mf.kernel.return_value = -1.1
        mock_mf.Hessian.return_value = MagicMock(kernel=MagicMock(return_value=raw_hess))
        calc._calc = calc._pyscf_dft = MagicMock(RKS=MagicMock(return_value=mock_mf))
        calc._pyscf_gto = MagicMock()

        a1 = _h2()
        a2 = _h2()
        h1 = calc.get_hessian(a1)
        assert calc.atoms is a1
        assert mock_mf.Hessian.call_count == 1

        h2_cached = calc.get_hessian(a2)
        assert calc.atoms is a2
        assert mock_mf.Hessian.call_count == 1
        np.testing.assert_allclose(h2_cached, h1)

        periodic = Atoms("H2", positions=H2_POS, cell=[10.0, 10.0, 10.0], pbc=True)
        with pytest.raises(ValueError, match="non-periodic"):
            calc.get_hessian(periodic)

    def test_pyscf_get_hessian_fd_fallback_preserves_equilibrium_and_raises_on_scf_failure(
        self,
    ) -> None:
        calc = PySCFPotential(
            model_name="b3lyp/sto-3g", density_fit=False, charge=1, mult=2, verbose=0
        )

        class _FakeMole:
            def __init__(self) -> None:
                self.atom: list[tuple[str, tuple[float, float, float]]] = []

            def build(self) -> None:
                return None

        def _make_uks(mol: _FakeMole) -> MagicMock:
            pos = np.array([xyz for _sym, xyz in mol.atom], dtype=float)
            # Quadratic in Å converted to Hartree / (Hartree/Bohr) so exact FD Hessian is I_6 eV/Å².
            e_ev = 0.5 * float(np.sum(pos**2))
            e_ha = e_ev / Hartree
            grad_ha_per_bohr = pos / (Hartree / Bohr)
            mf = MagicMock(converged=True, e_tot=e_ha)
            mf.kernel.return_value = e_ha
            mf.nuc_grad_method.return_value = MagicMock(
                kernel=MagicMock(return_value=grad_ha_per_bohr)
            )
            mf.Hessian.return_value = MagicMock(
                kernel=MagicMock(
                    side_effect=ValueError("cannot reshape array of size 0 into shape (0,0,0)")
                )
            )
            return mf

        calc._pyscf_gto = SimpleNamespace(Mole=_FakeMole)
        calc._calc = calc._pyscf_dft = SimpleNamespace(UKS=_make_uks)

        atoms = _h2()
        eq_pos = atoms.get_positions().copy()
        expected_e = 0.5 * float(np.sum(eq_pos**2))
        expected_f = -eq_pos

        calc.calculate(atoms, properties=["energy", "forces", "hessian"])
        assert calc.results["energy"] == pytest.approx(expected_e, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(calc.results["forces"], expected_f, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(calc.results["hessian"], np.eye(6), atol=1e-4)

        # SCF non-convergence must raise directly without invoking FD fallback.
        calc_fail = PySCFPotential(
            model_name="b3lyp/sto-3g", density_fit=False, charge=1, mult=2, verbose=0
        )
        bad_mf = MagicMock(converged=False)
        bad_mf.kernel.return_value = -1.0
        calc_fail._pyscf_gto = SimpleNamespace(Mole=_FakeMole)
        calc_fail._calc = calc_fail._pyscf_dft = SimpleNamespace(UKS=MagicMock(return_value=bad_mf))
        with (
            patch.object(calc_fail, "_hessian_via_finite_differences") as mock_fd,
            pytest.raises(RuntimeError, match="did not converge"),
        ):
            calc_fail.get_hessian(atoms)
        mock_fd.assert_not_called()

    @pytest.mark.slow
    def test_pyscf_live_h2_plus_get_hessian_fd_fallback(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        pytest.importorskip("pyscf")
        h2_plus = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.06]])
        pot = PySCFPotential(
            model_name="b3lyp/sto-3g",
            density_fit=False,
            charge=1,
            mult=2,
            verbose=0,
        )
        with caplog.at_level(logging.WARNING, logger="famex.potentials.pyscf_potential"):
            hess = pot.get_hessian(h2_plus)
        assert hess.shape == (6, 6)
        assert np.all(np.isfinite(hess))
        np.testing.assert_allclose(hess, hess.T, atol=1e-10)
        assert any("finite differences" in rec.message.lower() for rec in caplog.records)


def test_aimnet2_model_name_classification_and_canonicalization() -> None:
    assert canonicalize_aimnet_model_name("aimnet2_nse") == "aimnet2-nse"
    assert canonicalize_aimnet_model_name("aimnet2_nse_2") == "aimnet2_nse_2"
    assert canonicalize_aimnet_model_name("aimnet2-nse-s") == "aimnet2-nse-s"
    assert canonicalize_aimnet_model_name("aimnet2-rxn-2") == "aimnet2-rxn-2"

    assert is_closed_shell_aimnet2_model("aimnet2_nse") is False
    assert is_closed_shell_aimnet2_model("aimnet2_nse_2") is False
    assert is_closed_shell_aimnet2_model("aimnet2-nse-s") is False
    assert is_closed_shell_aimnet2_model("aimnet2-rxn-2") is True

    assert is_aimnet2_rxn_model("aimnet2_nse") is False
    assert is_aimnet2_rxn_model("aimnet2_nse_2") is False
    assert is_aimnet2_rxn_model("aimnet2-nse-s") is False
    assert is_aimnet2_rxn_model("aimnet2-rxn-2") is True


def test_get_forces_defensive_copy_from_tensor_storage() -> None:
    raw_storage = np.array([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]], dtype=np.float64)
    pot_copy = StatefulDummyBasePotential()
    pot_copy.ensure_loaded()
    pot_copy._calc.get_forces = lambda _a=None: FakeTensor(raw_storage)
    got_f = pot_copy.get_forces(_h2())
    got_f[0, 0] = 999.0
    assert raw_storage[0, 0] == pytest.approx(1.0)


def test_mace_free_energy_property_delegation() -> None:
    pot_fe = MACEPotential(device="cpu")
    pot_fe._calc = MockCalculator()
    pot_fe.calculate(_h2(), properties=["free_energy"])
    assert pot_fe.results["free_energy"] == pytest.approx(pot_fe.results["energy"])


def test_backend_charge_spin_capability_and_batch_forwarding() -> None:
    mace_mp = MACEPotential(model_name="mace-mp-0", device="cpu")
    with patch("famex.potentials.torchsim_batch.deps.has", return_value=False):
        for pot_obj, expected_cs, check_batch in (
            (mace_mp, False, True),
            (MACEPotential(model_name="mace-omol-0", device="cpu"), True, True),
            (PETPotential(device="cpu"), False, True),
            (PETPotential(model_path="local_pet_mad.pt", device="cpu"), False, False),
            (PETPotential(model_path="local_pet_omol.pth", device="cpu"), True, False),
            (OrbPotential(model_name="orb-v2", device="cpu"), False, True),
            (OrbPotential(model_name="omol", device="cpu"), True, True),
        ):
            assert pot_obj.supports_charge_spin is expected_cs
            if check_batch:
                assert _resolve_torchsim_context(pot_obj)[1].forward_charge_spin is expected_cs


def test_unsupported_charge_spin_warning_consistency(caplog: pytest.LogCaptureFixture) -> None:
    from famex.core.calculator_manager import CalculatorManager

    charged = _h2()
    charged.info = {"charge": 1, "spin": 2}

    # Named model: BasePotential._warn_if_charge_spin_unsupported vs CalculatorManager.
    _, expected_mace_msg = format_unsupported_charge_spin_warning(
        "mace", model_name="mace-mp-0", charge=1, mult=2
    )
    mace_mp = MACEPotential(model_name="mace-mp-0", device="cpu")
    with caplog.at_level(logging.WARNING, logger="famex.potentials"):
        mace_mp._prepare_evaluation_atoms(charged)
        mace_mp._prepare_evaluation_atoms(charged)
    pot_mace_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert pot_mace_msgs == [expected_mace_msg]

    caplog.clear()
    cm_mp = CalculatorManager(backend="mace", model_name="mace-mp-0", device="cpu")
    with caplog.at_level(logging.WARNING, logger="famex.core.calculator_manager"):
        cm_mp.validate_electronic_state(charged)
        cm_mp.validate_electronic_state(charged)
    cm_mace_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert cm_mace_msgs == [expected_mace_msg]
    assert pot_mace_msgs == cm_mace_msgs

    # model_path fallback when model_name is None.
    _, expected_path_msg = format_unsupported_charge_spin_warning(
        "pet", model_name=None, model_path="local_pet_mad.pt", charge=1, mult=2
    )
    assert "local_pet_mad.pt" in expected_path_msg
    caplog.clear()
    pet_path_pot = BasePotential(backend="pet", model_name=None, device="cpu")
    pet_path_pot.model_path = "local_pet_mad.pt"  # type: ignore[attr-defined]
    with caplog.at_level(logging.WARNING, logger="famex.potentials"):
        pet_path_pot._warn_if_charge_spin_unsupported(1, 2)
        pet_path_pot._warn_if_charge_spin_unsupported(1, 2)
    pot_path_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert pot_path_msgs == [expected_path_msg]

    caplog.clear()
    cm_pet = CalculatorManager(
        backend="pet", model_name=None, model_path="local_pet_mad.pt", device="cpu"
    )
    with caplog.at_level(logging.WARNING, logger="famex.core.calculator_manager"):
        cm_pet.validate_electronic_state(charged)
        cm_pet.validate_electronic_state(charged)
    cm_path_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert cm_path_msgs == [expected_path_msg]
    assert pot_path_msgs == cm_path_msgs


def test_mock_calculator_defensive_copy_and_info_state_change() -> None:
    assert isinstance(MockCalculator(), BasePotential)
    assert MockCalculator(default_spin=0).default_spin == 0
    mc = MockCalculator()
    h2_m = _h2()
    f1 = mc.get_forces(h2_m)
    f1[0, 0] = 12345.0
    assert mc.get_forces(h2_m)[0, 0] != 12345.0
    h2_m.info = {"charge": 1, "spin": 2}
    assert "info" in mc.check_state(h2_m)


def test_pyscf_default_dispersion_dependency_error() -> None:
    pyscf_default = PySCFPotential(model_name=None, verbose=0)
    assert (pyscf_default.xc, pyscf_default.basis) == ("b3lyp-d3bj", "def2-svp")
    with (
        patch(
            "famex.potentials.pyscf_potential.deps.require",
            side_effect=lambda name, **_kw: (
                (_ for _ in ()).throw(
                    DependencyError(
                        "pyscf_dispersion", "dispersion", "pip install pyscf-dispersion"
                    )
                )
                if name == "pyscf_dispersion"
                else MagicMock()
            ),
        ),
        pytest.raises(DependencyError, match="pyscf_dispersion"),
    ):
        pyscf_default._load_calculator()
