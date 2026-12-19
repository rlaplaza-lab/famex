"""Unit tests for AIMNet2 routing, package-model guardrails, and autograd Hessian sign."""

from __future__ import annotations

import logging
import warnings
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from ase import Atoms

import famex.potentials.aimnet2_potential as aimnet2_mod
from famex.backends.constants import format_install_command, install_package_spec
from famex.core.exceptions import DependencyError
from famex.potentials.aimnet2_potential import (
    AIMNet2Potential,
    NativeAIMNet2Calculator,
    generate_neighbor_list_numpy,
    get_model_path,
    is_aimnet2_rxn_model,
    is_aimnet_package_model,
    is_closed_shell_aimnet2_model,
    resolve_aimnet2_backend,
    validate_aimnet2_rxn_system,
    warn_closed_shell_mult,
)
from famex.utils.path_security import PathSecurityError


class _SimpleHarmonicModel:
    """Fake model: E = 0.5 * sum(coord^2); Hessian should be the identity."""

    def __init__(self) -> None:
        self.cutoff = 5.0
        self.cutoff_lr = float("inf")

    def eval(self) -> _SimpleHarmonicModel:
        return self

    def parameters(self) -> tuple[Any, ...]:
        return ()

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        import torch

        coord = data["coord"]
        n = coord.shape[0] - 1 if "nbmat" in data and data["nbmat"].shape[0] > 1 else coord.shape[0]
        data["energy"] = 0.5 * (coord[:n] ** 2).sum().unsqueeze(0)
        data["charges"] = torch.zeros_like(coord[:, 0])
        return data


def test_hessian_sign_convention_on_harmonic_potential(monkeypatch: pytest.MonkeyPatch) -> None:
    """NativeAIMNet2Calculator Hessian should yield +I for E = 0.5 * sum(r^2)."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        torch.jit, "load", lambda *_args, **_kwargs: _SimpleHarmonicModel(), raising=False
    )
    calc = NativeAIMNet2Calculator("dummy.jpt", device="cpu")
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    numbers = np.array([8, 1, 1], dtype=np.int64)

    out = calc({"coord": pos, "numbers": numbers, "charge": 0.0, "mult": 1.0}, hessian=True)
    hessian = out["hessian"].detach().cpu().numpy()
    np.testing.assert_allclose(hessian, np.eye(3 * len(pos)), atol=1e-6)


def test_legacy_torchscript_without_jit_load_raises_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PyTorch >=2.16 removes torch.jit.load; legacy .jpt loader raises DependencyError."""
    torch = pytest.importorskip("torch")
    monkeypatch.delattr(torch.jit, "load", raising=False)
    with pytest.raises(DependencyError, match="torch<2.16"):
        NativeAIMNet2Calculator("dummy.jpt", device="cpu")


class TestAimnet2Routing:
    """Alias resolution and backend kind selection."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("aimnet2-2025", "aimnet2-2025"),
            ("aimnet2_2025", "aimnet2-2025"),
            ("aimnet2-nse", "aimnet2-nse"),
            ("aimnet2nse", "aimnet2-nse"),
            ("aimnet2-rxn", "aimnet2-rxn"),
            ("aimnet2rxn", "aimnet2-rxn"),
            ("aimnet2_rxn", "aimnet2-rxn"),
            ("aimnet2-nse_2", "aimnet2-nse_2"),
            ("aimnet2-rxn_1", "aimnet2-rxn_1"),
            ("aimnet2-b973c-2025-d3_0", "aimnet2-b973c-2025-d3_0"),
        ],
    )
    def test_package_aliases_resolve_to_aimnet(self, name: str, expected: str) -> None:
        kind, identifier = resolve_aimnet2_backend(name)
        assert kind == "aimnet"
        assert identifier == expected
        assert is_aimnet_package_model(name)

    @pytest.mark.parametrize(
        "name",
        ["aimnet2", "aimnet2_wb97m", "aimnet2_b973c", "aimnet2-qr"],
    )
    def test_legacy_aliases_are_torchscript(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            aimnet2_mod,
            "get_model_path",
            lambda model_name: f"/fake/{model_name}.jpt",
        )
        kind, identifier = resolve_aimnet2_backend(name)
        assert kind == "torchscript"
        assert identifier.endswith(".jpt")
        assert not is_aimnet_package_model(name)

    def test_get_model_path_rejects_package_aliases(self) -> None:
        with pytest.raises(ValueError, match="official aimnet package"):
            get_model_path("aimnet2-2025")


class TestAimnet2Guardrails:
    """rxn scope checks and closed-shell mult warnings."""

    def test_rxn_detector(self) -> None:
        assert is_aimnet2_rxn_model("aimnet2-rxn")
        assert is_aimnet2_rxn_model("aimnet2rxn")
        assert is_aimnet2_rxn_model("aimnet2_rxn_2")
        assert not is_aimnet2_rxn_model("aimnet2-nse")
        assert not is_aimnet2_rxn_model("aimnet2")

    def test_closed_shell_detector(self) -> None:
        assert is_closed_shell_aimnet2_model("aimnet2")
        assert is_closed_shell_aimnet2_model("aimnet2-2025")
        assert is_closed_shell_aimnet2_model("aimnet2-rxn")
        assert not is_closed_shell_aimnet2_model("aimnet2-nse")
        assert not is_closed_shell_aimnet2_model("aimnet2-nse_1")

    def test_rxn_rejects_nonzero_charge(self) -> None:
        with pytest.raises(ValueError, match="net-neutral"):
            validate_aimnet2_rxn_system(1, [1, 6, 8])

    def test_rxn_rejects_non_hcno(self) -> None:
        with pytest.raises(ValueError, match="H, C, N, O"):
            validate_aimnet2_rxn_system(0, [1, 6, 9])

    def test_rxn_accepts_hcno_neutral(self) -> None:
        validate_aimnet2_rxn_system(0, [1, 6, 7, 8])

    def test_closed_shell_mult_warning_once(self, caplog) -> None:
        aimnet2_mod._CLOSED_SHELL_MULT_WARNED = False
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            warn_closed_shell_mult("aimnet2", 2)
        assert "aimnet2-nse" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            warn_closed_shell_mult("aimnet2", 3)
        assert caplog.records == []

    def test_nse_does_not_warn_for_open_shell(self, caplog) -> None:
        aimnet2_mod._CLOSED_SHELL_MULT_WARNED = False
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            warn_closed_shell_mult("aimnet2-nse", 2)
        assert caplog.records == []


class TestAimnet2PackageLoadErrors:
    """Missing aimnet package yields a clear install message."""

    def test_package_model_requires_aimnet(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(aimnet2_mod.deps, "has", lambda name: name == "torch")

        def _require(name: str, **_kwargs: object) -> MagicMock:
            if name == "torch":
                return MagicMock()
            raise ImportError(f"missing {name}")

        monkeypatch.setattr(aimnet2_mod.deps, "require", _require)

        with pytest.raises(ImportError, match="aimnet"):
            pot = AIMNet2Potential(model_name="aimnet2-nse", device="cpu")
            pot._load_calculator()

    def test_install_spec_for_aimnet(self) -> None:
        assert install_package_spec("aimnet") == "famex[aimnet]"
        assert format_install_command("aimnet") == "pip install famex[aimnet]"


class TestAimnet2RxnValidationOnCalculate:
    """FAMEX pre-checks fire before package evaluation."""

    def test_rxn_charge_rejected_on_calculate(self) -> None:
        pot = AIMNet2Potential.__new__(AIMNet2Potential)
        pot.model_name = "aimnet2-rxn"
        pot.charge = 1
        pot.mult = 1
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        with pytest.raises(ValueError, match="net-neutral"):
            pot._validate_system_for_model(atoms)

    def test_rxn_elements_rejected_on_calculate(self) -> None:
        pot = AIMNet2Potential.__new__(AIMNet2Potential)
        pot.model_name = "aimnet2-rxn"
        pot.charge = 0
        pot.mult = 1
        atoms = Atoms("HF", positions=[[0, 0, 0], [0, 0, 1]])
        with pytest.raises(ValueError, match="H, C, N, O"):
            pot._validate_system_for_model(atoms)


def _bare_potential(
    *,
    model_name: str = "aimnet2-2025",
    charge: int = 0,
    mult: int = 1,
    uses_package: bool = True,
) -> AIMNet2Potential:
    """Minimal AIMNet2Potential stub for evaluation-path unit tests."""
    pot = AIMNet2Potential.__new__(AIMNet2Potential)
    pot.model_name = model_name
    pot.charge = charge
    pot.mult = mult
    pot.device = "cpu"
    pot.atoms = None
    pot.results = {}
    pot._results_atoms_copy = None
    pot._results_charge_mult = None
    pot._uses_aimnet_package = uses_package
    pot._calc = MagicMock()
    pot._calc.results = {"energy": -76.4, "forces": [[0.0, 0.0, 0.0]]}
    return pot


class TestAimnet2PackageEvaluation:
    """Package path syncs FAMEX charge/mult and copies calculator results."""

    def test_sync_overwrites_conflicting_atoms_info(self) -> None:
        pot = _bare_potential(charge=-1, mult=3)
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        atoms.info["charge"] = 0
        atoms.info["spin"] = 1
        atoms.info["mult"] = 1
        pot.atoms = atoms

        pot._sync_package_charge_mult()

        assert atoms.info["charge"] == -1
        assert atoms.info["spin"] == 3
        assert atoms.info["mult"] == 3
        pot._calc.set_charge.assert_called_once_with(-1)
        pot._calc.set_mult.assert_called_once_with(3)

    def test_package_calculate_copies_results(self) -> None:
        pot = _bare_potential()
        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])
        pot._calc.results = {
            "energy": -0.5,
            "forces": [[0.1, 0.0, -0.1]],
        }

        pot.calculate(atoms, properties=["energy", "forces"])

        assert pot.results["energy"] == -0.5
        assert pot.results["forces"] == [[0.1, 0.0, -0.1]]
        pot._calc.calculate.assert_called_once()
        assert atoms.info["charge"] == 0
        assert atoms.info["spin"] == 1
        assert atoms.info["mult"] == 1

    def test_prepare_warns_only_on_torchscript_path(self, caplog) -> None:
        aimnet2_mod._CLOSED_SHELL_MULT_WARNED = False
        atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]])

        package_pot = _bare_potential(model_name="aimnet2-2025", mult=2)
        with (
            warnings.catch_warnings(record=True) as caught,
            caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name),
        ):
            warnings.simplefilter("always")
            package_pot._prepare_evaluation_atoms(atoms)
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings == []
        assert "aimnet2-nse" not in caplog.text

        aimnet2_mod._CLOSED_SHELL_MULT_WARNED = False
        torch_pot = _bare_potential(model_name="aimnet2", mult=2, uses_package=False)
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            torch_pot._prepare_evaluation_atoms(atoms)
        assert "aimnet2-nse" in caplog.text


class TestAimnet2SecurityAndBatchNeighborFixes:
    """Neighbor list mol_idx isolation, diagonal mask, and path hardening."""

    def test_generate_neighbor_list_isolates_molecules_without_spatial_offset(self) -> None:
        positions = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.74, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.74, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        mol_idx = np.array([0, 0, 1, 1], dtype=np.int64)
        nbmat = generate_neighbor_list_numpy(positions, cutoff=float("inf"), mol_idx=mol_idx)

        assert list(nbmat[0]) == [1]
        assert list(nbmat[1]) == [0]
        assert list(nbmat[2]) == [3]
        assert list(nbmat[3]) == [2]
        assert list(nbmat[4]) == [4]

    def test_generate_neighbor_list_diagonal_mask_allows_close_atoms(self) -> None:
        positions = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=np.float64)
        nbmat = generate_neighbor_list_numpy(positions, cutoff=5.0)
        assert list(nbmat[0]) == [1]
        assert list(nbmat[1]) == [0]

    def test_get_model_path_rejects_unknown_remote_and_escaping_symlink(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValueError, match="Unknown AIMNet2 model"):
            get_model_path("unknown_remote_model_xyz")

        work_dir = tmp_path / "work"
        work_dir.mkdir()
        outside = tmp_path / "secret.jpt"
        outside.write_bytes(b"data")
        link = work_dir / "escape.jpt"
        link.symlink_to(outside)

        monkeypatch.chdir(work_dir)
        with pytest.raises(PathSecurityError):
            get_model_path("escape.jpt")

    def test_calculate_batch_raises_type_error_for_non_native_calc(self) -> None:
        pot = _bare_potential(model_name="aimnet2", uses_package=False)
        pot._batch_probe_failed = False
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        with pytest.raises(TypeError, match="Expected NativeAIMNet2Calculator"):
            pot.calculate_batch([atoms])


class TestAimnet2ChargeSpinModelPathAndScalarEnergy:
    """Consistency of default_charge/default_spin/model_path/batch & 0-d energy."""

    def test_default_charge_spin_and_atoms_info_resolution_across_paths(self) -> None:
        class _FakeTensor:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def detach(self) -> _FakeTensor:
                return self

            def cpu(self) -> _FakeTensor:
                return self

            def numpy(self) -> np.ndarray:
                return self._arr

        seen: list[dict[str, object]] = []

        class _FakeNative(NativeAIMNet2Calculator):
            def __init__(self) -> None:
                pass

            def __call__(self, data, forces=False, hessian=False):
                seen.append(dict(data))
                n = len(data["coord"])
                if "mol_idx" in data:
                    n_sys = int(np.max(data["mol_idx"])) + 1
                    return {
                        "energy": _FakeTensor(np.full(n_sys, -1.5, dtype=np.float64)),
                        "forces": _FakeTensor(np.zeros((n, 3), dtype=np.float64)),
                    }
                out = {
                    "energy": _FakeTensor(np.array(-1.5, dtype=np.float64)),
                    "forces": _FakeTensor(np.zeros((n, 3), dtype=np.float64)),
                }
                if hessian:
                    out["hessian"] = _FakeTensor(np.eye(3 * n, dtype=np.float64))
                return out

        pot = AIMNet2Potential.__new__(AIMNet2Potential)
        pot.model_name = "aimnet2"
        pot.device = "cpu"
        pot.charge = None
        pot.mult = None
        pot.default_charge = 1
        pot.default_spin = 2
        pot.model_path = None
        pot.atoms = None
        pot.results = {}
        pot._results_atoms_copy = None
        pot._results_charge_mult = None
        pot._uses_aimnet_package = False
        pot._batch_probe_failed = False
        pot._calc = _FakeNative()

        a_default = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        a_info = Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]])
        a_info.info["charge"] = -1
        a_info.info["mult"] = 3

        pot.calculate(a_default, properties=["energy", "forces"])
        assert type(pot.results["energy"]) is float
        assert pot.results["energy"] == pytest.approx(-1.5)
        assert seen[-1]["charge"] == 1.0
        assert seen[-1]["mult"] == 2.0

        pot.calculate(a_info, properties=["energy"])
        assert seen[-1]["charge"] == -1.0
        assert seen[-1]["mult"] == 3.0

        pot.get_hessian(a_info)
        assert seen[-1]["charge"] == -1.0
        assert seen[-1]["mult"] == 3.0

        batch_out = pot.calculate_batch([a_default, a_info], properties=["energy", "forces"])
        assert len(batch_out) == 2
        np.testing.assert_allclose(seen[-1]["charge"], [1.0, -1.0])
        np.testing.assert_allclose(seen[-1]["mult"], [2.0, 3.0])

        pot.charge = 2
        pot.mult = 4
        pot.calculate_batch([a_info], properties=["energy"])
        np.testing.assert_allclose(seen[-1]["charge"], [2.0])
        np.testing.assert_allclose(seen[-1]["mult"], [4.0])

    def test_model_path_honored_and_validated(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(aimnet2_mod.deps, "require", lambda *_a, **_k: MagicMock())

        with pytest.raises(PathSecurityError):
            AIMNet2Potential(model_path="../escape.jpt", device="cpu")
        with pytest.raises(PathSecurityError):
            AIMNet2Potential(model_path="/abs/$unsafe/model.jpt", device="cpu")

        monkeypatch.chdir(tmp_path)
        local_ckpt = tmp_path / "custom.jpt"
        local_ckpt.write_bytes(b"fake")

        captured: list[tuple[str, str]] = []

        def _fake_native(path: str, device: str = "cpu") -> MagicMock:
            captured.append((path, device))
            return MagicMock()

        monkeypatch.setattr(aimnet2_mod, "NativeAIMNet2Calculator", _fake_native)
        pot = AIMNet2Potential(model_name="aimnet2-nse", model_path="custom.jpt", device="cpu")
        pot._load_calculator()
        assert captured == [(str(local_ckpt.resolve()), "cpu")]
        assert pot._uses_aimnet_package is False
