"""Unit tests for AIMNet2 official-package routing, guardrails, and evaluation."""

from __future__ import annotations

import logging
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase import Atoms

import famex.potentials.aimnet2_potential as aimnet2_mod
from famex.backends.constants import format_install_command, install_package_spec
from famex.backends.model_names import canonicalize_aimnet_model_name
from famex.potentials.aimnet2_potential import (
    AIMNet2Potential,
    is_aimnet2_rxn_model,
    is_closed_shell_aimnet2_model,
    validate_aimnet2_rxn_system,
)
from famex.utils.path_security import PathSecurityError


def _make_aimnet_potential(
    *, model_name: str = "aimnet2-2025", charge: int | None = 0, mult: int | None = 1
) -> AIMNet2Potential:
    pot = AIMNet2Potential(model_name=model_name, charge=charge, mult=mult, device="cpu")
    pot._calc = MagicMock()
    pot._calc.results = {"energy": -76.4, "forces": np.zeros((3, 3))}
    return pot


class TestAimnet2RoutingAndGuardrails:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("aimnet2", "aimnet2"),
            ("aimnet2_wb97m", "aimnet2"),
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
    def test_aliases_canonicalize(self, name: str, expected: str) -> None:
        assert canonicalize_aimnet_model_name(name) == expected

    def test_detectors_validation_and_install_specs(self) -> None:
        assert is_aimnet2_rxn_model("aimnet2-rxn") and is_aimnet2_rxn_model("aimnet2_rxn_2")
        assert not is_aimnet2_rxn_model("aimnet2-nse") and not is_aimnet2_rxn_model("aimnet2")

        assert is_closed_shell_aimnet2_model("aimnet2")
        assert is_closed_shell_aimnet2_model("aimnet2-rxn")
        assert not is_closed_shell_aimnet2_model("aimnet2-nse")
        assert not is_closed_shell_aimnet2_model("aimnet2-nse_1")

        validate_aimnet2_rxn_system(0, [1, 6, 7, 8])
        with pytest.raises(ValueError, match="net-neutral"):
            validate_aimnet2_rxn_system(1, [1, 6, 8])
        with pytest.raises(ValueError, match="H, C, N, O"):
            validate_aimnet2_rxn_system(0, [1, 6, 9])

        assert install_package_spec("aimnet") == "famex[aimnet]"
        assert format_install_command("aimnet") == "pip install famex[aimnet]"
        assert format_install_command("aimnet2") == "pip install famex[aimnet]"

    def test_closed_shell_warning_fires_once_and_nse_stays_silent(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        h2 = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
        pot = _make_aimnet_potential(model_name="aimnet2", charge=0, mult=3)
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            pot._validate_system_for_model(h2)
        assert "aimnet2-nse" in caplog.text

        caplog.clear()
        pot.charge, pot.mult = 1, 2
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            pot._validate_system_for_model(h2)
        assert caplog.records == []

        nse = _make_aimnet_potential(model_name="aimnet2-nse", charge=0, mult=3)
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            nse._validate_system_for_model(h2)
        assert caplog.records == []


class TestAimnet2PackageEvaluation:
    def test_requires_aimnet_package_lazily_on_load(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _require(name: str, **_kwargs: object) -> MagicMock:
            if name == "torch":
                return MagicMock()
            raise ImportError(f"missing {name}")

        monkeypatch.setattr(aimnet2_mod.deps, "require", _require)
        pot = AIMNet2Potential(model_name="aimnet2-nse", device="cpu")
        with pytest.raises(ImportError, match="aimnet"):
            pot._load_calculator()

    def test_sync_and_calculate_copies_results(self) -> None:
        pot = _make_aimnet_potential(charge=-1, mult=2)
        atoms = Atoms("H2O", positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        atoms.info.update({"charge": 0, "spin": 1})

        pot._prepare_evaluation_atoms(atoms)
        assert atoms.info["charge"] == -1 and atoms.info["spin"] == 2
        assert "mult" not in atoms.info
        pot._calc.set_charge.assert_called_once_with(-1)
        pot._calc.set_mult.assert_called_once_with(2)

        pot2 = _make_aimnet_potential()
        he = Atoms("He", positions=[[0.0, 0.0, 0.0]])
        pot2._calc.results = {"energy": -0.5, "forces": np.array([[0.1, 0.0, -0.1]])}
        pot2.calculate(he, properties=["energy", "forces"])
        assert pot2.results["energy"] == -0.5
        np.testing.assert_allclose(pot2.results["forces"], [[0.1, 0.0, -0.1]])
        pot2._calc.calculate.assert_called_once()

    def test_rxn_guardrails_on_calculate(self) -> None:
        pot = _make_aimnet_potential(model_name="aimnet2-rxn", charge=1, mult=2)
        h2o = Atoms("H2O", positions=[[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        with pytest.raises(ValueError, match="net-neutral"):
            pot.calculate(h2o, properties=["energy"])
        pot.charge, pot.mult = 0, 1
        with pytest.raises(ValueError, match="H, C, N, O"):
            pot.calculate(Atoms("HF", positions=[[0, 0, 0], [0, 0, 1]]), properties=["energy"])

    def test_model_path_validated_and_passed_to_aimnet_calculator(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(aimnet2_mod.deps, "require", lambda *_a, **_k: MagicMock())
        for unsafe in ("../escape.jpt", "/abs/$unsafe/model.jpt"):
            with pytest.raises(PathSecurityError):
                AIMNet2Potential(model_path=unsafe, device="cpu")

        monkeypatch.chdir(tmp_path)
        local_ckpt = tmp_path / "custom.jpt"
        local_ckpt.write_bytes(b"fake")

        captured: list[tuple[str, str]] = []
        fake_calcs = types.ModuleType("aimnet.calculators")
        fake_calcs.AIMNet2Calculator = lambda ident, device="cpu": (  # type: ignore[attr-defined]
            captured.append((ident, device)) or MagicMock()
        )
        fake_calcs.AIMNet2ASE = lambda base, charge=0, mult=1: MagicMock(base=base)  # type: ignore[attr-defined]
        fake_pkg = types.ModuleType("aimnet")
        fake_pkg.calculators = fake_calcs  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "aimnet", fake_pkg)
        monkeypatch.setitem(sys.modules, "aimnet.calculators", fake_calcs)

        pot = AIMNet2Potential(model_name="aimnet2-nse", model_path="custom.jpt", device="cpu")
        pot._load_calculator()
        assert captured == [(str(local_ckpt.resolve()), "cpu")]

    def test_base_calc_hessian_when_get_hessian_not_callable(self) -> None:
        pot = _make_aimnet_potential()
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        pot._calc.get_hessian = None
        raw_h = np.eye(6, dtype=np.float64).reshape(1, 2, 3, 2, 3)
        pot._calc.base_calc = MagicMock(return_value={"hessian": raw_h})

        assert pot._should_compute_hessian_first() is True
        np.testing.assert_allclose(pot.get_hessian(atoms), np.eye(6))

        # Regression: aimnet2-rxn validates system before loading checkpoint.
        unloaded_rxn = AIMNet2Potential(model_name="aimnet2-rxn", device="cpu")
        he = Atoms("He", positions=[[0.0, 0.0, 0.0]])
        with (
            patch.object(unloaded_rxn, "_load_calculator") as mock_load,
            pytest.raises(ValueError, match="aimnet2-rxn"),
        ):
            unloaded_rxn.get_potential_energy(he)
        mock_load.assert_not_called()
