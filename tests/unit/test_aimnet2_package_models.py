"""Unit tests for AIMNet2 dual-path routing and package-model guardrails."""

from __future__ import annotations

import logging
import warnings
from unittest.mock import MagicMock

import pytest
from ase import Atoms

import famex.potentials.aimnet2_potential as aimnet2_mod
from famex.backends.constants import format_install_command, install_package_spec
from famex.potentials.aimnet2_potential import (
    AIMNet2Potential,
    get_model_path,
    is_aimnet2_rxn_model,
    is_aimnet_package_model,
    is_closed_shell_aimnet2_model,
    resolve_aimnet2_backend,
    validate_aimnet2_rxn_system,
    warn_closed_shell_mult,
)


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
            validate_aimnet2_rxn_system(0, [1, 6, 9])  # F

    def test_rxn_accepts_hcno_neutral(self) -> None:
        validate_aimnet2_rxn_system(0, [1, 6, 7, 8])

    def test_closed_shell_mult_warning_once(self, caplog) -> None:
        import logging

        aimnet2_mod._CLOSED_SHELL_MULT_WARNED = False
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            warn_closed_shell_mult("aimnet2", 2)
        assert "aimnet2-nse" in caplog.text
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            warn_closed_shell_mult("aimnet2", 3)
        assert caplog.records == []

    def test_nse_does_not_warn_for_open_shell(self, caplog) -> None:
        import logging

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
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            package_pot._prepare_evaluation(atoms)
        assert caught == []

        aimnet2_mod._CLOSED_SHELL_MULT_WARNED = False
        torch_pot = _bare_potential(model_name="aimnet2", mult=2, uses_package=False)
        with caplog.at_level(logging.WARNING, logger=aimnet2_mod.logger.name):
            torch_pot._prepare_evaluation(atoms)
        assert "aimnet2-nse" in caplog.text
