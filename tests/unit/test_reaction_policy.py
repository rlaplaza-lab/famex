"""Tests for reaction-SMILES policy helpers and import isolation."""

from __future__ import annotations

import importlib

import pytest
from ase import Atoms

from famex.core.charge_spin import extract_charge_spin_from_atoms


def test_reaction_policy_import_does_not_require_embed_package_init() -> None:
    module = importlib.import_module("famex.io.reaction_policy")
    assert hasattr(module, "forbid_multi_arg_reaction_smiles")


def test_path_manager_import_does_not_load_strategies_package() -> None:
    module = importlib.import_module("famex.io.path_manager")
    assert hasattr(module, "PathManager")


def test_forbid_multi_arg_reaction_smiles() -> None:
    from famex.io.reaction_policy import forbid_multi_arg_reaction_smiles

    forbid_multi_arg_reaction_smiles(("C", "O"))
    with pytest.raises(ValueError, match="single string"):
        forbid_multi_arg_reaction_smiles(("C>>O", "extra"))


def test_forbid_reaction_smiles_single_loader() -> None:
    from famex.io.reaction_policy import forbid_reaction_smiles_single_loader

    forbid_reaction_smiles_single_loader("CCO")
    with pytest.raises(ValueError, match="reaction SMILES"):
        forbid_reaction_smiles_single_loader("C>>O")


def test_extract_charge_spin_reads_info_mult() -> None:
    atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]])
    atoms.info["mult"] = 3
    _charge, spin = extract_charge_spin_from_atoms(atoms)
    assert spin == 3
