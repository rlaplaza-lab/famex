"""AIMNet2 Machine Learning Potential integration via the official ``aimnet`` package."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np
from ase import Atoms

from famex.backends.constants import BACKEND_AIMNET2, DEFAULT_AIMNET2_MODEL
from famex.backends.dependencies import deps
from famex.backends.model_names import canonicalize_aimnet_model_name
from famex.potentials._load_utils import run_with_oom_release, unpack_batch_energy_forces
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import clear_calculator_state, serial_calculate_batch
from famex.utils.device import tensor_to_numpy
from famex.utils.logging import get_famex_logger
from famex.utils.path_security import validate_optional_model_path
from famex.utils.validation import require_non_periodic

logger = get_famex_logger(__name__)

_CLOSED_SHELL_MULT_WARNING = (
    "AIMNet2 model '%s' is closed-shell and ignores spin channels; "
    "for open-shell systems (mult > 1) use --model-name aimnet2-nse."
)
_RXN_ALLOWED_NUMBERS = frozenset({1, 6, 7, 8})
_AIMNET2_BATCH_PROPERTIES = frozenset({"energy", "forces"})
# Cap atoms per dense AIMNet2 batch chunk to bound VRAM usage before OOM chunk-halving.
_AIMNET2_MAX_BATCH_ATOMS = 4096


def _is_aimnet2_family(model_name: str, family: str) -> bool:
    """Return True if ``model_name`` belongs to ``aimnet2-{family}`` (hyphen/underscore/compact)."""
    lowered = canonicalize_aimnet_model_name(model_name).lower()
    normalized = lowered.replace("_", "-")
    return (
        normalized == f"aimnet2-{family}"
        or normalized.startswith(f"aimnet2-{family}-")
        or lowered.startswith(f"aimnet2{family}")
    )


def is_aimnet2_rxn_model(model_name: str) -> bool:
    """Return True if ``model_name`` is an AIMNet2-rxn family alias."""
    return _is_aimnet2_family(model_name, "rxn")


def is_closed_shell_aimnet2_model(model_name: str) -> bool:
    """Return True for AIMNet2 families that lack open-shell (NSE) channels."""
    return not _is_aimnet2_family(model_name, "nse")


def validate_aimnet2_rxn_system(charge: float | int, atomic_numbers: Sequence[int]) -> None:
    """Raise ``ValueError`` if the system is outside AIMNet2-rxn scope (neutral HCNO)."""
    if int(charge) != 0:
        raise ValueError(
            "aimnet2-rxn only supports net-neutral systems (zwitterions OK). "
            "For ions, use --model-name aimnet2 or aimnet2-nse."
        )
    bad = sorted({int(z) for z in atomic_numbers if int(z) not in _RXN_ALLOWED_NUMBERS})
    if bad:
        raise ValueError(
            "aimnet2-rxn only supports elements H, C, N, O "
            f"(atomic numbers {{1, 6, 7, 8}}); found unsupported numbers {bad}. "
            "For broader elements use --model-name aimnet2 or aimnet2-nse."
        )


class AIMNet2Potential(BasePotential):
    """ASE Calculator interface for AIMNet2 via ``aimnet[ase]``."""

    implemented_properties = ["energy", "forces", "hessian"]
    _default_backend = BACKEND_AIMNET2
    _default_model_name = DEFAULT_AIMNET2_MODEL
    _calculate_hessian_first = True

    def __init__(
        self,
        model_name: str = DEFAULT_AIMNET2_MODEL,
        model_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        validate_optional_model_path(model_path, must_exist=False)
        self.model_path: str | None = model_path
        super().__init__(model_name=canonicalize_aimnet_model_name(model_name), **kwargs)

    def _validate_system_for_model(
        self,
        target: Atoms,
        *,
        sync_atoms: bool = True,
        charge_mult: tuple[int, int] | None = None,
    ) -> tuple[int, int]:
        """Validate charge/spin and element/charge guardrails for the active model."""
        if charge_mult is not None:
            charge, mult = charge_mult
        else:
            charge, mult = (
                self._prepare_atoms_charge_spin(target)
                if sync_atoms
                else self._resolve_charge_mult(target)
            )
        if self.model_path is None:
            name = self.model_name or DEFAULT_AIMNET2_MODEL
            if is_aimnet2_rxn_model(name):
                validate_aimnet2_rxn_system(charge, target.numbers)
            if mult > 1 and is_closed_shell_aimnet2_model(name):
                self._warn_once("closed_shell_mult", _CLOSED_SHELL_MULT_WARNING, name)
        return charge, mult

    def _sync_calc_state(self, calc: Any, target: Atoms, charge: int, mult: int) -> None:
        calc_atoms = getattr(calc, "atoms", None)
        if (
            not isinstance(calc_atoms, Atoms)
            or len(calc_atoms) != len(target)
            or not np.array_equal(calc_atoms.numbers, target.numbers)
        ):
            calc.set_atoms(target.copy())
        if getattr(calc, "charge", None) != charge:
            calc.set_charge(charge)
        if getattr(calc, "mult", None) != mult:
            calc.set_mult(mult)

    def _backend_for_property(self, target: Atoms) -> Any | None:
        if self._calc is None:
            self._validate_system_for_model(target, sync_atoms=False)
        return super()._backend_for_property(target)

    def _prepare_evaluation_atoms(
        self, target: Atoms, *, charge_mult: tuple[int, int] | None = None
    ) -> Atoms:
        self.atoms = target
        charge, mult = self._validate_system_for_model(target, charge_mult=charge_mult)
        self._sync_calc_state(self._require_calc(), target, charge, mult)
        return target

    def _load_calculator(self) -> None:
        if self._calc is not None:
            return
        identifier = validate_optional_model_path(
            self.model_path, must_exist=True
        ) or canonicalize_aimnet_model_name(self.model_name)
        with self._load_context(label=self.model_path or self.model_name):
            deps.require("torch", purpose="AIMNet2 potentials")
            deps.require("aimnet", purpose="AIMNet2 potentials")
            from aimnet.calculators import AIMNet2ASE, AIMNet2Calculator

            base = AIMNet2Calculator(identifier, device=self.device)
            init_charge, init_mult = self._resolve_charge_mult(self.atoms)
            self._calc = AIMNet2ASE(base, charge=init_charge, mult=init_mult)

    @property
    def supports_batch_evaluation(self) -> bool:
        """Return True when the underlying AIMNet2Calculator supports dense batched calls."""
        if self._calc is None:
            return deps.has("torch") and deps.has("aimnet")
        return callable(getattr(self._calc, "base_calc", None))

    def _run_dense_batch_chunk(
        self,
        base_calc: Any,
        chunk_atoms: Sequence[Atoms],
        chunk_charges: Sequence[int],
        chunk_mults: Sequence[int],
        *,
        want_energy: bool,
        want_forces: bool,
    ) -> list[dict[str, Any]]:
        """Evaluate a same-atom-count chunk through ``base_calc``."""
        payload: dict[str, Any] = {
            "coord": np.stack([a.positions for a in chunk_atoms], axis=0).astype(
                np.float32, copy=False
            ),
            "numbers": np.stack([a.numbers for a in chunk_atoms], axis=0).astype(
                np.int64, copy=False
            ),
            "charge": np.asarray(chunk_charges, dtype=np.float32),
            "mult": np.asarray(chunk_mults, dtype=np.float32),
        }
        return unpack_batch_energy_forces(
            base_calc(payload, forces=want_forces),
            [len(chunk_atoms[0])] * len(chunk_atoms),
            want_energy=want_energy,
            want_forces=want_forces,
            label="AIMNet2 batch",
        )

    def calculate_batch(
        self,
        atoms_list: Sequence[Atoms],
        properties: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate energies and forces in native dense batches grouped by atom count."""
        items = list(atoms_list)
        if not items:
            return []
        props = self._validate_requested_properties(properties)
        if not set(props).issubset(_AIMNET2_BATCH_PROPERTIES):
            return serial_calculate_batch(self, items, props)

        charges: list[int] = []
        mults: list[int] = []
        groups: dict[int, list[int]] = defaultdict(list)
        for idx, atoms in enumerate(items):
            require_non_periodic(atoms, "AIMNet2Potential")
            c, m = self._validate_system_for_model(atoms, sync_atoms=False)
            charges.append(c)
            mults.append(m)
            groups[len(atoms)].append(idx)

        if not props:
            return [{} for _ in items]
        base_calc = getattr(self._require_calc(), "base_calc", None)
        if not callable(base_calc):
            return serial_calculate_batch(self, items, props)

        want_energy, want_forces = "energy" in props, "forces" in props
        results: list[dict[str, Any]] = [{} for _ in items]

        for n_atoms, group_indices in groups.items():
            if n_atoms == 0:
                for orig_idx in group_indices:
                    entry: dict[str, Any] = {}
                    if want_energy:
                        entry["energy"] = 0.0
                    if want_forces:
                        entry["forces"] = np.empty((0, 3), dtype=np.float64)
                    results[orig_idx] = entry
                continue

            chunk_size = min(len(group_indices), max(1, _AIMNET2_MAX_BATCH_ATOMS // n_atoms))
            pos = 0
            while pos < len(group_indices):
                sub = group_indices[pos : pos + chunk_size]
                chunk_out, oom, _ = run_with_oom_release(
                    partial(
                        self._run_dense_batch_chunk,
                        base_calc,
                        [items[i] for i in sub],
                        [charges[i] for i in sub],
                        [mults[i] for i in sub],
                        want_energy=want_energy,
                        want_forces=want_forces,
                    ),
                    caught=(RuntimeError,),
                    reraise_non_oom=True,
                )
                if oom or chunk_out is None:
                    if len(sub) > 1:
                        chunk_size = max(1, len(sub) // 2)
                        logger.warning("AIMNet2 batch OOM; reducing chunk size to %d.", chunk_size)
                        continue
                    logger.warning(
                        "AIMNet2 batch OOM at chunk size 1; falling back to serial evaluation for item %d.",
                        sub[0],
                    )
                    results[sub[0]] = serial_calculate_batch(self, [items[sub[0]]], props)[0]
                    pos += 1
                    continue
                for orig_idx, entry_out in zip(sub, chunk_out, strict=True):
                    results[orig_idx] = entry_out
                pos += len(sub)

        clear_calculator_state(self)
        return results

    def get_hessian(self, atoms: Atoms | None = None) -> np.ndarray:
        """Return analytical Hessian (3N x 3N, eV/Å²), with FD fallback if unavailable."""
        target, cached, (charge, mult) = self._prepare_hessian_request(
            atoms, prepare_fn=self._validate_system_for_model
        )
        if cached is not None:
            return cached
        calc = self._require_calc()
        self._sync_calc_state(calc, target, charge, mult)
        base_calc = getattr(calc, "base_calc", None)
        if not callable(base_calc):
            return self._finalize_hessian(self._hessian_via_finite_differences())

        def _compute_hessian() -> np.ndarray:
            out = base_calc(
                {
                    "coord": np.asarray(target.positions, dtype=np.float32),
                    "numbers": np.asarray(target.numbers, dtype=np.int64),
                    "charge": float(charge),
                    "mult": float(mult),
                },
                forces=True,
                hessian=True,
            )
            if not isinstance(out, dict) or out.get("hessian") is None:
                raise RuntimeError("aimnet base_calc did not return a hessian")
            self._record_requested_results(
                target, out, ("energy", "forces"), charge_mult=(charge, mult)
            )
            return tensor_to_numpy(out["hessian"])

        return self._compute_hessian_with_fd_fallback(
            target, _compute_hessian, backend_label="AIMNet2"
        )


__all__ = [
    "AIMNet2Potential",
    "is_aimnet2_rxn_model",
    "is_closed_shell_aimnet2_model",
    "validate_aimnet2_rxn_system",
]
