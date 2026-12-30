"""Differentiable SE(3) MLIP rigid docking strategy under ``target='minima', strategy='dock'``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, replace
from typing import Any

from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.dock.rigid_dock import (
    DockResult,
    RigidDockConfig,
    dock_complex_mlip,
    dock_reaction_endpoints_mlip,
    dock_reaction_mlip,
)
from famex.io.reaction import get_bonds
from famex.io.reaction_mapping import connected_components
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_OPT_STEPS,
    canonicalize_optimizer_name,
)
from famex.strategies.helpers import (
    attach_frequency_fields,
    profiler_section,
    run_single_point_frequencies_no_cleanup,
    warn_if_constraints_ignored,
)
from famex.strategies.kwargs_policy import DOCK_MINIMA_RUN_KEYS, take_allowed_kwargs
from famex.strategies.local import LocalMinimaStrategy
from famex.utils.logging import get_famex_logger
from famex.utils.validation import is_finite_number, require_int_at_least, require_positive_float

logger = get_famex_logger(__name__)

_DOCK_CONFIG_FIELDS: tuple[str, ...] = tuple(
    f.name for f in fields(RigidDockConfig) if f.name not in {"max_steps", "fmax"}
)
_DOCK_MINIMA_ALLOWED_KEYS: frozenset[str] = DOCK_MINIMA_RUN_KEYS | frozenset(_DOCK_CONFIG_FIELDS)


def _normalize_reactive_pairs(raw: Any) -> list[tuple[int, int]]:
    if raw is None:
        return []
    pairs: list[tuple[int, int]] = []
    for item in raw:
        parts = [p.strip() for p in item.split(",")] if isinstance(item, str) else list(item)
        if len(parts) != 2:
            raise ValueError(f"Invalid reactive_pair {item!r}; expected 2 atom indices")
        pairs.append((int(parts[0]), int(parts[1])))
    return pairs


def _dispatch_docking(
    atoms_seq: Sequence[Atoms],
    primary: Atoms,
    calc: Any,
    reactive_pairs: Sequence[tuple[int, int]],
    config: RigidDockConfig,
) -> tuple[Atoms, list[Atoms], DockResult | None, list[Atoms] | None, int, dict[str, Any]]:
    """Dispatch standalone multi-fragment docking vs single-sided/bilateral reaction docking."""
    endpoints: list[Atoms] | None = None
    mobile_idx = 0
    if len(atoms_seq) < 2:
        dock_res = dock_complex_mlip(
            primary, calculator=calc, reactive_pairs=reactive_pairs, config=config
        )
    else:
        r_atoms, p_atoms = atoms_seq[0], atoms_seq[-1]
        r_bonds, p_bonds = get_bonds(r_atoms), get_bonds(p_atoms)
        r_multi = len(connected_components(len(r_atoms), r_bonds)) > 1
        p_multi = len(connected_components(len(p_atoms), p_bonds)) > 1
        if r_multi and p_multi:
            if reactive_pairs:
                logger.warning("reactive_pairs is ignored for bilateral multi-fragment docking")
            prepared = [a.copy() for a in atoms_seq]
            prepared[0].info["bonds"], prepared[-1].info["bonds"] = r_bonds, p_bonds
            bilateral_stats: dict[str, Any] = {}
            bilateral = dock_reaction_endpoints_mlip(
                prepared, calculator=calc, config=config, stats_out=bilateral_stats
            )
            return bilateral[0].copy(), list(bilateral), None, bilateral, 0, bilateral_stats
        if not (r_multi or p_multi):
            raise ValueError(
                "minima:dock requires at least one multi-fragment structure "
                "(pass two or more fragments, e.g. 'A.B' or 'frag1.xyz frag2.xyz')"
            )
        mobile, ref = (r_atoms, p_atoms) if r_multi else (p_atoms, r_atoms)
        dock_res = dock_reaction_mlip(
            mobile,
            ref,
            calculator=calc,
            reactive_pairs=list(reactive_pairs) or None,
            config=config,
        )
        best_copy = dock_res.best_atoms.copy()
        endpoints = [best_copy, p_atoms.copy()] if r_multi else [r_atoms.copy(), best_copy]
        mobile_idx = 0 if r_multi else -1

    stats: dict[str, Any] = {
        "n_screened": dock_res.n_screened,
        "n_refined": dock_res.n_refined,
        "n_opt_steps": dock_res.n_opt_steps,
    }
    return dock_res.best_atoms.copy(), list(dock_res.poses), dock_res, endpoints, mobile_idx, stats


class DockMinimaStrategy(BaseStrategy):
    """Differentiable SE(3) MLIP rigid docking strategy (``minima:dock``)."""

    metadata = StrategyMetadata(
        name="minima:dock",
        target="minima",
        strategy="dock",
        description=(
            "Differentiable SE(3) MLIP rigid-body docking for two or more "
            "fragments (standalone complexes or reaction endpoints)"
        ),
        aliases=["dock"],
        requires_multiple_structures=False,
    )

    def run(
        self,
        atoms_list: Sequence[Atoms],
        fmax: float = DEFAULT_FMAX,
        steps: int | None = None,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Dock two or more molecular fragments rigidly on the MLIP PES."""
        atoms_seq = list(atoms_list)
        self.validate_inputs(atoms_seq)
        fmax = require_positive_float("fmax", fmax)
        run_extra = take_allowed_kwargs(kwargs, _DOCK_MINIMA_ALLOWED_KEYS, context="minima:dock")
        temp_raw = run_extra.get("temperature")
        temperature = (
            STANDARD_TEMPERATURE_K
            if temp_raw is None
            else require_positive_float("temperature", temp_raw)
        )
        effective_cleanup = bool(
            getattr(self.explorer, "cleanup_frequencies", False)
            if cleanup_frequencies is None
            else cleanup_frequencies
        )

        raw_base_cfg = getattr(self.explorer, "dock_config", None)
        base_config = (
            raw_base_cfg if isinstance(raw_base_cfg, RigidDockConfig) else RigidDockConfig()
        )
        dock_steps = (
            base_config.max_steps if steps is None else require_int_at_least("steps", steps, 0)
        )
        relax_steps_budget = DEFAULT_OPT_STEPS if steps is None else dock_steps

        cfg_kwargs: dict[str, Any] = {
            k: (tuple(run_extra[k]) if k == "reactive_window_scale" else run_extra[k])
            for k in _DOCK_CONFIG_FIELDS
            if run_extra.get(k) is not None
        }
        config = replace(base_config, max_steps=dock_steps, fmax=fmax, **cfg_kwargs)

        relax_docked = bool(run_extra.get("relax_docked", False))
        record_history = bool(run_extra.get("record_history", False))
        run_freq = bool(calculate_frequencies or effective_cleanup)
        if not relax_docked:
            raw_opt = run_extra.get("local_optimizer_name")
            if raw_opt is not None and canonicalize_optimizer_name(
                str(raw_opt), target="minima"
            ) != canonicalize_optimizer_name("default", target="minima"):
                logger.warning(
                    "Ignoring local_optimizer_name=%r for minima:dock because relax_docked=False.",
                    raw_opt,
                )
            warn_if_constraints_ignored(
                self.explorer, atoms_seq, "minima:dock rigid docking when relax_docked=False"
            )

        primary = atoms_seq[0].copy()
        with profiler_section(self.profiler, "calculator_setup"):
            calc = self.explorer._create_and_attach_calculator(
                primary, needs_hessian=run_freq, use_manager_symmetry=False
            )

        with profiler_section(self.profiler, "rigid_docking"):
            best, poses, dock_res, docked_endpoints, mobile_idx, dock_stats = _dispatch_docking(
                atoms_seq,
                primary,
                calc,
                _normalize_reactive_pairs(run_extra.get("reactive_pairs")),
                config,
            )

        dock_opt_steps = int(dock_stats.get("n_opt_steps", 0))
        if self.profiler is not None and dock_opt_steps:
            self.profiler.increment_call("optimizer_steps", dock_opt_steps)

        best.calc = calc
        extra: dict[str, Any] = {
            "poses": poses,
            "dock_mode": "mlip",
            "n_screened": dock_stats["n_screened"],
            "n_refined": dock_stats["n_refined"],
        }
        relax_steps = 0
        converged = (
            dock_res.converged if dock_res is not None else bool(dock_stats.get("converged", True))
        )

        if relax_docked:
            bilateral_endpoints = (
                docked_endpoints
                if dock_res is None and docked_endpoints is not None and len(docked_endpoints) >= 2
                else None
            )
            relax_targets = (
                [bilateral_endpoints[0], bilateral_endpoints[-1]]
                if bilateral_endpoints is not None
                else [best]
            )
            raw_v = run_extra.get("verbose")
            local_res = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler).run(
                atoms_list=relax_targets,
                fmax=fmax,
                steps=relax_steps_budget,
                calculate_frequencies=calculate_frequencies,
                cleanup_frequencies=effective_cleanup,
                temperature=temperature,
                record_history=record_history,
                local_optimizer_name=run_extra.get("local_optimizer_name", "default"),
                verbose=int(getattr(self.explorer, "verbose", 1) if raw_v is None else raw_v),
            )
            if local_res.get("optimization_trajectory") is not None:
                extra["optimization_trajectory"] = local_res["optimization_trajectory"]
            if local_res.get("frequency_cleanup") is not None:
                extra["frequency_cleanup"] = local_res["frequency_cleanup"]
            raw_steps = local_res.get("steps_taken")
            relax_steps = sum(
                int(s)
                for s in (raw_steps if isinstance(raw_steps, list) else [raw_steps])
                if is_finite_number(s)
            )
            raw_conv = local_res.get("converged", True)
            converged = (
                all(bool(c) for c in raw_conv) if isinstance(raw_conv, list) else bool(raw_conv)
            )
            if bilateral_endpoints is not None:
                opt_pair = local_res["optimized_atoms"]
                best = opt_pair[0]
                docked_endpoints = list(bilateral_endpoints)
                docked_endpoints[0], docked_endpoints[-1] = opt_pair[0].copy(), opt_pair[1].copy()
                poses = list(docked_endpoints)
                extra["poses"] = poses
                if "frequency_analysis" in local_res:
                    extra.update(
                        {
                            k: local_res[k]
                            for k in ("frequency_analysis", "is_minimum", "free_energy_correction")
                            if k in local_res
                        }
                    )
            else:
                best = local_res["optimized_atoms"]
                attach_frequency_fields(
                    extra, local_res.get("frequency_analysis"), result_key="is_minimum"
                )
                if docked_endpoints is not None:
                    docked_endpoints = list(docked_endpoints)
                    docked_endpoints[mobile_idx] = best.copy()
        else:
            if record_history and len(poses) >= 2:
                extra["optimization_trajectory"] = list(poses)
            run_single_point_frequencies_no_cleanup(
                best,
                self.explorer,
                calculate_frequencies=calculate_frequencies,
                cleanup_frequencies=effective_cleanup,
                temperature=temperature,
                context="minima:dock with relax_docked=False",
                target_dict=extra,
                result_key="is_minimum",
                profiler=self.profiler,
            )

        if dock_res is not None:
            extra["energies"] = [float(e) for e in dock_res.energies]
            if dock_res.interaction_energies is not None:
                extra["interaction_energies"] = [float(e) for e in dock_res.interaction_energies]
            if dock_res.fragment_energies is not None:
                extra["fragment_energies"] = list(dock_res.fragment_energies)
        if docked_endpoints is not None:
            extra["docked_endpoints"] = docked_endpoints

        result = self.prepare_result(
            optimized_atoms=best,
            steps_taken=dock_opt_steps + relax_steps,
            converged=converged,
            trajectory=list(poses),
            **extra,
        )
        return self._merge_profiler_results(result)


REGISTRY.register(DockMinimaStrategy)

__all__ = ["DockMinimaStrategy"]
