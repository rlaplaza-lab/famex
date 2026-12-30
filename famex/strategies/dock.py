"""Differentiable SE(3) MLIP rigid docking strategy under ``target='minima', strategy='dock'``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.dock.rigid_dock import (
    DockResult,
    RigidDockConfig,
    dock_complex_mlip,
    dock_reaction_mlip,
)
from famex.io.reaction import get_bonds
from famex.io.reaction_align import dock_reaction_endpoints_mlip
from famex.io.reaction_mapping import connected_components
from famex.optimizers.constants import DEFAULT_FMAX, DEFAULT_OPT_STEPS
from famex.strategies.helpers import (
    attach_frequency_fields,
    coerce_step_count,
    profiler_section,
    resolve_cleanup_frequencies,
    resolve_temperature,
    resolve_verbose,
    run_frequency_analysis_for_atoms,
)
from famex.strategies.kwargs_policy import (
    DOCK_CONFIG_FIELDS as _DOCK_CONFIG_FIELDS,
)
from famex.strategies.kwargs_policy import (
    DOCK_MINIMA_RUN_KEYS,
    take_allowed_kwargs,
)
from famex.strategies.local import LocalMinimaStrategy
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_int_at_least, require_positive_float

logger = get_famex_logger(__name__)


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
) -> tuple[Atoms, list[Atoms], DockResult | None, list[Atoms] | None, int, dict[str, int]]:
    """Dispatch standalone multi-fragment docking vs single-sided/bilateral reaction docking."""
    if len(atoms_seq) < 2:
        dock_res = dock_complex_mlip(
            primary, calculator=calc, reactive_pairs=reactive_pairs, config=config
        )
        stats = {
            "n_screened": dock_res.n_screened,
            "n_refined": dock_res.n_refined,
            "n_opt_steps": dock_res.n_opt_steps,
        }
        return dock_res.best_atoms.copy(), list(dock_res.poses), dock_res, None, 0, stats

    r_atoms, p_atoms = atoms_seq[0], atoms_seq[-1]
    r_bonds, p_bonds = get_bonds(r_atoms), get_bonds(p_atoms)
    r_multi = len(connected_components(len(r_atoms), r_bonds)) > 1
    p_multi = len(connected_components(len(p_atoms), p_bonds)) > 1
    if r_multi and p_multi:
        if reactive_pairs:
            logger.warning("reactive_pairs is ignored for bilateral multi-fragment docking")
        bilateral_stats: dict[str, int] = {}
        endpoints = dock_reaction_endpoints_mlip(
            atoms_seq, calculator=calc, config=config, stats_out=bilateral_stats
        )
        return endpoints[0].copy(), list(endpoints), None, endpoints, 0, bilateral_stats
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
        reactive_pairs=list(reactive_pairs) if reactive_pairs else None,
        config=config,
    )
    best = dock_res.best_atoms.copy()
    endpoints = [best.copy(), p_atoms.copy()] if r_multi else [r_atoms.copy(), best.copy()]
    stats = {
        "n_screened": dock_res.n_screened,
        "n_refined": dock_res.n_refined,
        "n_opt_steps": dock_res.n_opt_steps,
    }
    return best, list(dock_res.poses), dock_res, endpoints, (0 if r_multi else -1), stats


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
        steps: int = DEFAULT_OPT_STEPS,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Dock two or more molecular fragments rigidly on the MLIP PES."""
        atoms_seq = list(atoms_list)
        self.validate_inputs(atoms_seq)
        fmax = require_positive_float("fmax", fmax)
        steps = require_int_at_least("steps", steps, 0)
        run_extra = take_allowed_kwargs(kwargs, DOCK_MINIMA_RUN_KEYS, context="minima:dock")
        temperature = resolve_temperature(run_extra, default=STANDARD_TEMPERATURE_K)
        effective_cleanup = resolve_cleanup_frequencies(cleanup_frequencies, self.explorer)
        cfg_kwargs: dict[str, Any] = {
            k: run_extra[k]
            for k in _DOCK_CONFIG_FIELDS
            if k in run_extra and run_extra[k] is not None
        }
        if "reactive_window_scale" in cfg_kwargs:
            cfg_kwargs["reactive_window_scale"] = tuple(cfg_kwargs["reactive_window_scale"])
        config = RigidDockConfig(max_steps=steps, fmax=fmax, **cfg_kwargs)

        relax_docked = bool(run_extra.get("relax_docked", False))
        record_history = bool(run_extra.get("record_history", False))
        run_freq = bool(calculate_frequencies or effective_cleanup)
        if not relax_docked and effective_cleanup:
            logger.warning(
                "cleanup_frequencies=True requested for minima:dock with relax_docked=False; "
                "computing frequencies without mode-following cleanup."
            )
        primary = atoms_seq[0].copy()
        with profiler_section(self.profiler, "calculator_setup"):
            calc = self.explorer._create_and_attach_calculator(
                primary,
                needs_hessian=run_freq,
                use_manager_symmetry=False,
            )

        with profiler_section(self.profiler, "rigid_docking"):
            best, poses, dock_res, docked_endpoints, mobile_idx, dock_stats = _dispatch_docking(
                atoms_seq,
                primary,
                calc,
                _normalize_reactive_pairs(run_extra.get("reactive_pairs")),
                config,
            )

        best.calc = calc
        freq_result: dict[str, Any] | None = None
        cleanup_summary: Any = None
        opt_trajectory: Any = None
        relax_steps = 0
        converged = True
        if relax_docked:
            local_res = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler).run(
                atoms_list=[best],
                fmax=fmax,
                steps=steps,
                calculate_frequencies=calculate_frequencies,
                cleanup_frequencies=effective_cleanup,
                temperature=temperature,
                record_history=record_history,
                local_optimizer_name=run_extra.get("local_optimizer_name", "default"),
                verbose=resolve_verbose(run_extra, self.explorer),
            )
            best = local_res["optimized_atoms"]
            freq_result = local_res.get("frequency_analysis")
            cleanup_summary = local_res.get("frequency_cleanup")
            opt_trajectory = local_res.get("optimization_trajectory")
            relax_steps = coerce_step_count(local_res.get("steps_taken"))
            converged = bool(local_res.get("converged", True))
            if docked_endpoints is not None:
                docked_endpoints = list(docked_endpoints)
                docked_endpoints[mobile_idx] = best.copy()
        else:
            if record_history and len(poses) >= 2:
                opt_trajectory = list(poses)
            if run_freq:
                with profiler_section(self.profiler, "frequency_analysis"):
                    freq_result = run_frequency_analysis_for_atoms(
                        best, self.explorer, temperature=temperature
                    )

        extra: dict[str, Any] = {
            "poses": poses,
            "dock_mode": "mlip",
            "n_screened": dock_stats["n_screened"],
            "n_refined": dock_stats["n_refined"],
        }
        if opt_trajectory is not None:
            extra["optimization_trajectory"] = opt_trajectory
        attach_frequency_fields(extra, freq_result, result_key="is_minimum")
        if cleanup_summary is not None:
            extra["frequency_cleanup"] = cleanup_summary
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
            steps_taken=dock_stats.get("n_opt_steps", 0) + relax_steps,
            converged=converged,
            trajectory=list(poses),
            **extra,
        )
        return self._merge_profiler_results(result)


REGISTRY.register(DockMinimaStrategy)

__all__ = ["DOCK_MINIMA_RUN_KEYS", "DockMinimaStrategy"]
