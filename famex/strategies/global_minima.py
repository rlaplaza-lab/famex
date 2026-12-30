"""Global conformer search strategy under ``target='minima', strategy='global'``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
from typing import Any

from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.embed.conformers import ConformerConfig, generate_conformers
from famex.optimizers.constants import DEFAULT_FMAX
from famex.strategies.helpers import (
    profiler_section,
    resolve_cleanup_frequencies,
    resolve_temperature,
    run_single_point_frequencies_no_cleanup,
)
from famex.strategies.kwargs_policy import GLOBAL_MINIMA_RUN_KEYS, take_allowed_kwargs
from famex.utils.logging import get_famex_logger
from famex.utils.validation import require_int_at_least, require_positive_float

logger = get_famex_logger(__name__)

_CONFORMER_CONFIG_FIELDS: tuple[str, ...] = tuple(
    f.name for f in fields(ConformerConfig) if f.name != "temperature"
)
_GLOBAL_MINIMA_ALLOWED_KEYS: frozenset[str] = GLOBAL_MINIMA_RUN_KEYS | frozenset(
    _CONFORMER_CONFIG_FIELDS
)


class GlobalMinimaStrategy(BaseStrategy):
    """Global conformer search strategy (``minima:global``)."""

    metadata = StrategyMetadata(
        name="minima:global",
        target="minima",
        strategy="global",
        description=(
            "Global conformer search with batched MLIP relaxation, "
            "symmetry-aware RMSD deduplication, and Boltzmann ranking"
        ),
        aliases=["global", "conformers"],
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
        """Run global conformer search starting from ``atoms_list[0]``."""
        atoms_seq = list(atoms_list)
        self.validate_inputs(atoms_seq)
        fmax = require_positive_float("fmax", fmax)
        steps_val = (
            ConformerConfig.tight_steps
            if steps is None
            else require_int_at_least("steps", steps, 0)
        )
        run_extra = take_allowed_kwargs(
            kwargs, _GLOBAL_MINIMA_ALLOWED_KEYS, context="minima:global"
        )
        record_history = bool(run_extra.pop("record_history", False))
        temperature = resolve_temperature(run_extra, default=STANDARD_TEMPERATURE_K)
        effective_cleanup = resolve_cleanup_frequencies(cleanup_frequencies, self.explorer)

        if getattr(self.explorer, "constraints", None) or any(
            getattr(a, "constraints", None) for a in atoms_seq
        ):
            logger.warning(
                "Constraints are not enforced during minima:global conformer search and will be ignored."
            )

        source = atoms_seq[0].copy()
        run_freq = bool(calculate_frequencies or effective_cleanup)
        with profiler_section(self.profiler, "calculator_setup"):
            calc = self.explorer._create_and_attach_calculator(
                source,
                needs_hessian=run_freq,
                use_manager_symmetry=False,
            )

        cfg_kwargs: dict[str, Any] = {
            k: run_extra[k]
            for k in _CONFORMER_CONFIG_FIELDS
            if k in run_extra and run_extra[k] is not None
        }
        cfg_kwargs.setdefault("tight_fmax", fmax)
        cfg_kwargs.setdefault("tight_steps", steps_val)
        cfg_kwargs.setdefault("coarse_fmax", max(ConformerConfig.coarse_fmax, fmax))
        cfg_kwargs.setdefault("coarse_steps", min(ConformerConfig.coarse_steps, steps_val))
        config = ConformerConfig(
            temperature=temperature,
            **cfg_kwargs,
        )
        embed_config = run_extra.get("embed_config")

        reseed_from_smiles = False
        if run_extra.get("seed_method") is not None:
            raw_smiles = source.info.get("smiles")
            if isinstance(raw_smiles, str) and raw_smiles.strip():
                reseed_from_smiles = True
            else:
                logger.warning(
                    "seed_method=%r is ignored for non-SMILES 3D inputs.",
                    run_extra["seed_method"],
                )

        with profiler_section(self.profiler, "conformer_search"):
            ensemble = generate_conformers(
                source,
                calculator=calc,
                config=config,
                reseed_from_smiles=reseed_from_smiles,
                embed_config=embed_config,
            )

        if self.profiler is not None and ensemble.n_opt_steps:
            self.profiler.increment_call("optimizer_steps", ensemble.n_opt_steps)

        if not ensemble.conformers:
            raise RuntimeError("Global conformer search produced no valid conformers")

        best = ensemble.conformers[0].copy()
        best.calc = calc
        trajectory = list(ensemble.conformers)

        extra: dict[str, Any] = {
            "conformers": list(ensemble.conformers),
            "energies": [float(e) for e in ensemble.energies],
            "boltzmann_weights": [float(w) for w in ensemble.boltzmann_weights],
            "n_generated": ensemble.n_generated,
            "n_rejected_topology": ensemble.n_rejected_topology,
            "n_rejected_stereo": ensemble.n_rejected_stereo,
            "n_pruned_duplicates": ensemble.n_pruned_duplicates,
            "n_pruned_energy_window": ensemble.n_pruned_energy_window,
            "n_failed_optimization": ensemble.n_failed_optimization,
            "n_truncated": ensemble.n_truncated,
        }
        if record_history and len(trajectory) >= 2:
            extra["optimization_trajectory"] = list(trajectory)
        run_single_point_frequencies_no_cleanup(
            best,
            self.explorer,
            calculate_frequencies=calculate_frequencies,
            cleanup_frequencies=effective_cleanup,
            temperature=temperature,
            context="minima:global",
            target_dict=extra,
            result_key="is_minimum",
            profiler=self.profiler,
        )

        result = self.prepare_result(
            optimized_atoms=best,
            steps_taken=ensemble.n_opt_steps,
            converged=ensemble.converged,
            trajectory=trajectory,
            **extra,
        )
        return self._merge_profiler_results(result)


REGISTRY.register(GlobalMinimaStrategy)

__all__ = ["GlobalMinimaStrategy"]
