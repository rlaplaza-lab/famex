"""Multi-structure minima optimization strategy via interpolation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from ase import Atoms

from famex.analysis.physics_constants import STANDARD_TEMPERATURE_K
from famex.analysis.symmetry import molecular_symmetry_from_calculator
from famex.analysis.thermodynamics import read_free_energy_correction
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import DEFAULT_FMAX, DEFAULT_OPT_STEPS
from famex.strategies.helpers import force_fd_frequency_kwargs
from famex.strategies.kwargs_policy import LOCAL_OPTIMIZATION_RUN_KEYS, take_allowed_kwargs
from famex.strategies.minima import LocalMinimaStrategy


class MultiStructureMinimaInterpolateStrategy(BaseStrategy):
    """Multi-structure minima optimization strategy via interpolation."""

    metadata = StrategyMetadata(
        name="minima:interpolate",
        target="minima",
        strategy="interpolate",
        description="Minima optimization via interpolated path",
        aliases=[],
        requires_multiple_structures=True,
    )

    def run(
        self,
        atoms_list: list[Atoms],
        npoints: int = 11,
        method: str = "geodesic",
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run multi-structure minima optimization via interpolation.

        Parameters
        ----------
        atoms_list : list[Atoms]
            List of structures defining the path endpoints
        npoints : int, default=11
            Number of images in the interpolated path
        method : str, default="geodesic"
            Interpolation method for initial path generation
        fmax : float, default=0.05
            Force convergence threshold
        steps : int, default=1000
            Maximum optimization steps
        calculate_frequencies : bool, default=False
            Whether to perform frequency analysis on final optimized structures
        **kwargs
            Additional keyword arguments

        Returns
        -------
        dict[str, Any]
            Results dictionary containing optimized structures and metadata

        """
        self.validate_inputs(atoms_list)

        # Use PathManager to interpolate initial path
        path_mgr = PathManager(atoms_list)
        initial_path = path_mgr.interpolate(npoints=npoints, method=method)

        local_minima_strategy = LocalMinimaStrategy(explorer=self.explorer, profiler=self.profiler)

        optimized_structures: list[Atoms | list[Atoms]] = []
        converged_flags: list[bool] = []
        steps_taken: list[int] = []
        frequency_results: list[dict[str, Any] | None] = []
        cleanup_summaries: list[dict[str, Any] | None] = []
        run_extra = take_allowed_kwargs(
            kwargs, LOCAL_OPTIMIZATION_RUN_KEYS, context="minima:interpolate"
        )
        record_history = bool(run_extra.get("record_history", False))
        local_optimizer_name = str(run_extra.get("local_optimizer_name", "lbfgs"))
        if cleanup_frequencies is None:
            cleanup_frequencies = bool(getattr(self.explorer, "cleanup_frequencies", False))
        optimization_trajectory: list[Atoms] = []

        working_path: list[Atoms] = [atoms.copy() for atoms in initial_path]
        if self.explorer is not None:
            PathManager.attach_calculators(self.explorer, working_path)

        can_batch_lbfgs = self._can_use_batched_lbfgs(
            working_path,
            local_optimizer_name=local_optimizer_name,
            record_history=record_history,
            cleanup_frequencies=cleanup_frequencies,
            run_extra=run_extra,
        )
        batched = (
            self._try_batched_lbfgs(working_path, fmax=fmax, steps=steps)
            if can_batch_lbfgs
            else None
        )
        if batched is not None:
            optimized_structures, converged_flags, steps_taken = batched
            if calculate_frequencies and self.explorer is not None:
                temperature = float(run_extra.get("temperature", STANDARD_TEMPERATURE_K))
                prepare_freq = force_fd_frequency_kwargs(self.explorer)
                for structure in optimized_structures:
                    atoms = structure[0] if isinstance(structure, list) else structure
                    freq_kwargs: dict[str, Any] = {
                        "atoms": atoms,
                        "temperature": temperature,
                        "save_hessian": False,
                    }
                    freq_kwargs.update(prepare_freq(atoms))
                    batch_freq = self.explorer.calculate_frequencies(**freq_kwargs)
                    frequency_results.append(batch_freq if isinstance(batch_freq, dict) else None)
            else:
                frequency_results = [None] * len(optimized_structures)
            cleanup_summaries = [None] * len(optimized_structures)
        else:
            for image_index, atoms in enumerate(working_path):
                run_result = local_minima_strategy.run(
                    atoms_list=[atoms],
                    fmax=fmax,
                    steps=steps,
                    calculate_frequencies=calculate_frequencies,
                    cleanup_frequencies=cleanup_frequencies,
                    **run_extra,
                )
                optimized_atoms = run_result["optimized_atoms"]
                if isinstance(optimized_atoms, Atoms | list):
                    optimized_structures.append(optimized_atoms)
                else:
                    msg = (
                        "Local minima strategy returned unexpected optimized_atoms "
                        f"type: {type(optimized_atoms)!r}"
                    )
                    raise TypeError(msg)
                if "converged" not in run_result:
                    raise KeyError(
                        "Local minima strategy result is missing required key 'converged'"
                    )
                converged = run_result["converged"]
                steps_val = run_result.get("steps_taken", 0)
                if not isinstance(converged, bool | int):
                    raise TypeError(
                        "Local minima strategy returned unexpected converged type: "
                        f"{type(converged)!r}"
                    )
                converged_flags.append(bool(converged))
                if isinstance(steps_val, int | float):
                    steps_taken.append(int(steps_val))
                else:
                    steps_taken.append(0)
                if record_history:
                    image_frames = run_result.get("optimization_trajectory")
                    if isinstance(image_frames, list):
                        for frame in image_frames:
                            info = dict(frame.info or {})
                            info["image"] = image_index
                            frame.info = info
                            optimization_trajectory.append(frame)
                if (calculate_frequencies or cleanup_frequencies) and (
                    "frequency_analysis" in run_result
                ):
                    serial_freq: Any = run_result["frequency_analysis"]
                    frequency_results.append(serial_freq if isinstance(serial_freq, dict) else None)
                else:
                    frequency_results.append(None)
                serial_cleanup: Any = run_result.get("frequency_cleanup")
                cleanup_summaries.append(
                    serial_cleanup if isinstance(serial_cleanup, dict) else None
                )

        if not optimized_structures:
            raise RuntimeError("Minima interpolate produced no optimized structures")
        if len(optimized_structures) > 1:
            atoms_for_result: Atoms | Sequence[Atoms] = cast(Sequence[Atoms], optimized_structures)
        else:
            atoms_for_result = optimized_structures[0]
        result: dict[str, Any] = self.prepare_result(
            optimized_atoms=atoms_for_result,
            trajectory=optimized_structures,
            converged=converged_flags,
            steps_taken=steps_taken,
        )
        if optimization_trajectory:
            result["optimization_trajectory"] = optimization_trajectory

        if (calculate_frequencies or cleanup_frequencies) and any(
            f is not None for f in frequency_results
        ):
            result["frequency_analysis"] = frequency_results
            result["is_minimum"] = [
                f.get("is_minimum") if isinstance(f, dict) else None for f in frequency_results
            ]
            result["free_energy_correction"] = [
                read_free_energy_correction(f) if isinstance(f, dict) else None
                for f in frequency_results
            ]
        if any(summary is not None for summary in cleanup_summaries):
            result["frequency_cleanup"] = cleanup_summaries

        return self._merge_profiler_results(result)

    def _can_use_batched_lbfgs(
        self,
        path: Sequence[Atoms],
        *,
        local_optimizer_name: str,
        record_history: bool,
        cleanup_frequencies: bool,
        run_extra: dict[str, Any],
    ) -> bool:
        """Return True only when TorchSim batched LBFGS matches serial semantics."""
        optimizer_key = local_optimizer_name.lower().replace("-", "").replace("_", "")
        if optimizer_key != "lbfgs" or record_history or cleanup_frequencies:
            return False
        calc = next((atoms.calc for atoms in path if atoms.calc is not None), None)
        sym = molecular_symmetry_from_calculator(calc)
        if sym is not None and sym.should_project:
            return False
        if any(getattr(atoms, "constraints", None) for atoms in path):
            return False
        if getattr(self.explorer, "constraints", None):
            return False
        if getattr(self.explorer, "optimizer_kwargs", None):
            return False
        return (
            run_extra.get("initial_hessian") is None
            and getattr(self.explorer, "initial_hessian", None) is None
        )

    def _try_batched_lbfgs(
        self,
        path: Sequence[Atoms],
        *,
        fmax: float,
        steps: int,
    ) -> tuple[list[Atoms | list[Atoms]], list[bool], list[int]] | None:
        """Optimize all path images with one TorchSim LBFGS when available."""
        from famex.potentials.torchsim_batch import try_optimize_independent_lbfgs

        calc = next((atoms.calc for atoms in path if atoms.calc is not None), None)
        batched = try_optimize_independent_lbfgs(calc, list(path), fmax=fmax, max_steps=steps)
        if batched is None:
            return None
        optimized, converged_flags, steps_taken = batched
        return list(optimized), converged_flags, steps_taken


# Register the strategy
REGISTRY.register(MultiStructureMinimaInterpolateStrategy)
