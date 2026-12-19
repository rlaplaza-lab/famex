"""NEB (Nudged Elastic Band) and CI-NEB (Climbing Image NEB) path optimization strategies."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import (
    DEFAULT_DEDUP_ENERGY_THRESHOLD,
    DEFAULT_DEDUP_RMSD_THRESHOLD,
    PathManager,
)
from famex.optimizers.constants import (
    DEFAULT_FMAX,
    DEFAULT_NEB_SPRING_CONSTANT,
    DEFAULT_OPT_STEPS,
    DEFAULT_PATH_INTERPOLATION,
    DEFAULT_PATH_NPOINTS,
)
from famex.strategies.helpers import (
    interpolate_and_preflight,
    neb_method_name,
    profiler_section,
)
from famex.strategies.kwargs_policy import (
    NEB_FILTER_KEYS,
    NEB_OPTIMIZER_KEYS,
    take_allowed_kwargs,
)
from famex.strategies.neb_optimizer import NEBOptimizer
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class MultiStructureNEBStrategy(BaseStrategy):
    """Unified NEB strategy supporting both regular NEB and CI-NEB.

    This class handles both NEB and CI-NEB optimizations. The behavior is determined
    by the `climb` parameter and the strategy metadata used for registration.
    """

    metadata = StrategyMetadata(
        name="path:neb",
        target="path",
        strategy="neb",
        description="NEB path optimization with geodesic interpolation",
        aliases=["neb"],
        requires_multiple_structures=True,
    )

    def run(
        self,
        atoms_list: list[Atoms],
        npoints: int = DEFAULT_PATH_NPOINTS,
        method: str = DEFAULT_PATH_INTERPOLATION,
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        spring_constant: float = DEFAULT_NEB_SPRING_CONSTANT,
        climb: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run NEB or CI-NEB path optimization.

        Parameters
        ----------
        atoms_list : list[Atoms]
            List of structures defining the path endpoints
        npoints : int, default=11
            Number of images in the NEB path
        method : str, default="geodesic"
            Interpolation method for initial path generation
        fmax : float, default=0.05
            Force convergence threshold
        steps : int, default=1000
            Maximum optimization steps
        spring_constant : float, default=5.0
            Spring constant for NEB spring forces
        climb : bool, optional
            Whether to enable climbing image behavior. If None, uses default based on strategy:
            False for regular NEB, True for CI-NEB
        **kwargs : Any
            Additional keyword arguments

        Returns
        -------
        dict[str, Atoms | list[Atoms] | bool | int | float | str]
            Standardized result dictionary containing:
            - optimized_atoms: NEB path structures (list[Atoms])
            - strategy: Strategy name (str)
            - converged: Whether NEB optimization converged (bool)
            - trajectory: Final NEB path images (list[Atoms])
            - climb: Whether climbing image was used (bool)
            - optimization_trajectory: Recorded band snapshots when ``record_history=True``

        """
        self.validate_inputs(atoms_list)

        if climb is None:
            climb = self.metadata.name == "path:cineb"

        method_name = neb_method_name(climb=climb)
        path = interpolate_and_preflight(
            atoms_list,
            self.explorer,
            npoints=npoints,
            method=method,
            method_name=method_name,
        )

        neb_extra = take_allowed_kwargs(
            kwargs,
            NEB_OPTIMIZER_KEYS | NEB_FILTER_KEYS,
            context=self.metadata.name,
        )
        explicit_filter = (
            bool(neb_extra.pop("filter_redundant", False))
            or "rmsd_threshold" in neb_extra
            or "energy_threshold" in neb_extra
        )
        rmsd_threshold = float(neb_extra.pop("rmsd_threshold", DEFAULT_DEDUP_RMSD_THRESHOLD))
        energy_threshold = float(neb_extra.pop("energy_threshold", DEFAULT_DEDUP_ENERGY_THRESHOLD))
        if self.profiler is not None:
            self.profiler.snapshot_memory()

        neb_opt = NEBOptimizer(
            images=path,
            spring_constant=spring_constant,
            climb=climb,
            fmax=fmax,
            steps=steps,
            **neb_extra,
        )

        with profiler_section(self.profiler, "neb_optimization"):
            optimized_path, converged = neb_opt.optimize()
        if self.profiler is not None:
            self.profiler.increment_call("optimizer_steps", neb_opt.steps_taken)
        iteration_frames = list(neb_opt.iteration_frames)

        if optimized_path and explicit_filter:
            filtered_path, _removed_indices, warnings_list = (
                PathManager.filter_redundant_structures(
                    optimized_path,
                    input_structures=atoms_list,
                    rmsd_threshold=rmsd_threshold,
                    energy_threshold=energy_threshold,
                    strategy_name=self.metadata.name,
                )
            )

            for warning_msg in warnings_list:
                logger.warning("%s", warning_msg)

            optimized_path = filtered_path

        result = self.prepare_result(
            optimized_path,
            steps_taken=neb_opt.steps_taken,
            converged=converged,
            trajectory=optimized_path,
            climb=climb,
        )
        if iteration_frames:
            result["optimization_trajectory"] = iteration_frames
        return self._merge_profiler_results(result)


class MultiStructureCINEBStrategy(MultiStructureNEBStrategy):
    """CI-NEB (Climbing Image Nudged Elastic Band) path optimization strategy.

    This is a thin wrapper around MultiStructureNEBStrategy that registers CI-NEB
    with appropriate metadata. The actual implementation is shared with NEB.
    """

    metadata = StrategyMetadata(
        name="path:cineb",
        target="path",
        strategy="cineb",
        description="Climbing Image NEB (CI-NEB) optimization with geodesic interpolation",
        aliases=["cineb"],
        requires_multiple_structures=True,
    )


REGISTRY.register(MultiStructureNEBStrategy)
REGISTRY.register(MultiStructureCINEBStrategy)
