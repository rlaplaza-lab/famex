"""NEB (Nudged Elastic Band) and CI-NEB (Climbing Image NEB) path optimization strategies."""

from __future__ import annotations

from typing import Any

from ase import Atoms

from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.io.path_manager import PathManager
from famex.optimizers.constants import DEFAULT_FMAX, DEFAULT_OPT_STEPS
from famex.strategies.helpers import neb_method_name, preflight_band_path
from famex.strategies.kwargs_policy import NEB_OPTIMIZER_KEYS, pick_pass_through_kwargs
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
        npoints: int = 11,
        method: str = "geodesic",
        fmax: float = DEFAULT_FMAX,
        steps: int = DEFAULT_OPT_STEPS,
        spring_constant: float = 5.0,
        climb: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Atoms | list[Atoms] | bool | int | float | str]:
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
            - steps_taken: Number of optimization steps (int)
            - npoints: Number of images in the path (int)
            - method: Interpolation method used (str)
            - climb: Whether climbing image was used (bool)

        """
        self.validate_inputs(atoms_list)

        if climb is None:
            climb = self.metadata.name == "path:cineb"

        method_name = neb_method_name(climb=climb)

        path_mgr = PathManager(atoms_list)
        path = path_mgr.interpolate(npoints=npoints, method=method)

        preflight_band_path(path, self.explorer, method_name=method_name)

        neb_extra = pick_pass_through_kwargs(kwargs, NEB_OPTIMIZER_KEYS)
        neb_opt = NEBOptimizer(
            images=path,
            spring_constant=spring_constant,
            climb=climb,
            fmax=fmax,
            steps=steps,
            **neb_extra,
        )

        optimized_path, converged = neb_opt.optimize()
        iteration_frames = list(neb_opt.iteration_frames)

        if optimized_path:
            filtered_path, _removed_indices, warnings_list = (
                PathManager.filter_redundant_structures(
                    optimized_path,
                    input_structures=atoms_list,
                    rmsd_threshold=float(neb_extra.get("rmsd_threshold", 0.1)),
                    energy_threshold=float(neb_extra.get("energy_threshold", 0.001)),
                    strategy_name=self.metadata.name,
                )
            )

            for warning_msg in warnings_list:
                logger.warning("%s", warning_msg)

            optimized_path = filtered_path

        result = self.prepare_result(
            optimized_path,
            converged=converged,
            trajectory=optimized_path,
            climb=climb,
        )
        if iteration_frames:
            result["optimization_trajectory"] = iteration_frames
        return result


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
