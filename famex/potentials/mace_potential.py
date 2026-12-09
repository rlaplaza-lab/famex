"""MACE Machine Learning Potential integration for ASE.

This module implements a MACE calculator integration using the MACE-OMOL-0
foundation model for molecular systems, transition metals, and cations.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from famex.backends.constants import BACKEND_MACE, DEFAULT_MACE_MODEL
from famex.backends.dependencies import deps
from famex.backends.mace_compat import format_mace_e3nn_conflict_message, is_mace_e3nn_error
from famex.core.exceptions import FAMEXError
from famex.potentials._load_utils import BACKEND_LOAD_EXCEPTIONS, raise_backend_load_error
from famex.potentials.base_potential import BasePotential
from famex.potentials.torchsim_batch import TorchSimBatchMixin
from famex.utils.logging import get_famex_logger
from famex.utils.ml_warnings import quiet_backend_loading

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ase import Atoms

logger = get_famex_logger(__name__)

_MACE_MP_SIZES = frozenset(
    {
        "small",
        "medium",
        "large",
        "small-0b",
        "medium-0b",
        "small-0b2",
        "medium-0b2",
        "large-0b2",
        "medium-0b3",
        "medium-mpa-0",
        "medium-omat-0",
        "mh-0",
        "mh-1",
    }
)
_MACE_OFF_SIZES = frozenset({"small", "medium", "large"})


def parse_mace_model_name(model_name: str | None) -> tuple[str, str | None]:
    """Parse a MACE model identifier into ``(family, size)``.

    Supported families:
    - ``mace-omol`` / ``mace-omol-0`` (and ``mace-omol-*`` variants)
    - ``mace-mp`` / ``mace-mp-0`` / ``mace-mp-<size>`` / ``mace-mp-0-<size>``
    - ``mace-off`` / ``mace-off23`` / ``mace-off-<size>`` / ``mace-off23-<size>``
    """
    raw = (model_name or DEFAULT_MACE_MODEL).strip()
    lowered = raw.lower()

    if lowered in {"mace-omol", "mace-omol-0"}:
        return "omol", None
    if lowered.startswith("mace-omol-"):
        variant = lowered.removeprefix("mace-omol-")
        if variant:
            return "omol", variant

    if lowered in {"mace-mp", "mace-mp-0"}:
        return "mp", "medium"
    if lowered.startswith("mace-mp-0-"):
        size = lowered.removeprefix("mace-mp-0-")
        if size in _MACE_MP_SIZES:
            return "mp", size
    elif lowered.startswith("mace-mp-"):
        size = lowered.removeprefix("mace-mp-")
        if size in _MACE_MP_SIZES:
            return "mp", size

    if lowered in {"mace-off", "mace-off23", "mace-off-23"}:
        return "off", "medium"
    if lowered.startswith("mace-off23-"):
        size = lowered.removeprefix("mace-off23-")
        if size in _MACE_OFF_SIZES:
            return "off", size
    elif lowered.startswith("mace-off-"):
        size = lowered.removeprefix("mace-off-")
        if size in _MACE_OFF_SIZES:
            return "off", size

    msg = (
        f"Unknown MACE model '{raw}'. Expected 'mace-omol-0', 'mace-mp-0' "
        "(or 'mace-mp-{small,medium,large}'), or 'mace-off23' "
        "(or 'mace-off-{small,medium,large}')."
    )
    raise ValueError(msg)


class MACEPotential(TorchSimBatchMixin, BasePotential):
    """MACE potential calculator using foundation models.

    This calculator provides access to MACE foundation models, particularly
    the MACE-OMOL-0 model which is excellent for molecules, transition metals,
    and cations with charge/spin embedding capabilities.

    Supports analytical Hessian calculations for efficient frequency analysis.
    """

    implemented_properties = ["energy", "forces", "hessian"]

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize MACE potential calculator.

        Parameters
        ----------
        model_name : str, optional
            MACE model to use. Defaults to ``DEFAULT_MACE_MODEL``.
            Available options:
            - "mace-omol-0": Large model for molecules/transition metals/cations
            - "mace-mp-0": Materials Project models (small, medium, large)
            - "mace-off23": Organic chemistry models (small, medium, large)
        device : str, optional
            Device to run computations on ('cpu', 'cuda'). Auto-detected if None.
        **kwargs : dict
            Additional arguments passed to Calculator

        """
        if model_name is None:
            model_name = DEFAULT_MACE_MODEL
        self._calc: Any | None = None
        self._init_torchsim_batch_state()

        super().__init__(
            backend=BACKEND_MACE,
            model_name=model_name,
            device=device,
            **kwargs,
        )

    def _raise_e3nn_conflict(
        self, error: BaseException, *, hessian: bool = False, context: str
    ) -> None:
        msg = format_mace_e3nn_conflict_message(error, hessian=hessian)
        logger.debug("MACE %s failed due to e3nn compatibility issues", context)
        logger.debug("%s error details: %s", context, error)
        raise ImportError(msg) from error

    def _load_calculator(self) -> None:
        """Load the MACE calculator implementation."""
        if self._calc is not None:
            return

        try:
            deps.require("torch", purpose="MACE backend")

            family, model_size = parse_mace_model_name(self.model_name)
            with quiet_backend_loading(
                BACKEND_MACE,
                self.model_name,
                None,
                self.device,
                show_model_info=False,
            ):
                if family == "mp":
                    from mace.calculators import mace_mp

                    self._calc = mace_mp(model=model_size or "medium", device=self.device)
                elif family == "off":
                    from mace.calculators import mace_off

                    self._calc = mace_off(model=model_size or "medium", device=self.device)
                else:
                    from mace.calculators import mace_omol

                    if model_size is None:
                        self._calc = mace_omol(device=self.device)
                    else:
                        self._calc = mace_omol(model=model_size, device=self.device)
        except FAMEXError:
            raise
        except AttributeError as exc:
            if is_mace_e3nn_error(exc):
                self._raise_e3nn_conflict(exc, context="compatibility issue")
            raise
        except BACKEND_LOAD_EXCEPTIONS as exc:
            if is_mace_e3nn_error(exc):
                self._raise_e3nn_conflict(exc, context="compatibility issue")
            raise_backend_load_error(BACKEND_MACE, self.model_name, exc)

    def _torchsim_batch_allowed(self) -> bool:
        if self._calc is not None:
            models = getattr(self._calc, "models", None)
            if models is not None and len(models) != 1:
                return False
        return True

    def _build_torchsim_model(self) -> Any:
        import torch
        from torch_sim.models.mace import MaceModel

        calc = self._require_calc()
        models = getattr(calc, "models", None)
        if not models:
            raise RuntimeError("MACE calculator has no loaded models")
        if len(models) != 1:
            raise RuntimeError(
                f"TorchSim batching does not support multi-model MACE ensembles "
                f"(got {len(models)} models)"
            )
        # TorchSim stubs mark ModelInterface.forward abstract; runtime MaceModel is concrete.
        model_cls: Any = MaceModel
        return model_cls(
            model=models[0],
            device=torch.device(self.device),
            compute_forces=True,
            compute_stress=False,
        )

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] | None = None,
        system_changes: Any = None,
    ) -> None:
        """Calculate properties using the MACE calculator."""
        super().calculate(atoms, properties, system_changes)

        calc = self._require_calc()

        try:
            calc.calculate(self.atoms, properties, system_changes)
        except (AttributeError, RuntimeError) as e:
            if is_mace_e3nn_error(e):
                self._raise_e3nn_conflict(e, context="calculation")
            logger.debug("Unexpected error during MACE calculation", exc_info=True)
            raise

        self.results = calc.results.copy()

    def get_potential_energy(
        self, atoms: Atoms | None = None, force_consistent: bool = False
    ) -> float:
        """Get potential energy."""
        try:
            return super().get_potential_energy(atoms, force_consistent)
        except (AttributeError, RuntimeError) as e:
            if is_mace_e3nn_error(e):
                self._raise_e3nn_conflict(e, context="energy calculation")
            logger.debug("Unexpected error during MACE energy calculation", exc_info=True)
            raise

    def get_forces(self, atoms: Atoms | None = None) -> np.ndarray:
        """Get forces on atoms."""
        try:
            forces = super().get_forces(atoms)
        except (AttributeError, RuntimeError) as e:
            if is_mace_e3nn_error(e):
                self._raise_e3nn_conflict(e, context="force calculation")
            logger.debug("Unexpected error during MACE force calculation", exc_info=True)
            raise
        if forces is None:
            raise RuntimeError("MACE calculator did not return forces")
        return forces

    def get_hessian(self, atoms: Atoms | None = None) -> Any:
        """Get analytical Hessian matrix.

        Returns the Hessian matrix (3N x 3N) from MACE's analytical implementation.
        This is much faster and more accurate than finite differences.

        Parameters
        ----------
        atoms : Atoms, optional
            Atoms object to calculate Hessian for

        Returns
        -------
        np.ndarray
            Hessian matrix of shape (3N, 3N) where N is the number of atoms
        """
        if atoms is not None:
            self.atoms = atoms

        calc = self._require_calc()

        if not hasattr(calc, "get_hessian"):
            msg = (
                "MACE calculator does not support analytical Hessians. "
                "This might be due to an older version of mace-torch. "
                "Please update to the latest version."
            )
            logger.warning("MACE calculator does not support analytical Hessians")
            raise NotImplementedError(msg)

        try:
            if self.atoms is None:
                raise ValueError("atoms cannot be None")
            hessian = calc.get_hessian(atoms=self.atoms)
            n_atoms = len(self.atoms)
            if hasattr(hessian, "shape") and hessian.shape == (3 * n_atoms, n_atoms, 3):
                hessian = hessian.reshape(3 * n_atoms, 3 * n_atoms)
            return self._finalize_hessian(np.asarray(hessian, dtype=np.float64))
        except (AttributeError, RuntimeError) as e:
            if is_mace_e3nn_error(e):
                self._raise_e3nn_conflict(e, hessian=True, context="Hessian calculation")
            raise
