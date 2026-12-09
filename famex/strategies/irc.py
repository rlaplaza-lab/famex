"""IRC (Intrinsic Reaction Coordinate) path calculation strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from famex.analysis.frequency import FrequencyAnalysis
from famex.analysis.physics_constants import IMAGINARY_MODE_THRESHOLD_CM
from famex.core.base_strategy import BaseStrategy, StrategyMetadata
from famex.core.registry import REGISTRY
from famex.strategies.helpers import (
    _get_local_optimizer_class,
    build_optimizer_kwargs,
    profiler_section,
    validate_ts_structure,
)
from famex.strategies.kwargs_policy import IRC_RUN_KEYS, take_allowed_kwargs
from famex.strategies.utils import StrategyUtils
from famex.utils.logging import get_famex_logger

logger = get_famex_logger(__name__)


class LocalIRCStrategy(BaseStrategy):
    """IRC (Intrinsic Reaction Coordinate) path calculation strategy."""

    metadata = StrategyMetadata(
        name="path:irc",
        target="path",
        strategy="irc",
        description="IRC (Intrinsic Reaction Coordinate) path from transition state",
        aliases=["irc", "local:irc", "local-irc"],
        requires_multiple_structures=False,
    )

    def run(
        self,
        atoms_list: Sequence[Atoms],
        fmax: float = 0.05,
        steps: int = 100,
        step_size: float = 0.1,
        direction: str = "both",
        validate_ts: bool = True,
        **kwargs: Any,
    ) -> dict[str, Atoms | list[Atoms] | bool | int | float | str]:
        atoms_list = list(atoms_list)
        self.validate_inputs(atoms_list)

        direction_key = direction.lower()
        if direction_key not in ("forward", "backward", "both"):
            msg = f"Invalid direction: {direction}. Must be 'forward', 'backward', or 'both'"
            raise ValueError(msg)

        run_extra = take_allowed_kwargs(kwargs, IRC_RUN_KEYS, context="path:irc")
        local_optimizer_name = run_extra.get("local_optimizer_name", "bfgs")
        verbose = int(run_extra.get("verbose", getattr(self.explorer, "verbose", 1)))
        imag_threshold = float(run_extra.get("imag_threshold", IMAGINARY_MODE_THRESHOLD_CM))

        if self.profiler is not None:
            self.profiler.snapshot_memory()

        if len(atoms_list) != 1:
            msg = (
                "IRC runner expects a single structure (transition state), "
                f"got {len(atoms_list)} structures"
            )
            raise ValueError(msg)
        atoms_input = atoms_list[0]

        ts_atoms = atoms_input.copy()

        with profiler_section(self.profiler, "calculator_setup"):
            self.explorer._create_and_attach_calculator(ts_atoms, needs_hessian=True)
            self.explorer._apply_constraints(ts_atoms)

        validated_freq: FrequencyAnalysis | None = None
        if validate_ts:
            with profiler_section(self.profiler, "ts_validation"):
                _validation_result, freq_raw = validate_ts_structure(
                    ts_atoms,
                    self.explorer,
                    threshold=imag_threshold,
                    return_hessian=True,
                )
                if isinstance(freq_raw, FrequencyAnalysis):
                    validated_freq = freq_raw

        transition_mode, hessian_used = self._get_transition_vector(
            ts_atoms,
            freq_analysis=validated_freq,
            imag_threshold=imag_threshold,
        )

        logger.info("Starting IRC calculation from transition state")
        logger.info("Direction: %s, Max steps: %s, Step size: %s", direction, steps, step_size)
        logger.info("Force threshold: %s eV/Å", fmax)

        forward_path: list[Atoms] = []
        backward_path: list[Atoms] = []

        def snapshot(atoms: Atoms, energy: float | None = None) -> Atoms:
            """Copy a frame and keep its potential energy after the calculator is dropped."""
            if energy is None:
                energy = float(atoms.get_potential_energy())
            saved = cast(Atoms, atoms.copy())
            saved.info["potential_energy"] = float(energy)
            return saved

        def displace_along_mode(sign: float) -> Atoms:
            # ASE stubs type Atoms.copy() as Any; cast restores Atoms for mypy.
            # ts_atoms already carries constraints; Atoms.copy() preserves them.
            displaced = cast(Atoms, ts_atoms.copy())
            mode_3d = transition_mode.reshape((-1, 3))
            new_positions = displaced.get_positions() + sign * step_size * mode_3d
            displaced.set_positions(new_positions)
            self.explorer._create_and_attach_calculator(displaced)
            return displaced

        def _polish_endpoint(current: Atoms) -> Atoms:
            return self._polish_irc_endpoints(
                [current],
                fmax=fmax,
                local_optimizer_name=local_optimizer_name,
                verbose=verbose,
            )[0]

        def _advance_one_step(current: Atoms, forces: np.ndarray) -> Atoms | None:
            masses = current.get_masses()
            mw_forces = forces / np.sqrt(masses[:, np.newaxis])
            mw_forces_norm = float(np.linalg.norm(mw_forces))
            if mw_forces_norm < 1e-10:
                return None
            step_direction = mw_forces / mw_forces_norm
            displacement = step_size * step_direction / np.sqrt(masses[:, np.newaxis])
            next_atoms = current.copy()
            next_atoms.set_positions(current.get_positions() + displacement)
            self.explorer._create_and_attach_calculator(next_atoms)
            return cast(Atoms, next_atoms)

        def follow_irc_downhill(initial_atoms: Atoms, max_steps: int) -> tuple[list[Atoms], bool]:
            path: list[Atoms] = []
            current = initial_atoms.copy()
            if current.calc is None:
                self.explorer._create_and_attach_calculator(current)

            branch_converged = False
            for _step in range(max_steps):
                current_forces = current.get_forces()
                max_force = float(np.max(np.abs(current_forces)))
                if max_force < fmax:
                    logger.debug(
                        "IRC converged to minimum (max force: %.6f eV/Å), optimizing endpoint",
                        max_force,
                    )
                    path.append(snapshot(_polish_endpoint(current)))
                    branch_converged = True
                    break

                next_atoms = _advance_one_step(current, current_forces)
                if next_atoms is None:
                    break
                path.append(snapshot(next_atoms))
                current = next_atoms

            return path, branch_converged

        def follow_irc_downhill_both(
            forward_start: Atoms,
            backward_start: Atoms,
            max_steps: int,
        ) -> tuple[list[Atoms], bool, list[Atoms], bool]:
            """Advance forward and backward tips in lockstep with batched force evals."""
            tips: dict[str, Atoms] = {
                "forward": forward_start.copy(),
                "backward": backward_start.copy(),
            }
            paths: dict[str, list[Atoms]] = {"forward": [], "backward": []}
            active = {"forward": True, "backward": True}
            converged = {"forward": False, "backward": False}
            for tip in tips.values():
                if tip.calc is None:
                    self.explorer._create_and_attach_calculator(tip)

            calculator = tips["forward"].calc or tips["backward"].calc
            supports_batch = StrategyUtils.check_batch_support(calculator)
            pending_polish: list[tuple[str, Atoms]] = []
            pending_frames: dict[str, Atoms] = {}

            for _step in range(max_steps):
                eval_labels = [label for label, is_active in active.items() if is_active]
                if not eval_labels:
                    break

                batch_energies, forces_list, supports_batch = (
                    StrategyUtils.calculate_batch_energies_forces(
                        [tips[label] for label in eval_labels],
                        calculator,
                        supports_batch,
                    )
                )
                if len(batch_energies) != len(eval_labels) or len(forces_list) != len(eval_labels):
                    logger.warning(
                        "IRC batch size mismatch (energies=%s, forces=%s, tips=%s); "
                        "falling back to per-tip evaluation",
                        len(batch_energies),
                        len(forces_list),
                        len(eval_labels),
                    )
                    batch_energies, forces_list, supports_batch = (
                        StrategyUtils.calculate_batch_energies_forces(
                            [tips[label] for label in eval_labels],
                            calculator,
                            False,
                        )
                    )
                energy_by_label = dict(zip(eval_labels, batch_energies, strict=False))
                for label in list(pending_frames):
                    if label not in energy_by_label:
                        continue
                    paths[label].append(
                        snapshot(
                            pending_frames.pop(label),
                            energy=float(energy_by_label[label]),
                        )
                    )
                for label, forces in zip(eval_labels, forces_list, strict=False):
                    force_arr = np.asarray(forces, dtype=float)
                    if float(np.max(np.abs(force_arr))) < fmax:
                        pending_polish.append((label, tips[label]))
                        active[label] = False
                        converged[label] = True
                        continue
                    next_atoms = _advance_one_step(tips[label], force_arr)
                    if next_atoms is None:
                        active[label] = False
                    else:
                        pending_frames[label] = next_atoms
                        tips[label] = next_atoms

            if pending_frames:
                flush_labels = list(pending_frames.keys())
                flush_energies, _forces_list, supports_batch = (
                    StrategyUtils.calculate_batch_energies_forces(
                        [pending_frames[label] for label in flush_labels],
                        calculator,
                        supports_batch,
                    )
                )
                for label, energy in zip(flush_labels, flush_energies, strict=False):
                    if label in pending_frames:
                        paths[label].append(
                            snapshot(pending_frames.pop(label), energy=float(energy))
                        )

            if pending_polish:
                labels = [label for label, _atoms in pending_polish]
                polished = self._polish_irc_endpoints(
                    [atoms for _label, atoms in pending_polish],
                    fmax=fmax,
                    local_optimizer_name=local_optimizer_name,
                    verbose=verbose,
                )
                for label, polished_atoms in zip(labels, polished, strict=True):
                    polished_energy = float(polished_atoms.get_potential_energy())
                    paths[label].append(snapshot(polished_atoms, energy=polished_energy))

            return (
                paths["forward"],
                converged["forward"],
                paths["backward"],
                converged["backward"],
            )

        forward_converged = True
        backward_converged = True
        with profiler_section(self.profiler, "irc_calculation"):
            if direction_key == "both":
                logger.debug("Following IRC in forward and backward directions (batched)")
                forward_path, forward_converged, backward_path, backward_converged = (
                    follow_irc_downhill_both(
                        displace_along_mode(1.0),
                        displace_along_mode(-1.0),
                        steps,
                    )
                )
            else:
                if direction_key == "forward":
                    logger.debug("Following IRC in forward direction")
                    forward_path, forward_converged = follow_irc_downhill(
                        displace_along_mode(1.0), steps
                    )
                if direction_key == "backward":
                    logger.debug("Following IRC in backward direction")
                    backward_path, backward_converged = follow_irc_downhill(
                        displace_along_mode(-1.0), steps
                    )

        ts_snapshot = snapshot(ts_atoms)
        if direction_key == "both":
            trajectory = [
                *list(reversed(backward_path)),
                ts_snapshot,
                *forward_path,
            ]
            irc_converged = forward_converged and backward_converged
        elif direction_key == "forward":
            trajectory = [ts_snapshot, *forward_path]
            irc_converged = forward_converged
        else:
            trajectory = [*list(reversed(backward_path)), ts_snapshot]
            irc_converged = backward_converged

        logger.info("IRC calculation completed: %s images generated", len(trajectory))
        logger.info(
            "Forward path: %s images, Backward path: %s images",
            len(forward_path),
            len(backward_path),
        )

        result = self.prepare_result(
            trajectory,
            converged=irc_converged,
            trajectory=trajectory,
            forward_path=forward_path,
            backward_path=backward_path,
        )

        result["hessian_computed"] = True
        result["hessian"] = hessian_used

        return self._merge_profiler_results(result)

    def _polish_irc_endpoints(
        self,
        tips: list[Atoms],
        *,
        fmax: float,
        local_optimizer_name: str = "lbfgs",
        verbose: int = 1,
    ) -> list[Atoms]:
        """Polish one or two IRC endpoints; use batched LBFGS when possible."""
        if not tips:
            return []

        from famex.potentials.torchsim_batch import try_optimize_independent_lbfgs

        prepared: list[Atoms] = []
        for tip in tips:
            opt_copy = tip.copy()
            self.explorer._create_and_attach_calculator(opt_copy)
            prepared.append(opt_copy)

        optimizer_key = str(local_optimizer_name).lower().replace("-", "").replace("_", "")
        has_constraints = any(getattr(atoms, "constraints", None) for atoms in prepared) or bool(
            getattr(self.explorer, "constraints", None)
        )
        has_custom_opt_kwargs = bool(getattr(self.explorer, "optimizer_kwargs", None))
        has_initial_hessian = getattr(self.explorer, "initial_hessian", None) is not None
        if (
            optimizer_key == "lbfgs"
            and not has_constraints
            and not has_custom_opt_kwargs
            and not has_initial_hessian
        ):
            batched = try_optimize_independent_lbfgs(
                prepared[0].calc, prepared, fmax=fmax, max_steps=100
            )
            if batched is not None:
                return batched[0]

        opt_class = _get_local_optimizer_class(local_optimizer_name)
        opt_kwargs_base = build_optimizer_kwargs(
            local_optimizer_name, self.explorer, target="minima_local"
        )
        opt_kwargs_base.setdefault("verbose", verbose)
        if self.profiler is not None:
            opt_kwargs_base["profiler"] = self.profiler

        polished: list[Atoms] = []
        for atoms in prepared:
            opt = opt_class(atoms, **dict(opt_kwargs_base))
            opt.run(fmax=fmax, steps=100)
            polished.append(atoms)
        return polished

    def _get_transition_vector(
        self,
        ts_atoms: Atoms,
        imag_threshold: float,
        freq_analysis: FrequencyAnalysis | None = None,
    ) -> tuple[np.ndarray, NDArray[np.float64]]:
        """Return the imaginary-mode eigenvector and the Hessian used for it."""
        if freq_analysis is not None:
            freq = freq_analysis
            if freq._hessian is None:
                raise RuntimeError("Validated FrequencyAnalysis is missing a Hessian matrix")
            hessian_used = np.asarray(freq._hessian, dtype=np.float64)
        else:
            if ts_atoms.calc is None:
                self.explorer._create_and_attach_calculator(ts_atoms, needs_hessian=True)
            hessian_method = (
                "finite_differences"
                if getattr(self.explorer, "force_finite_diff_hessian", False)
                else "auto"
            )
            freq = FrequencyAnalysis(atoms=ts_atoms, calculator=ts_atoms.calc, verbose=0)
            hessian_used = np.asarray(freq.require_hessian(method=hessian_method), dtype=np.float64)
            freq.diagonalize_hessian()

        frequencies = freq.get_frequencies(unit="cm-1", imag_threshold=imag_threshold)
        modes = freq.get_normal_modes()

        imag = frequencies < -imag_threshold
        if not np.any(imag):
            msg = (
                "IRC requires a transition-state imaginary mode "
                f"(frequency < -{imag_threshold} cm^-1); none found."
            )
            raise RuntimeError(msg)

        mode_idx = int(np.argmin(np.where(imag, frequencies, np.inf)))
        mode = np.asarray(modes[:, mode_idx], dtype=np.float64)
        norm = float(np.linalg.norm(mode))
        if norm < 1e-12:
            msg = "IRC transition vector has zero norm"
            raise RuntimeError(msg)

        logger.debug(
            "IRC transition vector from mode %.1f cm^-1",
            float(frequencies[mode_idx]),
        )
        return mode / norm, hessian_used


REGISTRY.register(LocalIRCStrategy)
