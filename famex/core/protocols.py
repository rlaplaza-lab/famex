"""Protocol interfaces for type checking in FAMEX."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from ase import Atoms


class ExplorerProtocol(Protocol):
    backend: str
    model_name: str | None
    model_path: str | None
    device: str
    default_charge: int
    default_spin: int
    verbose: int
    atoms_list: list[Atoms]
    initial_hessian: Any
    force_finite_diff_hessian: bool
    cleanup_frequencies: bool
    molecular_symmetry: Any

    @property
    def constraints(self) -> Any: ...

    def _create_and_attach_calculator(
        self, atoms: Atoms, *, needs_hessian: bool = False
    ) -> object: ...

    def _apply_constraints(self, atoms: Atoms) -> list[object]: ...

    def _get_effective_optimizer(self) -> str: ...

    def _needs_hessian(
        self,
        *,
        calculate_frequencies: bool = False,
        cleanup_frequencies: bool | None = None,
        local_optimizer_name: str | None = None,
        require_ts: bool | None = None,
        stationary_point_target: str | None = None,
    ) -> bool: ...

    def calculate_frequencies(
        self,
        atoms: Atoms | None = None,
        delta: float = ...,
        method: str = "auto",
        temperature: float = ...,
        save_hessian: bool = True,
        indices: list[int] | None = None,
    ) -> dict[str, Any]: ...


class PerformanceProfilerProtocol(Protocol):
    def get_summary(self) -> dict[str, object]: ...

    def snapshot_memory(self) -> object: ...

    def increment_call(self, call_type: str, count: int = 1) -> None: ...

    def profile_section(self, name: str) -> Any: ...
