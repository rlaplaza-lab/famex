"""Tests that concrete classes satisfy FAMEX protocol contracts."""

from __future__ import annotations

from ase import Atoms

from famex.core.explorer import Explorer
from famex.utils.profiler import PerformanceProfiler


class TestProtocolImplementation:
    def test_explorer_implements_protocol(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        explorer = Explorer(atoms, backend="mock")

        assert hasattr(explorer, "backend")
        assert hasattr(explorer, "atoms_list")
        assert hasattr(explorer, "verbose")
        assert callable(explorer._create_and_attach_calculator)
        assert callable(explorer.calculate_frequencies)

    def test_profiler_implements_protocol(self):
        profiler = PerformanceProfiler()

        assert callable(profiler.get_summary)
        assert callable(profiler.snapshot_memory)
        assert callable(profiler.profile_section)
