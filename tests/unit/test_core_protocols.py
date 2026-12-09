"""Tests that concrete classes satisfy FAMEX protocol contracts."""

from __future__ import annotations

import inspect

from ase import Atoms

from famex.core.explorer import Explorer
from famex.core.protocols import ExplorerProtocol, PerformanceProfilerProtocol
from famex.utils.profiler import PerformanceProfiler


def _protocol_methods(protocol_cls: type) -> list[str]:
    return [
        name
        for name, value in vars(protocol_cls).items()
        if callable(value) and not name.startswith("__")
    ]


class TestProtocolImplementation:
    def test_explorer_implements_protocol(self) -> None:
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        explorer = Explorer(atoms, backend="mock")

        for attr_name in ExplorerProtocol.__annotations__:
            assert hasattr(explorer, attr_name), f"Explorer missing protocol attr {attr_name!r}"

        for method_name in _protocol_methods(ExplorerProtocol):
            impl = getattr(explorer, method_name, None)
            assert callable(impl), f"Explorer missing protocol method {method_name!r}"
            proto_params = list(
                inspect.signature(getattr(ExplorerProtocol, method_name)).parameters
            )[1:]
            impl_params = list(inspect.signature(impl).parameters)
            for param_name in proto_params:
                assert param_name in impl_params, (
                    f"Explorer.{method_name} missing protocol parameter {param_name!r}"
                )

    def test_profiler_implements_protocol(self) -> None:
        profiler = PerformanceProfiler()

        for attr_name in PerformanceProfilerProtocol.__annotations__:
            assert hasattr(profiler, attr_name), f"Profiler missing protocol attr {attr_name!r}"

        for method_name in _protocol_methods(PerformanceProfilerProtocol):
            impl = getattr(profiler, method_name, None)
            assert callable(impl), f"Profiler missing protocol method {method_name!r}"
            proto_params = list(
                inspect.signature(getattr(PerformanceProfilerProtocol, method_name)).parameters
            )[1:]
            impl_params = list(inspect.signature(impl).parameters)
            for param_name in proto_params:
                assert param_name in impl_params, (
                    f"PerformanceProfiler.{method_name} missing protocol parameter {param_name!r}"
                )
