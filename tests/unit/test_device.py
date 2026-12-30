from __future__ import annotations

import contextlib
import sys
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from famex.core.exceptions import ConfigurationError
from famex.utils import device as dev_mod
from famex.utils.device import (
    free_cuda_memory_bytes,
    get_device_info,
    get_optimal_device,
    is_cuda_available,
    is_cuda_device,
    normalize_device,
    release_cuda_cache,
    resolve_backend_device,
)
from tests.helpers import FakeTensor


def _make_mock_torch(
    *, available: bool = True, device_count: int = 1, name: str = "Test GPU", mem: int = 8 * 1024**3
) -> MagicMock:
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = available
    mock_torch.cuda.device_count.return_value = device_count
    mock_torch.cuda.get_device_name.return_value = name
    mock_torch.cuda.get_device_properties.return_value = MagicMock(total_memory=mem)
    mock_torch.cuda.mem_get_info.return_value = (123456, 654321)
    return mock_torch


class TestDeviceUtilities:
    def test_normalize_and_is_cuda_device(self):
        assert normalize_device("gpu") == "cuda"
        assert normalize_device("cuda:0") == "cuda:0"
        assert normalize_device("CUDA:1") == "cuda:1"
        assert normalize_device("cpu") == "cpu"

        for bad, match in (
            ("tpu", "Unknown device"),
            ("tpu:0", "Unknown device"),
            ("   ", "blank"),
        ):
            with pytest.raises(ConfigurationError, match=match):
                normalize_device(bad)

        assert is_cuda_device("cuda") is True
        assert is_cuda_device("gpu") is True
        assert is_cuda_device("cuda:0") is True
        assert is_cuda_device("cuda:invalid") is False
        assert is_cuda_device("cpu") is False
        assert is_cuda_device(None) is False
        assert is_cuda_device(types.SimpleNamespace(type="cuda")) is True
        assert is_cuda_device(types.SimpleNamespace(type="cpu")) is False

    def test_get_optimal_device_explicit_and_auto(self):
        assert get_optimal_device("cpu") == "cpu"
        assert get_optimal_device("  ") == get_optimal_device(None)
        with patch(
            "famex.utils.device.validate_cuda_device",
            side_effect=lambda dev, **_kw: normalize_device(dev),
        ) as mock_validate:
            for raw, expected in (
                ("CUDA", "cuda"),
                ("cuda", "cuda"),
                ("cuda:0", "cuda:0"),
                ("CUDA:1", "cuda:1"),
            ):
                assert get_optimal_device(raw) == expected
            assert mock_validate.call_count == 4

        with (
            patch("famex.utils.device.is_cuda_available", return_value=False),
            pytest.raises(ConfigurationError, match="CUDA is not available"),
        ):
            get_optimal_device("cuda")

        with patch("famex.utils.device.is_cuda_available", return_value=True):
            assert get_optimal_device(None) == "cuda"
        with patch("famex.utils.device.is_cuda_available", return_value=False):
            assert get_optimal_device(None) == "cpu"

    def test_validate_cuda_device_out_of_range_index_raises(self):
        mock_torch = _make_mock_torch(device_count=1)
        with (
            patch("famex.utils.device.is_cuda_available", return_value=True),
            patch("famex.backends.dependencies.deps.has", return_value=True),
            patch("famex.backends.dependencies.deps.get", return_value=mock_torch),
            pytest.raises(ConfigurationError, match="reports only 1 CUDA device"),
        ):
            resolve_backend_device("uma", "cuda:2")

    def test_is_cuda_available_handles_missing_torch_and_runtime_error(self, monkeypatch):
        from famex.backends.dependencies import deps

        is_cuda_available.cache_clear()
        try:
            monkeypatch.setattr(deps, "has", lambda _name: False)
            assert is_cuda_available() is False

            is_cuda_available.cache_clear()
            monkeypatch.setattr(deps, "has", lambda _name: True)
            monkeypatch.setattr(
                deps, "get", lambda _name: (_ for _ in ()).throw(RuntimeError("bad driver"))
            )
            assert is_cuda_available() is False
        finally:
            is_cuda_available.cache_clear()

    def test_resolve_backend_device_cpu_only_and_mlip(self):
        for backend, dev in (
            ("tblite", None),
            ("tblite", "cpu"),
            ("TBLite", "CPU"),
            ("pyscf", None),
            ("pyscf", "cpu"),
        ):
            assert resolve_backend_device(backend, dev) == "cpu"

        for backend, dev in (
            ("tblite", "cuda"),
            ("tblite", "cuda:1"),
            ("TBLite", "CUDA"),
            ("tblite", "gpu"),
            ("pyscf", "cuda:0"),
        ):
            with pytest.raises(ConfigurationError, match="does not support CUDA"):
                resolve_backend_device(backend, dev)

        with patch("famex.utils.device.get_optimal_device", return_value="cuda"):
            for backend in ("mace", "uma", "aimnet2", "orb", "so3lr", "pet"):
                assert resolve_backend_device(backend, None) == "cuda"

        assert resolve_backend_device("mace", "cpu") == "cpu"
        assert resolve_backend_device("uma", "CPU") == "cpu"

        with patch(
            "famex.utils.device.validate_cuda_device",
            side_effect=lambda dev, **_kw: normalize_device(dev),
        ) as mock_validate:
            assert resolve_backend_device("uma", "cuda:0") == "cuda:0"
            assert resolve_backend_device("uma", "CUDA:1") == "cuda:1"
            assert resolve_backend_device("uma", "gpu") == "cuda"
            assert mock_validate.call_count == 3

    def test_get_device_info_torch_so3lr_and_out_of_range(self):
        assert get_device_info("cpu") == {
            "device": "cpu",
            "cuda_available": False,
            "gpu_name": None,
            "gpu_memory": None,
        }

        mock_torch = _make_mock_torch(device_count=1)

        with patch("famex.backends.dependencies.deps") as mock_deps:
            mock_deps.has.return_value = True
            mock_deps.get.return_value = mock_torch
            info = get_device_info("cuda")
            assert info == {
                "device": "cuda",
                "cuda_available": True,
                "gpu_name": "Test GPU",
                "gpu_memory": 8 * 1024**3,
            }
            # Out-of-range PyTorch CUDA index reports unavailable.
            assert get_device_info("cuda:3", backend="uma")["cuda_available"] is False

            mock_torch.cuda.is_available.return_value = False
            assert get_device_info("cuda", backend="uma")["cuda_available"] is False

            mock_deps.has.side_effect = ImportError("No module")
            assert get_device_info("cuda", backend="uma")["cuda_available"] is False

        # SO3LR / JAX GPU info and out-of-range index.
        fake_jax = MagicMock()
        fake_jax.devices.return_value = [types.SimpleNamespace(device_kind="NVIDIA H100")]
        with patch("famex.backends.dependencies.deps.get", return_value=fake_jax):
            assert get_device_info("cuda:0", backend="so3lr") == {
                "device": "cuda:0",
                "cuda_available": True,
                "gpu_name": "NVIDIA H100",
                "gpu_memory": None,
            }
            assert get_device_info("cuda:2", backend="so3lr")["cuda_available"] is False

    def test_free_cuda_memory_bytes_and_release_cuda_cache(self, monkeypatch):
        mock_torch = _make_mock_torch()

        with patch("famex.backends.dependencies.deps") as mock_deps:
            mock_deps.get.return_value = mock_torch
            assert free_cuda_memory_bytes("gpu") == 123456
            mock_torch.cuda.mem_get_info.assert_called_with("cuda")
            assert free_cuda_memory_bytes("CUDA:0") == 123456
            mock_torch.cuda.mem_get_info.assert_called_with("cuda:0")
            assert free_cuda_memory_bytes("cpu") is None

        monkeypatch.setitem(sys.modules, "torch", mock_torch)
        release_cuda_cache(run_gc=False)
        mock_torch.cuda.empty_cache.assert_called_once()

        monkeypatch.delitem(sys.modules, "torch", raising=False)
        release_cuda_cache(run_gc=False)

    def test_cuda_oom_tensor_device_context_and_so3lr_validation(self, monkeypatch):
        assert dev_mod.is_cuda_oom(RuntimeError("CUDA out of memory")) is True
        assert dev_mod.is_cuda_oom(RuntimeError("CUBLAS out of memory")) is True
        assert dev_mod.is_cuda_oom(RuntimeError("regular error")) is False

        np.testing.assert_allclose(dev_mod.tensor_to_numpy(FakeTensor([1.0, 2.0])), [1.0, 2.0])

        with dev_mod.torch_cuda_device_context("cpu"):
            pass

        entered: list[int] = []
        fake_torch = types.ModuleType("torch")

        @contextlib.contextmanager
        def _fake_dev(idx: int):
            entered.append(idx)
            yield

        fake_cuda = MagicMock()
        fake_cuda.is_available.return_value = True
        fake_cuda.device_count.return_value = 2
        fake_cuda.device.side_effect = _fake_dev
        fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(
            "famex.backends.dependencies.deps.get",
            lambda name: fake_torch if name == "torch" else None,
        )

        with dev_mod.torch_cuda_device_context("cuda:1"):
            pass
        assert entered == [1]

        with pytest.raises(ConfigurationError, match="only 2 CUDA"):
            dev_mod.torch_cuda_device_context("cuda:5")

        assert dev_mod.validate_cuda_device("cuda:0", backend="mock") == "cuda:0"
        monkeypatch.setitem(sys.modules, "jax", None)
        with pytest.raises(ConfigurationError, match="JAX is not installed"):
            dev_mod.validate_cuda_device("cuda:0", backend="so3lr")

        fake_jax = MagicMock()
        fake_jax.devices.return_value = []
        monkeypatch.setattr(
            "famex.backends.dependencies.deps.get",
            lambda name: fake_jax if name == "jax" else fake_torch,
        )
        with pytest.raises(ConfigurationError, match="no JAX GPU"):
            dev_mod.validate_cuda_device("cuda:0", backend="so3lr")

        fake_jax.devices.return_value = ["gpu0"]
        with pytest.raises(ConfigurationError, match="only 1 GPU"):
            dev_mod.validate_cuda_device("cuda:2", backend="so3lr")
        assert dev_mod.validate_cuda_device("cuda:0", backend="so3lr") == "cuda:0"
        assert get_optimal_device(None, backend="so3lr") == "cuda"

        # jax_device_context enters default_device on CPU and rejects missing/out-of-range GPU
        jax_entered: list[str] = []
        fake_jax_ctx = types.ModuleType("jax")
        fake_jax_ctx.devices = lambda backend: ["cpu0"] if backend == "cpu" else []  # type: ignore[attr-defined]

        @contextlib.contextmanager
        def _jax_default_dev(dev: str):
            jax_entered.append(dev)
            yield

        fake_jax_ctx.default_device = _jax_default_dev  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "jax", fake_jax_ctx)
        monkeypatch.setattr(
            "famex.backends.dependencies.deps.get",
            lambda name: fake_jax_ctx if name == "jax" else None,
        )
        with dev_mod.jax_device_context("cpu"):
            pass
        assert jax_entered == ["cpu0"]
        with (
            pytest.raises(ConfigurationError, match="no JAX GPU devices"),
            dev_mod.jax_device_context("cuda:0"),
        ):
            pass
        fake_jax_ctx.devices = lambda backend: ["gpu0"]  # type: ignore[attr-defined]
        with (
            pytest.raises(ConfigurationError, match="only 1 GPU"),
            dev_mod.jax_device_context("cuda:3"),
        ):
            pass
