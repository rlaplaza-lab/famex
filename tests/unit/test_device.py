from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from famex.utils.device import (
    get_device_info,
    get_optimal_device,
    normalize_device,
    print_device_info,
    resolve_backend_device,
)


class TestDeviceUtilities:
    def test_normalize_device_aliases(self):
        assert normalize_device("gpu") == "cuda"
        assert normalize_device("cuda:0") == "cuda:0"
        assert normalize_device("CUDA:1") == "cuda:1"
        assert normalize_device("cpu") == "cpu"

    def test_normalize_device_rejects_unknown(self):
        with pytest.raises(ValueError, match="Unknown device"):
            normalize_device("tpu")
        with pytest.raises(ValueError, match="blank"):
            normalize_device("   ")

    def test_get_optimal_device_explicit(self):
        assert get_optimal_device("cpu") == "cpu"
        assert get_optimal_device("CUDA") == "cuda"  # Should lowercase
        assert get_optimal_device("cuda") == "cuda"
        assert get_optimal_device("cuda:0") == "cuda:0"
        assert get_optimal_device("CUDA:1") == "cuda:1"
        assert get_optimal_device("  ") == get_optimal_device(None)

    @patch("famex.utils.device.is_cuda_available", return_value=True)
    def test_get_optimal_device_auto_detect_cuda(self, _mock_cuda):
        assert get_optimal_device(None) == "cuda"

    @patch("famex.utils.device.is_cuda_available", return_value=False)
    def test_get_optimal_device_auto_detect_cpu(self, _mock_cuda):
        assert get_optimal_device(None) == "cpu"

    def test_is_cuda_available_handles_missing_torch_and_runtime_error(self, monkeypatch):
        from famex.backends.dependencies import deps
        from famex.utils.device import is_cuda_available

        is_cuda_available.cache_clear()
        try:
            monkeypatch.setattr(deps, "has", lambda name: False)
            assert is_cuda_available() is False

            is_cuda_available.cache_clear()
            monkeypatch.setattr(deps, "has", lambda name: True)
            monkeypatch.setattr(
                deps, "get", lambda name: (_ for _ in ()).throw(RuntimeError("bad driver"))
            )
            assert is_cuda_available() is False
        finally:
            is_cuda_available.cache_clear()

    def test_resolve_backend_device_tblite_defaults_cpu(self):
        assert resolve_backend_device("tblite", None) == "cpu"
        assert resolve_backend_device("tblite", "cpu") == "cpu"
        assert resolve_backend_device("TBLite", "CPU") == "cpu"
        assert resolve_backend_device("pyscf", None) == "cpu"
        assert resolve_backend_device("pyscf", "cpu") == "cpu"

    def test_resolve_backend_device_tblite_explicit_cuda_errors(self):
        with pytest.raises(ValueError, match="does not support CUDA"):
            resolve_backend_device("tblite", "cuda")
        with pytest.raises(ValueError, match="does not support CUDA"):
            resolve_backend_device("tblite", "cuda:1")
        with pytest.raises(ValueError, match="does not support CUDA"):
            resolve_backend_device("TBLite", "CUDA")
        with pytest.raises(ValueError, match="does not support CUDA"):
            resolve_backend_device("tblite", "gpu")
        with pytest.raises(ValueError, match="does not support CUDA"):
            resolve_backend_device("pyscf", "cuda:0")

    @patch("famex.utils.device.get_optimal_device", return_value="cuda")
    def test_resolve_backend_device_mlip_auto_cuda(self, _mock_optimal):
        assert resolve_backend_device("mace", None) == "cuda"
        assert resolve_backend_device("uma", None) == "cuda"
        assert resolve_backend_device("aimnet2", None) == "cuda"
        assert resolve_backend_device("orb", None) == "cuda"
        assert resolve_backend_device("so3lr", None) == "cuda"
        assert resolve_backend_device("pet", None) == "cuda"

    def test_resolve_backend_device_mlip_explicit_cpu(self):
        assert resolve_backend_device("mace", "cpu") == "cpu"
        assert resolve_backend_device("uma", "CPU") == "cpu"

    def test_resolve_backend_device_uma_cuda_index(self):
        assert resolve_backend_device("uma", "cuda:0") == "cuda:0"
        assert resolve_backend_device("uma", "CUDA:1") == "cuda:1"
        assert resolve_backend_device("uma", "gpu") == "cuda"

    @patch("famex.backends.dependencies.deps")
    def test_get_device_info_cpu(self, mock_deps):
        info = get_device_info("cpu")

        assert info["device"] == "cpu"
        assert info["cuda_available"] is False
        assert info["gpu_name"] is None
        assert info["gpu_memory"] is None

    @patch("famex.backends.dependencies.deps")
    def test_get_device_info_cuda_available(self, mock_deps):
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.get_device_name.return_value = "Test GPU"
        mock_device_props = MagicMock()
        mock_device_props.total_memory = 8 * 1024**3  # 8 GB
        mock_torch.cuda.get_device_properties.return_value = mock_device_props
        mock_deps.has.return_value = True
        mock_deps.get.return_value = mock_torch

        info = get_device_info("cuda")

        assert info["device"] == "cuda"
        assert info["cuda_available"] is True
        assert info["gpu_name"] == "Test GPU"
        assert info["gpu_memory"] == 8 * 1024**3

    @patch("famex.backends.dependencies.deps")
    def test_get_device_info_cuda_not_available(self, mock_deps):
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False
        mock_deps.has.return_value = True
        mock_deps.get.return_value = mock_torch

        info = get_device_info("cuda")

        assert info["device"] == "cuda"
        assert info["cuda_available"] is False
        assert info["gpu_name"] is None
        assert info["gpu_memory"] is None

    @patch("famex.backends.dependencies.deps")
    def test_get_device_info_import_error(self, mock_deps):
        mock_deps.has.side_effect = ImportError("No module")

        info = get_device_info("cuda")

        assert info["device"] == "cuda"
        assert info["cuda_available"] is False
        assert info["gpu_name"] is None
        assert info["gpu_memory"] is None

    @patch("famex.utils.device.logger")
    @patch("famex.backends.dependencies.deps")
    def test_print_device_info_cpu(self, mock_deps, mock_logger):
        print_device_info("cpu")

        mock_logger.info.assert_called_with("Using CPU device")

    @patch("famex.utils.device.logger")
    @patch("famex.backends.dependencies.deps")
    def test_print_device_info_cuda_available(
        self,
        mock_deps,
        mock_logger,
    ):
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.get_device_name.return_value = "Test GPU"
        mock_deps.has.return_value = True
        mock_deps.get.return_value = mock_torch

        print_device_info("cuda")

        # Should log GPU name
        mock_logger.info.assert_called()
        call_args = str(mock_logger.info.call_args)
        assert "CUDA" in call_args or "Test GPU" in call_args

    @patch("famex.utils.device.logger")
    @patch("famex.backends.dependencies.deps")
    def test_print_device_info_cuda_not_available(
        self,
        mock_deps,
        mock_logger,
    ):
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False
        mock_deps.has.return_value = True
        mock_deps.get.return_value = mock_torch

        print_device_info("cuda")

        # Should log warning about CUDA not available
        mock_logger.warning.assert_called()
        call_args = str(mock_logger.warning.call_args)
        assert "CUDA" in call_args or "not available" in call_args

    @patch("famex.utils.device.logger")
    @patch("famex.backends.dependencies.deps")
    def test_print_device_info_no_torch(
        self,
        mock_deps,
        mock_logger,
    ):
        mock_deps.has.return_value = False

        print_device_info("cuda")

        # Should log warning about PyTorch not available
        mock_logger.warning.assert_called()
        call_args = str(mock_logger.warning.call_args)
        assert "PyTorch" in call_args or "not available" in call_args

    @patch("famex.utils.device.logger")
    @patch("famex.backends.dependencies.deps")
    def test_print_device_info_import_error(
        self,
        mock_deps,
        mock_logger,
    ):
        mock_deps.has.side_effect = ImportError("No module")

        # Should not raise exception
        print_device_info("cuda")

        # Should log warning
        mock_logger.warning.assert_called()
