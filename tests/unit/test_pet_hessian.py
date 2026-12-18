"""Tests for PET analytical Hessian (math SDPA + FD fallback)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms

from famex.potentials.pet_potential import PETPotential, _math_attention_context


class TestMathAttentionContext:
    def test_context_enables_second_order_sdpa_autograd(self):
        torch = pytest.importorskip("torch")
        q = torch.tensor([[[[1.0, 0.5], [0.2, -0.3]]]], dtype=torch.float64, requires_grad=True)
        k = torch.tensor([[[[0.4, -0.1], [0.7, 0.2]]]], dtype=torch.float64)
        v = torch.tensor([[[[1.5, -0.5], [0.3, 0.8]]]], dtype=torch.float64)
        with _math_attention_context():
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            loss = (out**2).sum()
            (grad1,) = torch.autograd.grad(loss, q, create_graph=True)
            (grad2,) = torch.autograd.grad(grad1.sum(), q)
        assert torch.all(torch.isfinite(grad1))
        assert torch.all(torch.isfinite(grad2))
        assert float(grad2.abs().max()) > 0.0


class TestPETHessianFallback:
    def test_get_hessian_falls_back_to_fd_and_caches_result(self):
        pot = PETPotential(model_name="pet-mad-s", device="cpu")
        atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        pot.atoms = atoms
        fd = np.eye(6, dtype=np.float64) * 2.5

        with (
            patch.object(
                PETPotential,
                "_compute_analytical_hessian",
                side_effect=RuntimeError(
                    "derivative for aten::_scaled_dot_product_efficient_attention_backward "
                    "is not implemented"
                ),
            ) as mock_analytical,
            patch.object(
                PETPotential,
                "_hessian_via_finite_differences",
                return_value=fd,
            ) as mock_fd,
            patch("famex.potentials.pet_potential.logger") as mock_logger,
        ):
            result = pot.get_hessian(atoms)
            cached = pot.get_hessian(atoms)

        mock_logger.warning.assert_called_once()
        assert "finite differences" in mock_logger.warning.call_args.args[0]
        mock_analytical.assert_called_once()
        mock_fd.assert_called_once()
        np.testing.assert_allclose(result, fd)
        np.testing.assert_allclose(cached, fd)
        assert "hessian" in pot.results
