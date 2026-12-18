"""Tests for PET analytical Hessian (math SDPA + FD fallback)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
from ase import Atoms

from famex.potentials.pet_potential import PETPotential, _math_attention_context


class TestMathAttentionContext:
    def test_context_is_usable(self):
        pytest.importorskip("torch")
        with _math_attention_context():
            pass


class TestPETHessianFallback:
    def test_get_hessian_falls_back_to_fd(self):
        pot = PETPotential(model_name="pet-mad-s", device="cpu")
        pot.atoms = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]])
        fd = np.eye(6, dtype=np.float64)

        with (
            patch.object(
                PETPotential,
                "_compute_analytical_hessian",
                side_effect=RuntimeError(
                    "derivative for aten::_scaled_dot_product_efficient_attention_backward "
                    "is not implemented"
                ),
            ),
            patch.object(
                PETPotential,
                "_hessian_via_finite_differences",
                return_value=fd,
            ) as mock_fd,
            patch("famex.potentials.pet_potential.logger") as mock_logger,
        ):
            result = pot.get_hessian()
        mock_logger.warning.assert_called()
        assert "finite differences" in mock_logger.warning.call_args.args[0]

        assert np.allclose(result, fd)
        mock_fd.assert_called_once()
        assert "hessian" in pot.results
