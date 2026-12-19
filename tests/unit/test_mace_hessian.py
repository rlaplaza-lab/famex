"""Unit tests for MACEPotential Hessian symmetrization, ensemble averaging, and caching."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
from ase import Atoms

from famex.potentials.mace_potential import MACEPotential


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def detach(self) -> _FakeTensor:
        return self

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class TestMACEHessianSymmetrization:
    """MACE get_hessian should return (H + H.T) / 2, handle ensembles/tensors, and cache results."""

    def _stub(self, hessian: object) -> MACEPotential:
        with patch("famex.potentials.mace_potential.deps.require", return_value=MagicMock()):
            pot = MACEPotential(device="cpu")
        pot._calc = MagicMock()
        pot._calc.get_hessian = MagicMock(return_value=hessian)
        pot.atoms = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
        return pot

    def test_symmetrize_square_hessian_and_cache(self):
        raw = np.arange(81, dtype=np.float64).reshape(9, 9)
        pot = self._stub(raw)
        result = pot.get_hessian()
        np.testing.assert_allclose(result, 0.5 * (raw + raw.T))
        assert np.max(np.abs(result - result.T)) < 1e-15
        # Second call at identical geometry/electronic state hits BasePotential Hessian cache
        cached = pot.get_hessian()
        np.testing.assert_allclose(cached, result)
        assert pot._calc.get_hessian.call_count == 1

    def test_symmetrize_reshaped_3d_hessian(self):
        raw = np.arange(81, dtype=np.float64).reshape(9, 9)
        result = self._stub(raw.reshape(9, 3, 3)).get_hessian()
        assert result.shape == (9, 9)
        np.testing.assert_allclose(result, 0.5 * (raw + raw.T))

    def test_ensemble_list_and_detached_tensor_hessian(self):
        h1 = np.eye(9, dtype=np.float64) * 2.0
        h2 = np.eye(9, dtype=np.float64) * 6.0
        ens = self._stub([h1, h2]).get_hessian()
        np.testing.assert_allclose(ens, np.eye(9) * 4.0)

        tens = self._stub(_FakeTensor(h1)).get_hessian()
        np.testing.assert_allclose(tens, h1)
