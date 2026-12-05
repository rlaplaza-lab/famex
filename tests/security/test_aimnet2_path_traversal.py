from __future__ import annotations

import pytest

from famex.utils import path_security
from famex.utils.path_security import PathSecurityError
from tests.security.test_utils import EVIL_PATHS


class TestAIMNet2PathTraversal:
    @pytest.mark.parametrize("evil_name", EVIL_PATHS[:4])
    def test_aimnet2_model_path_traversal(self, evil_name):
        # Import here to avoid test failures if aimnet2 isn't available
        try:
            from famex.potentials.aimnet2_potential import get_model_path
        except (ImportError, ModuleNotFoundError):
            pytest.skip("AIMNet2 not available")

        with pytest.raises((ValueError, PathSecurityError, RuntimeError, ModuleNotFoundError)):
            get_model_path(evil_name)

    def test_aimnet2_uses_path_security_helpers(self):
        # Import here to avoid test failures if aimnet2 isn't available
        try:
            from famex.potentials import aimnet2_potential
        except ImportError:
            pytest.skip("AIMNet2 not available")

        # Path checks live on get_model_path via shared helpers, not a module re-export.
        assert aimnet2_potential.has_unsafe_components is path_security.has_unsafe_components
        assert aimnet2_potential.is_safe_relative_path is path_security.is_safe_relative_path
