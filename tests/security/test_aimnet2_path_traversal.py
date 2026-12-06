from __future__ import annotations

import pytest

from famex.potentials.aimnet2_potential import get_model_path
from famex.utils.path_security import PathSecurityError
from tests.security.test_utils import EVIL_PATHS


class TestAIMNet2PathTraversal:
    @pytest.mark.parametrize("evil_name", EVIL_PATHS[:4])
    def test_aimnet2_model_path_traversal(self, evil_name):
        with pytest.raises(PathSecurityError):
            get_model_path(evil_name)
