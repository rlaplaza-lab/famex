"""Unit tests for famex.potentials._load_utils (#59)."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from famex.core.exceptions import ConfigurationError, DependencyError
from famex.potentials._load_utils import (
    callable_parameters,
    load_backend_calculator,
    run_with_oom_release,
    unpack_batch_energy_forces,
)


def test_callable_parameters_valid_and_uninspectable() -> None:
    def _fn(a: int, b: str = "x") -> None:
        _ = (a, b)

    assert set(callable_parameters(_fn)) == {"a", "b"}
    assert callable_parameters(12345) == {}


def test_run_with_oom_release_branches() -> None:
    assert run_with_oom_release(lambda: 42, caught=(RuntimeError,)) == (42, False, None)

    # CUDA OOM releases cache and clears exception tracebacks
    def _raise_oom() -> None:
        raise RuntimeError("CUDA out of memory")

    with (
        patch("famex.potentials._load_utils.is_cuda_oom", return_value=True),
        patch("famex.potentials._load_utils.release_cuda_cache") as mock_release,
    ):
        val, was_oom, exc = run_with_oom_release(
            _raise_oom, caught=(RuntimeError,), reraise_non_oom=True
        )
    assert val is None and was_oom is True and isinstance(exc, RuntimeError)
    assert exc.__traceback__ is None
    mock_release.assert_called_once_with(run_gc=True)

    # Non-OOM caught exception returned vs reraised
    with patch("famex.potentials._load_utils.is_cuda_oom", return_value=False):
        val2, was_oom2, exc2 = run_with_oom_release(
            lambda: (_ for _ in ()).throw(ValueError("bad")),
            caught=(ValueError,),
            reraise_non_oom=False,
        )
        assert val2 is None and was_oom2 is False and isinstance(exc2, ValueError)
        with pytest.raises(ValueError, match="bad"):
            run_with_oom_release(
                lambda: (_ for _ in ()).throw(ValueError("bad")),
                caught=(ValueError,),
                reraise_non_oom=True,
            )

    # FAMEXError always reraises except DependencyError when catch_dependency_error=True
    with pytest.raises(ConfigurationError, match="cfg"):
        run_with_oom_release(
            lambda: (_ for _ in ()).throw(ConfigurationError("cfg")),
            caught=(Exception,),
            catch_dependency_error=True,
        )
    dep_err = DependencyError("mace", "testing", "pip install mace-torch")
    val_d, oom_d, exc_d = run_with_oom_release(
        lambda: (_ for _ in ()).throw(dep_err),
        caught=(RuntimeError,),
        catch_dependency_error=True,
    )
    assert val_d is None and oom_d is False and exc_d is dep_err


def test_unpack_batch_energy_forces_contracts_and_errors() -> None:
    out = {"energy": np.array([-1.0, -2.0]), "forces": np.ones((2, 2, 3))}
    unpacked = unpack_batch_energy_forces(
        out, [2, 2], want_energy=True, want_forces=True, label="test"
    )
    assert [e["energy"] for e in unpacked] == [-1.0, -2.0]
    np.testing.assert_allclose(unpacked[0]["forces"], np.ones((2, 3)))
    # Defensive copy verified
    unpacked[0]["forces"][0, 0] = 99.0
    assert out["forces"][0, 0, 0] == 1.0

    # Single-system 2D forces are promoted cleanly
    single = unpack_batch_energy_forces(
        {"energy": np.array(-3.0), "forces": np.zeros((3, 3))},
        [3],
        want_energy=True,
        want_forces=True,
        label="single",
    )
    assert single[0]["energy"] == -3.0 and single[0]["forces"].shape == (3, 3)

    # Variable-size forces_list happy path and mismatch error
    var = unpack_batch_energy_forces(
        {"energy": np.array([-1.0, -2.0])},
        [2, 3],
        want_energy=True,
        want_forces=True,
        label="var",
        forces_list=[np.zeros((2, 3)), np.ones((3, 3))],
    )
    assert var[0]["forces"].shape == (2, 3) and var[1]["forces"].shape == (3, 3)

    with pytest.raises(TypeError, match="expected a dict"):
        unpack_batch_energy_forces([], [2], want_energy=True, want_forces=False, label="bad")
    with pytest.raises(KeyError, match="missing requested 'energy'"):
        unpack_batch_energy_forces({}, [2], want_energy=True, want_forces=False, label="bad")
    with pytest.raises(ValueError, match="Expected 2 energies"):
        unpack_batch_energy_forces(
            {"energy": np.array([-1.0])}, [2, 2], want_energy=True, want_forces=False, label="bad"
        )
    with pytest.raises(KeyError, match="missing requested 'forces'"):
        unpack_batch_energy_forces({}, [2], want_energy=False, want_forces=True, label="bad")
    with pytest.raises(ValueError, match="Expected 2 force arrays"):
        unpack_batch_energy_forces(
            {},
            [2, 2],
            want_energy=False,
            want_forces=True,
            label="bad",
            forces_list=[np.zeros((2, 3))],
        )
    with pytest.raises(ValueError, match="incompatible with batch size"):
        unpack_batch_energy_forces(
            {"forces": np.zeros((3, 2, 3))},
            [2, 2],
            want_energy=False,
            want_forces=True,
            label="bad",
        )
    with pytest.raises(ValueError, match=r"does not match \(2, 3\)"):
        unpack_batch_energy_forces(
            {"forces": np.zeros((1, 4, 3))},
            [2],
            want_energy=False,
            want_forces=True,
            label="bad",
        )


def test_load_backend_calculator_rewrites_and_passes_famex_errors() -> None:
    with (
        pytest.raises(RuntimeError, match="backend API/dependency mismatch"),
        load_backend_calculator("mace", "mace-mp-0", quiet=False),
    ):
        raise TypeError("unexpected kwarg")

    with (
        pytest.raises(ValueError, match="invalid model configuration"),
        load_backend_calculator("uma", "uma-s-1p2", quiet=False),
    ):
        raise ValueError("bad checkpoint")

    with (
        pytest.raises(ConfigurationError, match="keep me"),
        load_backend_calculator("uma", "uma-s-1p2", quiet=False),
    ):
        raise ConfigurationError("keep me")
