"""Unit tests for CalculatorRegistry and create_calculator."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest

from famex.backends import registry as reg
from famex.backends.cache import clear_all_caches
from famex.backends.constants import (
    ALL_BACKENDS,
    BACKEND_MOCK,
    BACKEND_PACKAGE_NAMES,
    BACKEND_PET,
    BACKEND_PYSCF,
    BACKEND_REQUIREMENTS,
    BACKEND_TBLITE,
    BACKEND_UMA,
    DEFAULT_ORB_MODEL,
)
from famex.backends.model_names import canonicalize_model_name, normalize_backend_cache_kwargs
from famex.backends.registry import BACKEND_CLASSES, CalculatorRegistry, create_calculator
from famex.core.calculator_manager import CalculatorManager
from famex.core.exceptions import BackendError
from famex.potentials.mock_potential import MockCalculator
from famex.utils.device import resolve_backend_device


@pytest.fixture
def registry() -> CalculatorRegistry:
    return CalculatorRegistry()


class TestCalculatorRegistry:
    def test_metadata_consistency_and_registration(self, registry: CalculatorRegistry) -> None:
        all_set = set(ALL_BACKENDS)
        assert set(BACKEND_REQUIREMENTS) == all_set
        assert set(BACKEND_PACKAGE_NAMES) == all_set - {BACKEND_MOCK}
        assert set(BACKEND_CLASSES) == all_set
        assert BACKEND_CLASSES[BACKEND_PET] == ("famex.potentials.pet_potential", "PETPotential")

        assert not registry.is_registered("custom_x")
        assert "custom_x" not in registry
        sentinel_calc = MagicMock()
        registry.register("Custom_X", lambda **_kw: sentinel_calc)
        assert registry.is_registered("custom_x")
        assert "CUSTOM_X" in registry
        assert registry.create_calculator("CUSTOM_X") is sentinel_calc

    def test_lazy_loading_errors_and_case_normalization(
        self, caplog: pytest.LogCaptureFixture, registry: CalculatorRegistry
    ) -> None:
        registry._load_backend("MOCK")
        first = registry._registry[BACKEND_MOCK]
        registry._load_backend(BACKEND_MOCK)
        assert registry._registry[BACKEND_MOCK] is first

        registry._load_backend("nonexistent_backend")
        assert "nonexistent_backend" not in registry._registry

        with pytest.raises(ValueError, match="Backend 'tblite' does not support CUDA"):
            registry.create_calculator("TBLITE", device="cuda")

        with pytest.raises(BackendError, match="not available"):
            registry.create_calculator("nonexistent_backend")

        with patch.dict(BACKEND_CLASSES, {"broken_backend": ("nonexistent.mod", "MissingCls")}):
            with pytest.raises(BackendError, match="load failed"):
                registry.create_calculator("broken_backend")
            assert "broken_backend" not in registry.registered_backends()

        with patch.dict(
            BACKEND_CLASSES,
            {"test_attr_fail": ("famex.backends.registry", "nonexistent_attribute")},
        ):
            with caplog.at_level(logging.ERROR, logger="famex.backends.registry"):
                registry._load_backend("test_attr_fail")
            assert "test_attr_fail" not in registry._registry
            assert "Failed to load backend" in caplog.text

    @pytest.mark.parametrize(
        "params",
        [
            {"model_name": "test_model", "device": "cpu"},
            {"model_name": None, "model_path": None, "device": None},
            {
                "model_name": "test_model",
                "model_path": "/path/to/model",
                "device": "cpu",
                "charge": 1,
                "mult": 2,
            },
        ],
        ids=["with_params", "with_none", "all_params"],
    )
    def test_create_mock_with_params(
        self, params: dict[str, object], registry: CalculatorRegistry
    ) -> None:
        calc = registry.create_calculator(BACKEND_MOCK, **params)
        assert isinstance(calc, MockCalculator)
        for attr in ("charge", "mult", "device", "model_name"):
            if params.get(attr) is not None:
                assert getattr(calc, attr) == params[attr]


class TestCreateCalculatorFunction:
    @pytest.mark.parametrize(
        ("use_cache", "charge", "mult", "verbose"),
        [(False, 0, 1, 0), (True, 0, 1, 0), (False, 1, 2, 0), (False, 0, 1, 1)],
        ids=["no_cache", "with_cache", "with_charge_mult", "verbose"],
    )
    def test_variations_and_cache_reuse(
        self, use_cache: bool, charge: int, mult: int, verbose: int
    ) -> None:
        calc = create_calculator(
            BACKEND_MOCK, charge=charge, mult=mult, use_cache=use_cache, verbose=verbose
        )
        assert isinstance(calc, MockCalculator)
        assert (calc.charge, calc.mult) == (charge, mult)
        if use_cache:
            again = create_calculator(
                BACKEND_MOCK, charge=charge, mult=mult, use_cache=True, verbose=verbose
            )
            assert again is calc

    def test_cache_lookup_error_propagation_and_resolved_device(self) -> None:
        mock_cached = MagicMock()
        with (
            patch(
                "famex.backends.cache.get_or_create_cached_calculator",
                return_value=mock_cached,
            ) as mock_goc,
            patch("famex.backends.registry.calculator_registry.create_calculator") as mock_create,
        ):
            assert create_calculator(BACKEND_MOCK, use_cache=True) is mock_cached
            mock_goc.assert_called_once()
            mock_create.assert_not_called()

        with (
            patch(
                "famex.backends.cache.get_or_create_cached_calculator",
                side_effect=ImportError("cache unavailable"),
            ),
            pytest.raises(ImportError, match="cache unavailable"),
        ):
            create_calculator(BACKEND_MOCK, use_cache=True)

        clear_all_caches()
        resolved = resolve_backend_device(BACKEND_MOCK, None)
        calls = {"n": 0}
        real_create = reg.calculator_registry.create_calculator

        def _counting(*args, **kwargs):
            calls["n"] += 1
            return real_create(*args, **kwargs)

        with patch(
            "famex.backends.registry.calculator_registry.create_calculator",
            side_effect=_counting,
        ):
            c1 = create_calculator(BACKEND_MOCK, device=None, use_cache=True)
            c2 = create_calculator(BACKEND_MOCK, device=resolved, use_cache=True)
        assert calls["n"] == 1
        assert c1 is c2
        clear_all_caches()

    def test_backend_error_model_path_guard_and_case_insensitive_dispatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with (
            patch("famex.backends.registry.get_available_backends", return_value=["uma", "mace"]),
            pytest.raises(BackendError, match="uma.*mace"),
        ):
            create_calculator("nonexistent_backend")

        with (
            patch(
                "famex.backends.registry.calculator_registry.create_calculator",
                return_value=MagicMock(),
            ) as mock_create,
            patch("famex.backends.registry.logger") as mock_logger,
        ):
            create_calculator(BACKEND_UMA, model_path="local.pt", device="cpu", use_cache=False)
        mock_logger.warning.assert_called_once()
        assert mock_create.call_args.kwargs["model_path"] is None

        for allowed in (BACKEND_PET, "aimnet2"):
            with (
                patch(
                    "famex.backends.registry.calculator_registry.create_calculator",
                    return_value=MagicMock(),
                ) as mock_create,
                patch("famex.backends.registry.logger") as mock_logger,
            ):
                create_calculator(allowed, model_path="local.ckpt", device="cpu", use_cache=False)
            mock_logger.warning.assert_not_called()
            assert mock_create.call_args.kwargs["model_path"] == "local.ckpt"

        assert (
            CalculatorManager(backend="orb", model_name=None).get_effective_model_name()
            == DEFAULT_ORB_MODEL
        )
        seen: list[str] = []
        fake_reg = MagicMock()
        fake_reg.create_calculator.side_effect = lambda backend, **_kw: (
            seen.append(backend) or MockCalculator()
        )
        monkeypatch.setattr(reg, "calculator_registry", fake_reg)
        assert isinstance(create_calculator("UMA", device="cpu", use_cache=False), MockCalculator)
        assert seen == ["uma"]

    def test_cache_key_normalization_for_pyscf_tblite_and_paths(self) -> None:
        clear_all_caches()
        created: list[MagicMock] = []
        with patch(
            "famex.backends.registry.calculator_registry.create_calculator",
            side_effect=lambda **_kw: created.append(MagicMock()) or created[-1],
        ):
            # PySCF maps verbose < 3 -> 0 and verbose >= 3 -> 4
            c0 = create_calculator(BACKEND_PYSCF, device="cpu", verbose=0, use_cache=True)
            c1 = create_calculator(BACKEND_PYSCF, device="cpu", verbose=1, use_cache=True)
            c3 = create_calculator(BACKEND_PYSCF, device="cpu", verbose=3, use_cache=True)
            assert c0 is c1
            assert c0 is not c3

            # TBLite normalizes default initial_guess and strips None extra kwargs
            t1 = create_calculator(BACKEND_TBLITE, device="cpu", use_cache=True)
            t2 = create_calculator(
                BACKEND_TBLITE, device="cpu", initial_guess="sad", accuracy=None, use_cache=True
            )
            assert t1 is t2

            # model_path is normalized via os.path.normpath after security validation
            p1 = create_calculator(
                BACKEND_PET, model_path="./model.ckpt", device="cpu", use_cache=True
            )
            p2 = create_calculator(
                BACKEND_PET, model_path="model.ckpt", device="cpu", use_cache=True
            )
            assert p1 is p2

            from famex.utils.path_security import PathSecurityError

            # Traversal path must not hit the warm cache entry for model.ckpt
            with pytest.raises(PathSecurityError, match="Unsafe model path"):
                create_calculator(
                    BACKEND_PET, model_path="dir/../model.ckpt", device="cpu", use_cache=True
                )
        clear_all_caches()


def test_canonicalize_model_name_and_cache_kwargs() -> None:
    from famex.backends.model_names import (
        backend_model_supports_charge_spin,
        is_pet_checkpoint_spec,
    )

    assert canonicalize_model_name("orb", "omol") == "orb-v3-conservative-omol"
    assert canonicalize_model_name("mace", "mace-mp-0") == "mace-mp-medium"
    assert canonicalize_model_name("pet", "pet-mad-s") == "pet-mad-s@latest"
    assert canonicalize_model_name("aimnet2", "aimnet2_wb97m") == "aimnet2"
    assert canonicalize_model_name("pyscf", "B3LYP-D3BJ/Def2-SVP") == "b3lyp-d3bj/def2-svp"
    assert is_pet_checkpoint_spec("model.pth") is True
    assert is_pet_checkpoint_spec("model.jpt") is False
    # Regression: whitespace-only orb model_name falls back to DEFAULT_ORB_MODEL (omol) -> True.
    assert backend_model_supports_charge_spin("orb", model_name="   ") is True

    # Non-string task_name / version / dftd3_functional raise TypeError.
    with pytest.raises(TypeError, match="task_name"):
        normalize_backend_cache_kwargs(
            BACKEND_UMA,
            None,
            model_path=None,
            default_spin=1,
            verbose=0,
            factory_kwargs={"task_name": 123},
        )
    # UMA default_spin=None canonicalizes identically to effective_uma_default_spin.
    _, _, kw_none = normalize_backend_cache_kwargs(
        BACKEND_UMA,
        None,
        model_path=None,
        default_spin=None,
        verbose=0,
        factory_kwargs={"task_name": "omat"},
    )
    _, _, kw_zero = normalize_backend_cache_kwargs(
        BACKEND_UMA,
        None,
        model_path=None,
        default_spin=0,
        verbose=0,
        factory_kwargs={"task_name": "omat"},
    )
    assert kw_none == kw_zero


def test_backend_specs_match_pyproject_extras_and_validation() -> None:
    """Validate BackendSpec invariants against pyproject.toml."""
    import tomllib
    from pathlib import Path

    from famex.backends.constants import (
        BACKEND_SPECS,
        BackendSpec,
        format_install_command,
    )

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    for spec in BACKEND_SPECS:
        assert len(spec.requirements) == len(spec.packages)
        if spec.name != BACKEND_MOCK:
            assert spec.install_cmd.strip() or spec.full_install_cmd.strip()
            if spec.install_cmd.startswith("famex[") and spec.install_cmd.endswith("]"):
                extra_key = spec.install_cmd[len("famex[") : -1]
                assert extra_key in extras

    assert format_install_command("mock") == "built-in (no installation required)"
    with pytest.raises(ValueError, match="equal length"):
        BackendSpec("bad", "mod", "Cls", "m", requirements=("a",), packages=(), install_cmd="a")


def test_calculator_cache_generate_key_type_tag_safety() -> None:
    """Cache key generation produces deterministic 64-hex SHA-256 keys distinguishing key types."""
    from famex.backends.cache import CalculatorCache

    cache = CalculatorCache(max_size=2)
    k_mixed = cache._generate_key("mock", "m", "cpu", extra={1: "a", "b": 2})
    k_mixed_repeat = cache._generate_key("mock", "m", "cpu", extra={"b": 2, 1: "a"})
    k_int = cache._generate_key("mock", "m", "cpu", extra={1: "a"})
    k_str = cache._generate_key("mock", "m", "cpu", extra={"1": "a"})

    assert len(k_mixed) == 64
    assert k_mixed == k_mixed_repeat
    assert k_int != k_str


def test_normalize_backend_cache_kwargs_tblite_defaults() -> None:
    """TBLite cache-key normalization sets default initial_guess and strips None extra kwargs."""
    name, path, kw = normalize_backend_cache_kwargs(
        BACKEND_TBLITE,
        None,
        model_path=None,
        default_spin=1,
        verbose=1,
        factory_kwargs={"accuracy": None, "solvation": "alpb"},
    )
    assert name == "GFN2-xTB"
    assert path is None
    assert "accuracy" not in kw
    assert kw["solvation"] == "alpb"
    assert kw["initial_guess"] == "sad"


def test_non_integer_charge_rejected_even_with_warm_cache() -> None:
    """Reject non-integer charge (bool / float) even when an integer-keyed entry is cached."""
    clear_all_caches()
    try:
        create_calculator(BACKEND_MOCK, charge=1, use_cache=True)
        for bad_charge in (True, 1.5):
            with pytest.raises(ValueError, match="Invalid charge"):
                normalize_backend_cache_kwargs(
                    BACKEND_MOCK,
                    None,
                    model_path=None,
                    default_spin=1,
                    verbose=0,
                    factory_kwargs={"charge": bad_charge},
                )
            with pytest.raises(ValueError, match="Invalid charge"):
                create_calculator(BACKEND_MOCK, charge=bad_charge, use_cache=True)  # type: ignore[arg-type]
    finally:
        clear_all_caches()
