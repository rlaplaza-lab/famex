from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from famex.backends.constants import BACKEND_MOCK, BACKEND_PET, BACKEND_PYSCF, BACKEND_UMA
from famex.backends.registry import BACKEND_CLASSES, CalculatorRegistry, create_calculator
from famex.utils.validation import BackendError


@pytest.fixture
def registry():
    return CalculatorRegistry()


class TestCalculatorRegistry:
    def test_registry_initialization(self, registry):
        assert len(registry._registry) == 0
        assert len(BACKEND_CLASSES) > 0

    def test_backend_classes_include_mock(self):
        assert isinstance(BACKEND_CLASSES, dict)
        assert len(BACKEND_CLASSES) > 0
        assert BACKEND_MOCK in BACKEND_CLASSES

    def test_register_custom_backend(self, registry):
        def custom_factory(**kwargs):
            return MagicMock()

        registry.register("Custom_Backend", custom_factory)
        assert "custom_backend" in registry._registry

        calc = registry.create_calculator("CUSTOM_BACKEND")
        assert calc is not None

    def test_load_backend_normalizes_case(self, registry):
        registry._load_backend("MOCK")
        assert BACKEND_MOCK in registry._registry

    def test_create_calculator_passes_lowercased_backend_to_device_resolver(self, registry):
        with pytest.raises(ValueError, match="Backend 'tblite' does not support CUDA"):
            registry.create_calculator("TBLITE", device="cuda")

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
    def test_create_calculator_with_params(self, params, registry):
        calc = registry.create_calculator(BACKEND_MOCK, **params)
        assert calc is not None

    def test_create_calculator_mock(self, registry):
        calc = registry.create_calculator(BACKEND_MOCK)
        assert calc is not None
        # Verify it's an instance (not the class itself)
        assert not isinstance(calc, type)

    def test_create_calculator_unavailable_backend(self, registry):
        with pytest.raises(BackendError, match="not available"):
            registry.create_calculator("nonexistent_backend")

    def test_is_backend_available_mock(self, registry):
        assert registry.is_backend_available(BACKEND_MOCK) is True

    @patch("famex.backends.registry.is_backend_available")
    def test_is_backend_available_delegation(self, mock_available, registry):
        mock_available.return_value = True

        result = registry.is_backend_available("test_backend")
        assert result is True
        mock_available.assert_called_once_with("test_backend")


class TestRegistryLazyLoading:
    def test_pet_backend_registered(self):
        assert BACKEND_PET in BACKEND_CLASSES
        module_name, class_name = BACKEND_CLASSES[BACKEND_PET]
        assert module_name == "famex.potentials.pet_potential"
        assert class_name == "PETPotential"

    def test_load_backend_lazy(self, registry):
        assert BACKEND_MOCK in BACKEND_CLASSES

        registry._load_backend(BACKEND_MOCK)
        assert BACKEND_MOCK in registry._registry

    def test_load_backend_already_loaded(self, registry):
        registry._load_backend(BACKEND_MOCK)
        first_func = registry._registry.get(BACKEND_MOCK)

        registry._load_backend(BACKEND_MOCK)
        second_func = registry._registry.get(BACKEND_MOCK)

        assert first_func == second_func

    def test_load_nonexistent_backend(self, registry):
        registry._load_backend("nonexistent_backend")
        assert "nonexistent_backend" not in registry._registry

    def test_load_with_import_error(self, registry):
        with patch.dict(BACKEND_CLASSES, {"test_fail": ("nonexistent.module.path", "Missing")}):
            registry._load_backend("test_fail")
            assert "test_fail" not in registry._registry

    def test_load_with_attribute_error(self, famex_caplog, registry):
        with patch.dict(
            BACKEND_CLASSES,
            {"test_attr_fail": ("famex.backends.registry", "nonexistent_attribute")},
        ):
            with famex_caplog.at_level("ERROR", logger="famex.backends.registry"):
                registry._load_backend("test_attr_fail")

            assert "test_attr_fail" not in registry._registry
            assert any(
                "Failed to load backend" in record.message for record in famex_caplog.records
            )

    @patch("famex.backends.registry.importlib.import_module")
    def test_load_backend_import_error(self, mock_import, registry):
        mock_import.side_effect = ImportError("Module not found")

        with patch.dict(BACKEND_CLASSES, {"test_backend": ("fake.module", "FakeClass")}):
            registry._load_backend("test_backend")
            assert "test_backend" not in registry._registry


class TestCreateCalculatorFunction:
    @pytest.mark.parametrize(
        ("use_cache", "charge", "mult", "verbose"),
        [
            (False, 0, 1, 0),
            (True, 0, 1, 0),
            (False, 1, 2, 0),
            (False, 0, 1, 1),
        ],
        ids=["no_cache", "with_cache", "with_charge_mult", "verbose"],
    )
    def test_create_calculator_variations(self, use_cache, charge, mult, verbose):
        calc = create_calculator(
            backend=BACKEND_MOCK,
            model_name=None,
            model_path=None,
            device=None,
            default_charge=0,
            default_spin=1,
            charge=charge,
            mult=mult,
            use_cache=use_cache,
            verbose=verbose,
        )
        assert calc is not None

    def test_create_calculator_unavailable_backend(self):
        with pytest.raises(BackendError, match="not available"):
            create_calculator(
                backend="nonexistent_backend_xyz123",
                model_name=None,
                model_path=None,
                device=None,
                default_charge=0,
                default_spin=1,
            )

    def test_create_calculator_cache_behavior(self):
        calc1 = create_calculator(
            backend=BACKEND_MOCK,
            model_name=None,
            model_path=None,
            device=None,
            default_charge=0,
            default_spin=1,
            use_cache=True,
        )

        calc2 = create_calculator(
            backend=BACKEND_MOCK,
            model_name=None,
            model_path=None,
            device=None,
            default_charge=0,
            default_spin=1,
            use_cache=True,
        )

        # Both should work (may or may not be same object depending on cache)
        assert calc1 is not None
        assert calc2 is not None

    def test_create_calculator_uses_cached_when_available(self):
        mock_cached_calc = MagicMock()

        with (
            patch("famex.backends.cache.get_cached_calculator", return_value=mock_cached_calc),
            patch("famex.backends.registry.calculator_registry.create_calculator") as mock_create,
        ):
            calc = create_calculator(
                backend=BACKEND_MOCK,
                model_name=None,
                model_path=None,
                device=None,
                default_charge=0,
                default_spin=1,
                use_cache=True,
            )

            assert calc == mock_cached_calc
            mock_create.assert_not_called()

    def test_create_calculator_cache_key_uses_resolved_device(self):
        from famex.backends.cache import clear_all_caches
        from famex.utils.device import resolve_backend_device

        clear_all_caches()
        resolved = resolve_backend_device(BACKEND_MOCK, None)
        factory_calls = {"n": 0}
        real_create = create_calculator.__globals__["calculator_registry"].create_calculator

        def counting_create(*args, **kwargs):
            factory_calls["n"] += 1
            return real_create(*args, **kwargs)

        with patch(
            "famex.backends.registry.calculator_registry.create_calculator",
            side_effect=counting_create,
        ):
            calc1 = create_calculator(
                backend=BACKEND_MOCK,
                model_name=None,
                model_path=None,
                device=None,
                default_charge=0,
                default_spin=1,
                use_cache=True,
                verbose=1,
            )
            calc2 = create_calculator(
                backend=BACKEND_MOCK,
                model_name=None,
                model_path=None,
                device=resolved,
                default_charge=0,
                default_spin=1,
                use_cache=True,
                verbose=1,
            )

        assert factory_calls["n"] == 1
        assert calc1 is calc2
        clear_all_caches()

    def test_create_calculator_propagates_cache_errors(self):
        with patch("famex.backends.registry.calculator_registry.create_calculator") as mock_create:
            mock_create.return_value = MagicMock()

            with (
                patch(
                    "famex.backends.cache.get_cached_calculator",
                    side_effect=ImportError("cache unavailable"),
                ),
                pytest.raises(ImportError, match="cache unavailable"),
            ):
                create_calculator(
                    backend=BACKEND_MOCK,
                    model_name=None,
                    model_path=None,
                    device=None,
                    default_charge=0,
                    default_spin=1,
                    use_cache=True,
                )

            with (
                patch("famex.backends.cache.get_cached_calculator", return_value=None),
                patch(
                    "famex.backends.cache.cache_calculator",
                    side_effect=ImportError("cache write failed"),
                ),
                pytest.raises(ImportError, match="cache write failed"),
            ):
                create_calculator(
                    backend=BACKEND_MOCK,
                    model_name=None,
                    model_path=None,
                    device=None,
                    default_charge=0,
                    default_spin=1,
                    use_cache=True,
                )

    def test_create_calculator_backend_error_includes_available(self):
        with pytest.raises(BackendError) as exc_info:
            create_calculator(
                backend="nonexistent_backend",
                model_name=None,
                model_path=None,
                device=None,
                default_charge=0,
                default_spin=1,
            )

        error_msg = str(exc_info.value)
        assert "not available" in error_msg.lower() or "available" in error_msg.lower()

    def test_registry_is_registered_and_contains(self, registry):
        assert not registry.is_registered("custom_x")
        assert "custom_x" not in registry
        registry.register("Custom_X", lambda **_kw: MagicMock())
        assert registry.is_registered("custom_x")
        assert registry.is_registered("CUSTOM_X")
        assert "custom_x" in registry
        assert "CUSTOM_X" in registry

    def test_create_calculator_warns_for_unsupported_model_path_and_allows_pet_aimnet2(self):
        with (
            patch(
                "famex.backends.registry.calculator_registry.create_calculator",
                return_value=MagicMock(),
            ) as mock_create,
            patch("famex.backends.registry.logger") as mock_logger,
        ):
            create_calculator(
                backend=BACKEND_UMA,
                model_name=None,
                model_path="local.pt",
                device="cpu",
                default_charge=0,
                default_spin=1,
                use_cache=False,
            )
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
                create_calculator(
                    backend=allowed,
                    model_name=None,
                    model_path="local.ckpt",
                    device="cpu",
                    default_charge=0,
                    default_spin=1,
                    use_cache=False,
                )
            mock_logger.warning.assert_not_called()
            assert mock_create.call_args.kwargs["model_path"] == "local.ckpt"

    def test_pyscf_cache_key_includes_verbose(self):
        created: list[MagicMock] = []

        def _make(**_kwargs):
            calc = MagicMock()
            created.append(calc)
            return calc

        with patch(
            "famex.backends.registry.calculator_registry.create_calculator",
            side_effect=_make,
        ):
            c0 = create_calculator(
                backend=BACKEND_PYSCF,
                model_name=None,
                model_path=None,
                device="cpu",
                default_charge=0,
                default_spin=1,
                use_cache=True,
                verbose=0,
            )
            c3 = create_calculator(
                backend=BACKEND_PYSCF,
                model_name=None,
                model_path=None,
                device="cpu",
                default_charge=0,
                default_spin=1,
                use_cache=True,
                verbose=3,
            )
            c0_again = create_calculator(
                backend=BACKEND_PYSCF,
                model_name=None,
                model_path=None,
                device="cpu",
                default_charge=0,
                default_spin=1,
                use_cache=True,
                verbose=0,
            )

        assert c0 is not c3
        assert c0_again is c0
        assert len(created) == 2

    def test_orb_default_model_and_case_insensitive_create_calculator(self, monkeypatch):
        from famex.backends import registry as reg
        from famex.backends.constants import DEFAULT_ORB_MODEL
        from famex.core.calculator_manager import CalculatorManager
        from famex.potentials.mock_potential import MockCalculator

        assert CalculatorManager(backend="orb", model_name=None).get_effective_model_name() == (
            DEFAULT_ORB_MODEL
        )

        calls: list[str] = []

        class _FakeRegistry:
            def create_calculator(self, backend: str, **kwargs):
                calls.append(backend)
                return MockCalculator()

        monkeypatch.setattr(reg, "calculator_registry", _FakeRegistry())
        monkeypatch.setattr(reg.cache, "get_cached_calculator", lambda **kwargs: None)
        monkeypatch.setattr(reg.cache, "cache_calculator", lambda **kwargs: None)
        calc = reg.create_calculator(
            backend="UMA",
            model_name=None,
            model_path=None,
            device="cpu",
            default_charge=0,
            default_spin=1,
            use_cache=False,
        )
        assert isinstance(calc, MockCalculator)
        assert calls == ["uma"]
