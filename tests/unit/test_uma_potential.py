"""Unit tests for UMAPotential task_name, DFT-D3, Hessian reload, and asymmetry checks."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from ase.calculators.calculator import Calculator

from famex.backends import cache as cache_mod
from famex.backends.cache import CalculatorCache
from famex.backends.constants import DEFAULT_UMA_MODEL, DEFAULT_UMA_TASK
from famex.backends.registry import create_calculator
from famex.core.calculator_manager import CalculatorManager
from famex.core.exceptions import DependencyError
from famex.io.geometry import Geometry
from famex.potentials.uma_potential import UMAPotential, _atoms_for_fairchem, _ZeroASECalculator
from tests.helpers import QuadraticCalculator, h2_atoms


@contextlib.contextmanager
def _patch_uma_deps(
    *,
    pretrained: Any = None,
    fairchem_cls: Any = None,
    settings_cls: Any = None,
    dftd3_cls: Any = None,
) -> Iterator[dict[str, Any]]:
    mapping = {
        "uma": MagicMock(),
        "fairchem.core": MagicMock(),
        "fairchem_pretrained_mlip": pretrained or MagicMock(),
        "fairchem_calculator": fairchem_cls or MagicMock(),
        "fairchem_inference_settings": settings_cls or MagicMock(return_value="sp_settings"),
        "fairchem_dftd3_calculator": dftd3_cls,
    }
    with (
        patch("famex.potentials.uma_potential.deps._check_availability_lazy", return_value=True),
        patch(
            "famex.potentials.uma_potential.deps.get",
            side_effect=lambda name, default=None: mapping.get(name, default),
        ),
    ):
        yield mapping


class TestUMATaskNameDefaults:
    @pytest.mark.parametrize(
        ("task_name", "expected_task", "expected_spin"),
        [
            (DEFAULT_UMA_TASK, DEFAULT_UMA_TASK, 1),
            ("OMAT", "omat", 0),
        ],
    )
    def test_task_normalization_and_effective_spin(
        self, task_name: str, expected_task: str, expected_spin: int
    ) -> None:
        pot = UMAPotential(
            model_name=DEFAULT_UMA_MODEL, task_name=task_name, default_spin=1, device="cpu"
        )
        assert pot.task_name == expected_task
        assert pot.dftd3_functional is None
        assert pot.needs_hessian is False and pot._hessian_capable is False
        assert pot._effective_default_spin() == expected_spin

    def test_invalid_dftd3_functional_and_batch_disable(self) -> None:
        with pytest.raises(ValueError, match="Unsupported dftd3_functional"):
            UMAPotential(model_name=DEFAULT_UMA_MODEL, dftd3_functional="b3lyp", device="cpu")

        pot = UMAPotential(dftd3_functional="pbe", device="cpu")
        assert pot.supports_batch_evaluation is False
        assert pot.get_torchsim_model() is None


class TestUMATaskNameLoad:
    def test_load_passes_task_name_and_wraps_dftd3(self) -> None:
        mock_predictor = MagicMock()
        mock_pretrained = MagicMock()
        mock_pretrained.get_predict_unit.return_value = mock_predictor
        mock_fairchem_cls = MagicMock(return_value=MagicMock(name="fairchem_calc"))
        mock_settings_cls = MagicMock(return_value=MagicMock(name="settings"))

        pot = UMAPotential(task_name="omat", needs_hessian=True, device="cpu")
        with (
            _patch_uma_deps(
                pretrained=mock_pretrained,
                fairchem_cls=mock_fairchem_cls,
                settings_cls=mock_settings_cls,
            ),
            patch.object(pot, "_set_model_precision"),
        ):
            pot._load_calculator()
        assert mock_settings_cls.call_args.kwargs["predict_untrained_hessian"] == {"omat"}
        mock_fairchem_cls.assert_called_once_with(mock_predictor, task_name="omat")

        mock_dftd3_calc = MagicMock(name="dftd3_calc")
        mock_dftd3_cls = MagicMock(return_value=mock_dftd3_calc)
        pot_d3 = UMAPotential(task_name="omat", dftd3_functional="r2scan", device="cpu")
        with (
            _patch_uma_deps(
                pretrained=mock_pretrained,
                fairchem_cls=mock_fairchem_cls,
                dftd3_cls=mock_dftd3_cls,
            ),
            patch.object(pot_d3, "_set_model_precision"),
        ):
            pot_d3._load_calculator()
        mock_dftd3_cls.assert_called_once_with(
            mock_fairchem_cls.return_value, functional="r2scan", device="cpu"
        )
        assert mock_pretrained.get_predict_unit.call_args.kwargs["inference_settings"] == (
            "sp_settings"
        )
        assert pot_d3._fairchem_calc is mock_fairchem_cls.return_value
        assert pot_d3._calc is mock_dftd3_calc

    def test_inference_settings_non_hessian_uses_single_point_dataclass(self) -> None:
        pot = UMAPotential(needs_hessian=False, device="cpu")
        mock_settings_cls = MagicMock(return_value=MagicMock(name="single_point_settings"))
        with patch("famex.potentials.uma_potential.deps.require", return_value=mock_settings_cls):
            settings = pot._inference_settings_for_load(hessian_capable=False)
        assert settings is mock_settings_cls.return_value
        mock_settings_cls.assert_called_once_with(
            tf32=False,
            activation_checkpointing=True,
            merge_mole=False,
            compile=False,
            external_graph_gen=False,
            internal_graph_gen_version=2,
        )


class TestCreateCalculatorAndManagerUMATask:
    def test_forwarding_ignoring_and_cache_keys(self) -> None:
        with patch(
            "famex.backends.registry.calculator_registry.create_calculator",
            return_value=MagicMock(),
        ) as mock_create:
            create_calculator(
                backend="uma",
                device="cpu",
                use_cache=False,
                needs_hessian=True,
                task_name="oc25",
                dftd3_functional="pbe",
            )
        kwargs = mock_create.call_args.kwargs
        assert (kwargs["needs_hessian"], kwargs["task_name"], kwargs["dftd3_functional"]) == (
            True,
            "oc25",
            "pbe",
        )

        with (
            patch(
                "famex.backends.registry.calculator_registry.create_calculator",
                return_value=MagicMock(),
            ) as mock_create,
            patch("famex.backends.registry.logger") as mock_logger,
        ):
            create_calculator(
                backend="aimnet2",
                device="cpu",
                use_cache=False,
                task_name="omat",
                dftd3_functional="r2scan",
            )
        assert "task_name" not in mock_create.call_args.kwargs
        assert "dftd3_functional" not in mock_create.call_args.kwargs
        mock_logger.warning.assert_called_once()

        manager = CalculatorManager(
            backend="uma", device="cpu", task_name="odac", dftd3_functional="pbe"
        )
        atoms = h2_atoms()
        atoms.info.update({"charge": 0, "spin": 0})
        with patch(
            "famex.core.calculator_manager.create_calculator", return_value=MagicMock()
        ) as mock_mgr:
            manager.create_and_attach_calculator(atoms, needs_hessian=False)
        assert mock_mgr.call_args.kwargs["task_name"] == "odac"
        assert mock_mgr.call_args.kwargs["dftd3_functional"] == "pbe"

        cache = CalculatorCache()
        key_omol = cache._generate_key("uma", DEFAULT_UMA_MODEL, "cpu", task_name="omol")
        key_omat = cache._generate_key("uma", DEFAULT_UMA_MODEL, "cpu", task_name="omat")
        key_d3 = cache._generate_key(
            "uma", DEFAULT_UMA_MODEL, "cpu", task_name="omat", dftd3_functional="r2scan"
        )
        assert len({key_omol, key_omat, key_d3}) == 3

        # UMA cache key preserves default_spin=1 vs default_spin=0 without collapsing.
        from famex.backends.model_names import normalize_backend_cache_kwargs

        _, _, kw_spin1 = normalize_backend_cache_kwargs(
            "uma",
            DEFAULT_UMA_MODEL,
            model_path=None,
            default_spin=1,
            verbose=0,
            factory_kwargs={"task_name": "omat"},
        )
        _, _, kw_spin0 = normalize_backend_cache_kwargs(
            "uma",
            DEFAULT_UMA_MODEL,
            model_path=None,
            default_spin=0,
            verbose=0,
            factory_kwargs={"task_name": "omat"},
        )
        assert kw_spin1["default_spin"] == 1 and kw_spin0["default_spin"] == 0
        assert cache._generate_key("uma", DEFAULT_UMA_MODEL, "cpu", **kw_spin1) != (
            cache._generate_key("uma", DEFAULT_UMA_MODEL, "cpu", **kw_spin0)
        )


class TestUMAPotentialReloadAndBehavior:
    def test_compiled_reloads_once_and_symmetrizes_and_caches_hessian(self) -> None:
        pot = UMAPotential(needs_hessian=False, device="cpu")
        pot.atoms = h2_atoms(axis="z")
        load_count = {"n": 0}

        def _fake_load() -> None:
            load_count["n"] += 1
            pot._calc = MagicMock()
            pot.predictor = MagicMock()
            pot._hessian_capable = pot.needs_hessian

        raw_asym = np.eye(6, dtype=np.float64)
        raw_asym[0, 1] = 2e-4

        with (
            patch.object(UMAPotential, "_load_calculator", side_effect=_fake_load),
            patch.object(
                UMAPotential, "_hessian_via_fairchem_task", return_value=raw_asym
            ) as mock_h,
        ):
            pot._calc = MagicMock()
            pot.predictor = MagicMock()
            h_sym = pot.get_hessian()
            assert load_count["n"] == 1 and pot._hessian_capable is True
            assert mock_h.call_count == 1
            assert h_sym[0, 1] == pytest.approx(1e-4) and h_sym[1, 0] == pytest.approx(1e-4)

            # Second call hits cache directly.
            np.testing.assert_allclose(pot.get_hessian(), h_sym)
            assert mock_h.call_count == 1

            # Displacing geometry recomputes without reloading again.
            pot.atoms.positions[0, 0] += 0.05
            pot.get_hessian()
            assert load_count["n"] == 1 and mock_h.call_count == 2

    def test_calculate_defaults_and_non_omol_spin_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        pot = UMAPotential(device="cpu", charge=-1, mult=2)
        atoms = h2_atoms()
        pot.atoms = atoms
        mock_calc = MagicMock()
        mock_calc.results = {"energy": -1.5, "forces": np.zeros((2, 3))}
        pot._calc = mock_calc
        pot.calculate(atoms=None, properties=None)
        assert pot.results["energy"] == -1.5 and "forces" in pot.results
        assert atoms.info["charge"] == -1 and atoms.info["spin"] == 2

        pot_omat = UMAPotential(device="cpu", task_name="omat", default_spin=1)
        h2 = h2_atoms()
        with caplog.at_level(logging.WARNING, logger="famex.potentials.uma_potential"):
            c1, s1 = pot_omat._prepare_atoms_charge_spin(h2)
            pot_omat._prepare_atoms_charge_spin(h2_atoms())
        assert (c1, s1) == (0, 0)
        assert sum("typically expects spin=0" in r.message for r in caplog.records) == 1

        pot_omol = UMAPotential(device="cpu", task_name="omol")
        h2_mult = h2_atoms()
        h2_mult.info["mult"] = 3
        pot_omol._prepare_atoms_charge_spin(h2_mult)
        assert h2_mult.info["spin"] == 3 and h2_mult.info["charge"] == 0

    def test_dftd3_hessian_preserves_d3_ef_and_asymmetry_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        pot = UMAPotential(device="cpu", dftd3_functional="pbe")
        atoms = h2_atoms()
        pot.atoms = atoms
        pot.results = {"energy": -10.0, "forces": np.ones((2, 3))}
        bare_calc = MagicMock()
        bare_calc.results = {"energy": -9.0, "forces": np.zeros((2, 3)), "hessian": np.eye(6)}
        pot._calc = MagicMock()
        pot._fairchem_calc = bare_calc
        assert pot._hessian_via_fairchem_task().shape == (6, 6)
        assert pot.results["energy"] == -10.0
        np.testing.assert_array_equal(pot.results["forces"], np.ones((2, 3)))

        pot_sym = UMAPotential(device="cpu")
        pot_sym.atoms = atoms
        raw = np.eye(6, dtype=np.float64)
        raw[0, 1] = 5e-5
        with caplog.at_level(logging.WARNING, logger="famex.potentials.uma_potential"):
            sym = pot_sym._finalize_hessian(raw.reshape(2, 3, 2, 3))
        assert sym[0, 1] == pytest.approx(2.5e-5) and sym[1, 0] == pytest.approx(2.5e-5)
        assert "asymmetry" in caplog.text.lower()

        caplog.clear()
        clean = np.eye(6, dtype=np.float64)
        clean[0, 1] = 5e-6
        with caplog.at_level(logging.WARNING, logger="famex.potentials.uma_potential"):
            pot_sym._finalize_hessian(clean)
        assert "asymmetry" not in caplog.text.lower()

    def test_atoms_for_fairchem_and_ndarray_info_safety(self) -> None:
        geom = Geometry(["H", "H"], positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]], charge=1, mult=2)
        assert _atoms_for_fairchem(geom).info == {"charge": 1, "spin": 2}

        aliased = h2_atoms()
        aliased.info["multiplicity"] = 3
        assert _atoms_for_fairchem(aliased, charge_override=-1).info == {"charge": -1, "spin": 3}

        class _StrictInfoCalc(Calculator):
            implemented_properties = ["energy", "forces", "hessian"]

            def check_state(self, atoms, tol=1e-15):
                state = super().check_state(atoms, tol=tol)
                if (not state) and (self.atoms.info != atoms.info):
                    state.append("info")
                return state

            def calculate(self, atoms=None, properties=("energy",), system_changes=()):
                super().calculate(atoms, list(properties), list(system_changes))
                assert atoms is not None and set(atoms.info).issubset({"charge", "spin"})
                self.results = {
                    "energy": -1.25,
                    "forces": np.zeros((len(atoms), 3), dtype=np.float64),
                    "hessian": np.eye(3 * len(atoms), dtype=np.float64),
                }

        pot = UMAPotential(device="cpu", charge=0, mult=1)
        strict_calc = _StrictInfoCalc()
        pot._calc = pot._fairchem_calc = strict_calc
        pot._hessian_capable = True

        atoms = h2_atoms()
        atoms.info["bonds"] = np.array([[0, 1]], dtype=np.int64)
        assert pot.get_potential_energy(atoms) == pytest.approx(-1.25)
        assert pot.get_forces(atoms).shape == (2, 3)
        pot.calculate(atoms)
        assert pot.get_hessian(atoms).shape == (6, 6)
        np.testing.assert_array_equal(atoms.info["bonds"], np.array([[0, 1]], dtype=np.int64))

    def test_reload_evicts_cache_and_errors_propagate(self) -> None:
        cache_mod.clear_all_caches()
        pot = UMAPotential(device="cpu", needs_hessian=False)
        pot._calc = MagicMock()
        pot._torchsim_model = MagicMock()
        cache_mod._calculator_cache.get_or_create(
            lambda: pot, "uma", DEFAULT_UMA_MODEL, "cpu", needs_hessian=False
        )

        with patch.object(
            pot,
            "_load_calculator",
            side_effect=lambda: (
                setattr(pot, "_calc", MagicMock()),
                setattr(pot, "_hessian_capable", True),
            ),
        ):
            pot._ensure_hessian_capable()
        assert pot._torchsim_model is None and pot._hessian_capable is True
        assert len(cache_mod._calculator_cache) == 0
        replacement = MagicMock(name="replacement_uma")
        assert (
            cache_mod._calculator_cache.get_or_create(
                lambda: replacement, "uma", DEFAULT_UMA_MODEL, "cpu", needs_hessian=False
            )
            is replacement
        )
        cache_mod.clear_all_caches()

        atoms = h2_atoms()
        with (
            patch.object(
                UMAPotential,
                "_ensure_hessian_capable",
                side_effect=DependencyError("uma", "UMA potentials", "pip install fairchem-core"),
            ),
            pytest.raises(DependencyError, match="uma"),
        ):
            UMAPotential(device="cpu").get_hessian(atoms)

        pot_d3 = UMAPotential(device="cpu", dftd3_functional="pbe")
        pot_d3._calc, pot_d3.predictor, pot_d3._hessian_capable = MagicMock(), MagicMock(), True
        with (
            patch.object(UMAPotential, "_hessian_via_fairchem_task", return_value=np.eye(6)),
            patch.object(UMAPotential, "_d3_dispersion_hessian", return_value=None),
            pytest.raises(RuntimeError, match="DFT-D3 dispersion Hessian invalid"),
        ):
            pot_d3.get_hessian(atoms)
        assert "hessian" not in pot_d3.results

        # Regression: batch sanitization must not convert omol default spin stamp into explicit spin on omat.
        h2_stamped = h2_atoms()
        UMAPotential(task_name="omol", device="cpu")._prepare_atoms_charge_spin(h2_stamped)
        omat = UMAPotential(task_name="omat", device="cpu")
        sanitized = omat._sanitize_batch_atoms([h2_stamped])[0]
        assert "spin" not in sanitized.info and omat._resolve_charge_mult(sanitized) == (0, 0)

    def test_cuda_wrap_torchsim_no_duplicate_and_negative_spin(self) -> None:
        pot_cuda = UMAPotential(dftd3_functional="pbe", device="cpu")
        pot_cuda.device = "cuda:0"
        mock_dftd3_cls = MagicMock()
        with patch("famex.potentials.uma_potential.deps.require", return_value=mock_dftd3_cls):
            pot_cuda._wrap_dftd3(MagicMock())
        assert mock_dftd3_cls.call_args.kwargs["device"] == "cuda"

        uma_ts = UMAPotential(device="cpu")
        uma_ts._calc = MagicMock(name="loaded_calc")
        uma_ts.predictor = SimpleNamespace(model=None)
        fake_fairchem_cls = MagicMock(side_effect=TypeError("predictor kwarg unsupported"))
        fake_torch = SimpleNamespace(float32="float32", float64="float64", device=lambda d: d)
        with (
            patch.dict(
                sys.modules,
                {
                    "torch": fake_torch,
                    "torch_sim": SimpleNamespace(),
                    "torch_sim.models": SimpleNamespace(),
                    "torch_sim.models.fairchem": SimpleNamespace(FairChemModel=fake_fairchem_cls),
                },
            ),
            patch("famex.potentials.torchsim_batch.deps.has", return_value=True),
        ):
            assert uma_ts.get_torchsim_model() is None
        assert fake_fairchem_cls.call_count == 1
        assert fake_fairchem_cls.call_args.kwargs["model"] is uma_ts.predictor

        mgr = CalculatorManager(backend="uma", task_name="omat", default_spin=0)
        h2 = h2_atoms()
        mgr.validate_electronic_state(h2)
        h2.info["spin"] = -1
        with pytest.raises(ValueError, match="Spin multiplicity"):
            mgr.validate_electronic_state(h2)


def test_zero_calc_d3_hessian_and_dtype_fallback_resets_torchsim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover _ZeroASECalculator, D3 Hessian addition/mismatch, and precision-switch TorchSim reset."""
    h2 = h2_atoms()
    zcalc = _ZeroASECalculator()
    zcalc.calculate(h2)
    assert zcalc.results["energy"] == 0.0
    np.testing.assert_allclose(zcalc.results["forces"], np.zeros((2, 3)))

    uma = UMAPotential(device="cpu", dftd3_functional="r2scan")
    uma.atoms = h2
    uma.predictor = SimpleNamespace(model=MagicMock())
    uma._torchsim_probe_failed = True

    monkeypatch.setattr(
        "famex.potentials.uma_potential.deps.require",
        MagicMock(side_effect=DependencyError("fairchem", "UMA DFT-D3 dispersion", "pip install")),
    )
    with pytest.raises(DependencyError, match="DFT-D3"):
        uma._wrap_dftd3(zcalc)

    monkeypatch.setattr(
        "famex.potentials.uma_potential.deps.require",
        lambda _n, **_kw: lambda base, functional, device: QuadraticCalculator(k=3.0),
    )
    d3_h = uma._d3_dispersion_hessian(h2)
    assert d3_h is not None
    np.testing.assert_allclose(d3_h, 3.0 * np.eye(6), atol=1e-5)

    for err_msg, method_name in (
        ("expected scalar type Double but found Float", "double"),
        ("mat1 and mat2 must have the same dtype, but got Double and Float", "float"),
    ):
        uma._torchsim_model = MagicMock()
        attempts = {"n": 0}

        def _flaky(msg: str = err_msg, counter: dict[str, int] = attempts) -> str:
            counter["n"] += 1
            if counter["n"] == 1:
                raise RuntimeError(msg)
            return "ok"

        assert uma._run_with_dtype_fallback(_flaky) == "ok"
        getattr(uma.predictor.model, method_name).assert_called_once()
        assert uma._torchsim_model is None

    uma._hessian_capable = True
    uma._calc = object()
    monkeypatch.setattr(uma, "_hessian_via_fairchem_task", lambda **_kw: 2.0 * np.eye(6))
    with patch.object(uma, "_finalize_hessian", wraps=uma._finalize_hessian) as spy_fin:
        np.testing.assert_allclose(uma.get_hessian(h2), 5.0 * np.eye(6), atol=1e-5)
    assert spy_fin.call_count == 1

    uma.results = {}
    monkeypatch.setattr(uma, "_d3_dispersion_hessian", lambda _t: np.eye(3))
    with pytest.raises(RuntimeError, match="DFT-D3 dispersion Hessian invalid"):
        uma.get_hessian(h2)
    assert "hessian" not in uma.results

    # Regression: _sanitize_batch_atoms rejects invalid atoms.info consistently with serial path.
    bad = h2.copy()
    bad.info["charge"] = "invalid"
    with pytest.raises(ValueError, match="Invalid charge"):
        uma._sanitize_batch_atoms([bad])
