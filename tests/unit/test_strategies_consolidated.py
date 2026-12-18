from __future__ import annotations

import warnings
from unittest.mock import patch

import numpy as np
import pytest

from famex.core.explorer import Explorer
from famex.strategies.irc import LocalIRCStrategy
from famex.strategies.minima import LocalMinimaStrategy
from famex.strategies.minima_interpolate import MultiStructureMinimaInterpolateStrategy
from famex.strategies.neb import MultiStructureCINEBStrategy, MultiStructureNEBStrategy
from famex.strategies.path_interpolate import PathInterpolateStrategy
from famex.strategies.ts import LocalTSStrategy
from famex.strategies.ts_interpolate import MultiStructureTSGuessStrategy
from tests.constants import (
    LOOSE_FMAX,
    QUICK_STEPS,
    QUICK_STEPS_EXTENDED,
    TIGHT_FMAX,
    VERY_LOOSE_FMAX,
)
from tests.helpers import StandardTestAssertions


def _stub_irc_transition_mode(monkeypatch, strategy: LocalIRCStrategy, n_atoms: int) -> None:
    mode = np.zeros(3 * n_atoms)
    mode[3] = 1.0
    mode /= np.linalg.norm(mode)
    hessian = np.eye(3 * n_atoms, dtype=np.float64)

    def _fake_transition_vector(*_a, **_k):
        return mode, hessian

    monkeypatch.setattr(strategy, "_get_transition_vector", _fake_transition_vector)


# ============================================================================
# Shared Fixtures
# ============================================================================
# Note: water_molecule, h2_molecule, reactant_product_pair, and
# water_dissociation_ts_guess are available from conftest.py.
# Only test-specific fixtures are defined here.


# ============================================================================
# Strategy Initialization Tests
# ============================================================================


class TestStrategyInitialization:
    @pytest.mark.parametrize(
        ("strategy_class", "atoms_fixture", "expected_attrs"),
        [
            (LocalMinimaStrategy, "water_molecule", {"profiler": None}),
            (LocalTSStrategy, "water_dissociation_ts_guess", {}),
            (LocalIRCStrategy, "water_dissociation_ts_guess", {}),
            (MultiStructureNEBStrategy, "reactant_product_pair", {}),
            (MultiStructureCINEBStrategy, "reactant_product_pair", {}),
            (PathInterpolateStrategy, "reactant_product_pair", {}),
        ],
        ids=["minima", "ts", "irc", "neb", "cineb", "path_interpolate"],
    )
    def test_strategy_initialization(self, request, strategy_class, atoms_fixture, expected_attrs):
        atoms = request.getfixturevalue(atoms_fixture)
        if isinstance(atoms, tuple):
            explorer = Explorer(list(atoms), backend="mock")
        else:
            explorer = Explorer(atoms, backend="mock")

        strategy = strategy_class(explorer)

        assert strategy.explorer == explorer
        for attr, expected_value in expected_attrs.items():
            assert getattr(strategy, attr) == expected_value


# ============================================================================
# Single-Structure Strategy Tests
# ============================================================================


class TestSingleStructureStrategies:
    @pytest.mark.parametrize(
        ("strategy_class", "atoms_fixture", "expected_strategy_name"),
        [
            (
                LocalMinimaStrategy,
                "h2_molecule",
                "minima:local",
            ),
            (
                LocalIRCStrategy,
                "water_dissociation_ts_guess",
                "path:irc",
            ),
        ],
        ids=["minima", "irc"],
    )
    def test_strategy_run_basic(
        self,
        request,
        monkeypatch,
        strategy_class,
        atoms_fixture,
        expected_strategy_name,
    ):
        atoms = request.getfixturevalue(atoms_fixture)
        explorer = Explorer(atoms, backend="mock")
        strategy = strategy_class(explorer)
        run_kwargs: dict = {"steps": QUICK_STEPS, "fmax": LOOSE_FMAX}
        if strategy_class is LocalIRCStrategy:
            _stub_irc_transition_mode(monkeypatch, strategy, len(atoms))
            run_kwargs["validate_ts"] = False

        result = strategy.run([atoms], **run_kwargs)
        StandardTestAssertions.assert_optimization_result(result)
        assert result["strategy"] == expected_strategy_name

    def test_strategy_run_with_frequencies(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalMinimaStrategy(explorer)

        result = strategy.run(
            [atoms], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX, calculate_frequencies=True
        )
        StandardTestAssertions.assert_optimization_result(result)
        assert "frequency_analysis" in result
        assert "is_minimum" in result
        assert "free_energy_correction" in result


# ============================================================================
# Multi-Structure Strategy Tests
# ============================================================================


class TestMultiStructureStrategies:
    @pytest.mark.parametrize(
        ("strategy_class", "expected_strategy_name"),
        [
            (MultiStructureNEBStrategy, "path:neb"),
            (MultiStructureCINEBStrategy, "path:cineb"),
            (MultiStructureMinimaInterpolateStrategy, "minima:interpolate"),
            (PathInterpolateStrategy, "path:interpolate"),
        ],
        ids=["neb", "cineb", "minima_interpolate", "path_interpolate"],
    )
    def test_multi_structure_strategy_run_basic(
        self, reactant_product_pair, strategy_class, expected_strategy_name
    ):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = strategy_class(explorer)

        # PathInterpolateStrategy doesn't need steps/fmax, others do
        if strategy_class == PathInterpolateStrategy:
            result = strategy.run([reactant, product], npoints=5)
        else:
            result = strategy.run(
                [reactant, product], npoints=5, steps=QUICK_STEPS, fmax=LOOSE_FMAX
            )

        StandardTestAssertions.assert_optimization_result(result)
        assert result["strategy"] == expected_strategy_name
        assert isinstance(result["optimized_atoms"], list)

    @pytest.mark.parametrize(
        ("strategy_class", "method"),
        [
            (MultiStructureNEBStrategy, "linear"),
            (MultiStructureNEBStrategy, "geodesic"),
            (MultiStructureNEBStrategy, "idpp"),
            (MultiStructureCINEBStrategy, "linear"),
            (MultiStructureCINEBStrategy, "geodesic"),
            (MultiStructureCINEBStrategy, "idpp"),
            (MultiStructureMinimaInterpolateStrategy, "linear"),
            (MultiStructureMinimaInterpolateStrategy, "geodesic"),
            (MultiStructureMinimaInterpolateStrategy, "idpp"),
            (PathInterpolateStrategy, "linear"),
            (PathInterpolateStrategy, "geodesic"),
            (PathInterpolateStrategy, "idpp"),
        ],
        ids=[
            "neb_linear",
            "neb_geodesic",
            "neb_idpp",
            "cineb_linear",
            "cineb_geodesic",
            "cineb_idpp",
            "minima_interpolate_linear",
            "minima_interpolate_geodesic",
            "minima_interpolate_idpp",
            "path_interpolate_linear",
            "path_interpolate_geodesic",
            "path_interpolate_idpp",
        ],
    )
    def test_strategy_run_with_interpolation_methods(
        self, reactant_product_pair, strategy_class, method
    ):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = strategy_class(explorer)

        if strategy_class == PathInterpolateStrategy:
            # PathInterpolateStrategy doesn't need steps/fmax
            result = strategy.run([reactant, product], npoints=5, method=method)
            assert result["optimized_atoms"] is not None
            assert isinstance(result["optimized_atoms"], list)
        else:
            result = strategy.run(
                [reactant, product],
                npoints=5,
                method=method,
                steps=QUICK_STEPS_EXTENDED,
                fmax=LOOSE_FMAX,
            )
            assert result["optimized_atoms"] is not None
            assert isinstance(result["optimized_atoms"], list)

    @pytest.mark.parametrize(
        "strategy_class",
        [MultiStructureNEBStrategy, MultiStructureCINEBStrategy],
        ids=["neb", "cineb"],
    )
    def test_path_strategy_validates_minimum_images(self, reactant_product_pair, strategy_class):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = strategy_class(explorer)

        with pytest.raises(ValueError, match="at least 3 images"):
            strategy.run(
                [reactant, product], npoints=2, steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX
            )

    @pytest.mark.parametrize(
        "strategy_class",
        [MultiStructureNEBStrategy, MultiStructureCINEBStrategy],
        ids=["neb", "cineb"],
    )
    def test_path_strategy_filters_redundant_structures(
        self, reactant_product_pair, strategy_class
    ):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = strategy_class(explorer)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = strategy.run(
                [reactant, product],
                npoints=5,
                steps=QUICK_STEPS_EXTENDED,
                fmax=LOOSE_FMAX,
                rmsd_threshold=0.1,
                energy_threshold=0.001,
            )
            assert result["optimized_atoms"] is not None

    @pytest.mark.parametrize(
        ("strategy_class", "patch_module"),
        [
            (MultiStructureNEBStrategy, "famex.io.path_manager.PathManager.attach_calculators"),
            (MultiStructureCINEBStrategy, "famex.io.path_manager.PathManager.attach_calculators"),
        ],
        ids=["neb", "cineb"],
    )
    def test_path_strategy_handles_calculator_attachment_failure(
        self, reactant_product_pair, strategy_class, patch_module
    ):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = strategy_class(explorer)

        with patch(patch_module) as mock_attach:
            mock_attach.side_effect = lambda explorer, path: None

            with pytest.raises(RuntimeError, match="Failed to attach calculators"):
                strategy.run(
                    [reactant, product], npoints=5, steps=QUICK_STEPS_EXTENDED, fmax=VERY_LOOSE_FMAX
                )


# ============================================================================
# Strategy-Specific Tests
# ============================================================================


class TestLocalMinimaStrategy:
    def test_run_with_different_optimizers(self, h2_molecule):
        atoms = h2_molecule
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalMinimaStrategy(explorer)

        for optimizer in ["LBFGS", "BFGS"]:
            result = strategy.run(
                [atoms], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX, local_optimizer_name=optimizer
            )
            assert result["optimized_atoms"] is not None

    def test_run_multiple_structures(self, water_molecule):
        atoms1 = water_molecule
        atoms2 = water_molecule.copy()
        explorer = Explorer([atoms1, atoms2], backend="mock")
        strategy = LocalMinimaStrategy(explorer)

        result = strategy.run([atoms1, atoms2], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX)

        assert isinstance(result["optimized_atoms"], list)
        assert len(result["optimized_atoms"]) == 2
        assert isinstance(result["converged"], list)
        assert len(result["converged"]) == 2

    def test_run_single_structure_list(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalMinimaStrategy(explorer)

        result = strategy.run([atoms], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX)

        assert isinstance(result["optimized_atoms"], type(atoms))
        assert isinstance(result["converged"], bool)

    def test_run_with_initial_hessian(self, water_molecule, monkeypatch):
        atoms = water_molecule
        n = len(atoms) * 3
        initial = np.eye(n) * 2.5
        explorer = Explorer(atoms, backend="mock", initial_hessian=initial)
        import famex.strategies.minima as minima_mod

        captured: dict[str, object] = {}
        real_build = minima_mod.build_optimizer_kwargs

        def _capture(name, explorer_arg, *, target="minima_local"):
            kwargs = real_build(name, explorer_arg, target=target)
            captured["kwargs"] = dict(kwargs)
            return kwargs

        monkeypatch.setattr(minima_mod, "build_optimizer_kwargs", _capture)
        strategy = LocalMinimaStrategy(explorer)

        result = strategy.run(
            [atoms],
            steps=QUICK_STEPS_EXTENDED,
            fmax=LOOSE_FMAX,
            local_optimizer_name="trust-krylov",
        )
        assert result["optimized_atoms"] is not None
        assert "kwargs" in captured
        assert np.allclose(captured["kwargs"]["initial_hessian"], initial)

    def test_run_with_profiler(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock", profile=True)
        strategy = LocalMinimaStrategy(explorer, profiler=explorer.profiler)

        result = strategy.run([atoms], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX)

        assert "performance" in result
        assert result["optimized_atoms"] is not None

    def test_with_constraints(self, water_molecule):
        atoms = water_molecule.copy()
        initial_pos0 = atoms.positions[0].copy()
        initial_pos1 = atoms.positions[1].copy()
        explorer = Explorer(atoms, backend="mock", constraints="fix 0")
        strategy = LocalMinimaStrategy(explorer)

        result = strategy.run([atoms], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX)
        opt_atoms = result["optimized_atoms"]
        assert opt_atoms is not None
        assert np.allclose(opt_atoms.positions[0], initial_pos0)
        assert not np.allclose(opt_atoms.positions[1], initial_pos1)

    def test_handles_optimizer_failure(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalMinimaStrategy(explorer)

        result = strategy.run([atoms], steps=QUICK_STEPS, fmax=TIGHT_FMAX)

        StandardTestAssertions.assert_optimization_result(result)


class TestLocalTSStrategy:
    def test_validates_backend(self, water_dissociation_ts_guess):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalTSStrategy(explorer)

        with pytest.raises(ValueError, match="not suitable for transition state"):
            strategy.run([atoms], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX)

    def test_run_multiple_structures(self, water_dissociation_ts_guess):
        atoms1 = water_dissociation_ts_guess.copy()
        atoms2 = water_dissociation_ts_guess.copy()
        explorer = Explorer([atoms1, atoms2], backend="mock")
        strategy = LocalTSStrategy(explorer)

        with pytest.raises(ValueError, match="not suitable"):
            strategy.run([atoms1, atoms2], steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX)


class TestMultiStructureInterpolateStrategies:
    @pytest.mark.parametrize(
        "strategy_class",
        [MultiStructureMinimaInterpolateStrategy, MultiStructureTSGuessStrategy],
        ids=["minima", "ts"],
    )
    def test_run_with_frequencies(self, reactant_product_pair, strategy_class):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = strategy_class(explorer)

        if strategy_class == MultiStructureTSGuessStrategy:
            with pytest.raises(ValueError, match="not suitable for transition state"):
                strategy.run(
                    [reactant, product],
                    npoints=5,
                    steps=QUICK_STEPS,
                    fmax=LOOSE_FMAX,
                    calculate_frequencies=True,
                )
        else:
            result = strategy.run(
                [reactant, product],
                npoints=5,
                steps=QUICK_STEPS,
                fmax=LOOSE_FMAX,
                calculate_frequencies=True,
            )
            assert "frequency_analysis" in result
            assert "is_minimum" in result

    def test_minima_interpolate_propagates_optimization_failure(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureMinimaInterpolateStrategy(explorer)

        with patch.object(LocalMinimaStrategy, "run") as mock_run:
            mock_run.side_effect = [
                {"optimized_atoms": reactant, "converged": True},
                ValueError("Error"),
            ]

            with pytest.raises(ValueError, match="Error"):
                strategy.run([reactant, product], npoints=3, steps=QUICK_STEPS, fmax=LOOSE_FMAX)

    def test_minima_interpolate_requires_multiple_structures(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")
        strategy = MultiStructureMinimaInterpolateStrategy(explorer)

        with pytest.raises(ValueError, match="at least 2"):
            strategy.run([atoms], npoints=5, steps=QUICK_STEPS, fmax=LOOSE_FMAX)

    def test_minima_interpolate_filters_unknown_kwargs(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureMinimaInterpolateStrategy(explorer)

        # Strict kwargs policy: unknown keys must raise TypeError.
        with pytest.raises(TypeError, match="Unknown keyword arguments for minima:interpolate"):
            strategy.run(
                [reactant, product],
                npoints=3,
                steps=QUICK_STEPS,
                fmax=LOOSE_FMAX,
                method="linear",
                npoints_unused_by_local=99,
            )

        # Explorer-injected keys (e.g. cleanup_frequencies, verbose, local_optimizer_name) succeed.
        result = strategy.run(
            [reactant, product],
            npoints=3,
            steps=QUICK_STEPS,
            fmax=LOOSE_FMAX,
            method="linear",
            cleanup_frequencies=False,
            verbose=0,
            local_optimizer_name="lbfgs",
        )
        assert result["optimized_atoms"] is not None

    def test_minima_interpolate_returns_per_image_frequency_lists(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureMinimaInterpolateStrategy(explorer)

        result = strategy.run(
            [reactant, product],
            npoints=3,
            steps=QUICK_STEPS,
            fmax=LOOSE_FMAX,
            method="linear",
            calculate_frequencies=True,
        )
        assert isinstance(result["is_minimum"], list)
        assert len(result["is_minimum"]) == 3
        assert isinstance(result["free_energy_correction"], list)
        assert len(result["free_energy_correction"]) == 3

    def test_minima_interpolate_gates_batched_lbfgs(self, reactant_product_pair):
        from ase.constraints import FixAtoms

        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureMinimaInterpolateStrategy(explorer)
        path = [reactant.copy(), product.copy()]

        assert strategy._can_use_batched_lbfgs(
            path,
            local_optimizer_name="lbfgs",
            record_history=False,
            cleanup_frequencies=False,
            run_extra={},
        )
        assert not strategy._can_use_batched_lbfgs(
            path,
            local_optimizer_name="bfgs",
            record_history=False,
            cleanup_frequencies=False,
            run_extra={},
        )
        assert not strategy._can_use_batched_lbfgs(
            path,
            local_optimizer_name="lbfgs",
            record_history=True,
            cleanup_frequencies=False,
            run_extra={},
        )
        assert not strategy._can_use_batched_lbfgs(
            path,
            local_optimizer_name="lbfgs",
            record_history=False,
            cleanup_frequencies=True,
            run_extra={},
        )
        assert not strategy._can_use_batched_lbfgs(
            path,
            local_optimizer_name="lbfgs",
            record_history=False,
            cleanup_frequencies=False,
            run_extra={"initial_hessian": np.eye(9)},
        )
        constrained_path = [reactant.copy(), product.copy()]
        constrained_path[0].set_constraint(FixAtoms(indices=[0]))
        assert not strategy._can_use_batched_lbfgs(
            constrained_path,
            local_optimizer_name="lbfgs",
            record_history=False,
            cleanup_frequencies=False,
            run_extra={},
        )

    def test_minima_rejects_require_ts_kwarg(self, water_molecule):
        explorer = Explorer(water_molecule, backend="mock")
        strategy = LocalMinimaStrategy(explorer)
        with pytest.raises(TypeError, match="Unknown keyword arguments for minima:local"):
            strategy.run([water_molecule], steps=1, require_ts=True)

    def test_cineb_run_with_climb_false(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureCINEBStrategy(explorer)

        result = strategy.run(
            [reactant, product], npoints=5, climb=False, steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX
        )
        assert result["optimized_atoms"] is not None

    def test_neb_validates_inputs(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")
        strategy = MultiStructureNEBStrategy(explorer)

        with pytest.raises(ValueError, match="No atoms provided"):
            strategy.run([])

    def test_neb_run_with_spring_constant(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureNEBStrategy(explorer)

        result = strategy.run(
            [reactant, product],
            npoints=5,
            spring_constant=10.0,
            steps=QUICK_STEPS_EXTENDED,
            fmax=LOOSE_FMAX,
        )
        assert result["optimized_atoms"] is not None

    def test_neb_path_length_exactly_3(self, reactant_product_pair):
        """Test NEB works with exactly 3 images (minimum required)."""
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureNEBStrategy(explorer)

        # Should work with npoints=3 (minimum required)
        result = strategy.run(
            [reactant, product], npoints=3, steps=QUICK_STEPS_EXTENDED, fmax=VERY_LOOSE_FMAX
        )
        assert result["optimized_atoms"] is not None

    def test_neb_nested_path_flattening(self, reactant_product_pair):
        """Test NEB handles nested path structure and flattens it."""
        from unittest.mock import patch

        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureNEBStrategy(explorer)

        # Create a path that could appear nested
        flat_path = [reactant, product, reactant]  # 3+ atoms for valid path

        with patch("famex.strategies.neb.PathManager.interpolate") as mock_interpolate:
            mock_interpolate.return_value = flat_path

            # Should handle the path structure
            result = strategy.run(
                [reactant, product], npoints=5, steps=QUICK_STEPS_EXTENDED, fmax=LOOSE_FMAX
            )
            assert result is not None

    def test_neb_calculator_attachment_failure_detailed(self, reactant_product_pair):
        """Test NEB raises RuntimeError when calculator attachment fails."""
        from unittest.mock import patch

        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureNEBStrategy(explorer)

        with patch("famex.strategies.neb.PathManager.attach_calculators") as mock_attach:
            # Simulate attachment that doesn't attach calculators
            def mock_attach_func(explorer, path):
                # Don't attach calculators - leave calc as None
                for img in path:
                    img.calc = None

            mock_attach.side_effect = mock_attach_func

            with pytest.raises(RuntimeError, match="Failed to attach calculators"):
                strategy.run(
                    [reactant, product], npoints=5, steps=QUICK_STEPS_EXTENDED, fmax=VERY_LOOSE_FMAX
                )

    def test_cineb_run_with_spring_constant(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = MultiStructureCINEBStrategy(explorer)

        result = strategy.run(
            [reactant, product],
            npoints=5,
            spring_constant=10.0,
            steps=QUICK_STEPS_EXTENDED,
            fmax=LOOSE_FMAX,
        )
        assert result["optimized_atoms"] is not None


class TestLocalIRCStrategy:
    def test_irc_basic_functionality(self, water_dissociation_ts_guess, monkeypatch):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalIRCStrategy(explorer)
        _stub_irc_transition_mode(monkeypatch, strategy, len(atoms))

        result = strategy.run(
            [atoms],
            steps=QUICK_STEPS,
            step_size=0.1,
            fmax=LOOSE_FMAX,
            direction="both",
            validate_ts=False,
        )

        assert "trajectory" in result
        assert result["strategy"] == "path:irc"
        assert isinstance(result["trajectory"], list)
        assert len(result["trajectory"]) > 0
        assert result["hessian_computed"] is True
        assert isinstance(result["hessian"], np.ndarray)
        assert result["hessian"].shape == (3 * len(atoms), 3 * len(atoms))

    @pytest.mark.parametrize(
        "direction", ["forward", "backward", "both"], ids=["forward", "backward", "both"]
    )
    def test_irc_directions(self, water_dissociation_ts_guess, direction, monkeypatch):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalIRCStrategy(explorer)
        _stub_irc_transition_mode(monkeypatch, strategy, len(atoms))

        result = strategy.run(
            [atoms],
            steps=QUICK_STEPS,
            step_size=0.1,
            fmax=LOOSE_FMAX,
            direction=direction,
            validate_ts=False,
        )

        assert "trajectory" in result
        if direction == "forward":
            assert "forward_path" in result
        elif direction == "backward":
            assert "backward_path" in result

    def test_irc_requires_single_structure(self, water_dissociation_ts_guess):
        atoms1 = water_dissociation_ts_guess.copy()
        atoms2 = water_dissociation_ts_guess.copy()
        explorer = Explorer([atoms1, atoms2], backend="mock")
        strategy = LocalIRCStrategy(explorer)

        with pytest.raises(ValueError, match="single structure"):
            strategy.run([atoms1, atoms2], steps=QUICK_STEPS, step_size=0.1, fmax=LOOSE_FMAX)

    def test_irc_requires_imaginary_mode(self, h2_equilibrium_molecule):
        atoms = h2_equilibrium_molecule.copy()
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalIRCStrategy(explorer)

        with pytest.raises(RuntimeError, match="imaginary mode"):
            strategy.run(
                [atoms],
                steps=QUICK_STEPS,
                step_size=0.1,
                fmax=LOOSE_FMAX,
                validate_ts=False,
            )

    def test_irc_reports_not_converged_when_max_steps_exhausted(
        self, water_dissociation_ts_guess, monkeypatch
    ):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock")
        strategy = LocalIRCStrategy(explorer)
        _stub_irc_transition_mode(monkeypatch, strategy, len(atoms))

        # Tiny fmax + few steps: branches exhaust without reaching a minimum.
        result = strategy.run(
            [atoms],
            steps=2,
            step_size=0.01,
            fmax=1e-12,
            direction="forward",
            validate_ts=False,
        )
        assert result["converged"] is False

    def test_irc_does_not_duplicate_constraints_and_requests_hessian(
        self, water_dissociation_ts_guess, monkeypatch
    ):
        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock", constraints="harmonic_bond 0,1 k=10.0")
        strategy = LocalIRCStrategy(explorer)
        _stub_irc_transition_mode(monkeypatch, strategy, len(atoms))

        attach_calls: list[bool] = []
        orig_attach = explorer._create_and_attach_calculator

        def _track_attach(target_atoms, needs_hessian=False, **kw):
            attach_calls.append(bool(needs_hessian))
            return orig_attach(target_atoms, needs_hessian=needs_hessian, **kw)

        monkeypatch.setattr(explorer, "_create_and_attach_calculator", _track_attach)
        result = strategy.run(
            [atoms],
            steps=4,
            step_size=0.05,
            fmax=1e-12,
            direction="both",
            validate_ts=False,
        )
        assert attach_calls and attach_calls[0] is True
        for frame in result["trajectory"]:
            assert len(frame.constraints) == 1

    def test_irc_honors_force_finite_diff_hessian(self, water_dissociation_ts_guess, monkeypatch):
        from famex.analysis.frequency import FrequencyAnalysis

        atoms = water_dissociation_ts_guess.copy()
        explorer = Explorer(atoms, backend="mock", force_finite_diff_hessian=True)
        strategy = LocalIRCStrategy(explorer)

        methods_seen: list[str] = []

        def _fake_require_hessian(self, method="auto", **_kw):
            methods_seen.append(method)
            self._hessian = np.eye(3 * len(atoms), dtype=np.float64)
            return self._hessian

        def _fake_diag(self):
            return None

        monkeypatch.setattr(FrequencyAnalysis, "require_hessian", _fake_require_hessian)
        monkeypatch.setattr(FrequencyAnalysis, "diagonalize_hessian", _fake_diag)
        monkeypatch.setattr(
            FrequencyAnalysis,
            "get_frequencies",
            lambda self, **_kw: np.array([-300.0] + [200.0] * (3 * len(atoms) - 1)),
        )
        monkeypatch.setattr(
            FrequencyAnalysis,
            "get_normal_modes",
            lambda self: np.eye(3 * len(atoms), dtype=np.float64),
        )

        explorer._create_and_attach_calculator(atoms, needs_hessian=True)
        vec, _hess = strategy._get_transition_vector(atoms, imag_threshold=50.0)
        assert methods_seen == ["finite_differences"]
        assert np.isclose(np.linalg.norm(vec), 1.0)


class TestPathInterpolateStrategy:
    def test_path_interpolate_basic(self, reactant_product_pair):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = PathInterpolateStrategy(explorer)

        result = strategy.run([reactant, product], npoints=5, method="linear")

        assert "optimized_atoms" in result
        assert "strategy" in result
        assert result["strategy"] == "path:interpolate"
        assert isinstance(result["optimized_atoms"], list)
        assert len(result["optimized_atoms"]) == 5
        assert result["converged"] is True

    @pytest.mark.parametrize(
        "method", ["linear", "geodesic", "idpp"], ids=["linear", "geodesic", "idpp"]
    )
    def test_path_interpolate_methods(self, reactant_product_pair, method):
        reactant, product = reactant_product_pair
        explorer = Explorer([reactant, product], backend="mock")
        strategy = PathInterpolateStrategy(explorer)

        result = strategy.run([reactant, product], npoints=5, method=method)

        assert isinstance(result["optimized_atoms"], list)
        assert len(result["optimized_atoms"]) == 5

    def test_path_interpolate_requires_multiple_structures(self, water_molecule):
        atoms = water_molecule
        explorer = Explorer(atoms, backend="mock")
        strategy = PathInterpolateStrategy(explorer)

        with pytest.raises(ValueError, match="at least 2"):
            strategy.run([atoms], npoints=5)

    def test_cleanup_frequencies_false_is_honored_over_explorer_default(self, monkeypatch):
        from unittest.mock import MagicMock

        from ase import Atoms

        from famex.strategies import minima as minima_mod

        captured: dict[str, object] = {}

        def _fake_common(**kwargs: object) -> dict[str, object]:
            captured.update(kwargs)
            return {"optimized_atoms": Atoms("H")}

        monkeypatch.setattr(minima_mod, "_run_local_optimization_common", _fake_common)
        explorer = MagicMock()
        explorer.cleanup_frequencies = True
        LocalMinimaStrategy(explorer).run([Atoms("H")], cleanup_frequencies=False)
        assert captured.get("cleanup_frequencies") is False
