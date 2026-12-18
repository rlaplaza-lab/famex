from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

import famex
from famex.optimizers.constants import DEFAULT_PATH_INTERPOLATION, DEFAULT_PATH_NPOINTS
from famex.utils.kabsch import kabsch_rmsd, kabsch_transform, proper_rotation_about_origin
from tests.helpers import StandardTestAssertions


class TestPathManager:
    def test_linear_interpolation_and_lengths(self, mock_backend):
        reactant = Atoms("H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
        product = Atoms("H2O", positions=[[0, 0, 0], [1.0, 0, 0], [-0.3, 0.9, 0]])

        path_mgr = famex.PathManager([reactant, product], calculator=mock_backend)
        path = path_mgr.interpolate(npoints=5, method="linear")

        assert len(path) == 5
        for structure in path:
            assert len(structure) == 3
            StandardTestAssertions.assert_reasonable_geometry(structure, "mock")

    def test_reactant_product_energies(self, mock_backend):
        reactant = Atoms("H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
        product = Atoms("H2O", positions=[[0, 0, 0], [1.0, 0, 0], [-0.3, 0.9, 0]])

        path_mgr = famex.PathManager([reactant, product], calculator=mock_backend)

        reactant_energy = path_mgr.reactant.energy
        product_energy = path_mgr.product.energy
        assert reactant_energy is not None
        assert product_energy is not None
        StandardTestAssertions.assert_energy_reasonable(reactant_energy, "mock")
        StandardTestAssertions.assert_energy_reasonable(product_energy, "mock")

    def test_multi_segment_interpolation(self, mock_backend):
        struct1 = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
        struct2 = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]])
        struct3 = Atoms("H2", positions=[[0, 0, 0], [1.5, 0, 0]])

        path_mgr = famex.PathManager([struct1, struct2, struct3], calculator=mock_backend)
        path = path_mgr.interpolate(npoints=7, method="linear")

        # Should have 7 total points across 2 segments
        assert len(path) == 7
        # All structures should have 2 atoms
        for structure in path:
            assert len(structure) == 2

    def test_calculate_rmsd(self):
        atoms1 = Atoms("H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
        atoms2 = Atoms("H2O", positions=[[0, 0, 0], [1.0, 0, 0], [-0.3, 0.9, 0]])

        rmsd = famex.PathManager.calculate_rmsd(atoms1, atoms2)

        assert isinstance(rmsd, float)
        assert rmsd >= 0
        assert rmsd < 1.0  # Should be small for similar structures

    def test_calculate_rmsd_kabsch_invariant_to_rotation(self):
        """Proper Kabsch RMSD must be ~0 for a rigidly rotated copy."""
        atoms1 = Atoms(
            "CH4",
            positions=[
                [0.0, 0.0, 0.0],
                [1.09, 0.0, 0.0],
                [-0.36, 1.03, 0.0],
                [-0.36, -0.51, 0.89],
                [-0.36, -0.51, -0.89],
            ],
        )
        rng = np.random.default_rng(0)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1.0
        atoms2 = atoms1.copy()
        atoms2.set_positions(atoms1.get_positions() @ rotation.T + np.array([2.0, -3.0, 1.5]))

        rmsd = famex.PathManager.calculate_rmsd(atoms1, atoms2, align=True)
        assert rmsd < 1e-8

        # Mirror image must not collapse to ~0 under a proper-rotation Kabsch.
        mirror = atoms1.copy()
        pos = atoms1.get_positions().copy()
        pos[:, 0] *= -1.0
        mirror.set_positions(pos)
        mirror_rmsd = famex.PathManager.calculate_rmsd(atoms1, mirror, align=True)
        assert mirror_rmsd > 1.0
        assert kabsch_rmsd(atoms1.get_positions(), atoms2.get_positions()) < 1e-8
        assert kabsch_rmsd(atoms1.get_positions(), mirror.get_positions()) > 1.0

    def test_find_ts_guess(self, mock_backend):
        # Create a simple path with known energies
        path = []
        for i in range(5):
            atoms = Atoms("H2", positions=[[0, 0, 0], [0.7 + i * 0.1, 0, 0]])
            atoms.calc = mock_backend
            path.append(atoms)

        ts_structure, ts_index = famex.PathManager.find_ts_guess(path)

        assert ts_structure is not None
        assert 0 <= ts_index < len(path)
        assert ts_structure == path[ts_index]

    def test_filter_redundant_structures(self, mock_backend):
        # Create some structures, some redundant
        struct1 = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
        struct2 = Atoms("H2", positions=[[0, 0, 0], [0.701, 0, 0]])  # Very similar
        struct3 = Atoms("H2", positions=[[0, 0, 0], [1.5, 0, 0]])  # Different

        for struct in [struct1, struct2, struct3]:
            struct.calc = mock_backend

        filtered, removed, warnings = famex.PathManager.filter_redundant_structures(
            [struct1, struct2, struct3],
            rmsd_threshold=0.05,
            energy_threshold=0.01,
        )

        assert isinstance(filtered, list)
        assert isinstance(removed, list)
        assert isinstance(warnings, list)
        assert len(filtered) == 2
        assert len(removed) == 1

    def test_filter_redundant_keeps_structures_without_energy(self):
        struct1 = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
        struct2 = Atoms("H2", positions=[[0, 0, 0], [0.701, 0, 0]])
        # No calculators → energies are None; low RMSD must not crash or drop.
        filtered, removed, _warnings = famex.PathManager.filter_redundant_structures(
            [struct1, struct2],
            rmsd_threshold=0.05,
            energy_threshold=0.01,
        )
        assert len(filtered) == 2
        assert removed == []

    def test_multi_segment_interpolate_requires_enough_points(self, mock_backend):
        struct1 = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
        struct2 = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]])
        struct3 = Atoms("H2", positions=[[0, 0, 0], [1.5, 0, 0]])
        path_mgr = famex.PathManager([struct1, struct2, struct3], calculator=mock_backend)
        with pytest.raises(ValueError, match="npoints .* must be >="):
            path_mgr.interpolate(npoints=2, method="linear")
        path = path_mgr.interpolate(npoints=3, method="linear")
        assert len(path) == 3

    def test_initialization_requires_multiple_structures(self):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        with pytest.raises(ValueError, match="requires at least 2 structures"):
            famex.PathManager(atoms)
        with pytest.raises(ValueError, match="requires at least 2 structures"):
            famex.PathManager([])

    def test_initialization_rejects_incompatible_structures(self):
        atoms1 = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
        atoms2 = Atoms("H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
        with pytest.raises(ValueError, match="Atom counts do not match"):
            famex.PathManager([atoms1, atoms2])

    def test_short_path_ts_guess(self, mock_backend):
        path = [
            Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]]),
            Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]]),
        ]
        for atoms in path:
            atoms.calc = mock_backend

        ts_structure, ts_index = famex.PathManager.find_ts_guess(path)
        assert ts_structure is not None
        assert 0 <= ts_index < len(path)

    def test_filter_redundant_input_only_warning_with_multiple_inputs(self, mock_backend):
        r = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
        p = Atoms("H2", positions=[[0, 0, 0], [2.0, 0, 0]])
        mid = Atoms("H2", positions=[[0, 0, 0], [1.35, 0, 0]])
        for atoms in (r, p, mid):
            atoms.calc = mock_backend

        _, _, warnings_only = famex.PathManager.filter_redundant_structures(
            [r.copy(), p.copy()],
            input_structures=[r, p],
            rmsd_threshold=0.05,
            energy_threshold=0.01,
        )
        assert any("only found input structures" in w for w in warnings_only)

        _, _, warnings_new = famex.PathManager.filter_redundant_structures(
            [r.copy(), mid, p.copy()],
            input_structures=[r, p],
            rmsd_threshold=0.05,
            energy_threshold=0.01,
        )
        assert not any("only found input structures" in w for w in warnings_new)

    def test_interpolate_propagates_cell_and_pbc(self, mock_backend):
        cell = np.diag([10.0, 10.0, 10.0])
        r = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]], cell=cell, pbc=True)
        p = Atoms("H2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=cell, pbc=True)
        path_mgr = famex.PathManager([r, p], calculator=mock_backend)
        path = path_mgr.interpolate(npoints=4, method="linear")
        for image in path:
            assert np.allclose(image.get_cell().array, cell)
            assert bool(np.all(image.get_pbc()))

    @pytest.mark.parametrize("bad_energy", [float("nan"), float("inf"), float("-inf")])
    def test_find_ts_guess_rejects_non_finite_energy(self, bad_energy):
        from ase.calculators.singlepoint import SinglePointCalculator

        imgs = [
            Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]]),
            Atoms("H2", positions=[[0, 0, 0], [1.2, 0, 0]]),
            Atoms("H2", positions=[[0, 0, 0], [1.8, 0, 0]]),
        ]
        imgs[0].calc = SinglePointCalculator(imgs[0], energy=-1.0)
        imgs[1].calc = SinglePointCalculator(imgs[1], energy=bad_energy)
        imgs[2].calc = SinglePointCalculator(imgs[2], energy=-0.5)

        with pytest.raises(RuntimeError, match="Non-finite energy"):
            famex.PathManager.find_ts_guess(imgs)

    def test_interpolate_defaults_align_with_shared_path_constants(self, mock_backend):
        """Bug #5 regression: PathManager.interpolate defaults to 11 images via geodesic."""
        reactant = Atoms("H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
        product = Atoms("H2O", positions=[[0, 0, 0], [1.05, 0, 0], [-0.30, 0.90, 0]])
        path_mgr = famex.PathManager([reactant, product], calculator=mock_backend)
        default_path = path_mgr.interpolate()
        explicit_path = path_mgr.interpolate(
            npoints=DEFAULT_PATH_NPOINTS,
            method=DEFAULT_PATH_INTERPOLATION,
        )
        assert len(default_path) == DEFAULT_PATH_NPOINTS == 11
        for img_default, img_explicit in zip(default_path, explicit_path, strict=True):
            np.testing.assert_allclose(img_default.positions, img_explicit.positions, atol=1e-6)

    def test_kabsch_rotation_proper_rotation_and_reflection_rejection(self):
        ref = np.array([[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.2, 1.1, 0.0], [0.3, 0.4, 0.9]])
        rot_z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        mobile = ref @ rot_z.T + np.array([3.5, -2.0, 1.25])

        r_opt, t_opt, rmsd = kabsch_transform(ref, mobile)
        assert rmsd == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(mobile @ r_opt + t_opt, ref, atol=1e-12)
        assert kabsch_rmsd(ref, mobile) == pytest.approx(0.0, abs=1e-12)

        reflected = ref.copy()
        reflected[:, 2] *= -1.0
        r_mat = proper_rotation_about_origin(
            ref - ref.mean(axis=0), reflected - reflected.mean(axis=0)
        )
        assert np.linalg.det(r_mat) == pytest.approx(1.0, abs=1e-12)

        empty = np.zeros((0, 3))
        r_e, t_e, rmsd_e = kabsch_transform(empty, empty)
        np.testing.assert_allclose(r_e, np.eye(3))
        np.testing.assert_allclose(t_e, np.zeros(3))
        assert rmsd_e == 0.0
        assert kabsch_rmsd(ref[:2], ref[:3]) == float("inf")

        with pytest.raises(ValueError, match="matching point counts"):
            proper_rotation_about_origin(ref[:2], ref[:3])
