from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms

import famex
from famex.optimizers.constants import DEFAULT_PATH_INTERPOLATION, DEFAULT_PATH_NPOINTS
from famex.utils.kabsch import kabsch_rmsd
from tests.helpers import StandardTestAssertions, h2_atoms, random_proper_rotation


@pytest.fixture
def h2o_pair() -> tuple[Atoms, Atoms]:
    reactant = Atoms("H2O", positions=[[0, 0, 0], [0.95, 0, 0], [-0.24, 0.93, 0]])
    product = Atoms("H2O", positions=[[0, 0, 0], [1.0, 0, 0], [-0.3, 0.9, 0]])
    return reactant, product


class TestPathManager:
    def test_linear_interpolation_and_lengths(self, mock_backend, h2o_pair):
        reactant, product = h2o_pair

        path_mgr = famex.PathManager([reactant, product], calculator=mock_backend)
        path = path_mgr.interpolate(npoints=5, method="linear")

        assert len(path) == 5
        np.testing.assert_allclose(path[0].positions, reactant.positions)
        np.testing.assert_allclose(path[-1].positions, product.positions)
        np.testing.assert_allclose(
            path[2].positions, 0.5 * (reactant.positions + product.positions)
        )
        for structure in path:
            assert len(structure) == 3
            StandardTestAssertions.assert_reasonable_geometry(structure, "mock")

    def test_reactant_product_energies(self, mock_backend, h2o_pair):
        reactant, product = h2o_pair

        path_mgr = famex.PathManager([reactant, product], calculator=mock_backend)

        reactant.calc = mock_backend
        product.calc = mock_backend
        assert path_mgr.reactant.energy == pytest.approx(reactant.get_potential_energy())
        assert path_mgr.product.energy == pytest.approx(product.get_potential_energy())

    def test_multi_segment_interpolation(self, mock_backend):
        s1, s2, s3 = h2_atoms(0.7), h2_atoms(1.0), h2_atoms(1.5)

        path_mgr = famex.PathManager([s1, s2, s3], calculator=mock_backend)
        path = path_mgr.interpolate(npoints=7, method="linear")

        assert len(path) == 7
        np.testing.assert_allclose(path[0].positions, s1.positions)
        np.testing.assert_allclose(path[3].positions, s2.positions)
        np.testing.assert_allclose(path[-1].positions, s3.positions)

    def test_calculate_rmsd(self, h2o_pair):
        atoms1, atoms2 = h2o_pair

        rmsd = famex.PathManager.calculate_rmsd(atoms1, atoms2, align=False)
        expected = float(
            np.sqrt(np.mean(np.sum((atoms1.positions - atoms2.positions) ** 2, axis=1)))
        )
        assert rmsd == pytest.approx(expected, rel=1e-12)
        aligned_rmsd = famex.PathManager.calculate_rmsd(atoms1, atoms2, align=True)
        assert aligned_rmsd == pytest.approx(
            kabsch_rmsd(atoms1.positions, atoms2.positions), rel=1e-12
        )
        assert 0.0 < aligned_rmsd <= rmsd + 1e-12
        assert famex.PathManager.calculate_rmsd(atoms1, atoms1) == pytest.approx(0.0, abs=1e-12)
        assert np.isnan(famex.PathManager.calculate_rmsd(Atoms(), Atoms()))

    def test_calculate_rmsd_kabsch_invariant_to_rotation(self, methane_molecule):
        """Proper Kabsch RMSD must be ~0 for a rigidly rotated copy."""
        atoms1 = methane_molecule.copy()
        rotation = random_proper_rotation(np.random.default_rng(0))
        atoms2 = atoms1.copy()
        atoms2.set_positions(atoms1.get_positions() @ rotation.T + np.array([2.0, -3.0, 1.5]))

        assert famex.PathManager.calculate_rmsd(atoms1, atoms2, align=True) < 1e-8

        # Mirror image must not collapse to ~0 under a proper-rotation Kabsch.
        mirror = atoms1.copy()
        pos = atoms1.get_positions().copy()
        pos[:, 0] *= -1.0
        mirror.set_positions(pos)
        assert famex.PathManager.calculate_rmsd(atoms1, mirror, align=True) > 1.0
        assert kabsch_rmsd(atoms1.get_positions(), atoms2.get_positions()) < 1e-8
        assert kabsch_rmsd(atoms1.get_positions(), mirror.get_positions()) > 1.0

    def test_find_ts_guess(self, mock_backend):
        path = [h2_atoms(0.7 + i * 0.1) for i in range(5)]
        for atoms in path:
            atoms.calc = mock_backend

        ts_structure, ts_index = famex.PathManager.find_ts_guess(path)
        energies = [a.get_potential_energy() for a in path]
        assert ts_index == 1 + int(np.argmax(energies[1:-1]))
        assert ts_structure == path[ts_index]

    def test_filter_redundant_structures(self, mock_backend):
        structs = [h2_atoms(0.7), h2_atoms(0.701), h2_atoms(1.5)]
        for struct in structs:
            struct.calc = mock_backend

        filtered, removed, warnings = famex.PathManager.filter_redundant_structures(
            structs, rmsd_threshold=0.05, energy_threshold=0.01
        )
        assert len(filtered) == 2 and removed == [1] and warnings

    def test_filter_redundant_keeps_structures_without_energy(self):
        # No calculators -> energies are None; low RMSD must not crash or drop.
        filtered, removed, _warnings = famex.PathManager.filter_redundant_structures(
            [h2_atoms(0.7), h2_atoms(0.701)], rmsd_threshold=0.05, energy_threshold=0.01
        )
        assert len(filtered) == 2 and removed == []

    def test_multi_segment_interpolate_requires_enough_points(self, mock_backend):
        path_mgr = famex.PathManager(
            [h2_atoms(0.7), h2_atoms(1.0), h2_atoms(1.5)], calculator=mock_backend
        )
        with pytest.raises(ValueError, match="npoints .* must be >="):
            path_mgr.interpolate(npoints=2, method="linear")
        assert len(path_mgr.interpolate(npoints=3, method="linear")) == 3

    def test_initialization_requires_multiple_structures(self):
        with pytest.raises(ValueError, match="requires at least 2 structures"):
            famex.PathManager(h2_atoms())
        with pytest.raises(ValueError, match="requires at least 2 structures"):
            famex.PathManager([])

    def test_initialization_rejects_incompatible_structures(self, h2o_pair):
        with pytest.raises(ValueError, match="Atom counts do not match"):
            famex.PathManager([h2_atoms(), h2o_pair[0]])

    def test_short_path_ts_guess(self, mock_backend):
        path = [h2_atoms(0.7), h2_atoms(0.8)]
        for atoms in path:
            atoms.calc = mock_backend

        ts_structure, ts_index = famex.PathManager.find_ts_guess(path)
        assert ts_index == int(np.argmax([a.get_potential_energy() for a in path]))
        assert ts_structure == path[ts_index]

    def test_filter_redundant_input_only_warning_with_multiple_inputs(self, mock_backend):
        r, mid, p = h2_atoms(0.7), h2_atoms(1.35), h2_atoms(2.0)
        for atoms in (r, mid, p):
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

    def test_interpolate_strips_cell_and_rejects_pbc(self, mock_backend):
        cell = np.diag([10.0, 10.0, 10.0])
        r = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]], cell=cell, pbc=False)
        p = Atoms("H2", positions=[[0, 0, 0], [1.4, 0, 0]], cell=cell, pbc=False)
        path_mgr = famex.PathManager([r, p], calculator=mock_backend)
        path = path_mgr.interpolate(npoints=4, method="linear")
        for image in path:
            np.testing.assert_allclose(image.get_cell().array, 0.0, atol=1e-15)
            assert not any(image.get_pbc())
        r_pbc = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]], cell=cell, pbc=True)
        with pytest.raises(ValueError, match="non-periodic"):
            famex.PathManager([r_pbc, p], calculator=mock_backend)
        mutated_geom = famex.Geometry(ase_atoms=r)
        mutated_geom.set_pbc(True)
        with pytest.raises(ValueError, match="non-periodic"):
            famex.PathManager([mutated_geom, p], calculator=mock_backend)

    def test_interpolate_preserves_isotopes_reference_constraints_and_frozen_atoms(
        self, h2_equilibrium_molecule
    ):
        from famex.constraints import HarmonicBondASEConstraint

        a1 = h2_equilibrium_molecule.copy()
        a1.set_masses([2.01410178, 1.00782503])
        a2 = a1.copy()
        a2.positions[1, 2] = 1.2
        for frame in famex.PathManager([a1, a2]).interpolate(npoints=4, method="linear"):
            np.testing.assert_allclose(frame.get_masses(), [2.01410178, 1.00782503])

        reactant = Atoms(
            "OHCH",
            positions=[[0.0, 0.0, 0.0], [0.98, 0.0, 0.0], [2.10, 0.15, 0.0], [2.80, -0.55, 0.35]],
        )
        product = Atoms(
            "OHCH",
            positions=[
                [0.0, 0.0, 0.0],
                [1.35, 0.25, -0.10],
                [2.10, 0.15, 0.0],
                [2.50, 0.85, -0.30],
            ],
        )
        expected_r0 = float(reactant.get_distance(0, 1))
        exp = famex.Explorer(
            [reactant, product],
            backend="mock",
            device="cpu",
            constraints="fix 0,2; harmonic_bond 0,1 k=6.0",
            symmetry=False,
            verbose=0,
        )
        endpoints = famex.PathManager.prepare_constrained_endpoints(exp, [reactant, product])
        pm = famex.PathManager(endpoints)
        for method in ("geodesic", "idpp"):
            images = pm.interpolate(npoints=5, method=method)
            famex.PathManager.attach_calculators(exp, images)
            for idx, img in enumerate(images):
                hb = next(c for c in img.constraints if isinstance(c, HarmonicBondASEConstraint))
                assert hb.r0 == pytest.approx(expected_r0, rel=1e-12)
                if 0 < idx < len(images) - 1:
                    np.testing.assert_allclose(img.positions[0], reactant.positions[0], atol=1e-14)
                    np.testing.assert_allclose(img.positions[2], reactant.positions[2], atol=1e-14)

    @pytest.mark.parametrize("bad_energy", [float("nan"), float("inf"), float("-inf")])
    def test_find_ts_guess_rejects_non_finite_energy(self, bad_energy):
        from ase.calculators.singlepoint import SinglePointCalculator

        imgs = [h2_atoms(0.7), h2_atoms(1.2), h2_atoms(1.8)]
        imgs[0].calc = SinglePointCalculator(imgs[0], energy=-1.0)
        imgs[1].calc = SinglePointCalculator(imgs[1], energy=bad_energy)
        imgs[2].calc = SinglePointCalculator(imgs[2], energy=-0.5)

        with pytest.raises(RuntimeError, match="Non-finite energy"):
            famex.PathManager.find_ts_guess(imgs)

    def test_interpolate_defaults_align_with_shared_path_constants(self, mock_backend, h2o_pair):
        """Bug #5 regression: PathManager.interpolate defaults to 11 images via geodesic."""
        reactant, product = h2o_pair
        path_mgr = famex.PathManager([reactant, product], calculator=mock_backend)
        default_path = path_mgr.interpolate()
        explicit_path = path_mgr.interpolate(
            npoints=DEFAULT_PATH_NPOINTS,
            method=DEFAULT_PATH_INTERPOLATION,
        )
        assert len(default_path) == DEFAULT_PATH_NPOINTS == 11
        assert DEFAULT_PATH_INTERPOLATION == "geodesic"
        geodesic_path = path_mgr.interpolate(npoints=11, method="geodesic")
        for img_default, img_explicit, img_geo in zip(
            default_path, explicit_path, geodesic_path, strict=True
        ):
            np.testing.assert_allclose(img_default.positions, img_explicit.positions, atol=1e-6)
            np.testing.assert_allclose(img_default.positions, img_geo.positions, atol=1e-6)

    def test_rank_ts_candidate_indices_edge_cases(self):
        rank = famex.PathManager.rank_ts_candidate_indices

        assert rank([]) == []
        assert [i for i, _ in rank([1.0])] == [0]
        assert [i for i, _ in rank([1.0, 2.0])] == [1, 0]
        assert [i for i, _ in rank([0.0, 1.0, 2.0, 3.0])] == [2, 1]  # monotone ramp
        assert [i for i, _ in rank([0.0, 2.0, 2.0, 0.0])] == [1, 2]  # plateau
        # Interior local peak (index 1, E=2.0) must beat higher non-peak shoulder (index 3, E=3.0).
        assert [i for i, _ in rank([0.0, 2.0, 1.0, 3.0, 5.0])] == [1, 3, 2]
        from ase.calculators.singlepoint import SinglePointCalculator

        peak_imgs = [h2_atoms(0.7 + 0.1 * i) for i in range(5)]
        for img, e_val in zip(peak_imgs, [0.0, 2.0, 1.0, 3.0, 5.0], strict=True):
            img.calc = SinglePointCalculator(img, energy=e_val)
        _ts_img, ts_idx = famex.PathManager.find_ts_guess(peak_imgs)
        assert ts_idx == 1
        assert [i for i, _ in rank([0.0, float("nan"), 1.5, 0.0])] == [2]
        assert [i for i, _ in rank([float("nan"), float("nan"), float("nan")])] == [1]
