"""Tests for the destriping of the fitting planes"""

import unittest
from unittest.mock import patch

import dask.array as da
import numpy as np
from aind_flatfield_correction.core.basicpy import tiles
from aind_smartspim_destripe import filtering
from aind_smartspim_flatfield_estimation import destripe


class TestBlockMean(unittest.TestCase):
    """Tests for the downsampling"""

    def test_mean_of_each_block(self):
        """Tests exact block means"""
        plane = np.arange(16, dtype=np.float32).reshape(4, 4)

        small = destripe.block_mean(plane, 2, (2, 2))

        np.testing.assert_array_equal(small, [[2.5, 4.5], [10.5, 12.5]])
        self.assertEqual(small.dtype, np.float32)

    def test_partial_blocks_repeat_the_edge(self):
        """Tests a plane that is not a multiple of the factor"""
        plane = np.ones((5, 3), dtype=np.float32)

        small = destripe.block_mean(plane, 2, (3, 2))

        np.testing.assert_array_equal(small, np.ones((3, 2)))

    def test_matches_the_level_shape(self):
        """Tests the crop and the edge padding to the estimation-level shape"""
        plane = np.ones((8, 8), dtype=np.float32)

        self.assertEqual(destripe.block_mean(plane, 2, (3, 3)).shape, (3, 3))
        np.testing.assert_array_equal(destripe.block_mean(plane, 2, (5, 4)), np.ones((5, 4)))


class TestDestripePlane(unittest.TestCase):
    """Tests for the destriping of one plane"""

    def setUp(self):
        """Builds a plane with horizontal stripes"""
        rng = np.random.default_rng(0)
        rows = 300 + 80 * (np.arange(65) % 7 == 0)
        self.plane = (rows[:, None] + rng.normal(0, 5, (65, 81))).astype(np.uint16)

    def test_same_as_the_destripe_capsule(self):
        """Tests the filter call and the uint16 storage of the destripe capsule"""
        expected = filtering.filter_stripes(
            self.plane,
            "",
            no_cells_config=destripe.NO_CELLS_CONFIG,
            cells_config=destripe.CELLS_CONFIG,
            microscope_high_int=destripe.MICROSCOPE_HIGH_INT,
        )[:65, :81]
        expected = np.clip(expected, 0, 65535).astype(np.uint16)

        destriped = destripe.destripe_plane(self.plane)

        self.assertEqual(destriped.shape, (65, 81))
        self.assertEqual(destriped.dtype, np.float32)
        np.testing.assert_array_equal(destriped, expected.astype(np.float32))

    def test_reduces_the_stripes(self):
        """Tests that the row-to-row variation goes down"""
        destriped = destripe.destripe_plane(self.plane)

        before = np.std(self.plane.mean(axis=1))
        after = np.std(destriped.mean(axis=1))
        self.assertLess(after, before)


def identity_destripe(plane):
    """Stands in for destripe_plane: keeps the plane"""
    return plane.astype(np.float32)


class TestDestripedStackLoader(unittest.TestCase):
    """Tests for the stack loader given to the package"""

    def setUp(self):
        """Builds two tiles: level 0 is (40, 16, 24) in chunks of 8 planes"""
        rng = np.random.default_rng(1)
        self.full = {
            name: rng.integers(100, 200, (40, 16, 24)).astype(np.uint16)
            for name in ("a.ome.zarr", "b.ome.zarr")
        }

    def open_tile(self, base_path, name, level):
        """Serves the tiles: level 0 in chunks of 8, level 2 as block means"""
        full = self.full[name]
        if int(level) == 0:
            return da.from_array(full, chunks=(8, 16, 24))
        small = full.reshape(40, 4, 4, 6, 4).mean(axis=(2, 4))
        return da.from_array(small, chunks=(8, 4, 6))

    def load(self, loader, max_planes=12, open_tile=None):
        """Runs the loader on the fake tiles, without the real filter"""
        with patch.object(tiles, "open_tile", side_effect=open_tile or self.open_tile):
            with patch.object(destripe, "destripe_plane", identity_destripe):
                return loader("/data/ch", list(self.full), 2, max_planes)

    def test_returns_the_package_stack(self):
        """Tests shape, spans, manifest and the block means of the chosen planes"""
        stack = self.load(destripe.DestripedStackLoader(n_workers=1))

        self.assertEqual(stack.slices.shape, (12, 4, 6))
        self.assertEqual(stack.z_offsets, {0: (0, 6), 1: (6, 12)})
        self.assertEqual((stack.n_planes, stack.height, stack.width), (6, 4, 6))
        record = stack.manifest[1]
        self.assertEqual(record.name, "b.ome.zarr")
        self.assertEqual(record.shape, (40, 4, 6))
        self.assertFalse(record.padded)
        z_indices = np.array(record.z_indices)
        # The planes the package fits on raw tiles, across every chunk of the middle.
        np.testing.assert_array_equal(z_indices, tiles.pick_z_planes(40, 6))
        self.assertEqual(np.unique(z_indices // 8).tolist(), [1, 2, 3])
        expected = self.full["b.ome.zarr"][z_indices].reshape(6, 4, 4, 6, 4).mean(axis=(2, 4))
        np.testing.assert_allclose(stack.slices[6:], expected, rtol=1e-6)
        self.assertAlmostEqual(record.mean, float(expected.mean()), places=3)

    def test_rejects_a_level_that_is_not_a_halving(self):
        """Tests the check of the estimation-level shape against level 0"""

        def wrong_level(base_path, name, level):
            if int(level) == 0:
                return self.open_tile(base_path, name, level)
            return da.zeros((40, 5, 6), chunks=(8, 5, 6))

        with self.assertRaises(ValueError):
            self.load(destripe.DestripedStackLoader(n_workers=1), open_tile=wrong_level)

    def test_rejects_bad_settings(self):
        """Tests the constructor checks"""
        with self.assertRaises(ValueError):
            destripe.DestripedStackLoader(n_workers=0)

    def test_worker_count(self):
        """Tests the explicit count, capped by the tiles, and the memory bound"""
        self.assertEqual(destripe.DestripedStackLoader(n_workers=8)._worker_count(3, 10), 3)

        loader = destripe.DestripedStackLoader()
        gib = 1024**3
        with patch("aind_flatfield_correction.core.basicpy.config.get_cpu_limit", return_value=16):
            with patch.object(destripe.psutil, "virtual_memory") as memory:
                memory.return_value.available = 10 * gib
                self.assertEqual(loader._worker_count(28, gib), 4)
                memory.return_value.available = 0
                self.assertEqual(loader._worker_count(28, gib), 1)

    def test_runs_the_tiles_in_worker_processes(self):
        """Tests that the pool results come back in the order of the jobs"""
        jobs = [("a", np.array([0]), 8, (4, 6)), ("b", np.array([1]), 8, (4, 6))]

        class InlinePool:
            """Runs the submitted calls at once"""

            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def submit(self, function, *args):
                future = unittest.mock.MagicMock()
                future.result.return_value = function(*args)
                return future

        def fake_tile(base_path, tile, z_indices, depth, factor, shape):
            return np.full((1, *shape), ord(tile), dtype=np.float32)

        with patch.object(destripe, "ProcessPoolExecutor", InlinePool):
            with patch.object(destripe, "destripe_tile_planes", fake_tile):
                results = destripe.DestripedStackLoader._run("/data", jobs, 4, 2)

        self.assertEqual([r[0, 0, 0] for r in results], [ord("a"), ord("b")])

    def test_describe_records_the_destripe_settings(self):
        """Tests the record written to the processing metadata"""
        record = destripe.DestripedStackLoader().describe()

        self.assertTrue(record["destriped"])
        self.assertEqual(record["cells_config"], destripe.CELLS_CONFIG)
        self.assertEqual(record["microscope_high_int"], 2500)
        self.assertEqual(
            record["z_sampling"], "aind_flatfield_correction.core.basicpy.tiles.pick_z_planes"
        )
        self.assertIsNotNone(record["destripe_version"])

    def test_destripe_version_without_the_package(self):
        """Tests the version when aind-smartspim-destripe is missing"""
        with patch.dict("sys.modules", {"aind_smartspim_destripe": None}):
            self.assertIsNone(destripe._destripe_version())


if __name__ == "__main__":
    unittest.main()
