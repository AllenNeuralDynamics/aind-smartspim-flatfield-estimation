"""Tests for the destriping of the fitting planes"""

import unittest
from unittest.mock import patch

import dask.array as da
import numpy as np
from aind_flatfield_correction.core.basicpy import tiles
from aind_smartspim_destripe import filtering
from aind_smartspim_flatfield_estimation import destripe


class TestPickChunkPlanes(unittest.TestCase):
    """Tests for the choice of the Z planes"""

    def test_planes_come_from_a_few_chunks_in_the_middle(self):
        """Tests 4 chunks spread over the middle 60% of Z, planes split evenly"""
        z_indices = destripe.pick_chunk_planes(z_dim=2000, chunk_depth=128, n_planes=72)

        self.assertEqual(z_indices.size, 72)
        self.assertTrue(np.all(np.diff(z_indices) > 0))
        self.assertGreaterEqual(z_indices.min(), 400)
        self.assertLess(z_indices.max(), 1600)
        chunks, counts = np.unique(z_indices // 128, return_counts=True)
        self.assertEqual(chunks.tolist(), [3, 6, 9, 12])
        self.assertEqual(counts.tolist(), [18, 18, 18, 18])

    def test_never_more_than_the_budget(self):
        """Tests the trim when the chunks give more planes than wanted"""
        z_indices = destripe.pick_chunk_planes(z_dim=2000, chunk_depth=128, n_planes=10, n_chunks=3)

        self.assertEqual(z_indices.size, 10)
        self.assertEqual(np.unique(z_indices // 128).size, 3)

    def test_a_shallow_tile_uses_the_chunks_it_has(self):
        """Tests fewer chunks than asked and fewer planes than the budget"""
        z_indices = destripe.pick_chunk_planes(z_dim=100, chunk_depth=128, n_planes=200)

        self.assertEqual(z_indices.tolist(), list(range(20, 80)))

    def test_a_thin_stack_uses_all_its_planes(self):
        """Tests the fallback when the middle part is empty"""
        z_indices = destripe.pick_chunk_planes(
            z_dim=2, chunk_depth=128, n_planes=5, edge_fraction=0.5
        )

        self.assertEqual(z_indices.tolist(), [0, 1])

    def test_rejects_counts_below_one(self):
        """Tests the argument checks"""
        for kwargs in (
            {"z_dim": 0, "chunk_depth": 128, "n_planes": 5},
            {"z_dim": 10, "chunk_depth": 0, "n_planes": 5},
            {"z_dim": 10, "chunk_depth": 128, "n_planes": 0},
            {"z_dim": 10, "chunk_depth": 128, "n_planes": 5, "n_chunks": 0},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                destripe.pick_chunk_planes(**kwargs)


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
        stack = self.load(destripe.DestripedStackLoader(n_chunks=2, n_workers=1))

        self.assertEqual(stack.slices.shape, (12, 4, 6))
        self.assertEqual(stack.z_offsets, {0: (0, 6), 1: (6, 12)})
        self.assertEqual((stack.n_planes, stack.height, stack.width), (6, 4, 6))
        record = stack.manifest[1]
        self.assertEqual(record.name, "b.ome.zarr")
        self.assertEqual(record.shape, (40, 4, 6))
        self.assertFalse(record.padded)
        z_indices = np.array(record.z_indices)
        self.assertEqual(np.unique(z_indices // 8).size, 2)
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
            destripe.DestripedStackLoader(n_chunks=0)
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
        record = destripe.DestripedStackLoader(n_chunks=3).describe()

        self.assertTrue(record["destriped"])
        self.assertEqual(record["cells_config"], destripe.CELLS_CONFIG)
        self.assertEqual(record["microscope_high_int"], 2500)
        self.assertEqual(record["z_sampling"]["n_chunks_per_tile"], 3)
        self.assertIsNotNone(record["destripe_version"])

    def test_destripe_version_without_the_package(self):
        """Tests the version when aind-smartspim-destripe is missing"""
        with patch.dict("sys.modules", {"aind_smartspim_destripe": None}):
            self.assertIsNone(destripe._destripe_version())


if __name__ == "__main__":
    unittest.main()
