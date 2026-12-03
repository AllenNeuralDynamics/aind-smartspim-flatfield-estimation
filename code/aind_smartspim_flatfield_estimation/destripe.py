"""
Destriping of the fitting planes before the flatfield fit.

The destripe capsule applies the flatfield to destriped images:
(destriped - dark) / flat. This module makes the fit see images
processed the same way. It reads the fitting planes at full
resolution, destripes them with the filter of the destripe capsule
(aind-smartspim-destripe), and block-averages them down to the
estimation level. The package then subtracts the darkfield and fits.

The planes come from a few whole zarr chunks spread over the middle of
each tile, not from evenly spaced Z indices: a full-resolution chunk is
128 planes deep, so evenly spaced planes would read almost the whole
middle of every tile.
"""

import logging
import math
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil

logger = logging.getLogger(__name__)

# Settings of the destripe capsule (aind-smartspim-destripe ec496f9,
# run_capsule.py and zarr_destriper.execute_worker). The fit must see the
# images the flat is applied to, so these must follow that capsule.
NO_CELLS_CONFIG = {"wavelet": "db3", "level": None, "sigma": 128, "max_threshold": 12}
CELLS_CONFIG = {"wavelet": "db3", "level": None, "sigma": 64, "max_threshold": 3}
MICROSCOPE_HIGH_INT = 2500

# Fraction of Z left out at each end of a tile, as in the package
# (tiles.pick_z_planes): the planes near the ends are mostly background.
EDGE_FRACTION = 0.2
# Number of full-resolution zarr chunks the planes of one tile come from.
DEFAULT_N_CHUNKS = 4
# Level the planes are read and destriped at.
FULL_RESOLUTION_LEVEL = 0
UINT16_MAX = 65535


def pick_chunk_planes(
    z_dim: int,
    chunk_depth: int,
    n_planes: int,
    n_chunks: int = DEFAULT_N_CHUNKS,
    edge_fraction: float = EDGE_FRACTION,
) -> np.ndarray:
    """
    Chooses about n_planes Z indices inside a few zarr chunks.

    The chunks are spread evenly over the middle of the tile (without
    edge_fraction of Z at each end). Each chunk gives the same number of
    evenly spaced planes, inside the middle part.

    Parameters
    ----------
    z_dim: int
        Number of Z planes of the tile.
    chunk_depth: int
        Depth of one zarr chunk in Z.
    n_planes: int
        Number of planes wanted. The result has at most this many.
    n_chunks: int
        Number of chunks to take the planes from. Default: 4
    edge_fraction: float
        Fraction of Z left out at each end. Default: 0.2

    Raises
    ------
    ValueError:
        If z_dim, chunk_depth, n_planes or n_chunks is less than 1.

    Returns
    -------
    np.ndarray
        Sorted, unique Z indices, shape (n,), with n <= n_planes.
    """
    if min(z_dim, chunk_depth, n_planes, n_chunks) < 1:
        raise ValueError(
            f"z_dim, chunk_depth, n_planes and n_chunks must be at least 1, got "
            f"{z_dim}, {chunk_depth}, {n_planes}, {n_chunks}"
        )

    start = int(z_dim * edge_fraction)
    end = z_dim - start
    if end - start < 1:  # thin stack: use all of it
        start, end = 0, z_dim

    first_chunk, last_chunk = start // chunk_depth, (end - 1) // chunk_depth
    n_available = last_chunk - first_chunk + 1
    chunks = np.unique(
        np.linspace(first_chunk, last_chunk, min(n_chunks, n_available)).round().astype(int)
    )

    per_chunk = math.ceil(n_planes / len(chunks))
    picks = []
    for chunk in chunks:
        low = max(int(chunk) * chunk_depth, start)
        high = min((int(chunk) + 1) * chunk_depth, end)
        count = min(per_chunk, high - low)
        picks.append(np.linspace(low, high - 1, count).round().astype(int))

    z_indices = np.unique(np.concatenate(picks))
    if z_indices.size > n_planes:  # trim evenly, keep every chunk
        keep = np.linspace(0, z_indices.size - 1, n_planes).round().astype(int)
        z_indices = z_indices[keep]
    return z_indices


def destripe_plane(plane: np.ndarray) -> np.ndarray:
    """
    Destripes one full-resolution plane as the destripe capsule does.

    The capsule calls filter_stripes without shadow correction here (the
    flat is what is being estimated), then stores the result as uint16.

    Parameters
    ----------
    plane: np.ndarray
        Raw plane, shape (H, W).

    Returns
    -------
    np.ndarray
        Destriped plane, shape (H, W), float32 with uint16 values.
    """
    # Imported here: only the destriping needs pywt and the destripe package.
    from aind_smartspim_destripe import filtering

    filtered = filtering.filter_stripes(
        image=plane,
        input_tile_path="",
        no_cells_config=NO_CELLS_CONFIG,
        cells_config=CELLS_CONFIG,
        shadow_correction=None,
        microscope_high_int=MICROSCOPE_HIGH_INT,
    )
    # The wavelet reconstruction can be one pixel larger than the input.
    filtered = filtered[: plane.shape[0], : plane.shape[1]]
    return np.clip(filtered, 0, UINT16_MAX).astype(np.uint16).astype(np.float32)


def block_mean(plane: np.ndarray, factor: int, shape: Tuple[int, int]) -> np.ndarray:
    """
    Downsamples a plane by the mean of factor x factor blocks.

    A partial block at the bottom or right edge is completed by repeating
    the edge pixels. The result is cropped or edge-padded to shape, the
    plane shape of the estimation level.

    Parameters
    ----------
    plane: np.ndarray
        Plane at full resolution, shape (H, W).
    factor: int
        Block size, 2 ** level for a pyramid that halves each level.
    shape: Tuple[int, int]
        Plane shape (h, w) of the estimation level.

    Returns
    -------
    np.ndarray
        Downsampled plane, shape (h, w), float32.
    """
    height, width = plane.shape
    pad_h, pad_w = (-height) % factor, (-width) % factor
    if pad_h or pad_w:
        plane = np.pad(plane, ((0, pad_h), (0, pad_w)), mode="edge")
    blocks = plane.reshape(plane.shape[0] // factor, factor, plane.shape[1] // factor, factor)
    small = blocks.mean(axis=(1, 3), dtype=np.float64)[: shape[0], : shape[1]]
    missing_h, missing_w = shape[0] - small.shape[0], shape[1] - small.shape[1]
    if missing_h or missing_w:
        small = np.pad(small, ((0, missing_h), (0, missing_w)), mode="edge")
    return small.astype(np.float32)


def destripe_tile_planes(
    base_path: str,
    tile: str,
    z_indices: Sequence[int],
    chunk_depth: int,
    factor: int,
    shape: Tuple[int, int],
) -> np.ndarray:
    """
    Reads, destripes and downsamples the chosen planes of one tile.

    The planes are read one chunk at a time to bound the memory.

    Parameters
    ----------
    base_path: str
        Channel folder with the zarr tiles.
    tile: str
        Tile name, for example 345020_229180.ome.zarr.
    z_indices: Sequence[int]
        Sorted Z indices to read.
    chunk_depth: int
        Depth of one full-resolution zarr chunk in Z.
    factor: int
        Downsampling factor from full resolution to the estimation level.
    shape: Tuple[int, int]
        Plane shape (h, w) of the tile at the estimation level.

    Returns
    -------
    np.ndarray
        Destriped planes at the estimation level, shape
        (len(z_indices), h, w), float32.
    """
    from aind_flatfield_correction.core.basicpy.config import limit_worker_threads
    from aind_flatfield_correction.core.basicpy.tiles import open_tile

    limit_worker_threads(1)
    arr = open_tile(base_path, tile, FULL_RESOLUTION_LEVEL)
    z_indices = np.asarray(z_indices, dtype=int)
    out = np.empty((z_indices.size, shape[0], shape[1]), dtype=np.float32)
    done = 0
    for chunk in np.unique(z_indices // chunk_depth):
        in_chunk = z_indices[z_indices // chunk_depth == chunk]
        planes = np.asarray(arr[in_chunk].compute())
        for plane in planes:
            out[done] = block_mean(destripe_plane(plane), factor, shape)
            done += 1
        del planes
    return out


class DestripedStackLoader:
    """
    Stack loader for the package that destripes the planes before the fit.

    It has the signature of aind_flatfield_correction ... tiles.load_fit_stack
    and returns the same FitStack, at the estimation level and before the
    darkfield subtraction. Only the planes differ: they are destriped at
    full resolution, then block-averaged to the estimation level.

    Parameters
    ----------
    n_chunks: int
        Number of full-resolution zarr chunks the planes of one tile come
        from. Default: 4
    n_workers: Optional[int]
        Worker processes, one tile each. None chooses from the CPU count
        and the available memory. Default: None
    """

    def __init__(self, n_chunks: int = DEFAULT_N_CHUNKS, n_workers: Optional[int] = None):
        if n_chunks < 1:
            raise ValueError(f"n_chunks must be at least 1, got {n_chunks}")
        if n_workers is not None and n_workers < 1:
            raise ValueError(f"n_workers must be at least 1, got {n_workers}")
        self.n_chunks = n_chunks
        self.n_workers = n_workers

    def describe(self) -> Dict:
        """
        Records the destriping settings for the processing metadata.

        Returns
        -------
        Dict
            Filter settings, plane sampling and levels.
        """
        return {
            "destriped": True,
            "filter": "aind_smartspim_destripe.filtering.filter_stripes",
            "destripe_version": _destripe_version(),
            "no_cells_config": dict(NO_CELLS_CONFIG),
            "cells_config": dict(CELLS_CONFIG),
            "microscope_high_int": MICROSCOPE_HIGH_INT,
            "destripe_level": FULL_RESOLUTION_LEVEL,
            "downsampling": "block mean",
            "z_sampling": {
                "n_chunks_per_tile": self.n_chunks,
                "edge_fraction": EDGE_FRACTION,
            },
        }

    def _worker_count(self, n_tiles: int, chunk_bytes: int) -> int:
        """
        Chooses the number of worker processes.

        Parameters
        ----------
        n_tiles: int
            Number of tiles to process.
        chunk_bytes: int
            Size of one full-resolution chunk read by a worker.

        Returns
        -------
        int
            Worker count, at least 1.
        """
        if self.n_workers is not None:
            return min(self.n_workers, n_tiles)
        from aind_flatfield_correction.core.basicpy.config import get_cpu_limit

        # One chunk plus the float64 temporaries of the filter, twice over.
        per_worker = 2 * chunk_bytes + 512 * 1024**2
        by_memory = int(psutil.virtual_memory().available // per_worker)
        return max(1, min(get_cpu_limit(), n_tiles, by_memory))

    def __call__(self, base_path: str, tiles: List[str], level, max_planes: int):
        """
        Builds the fitting stack from destriped planes.

        Parameters
        ----------
        base_path: str
            Channel folder with the zarr tiles.
        tiles: List[str]
            Tile names of one channel (one laser side).
        level: int or str
            Estimation level. Each level halves the plane.
        max_planes: int
            Total image budget across all the tiles.

        Raises
        ------
        ValueError:
            If a tile's estimation level is not its full resolution
            halved level times.

        Returns
        -------
        FitStack
            Destriped planes at the estimation level, shape
            (n_tiles * planes_per_tile, H, W), with the per-tile spans
            and manifest of the package.
        """
        from aind_flatfield_correction.core.basicpy.tiles import (
            FitStack,
            TileRecord,
            open_tile,
            probe_tile_shapes,
        )

        factor = 2 ** (int(level) - FULL_RESOLUTION_LEVEL)
        shapes = probe_tile_shapes(base_path, tiles, level)
        max_h = max(shape[1] for shape in shapes.values())
        max_w = max(shape[2] for shape in shapes.values())
        min_z = min(shape[0] for shape in shapes.values())
        n_planes = int(min(max(1, max_planes // len(tiles)), min_z))

        jobs = []
        chunk_bytes = 0
        for tile in tiles:
            full = open_tile(base_path, tile, FULL_RESOLUTION_LEVEL)
            small = shapes[tile]
            if (math.ceil(full.shape[1] / factor), math.ceil(full.shape[2] / factor)) != small[1:]:
                raise ValueError(
                    f"Tile {tile}: level {level} shape {small[1:]} is not level "
                    f"{FULL_RESOLUTION_LEVEL} shape {full.shape[1:]} divided by {factor}"
                )
            chunk_depth = int(full.chunksize[0])
            chunk_bytes = max(
                chunk_bytes, chunk_depth * full.shape[1] * full.shape[2] * full.dtype.itemsize
            )
            z_indices = pick_chunk_planes(full.shape[0], chunk_depth, n_planes, self.n_chunks)
            jobs.append((tile, z_indices, chunk_depth, (small[1], small[2])))

        n_workers = self._worker_count(len(tiles), chunk_bytes)
        logger.info(
            f"Destriping {sum(len(job[1]) for job in jobs)} planes of {len(tiles)} tiles at "
            f"level {FULL_RESOLUTION_LEVEL} ({n_planes} planes per tile from up to "
            f"{self.n_chunks} chunks), {n_workers} workers, then block mean to level {level}"
        )
        results = self._run(base_path, jobs, factor, n_workers)

        stack = np.zeros((sum(len(job[1]) for job in jobs), max_h, max_w), dtype=np.float32)
        z_offsets, manifest, offset = {}, [], 0
        for index, ((tile, z_indices, _, shape), planes) in enumerate(zip(jobs, results)):
            end = offset + planes.shape[0]
            stack[offset:end, : shape[0], : shape[1]] = planes
            z_offsets[index] = (offset, end)
            manifest.append(
                TileRecord(
                    name=tile,
                    shape=tuple(shapes[tile]),
                    z_indices=tuple(int(z) for z in z_indices),
                    mean=float(planes.mean()),
                    padded=shape != (max_h, max_w),
                )
            )
            offset = end

        logger.info(
            f"Destriped stack: {stack.shape} min={float(stack.min()):.1f} "
            f"max={float(stack.max()):.1f}"
        )
        return FitStack(stack, z_offsets, n_planes, max_h, max_w, tuple(manifest))

    @staticmethod
    def _run(
        base_path: str,
        jobs: List[Tuple[str, np.ndarray, int, Tuple[int, int]]],
        factor: int,
        n_workers: int,
    ) -> List[np.ndarray]:
        """
        Destripes the planes of every tile, in worker processes if more than one.

        Parameters
        ----------
        base_path: str
            Channel folder with the zarr tiles.
        jobs: List[Tuple[str, np.ndarray, int, Tuple[int, int]]]
            Per tile: name, Z indices, chunk depth and estimation-level shape.
        factor: int
            Downsampling factor.
        n_workers: int
            Worker processes.

        Returns
        -------
        List[np.ndarray]
            Destriped planes of each tile, in the order of jobs.
        """
        if n_workers == 1:
            return [
                destripe_tile_planes(base_path, tile, z_indices, depth, factor, shape)
                for tile, z_indices, depth, shape in jobs
            ]

        # spawn: the parent has already loaded jax, which is not fork-safe.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=context) as pool:
            futures = [
                pool.submit(destripe_tile_planes, base_path, tile, z_indices, depth, factor, shape)
                for tile, z_indices, depth, shape in jobs
            ]
            results = []
            for done, future in enumerate(futures, 1):
                results.append(future.result())
                logger.info(f"Destriped {done}/{len(jobs)} tiles")
        return results


def _destripe_version() -> Optional[str]:
    """
    Version of the installed aind-smartspim-destripe package.

    Returns
    -------
    Optional[str]
        The version, or None if the package is not installed.
    """
    try:
        from aind_smartspim_destripe import __version__
    except ImportError:
        return None
    return __version__
