"""
Thin layer between the SmartSPIM capsule and the
aind-flatfield-correction package. The package estimates the
flatfield. This module builds its arguments, reads its report and
writes the files that the SmartSPIM destripe capsule expects.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import tifffile as tif

from aind_smartspim_flatfield_estimation._types import PathLike

# Default selection of the tiles: every zarr in the channel folder.
TILE_PATTERN = r"\.zarr$"
# Keys of the package sidecar that must exist. A renamed key must not
# silently become "not suspicious".
REQUIRED_SIDECAR_KEYS = ("suspicious", "guard", "params", "scaling", "plane_filter", "darkmap")


class FlatfieldEstimationError(RuntimeError):
    """Base class for estimation problems found after a run."""


class SearchSkippedError(FlatfieldEstimationError):
    """The package did not run the parameter search."""

    def __init__(self, reason_by_channel: Dict[str, str]):
        self.reason_by_channel = reason_by_channel
        details = "; ".join(f"{channel}: {reason}" for channel, reason in reason_by_channel.items())
        super().__init__(f"Parameter search skipped. {details}")


@dataclass(frozen=True)
class CorrectionOptions:
    """
    Options of the package estimation that the capsule sets explicitly,
    so that a change of a package default does not change the capsule.

    Attributes
    ----------
    scale_flatfield: bool
        True to save the flatfield with its scale_percentile at 1
        instead of its mean, so the correction almost only brightens.
        Default: True
    scale_percentile: float
        Percentile of the flatfield mapped to 1, in (0, 100].
        Default: 99.9, the package default.
    drop_concentrated_planes: bool
        True to drop the bright planes with one dominant bright region
        before the fit. The package drops them only when its pre-fit
        check finds concentrated signal. Default: True
    darkmap_when_dark_matters: bool
        True to rebuild the darkfield from the darkest tiles when the
        pre-fit check finds that the darkfield matters. The rebuilt
        darkfield is used only if it passes its own checks. Default: True
    darkmap_n_tiles: int
        Number of darkest tiles the darkfield is rebuilt from.
        Default: 12, the package default.
    share_column_profile: bool
        Capsule-side, not passed to the package. True to remove the
        tissue-layout tilt from the left-to-right (column) profile of each
        laser side's flat (its symmetric part is kept), while each side
        keeps its own top-to-bottom shape. See share_column_profile.
        Default: True
    destripe_before_fit: bool
        Capsule-side, passed to the package as its stack loader. True to
        fit the flatfield on planes destriped at full resolution with the
        destripe capsule's filter, then block-averaged to the estimation
        level: the images the flatfield is applied to. See
        destripe.DestripedStackLoader. Default: True
    smoothness_flatfield: float
        Configured smoothness_flatfield of the package, passed with
        --basic-config. It is the fallback: the package uses it when the
        search winner does not hold up on more planes, or when the winner
        fails the plausibility check and is refitted. It is also the
        incumbent that every search candidate must beat, and the reference
        of the check that rejects an over-smoothed flat. Default: 5.0
        (the best SmartSPIM flats are at 4 to 10; the package default, 1,
        gives blotchy flats).
    """

    scale_flatfield: bool = True
    scale_percentile: float = 99.9
    drop_concentrated_planes: bool = True
    darkmap_when_dark_matters: bool = True
    darkmap_n_tiles: int = 12
    share_column_profile: bool = True
    destripe_before_fit: bool = True
    smoothness_flatfield: float = 5.0


@dataclass
class EstimationReport:
    """
    What the package recorded about one flatfield estimation.

    Attributes
    ----------
    suspicious: bool
        True if the plausibility check failed.
    guard_reasons: List[str]
        One reason per failed plausibility check.
    search_reason: Optional[str]
        None if the parameter search ran. Otherwise the reason it did not.
    params: dict
        Parameters used for the final fit.
    sidecar: dict
        The complete sidecar json written by the package.
    """

    suspicious: bool
    guard_reasons: List[str]
    search_reason: Optional[str]
    params: dict
    sidecar: dict = field(repr=False)

    @property
    def search_skipped(self) -> bool:
        """True if the parameter search did not run."""
        return self.search_reason is not None

    @property
    def darkfield_replaced(self) -> bool:
        """True if the package used a darkfield rebuilt from the darkest tiles."""
        return bool((self.sidecar.get("darkmap") or {}).get("applied"))

    @property
    def darkfield_rebuild_failed(self) -> bool:
        """True if the darkfield mattered but the rebuilt one failed its checks."""
        return (self.sidecar.get("darkmap") or {}).get("passed") is False

    @property
    def flatfield_scaled(self) -> bool:
        """True if the package scaled the flatfield."""
        return bool((self.sidecar.get("scaling") or {}).get("applied"))

    @property
    def planes_dropped(self) -> int:
        """Number of planes the concentrated-signal filter dropped."""
        plane_filter = self.sidecar.get("plane_filter") or {}
        return int(plane_filter.get("n_dropped", 0)) if plane_filter.get("applied") else 0


def build_tile_pattern(tile_ids: Sequence[str]) -> str:
    """
    Builds the regex that selects the tiles of one laser side.

    Tile folders are named <X>_<Y>.ome.zarr, and laser_tiles.json
    lists the <X>_<Y> ids of each side.

    Parameters
    ----------
    tile_ids: Sequence[str]
        Tile ids of one side, for example "345020_229180".

    Raises
    ------
    ValueError:
        If there are no tile ids.

    Returns
    -------
    str
        Regex for the --tile-pattern argument of the package.
    """
    if not tile_ids:
        raise ValueError("At least one tile id is needed to build a tile pattern.")

    alternatives = "|".join(re.escape(tile_id) for tile_id in sorted(tile_ids))
    return rf"^(?:{alternatives})\.ome\.zarr$"


def build_estimate_argv(
    channel_path: str,
    darkfield_path: str,
    output_folder: str,
    output_name: str,
    pyramid_level: int,
    max_search_minutes: float,
    validate: bool = True,
    tile_pattern: str = TILE_PATTERN,
    options: CorrectionOptions = CorrectionOptions(),
) -> List[str]:
    """
    Builds the command-line arguments for the package estimation.

    The list never has --skip-search. The parameter
    search is mandatory. --upsample is always passed: the capsule reads
    the full-resolution flatfield and darkfield.

    Parameters
    ----------
    channel_path: str
        Folder (local or s3://) with the zarr tiles of one channel.
    darkfield_path: str
        Path to the microscope darkfield image.
    output_folder: str
        Folder where the package writes its products.
    output_name: str
        Name of the package products, for example the channel name.
    pyramid_level: int
        Multiscale level used in the estimation.
    max_search_minutes: float
        Budget of the parameter search of one call. The package skips
        the search when its projected cost is more than half of this.
    validate: bool
        True to write the validation figures. Default: True
    tile_pattern: str
        Regex that selects the tiles. Default: all the zarr tiles.
        Use build_tile_pattern to select the tiles of one side.
    options: CorrectionOptions
        Scaling, plane filter, darkfield rebuild and fallback smoothness
        options. Every one is passed explicitly. Default: CorrectionOptions()

    Returns
    -------
    List[str]
        Arguments for aind_flatfield_correction ... cli.main
    """
    argv = [
        str(channel_path),
        "--tile-pattern",
        tile_pattern,
        "--output-name",
        output_name,
        "--output-folder",
        str(output_folder),
        "--pyramid-level",
        str(pyramid_level),
        "--darkfield-image",
        str(darkfield_path),
        "--method",
        "fit",
        "--max-search-minutes",
        str(max_search_minutes),
        "--upsample",
        "--scale-flatfield" if options.scale_flatfield else "--no-scale-flatfield",
        "--scale-percentile",
        str(options.scale_percentile),
        "--darkmap-n-tiles",
        str(options.darkmap_n_tiles),
        # Merged over the package's solver defaults: only the smoothness changes.
        "--basic-config",
        json.dumps({"smoothness_flatfield": float(options.smoothness_flatfield)}),
    ]

    if options.drop_concentrated_planes:
        argv.append("--drop-concentrated-planes")

    if options.darkmap_when_dark_matters:
        argv.append("--darkmap-when-dark-matters")

    if validate:
        argv.append("--validate")

    return argv


def run_estimate(argv: List[str], stack_loader: Optional[Callable] = None) -> None:
    """
    Runs the package estimation.

    Parameters
    ----------
    argv: List[str]
        Arguments from build_estimate_argv.
    stack_loader: Optional[Callable]
        Reads the fitting stack instead of the package loader, for
        example a destripe.DestripedStackLoader. Default: None, the
        package reads the tiles as they are.
    """
    # Imported here because the package loads jax, which is slow.
    from aind_flatfield_correction.core.basicpy.cli import main

    try:
        main(argv, stack_loader=stack_loader)
    except SystemExit as error:
        # argparse exits with SystemExit, which is not an Exception and
        # would skip the stage_failure log of the capsule.
        if error.code not in (None, 0):
            raise FlatfieldEstimationError(
                f"The package exited with code {error.code!r} for arguments {argv}"
            ) from error


def read_estimation_report(sidecar_path: PathLike) -> EstimationReport:
    """
    Reads the sidecar json that the package writes after an estimation.

    Parameters
    ----------
    sidecar_path: str
        Path to flatfield_<name>.json

    Raises
    ------
    FileNotFoundError:
        If the sidecar does not exist. The package did not finish.
    ValueError:
        If the sidecar misses a required key. The package format
        might have changed.

    Returns
    -------
    EstimationReport
        Verdicts of the plausibility check and the parameter search.
    """
    sidecar_path = Path(sidecar_path)

    if not sidecar_path.exists():
        raise FileNotFoundError(f"The package did not write {sidecar_path}. Check its log.")

    with open(sidecar_path) as sidecar_file:
        sidecar = json.load(sidecar_file)

    missing = [key for key in REQUIRED_SIDECAR_KEYS if key not in sidecar]
    if missing:
        raise ValueError(f"The sidecar {sidecar_path} misses the keys {missing}.")

    return EstimationReport(
        suspicious=bool(sidecar["suspicious"]),
        guard_reasons=list((sidecar.get("guard") or {}).get("reasons", [])),
        search_reason=(sidecar.get("search") or {}).get("reason"),
        params=sidecar["params"] or {},
        sidecar=sidecar,
    )


def share_column_profile(
    flats: Dict[str, np.ndarray], scale_percentile: Optional[float] = None
) -> Tuple[Dict[str, np.ndarray], dict]:
    """
    Removes the tissue-layout tilt from the left-to-right profile of the
    flats of the laser sides.

    SmartSPIM lights each tile from one side. The two light sheets have
    their own optics, so the top-to-bottom shape of the illumination
    differs between the sides, and each side gets its own flatfield. Left
    to right, along the propagation of the sheet, the illumination is even
    and the camera vignetting is shared and symmetric about the centre of
    the field. A flat fitted on one side's tiles cannot tell that profile
    from the layout of the tissue in those tiles: the tiles of the left
    side see background on their left and tissue on their right, the
    tiles of the right side the mirror image. That layout becomes a
    one-way left-to-right tilt in each side's flat, which the correction
    turns into seams between neighbouring tiles.

    Each side's column profile c_s(x) (mean over rows, divided by the
    mean) is replaced by its symmetric part,

        S_s(x) = sqrt(c_s(x) c_s(W-1-x))
        flat'_s(y, x) = flat_s(y, x) * S_s(x) / c_s(x)

    In log, S_s is the mean of the profile and its mirror image: the
    one-way tilt cancels, the symmetric vignetting is kept. Each column of
    the flat is scaled by one factor, so every side keeps its top-to-bottom
    shape and its 2-D detail, and no other side is needed. The symmetric
    part cannot keep a real one-sided left-to-right falloff (an off-centre
    optical axis). On four SmartSPIM datasets (16 channels) the seams
    between neighbouring tiles went from 26% median (per-side flats) to
    3.3% (raw tiles 3.1%).

    Each result is then normalized again, its scale_percentile mapped to 1
    (as the package's scaling) or its mean to 1.

    Parameters
    ----------
    flats: Dict[str, np.ndarray]
        Full-resolution flatfield of each laser side, shape (height, width),
        all the same shape.
    scale_percentile: Optional[float]
        Percentile mapped to 1 after the change, or None to normalize to a
        mean of 1. Default: None

    Raises
    ------
    ValueError:
        With no flat, flats of different shapes, or a flat that is not
        finite and positive.

    Returns
    -------
    Tuple[Dict[str, np.ndarray], dict]
        The new flat of each side (float32, same shape), and a report: the
        left-to-right range (max / min) of each side's column profile
        before and after, the range of the tilt removed from each side
        (c_s / S_s), and the normalization.
    """
    if not flats:
        raise ValueError("The symmetric column profile needs the flat of one side at least.")

    arrays = {side: np.asarray(flat, dtype=np.float64) for side, flat in flats.items()}
    shapes = {flat.shape for flat in arrays.values()}
    if len(shapes) != 1 or len(next(iter(shapes))) != 2:
        raise ValueError(f"The flats must be 2-D with the same shape, got {shapes}.")
    for side, flat in arrays.items():
        if not np.all(np.isfinite(flat)) or flat.min() <= 0:
            raise ValueError(f"The flat of side {side} is not finite and positive.")

    profiles = {side: flat.mean(axis=0) / flat.mean() for side, flat in arrays.items()}
    symmetric = {side: np.sqrt(profile * profile[::-1]) for side, profile in profiles.items()}

    corrected, scales = {}, {}
    for side, flat in arrays.items():
        combined = flat / profiles[side][None, :] * symmetric[side][None, :]
        scale = (
            float(np.percentile(combined, scale_percentile))
            if scale_percentile is not None
            else float(combined.mean())
        )
        corrected[side] = (combined / scale).astype(np.float32)
        scales[side] = scale

    ratio = lambda profile: float(profile.max() / profile.min())  # noqa: E731
    report = {
        "applied": True,
        "method": "column profile = symmetric part of each side's own profile, sqrt(c(x) c(W-1-x))",
        "sides": sorted(arrays),
        "column_range_before": {side: ratio(profile) for side, profile in profiles.items()},
        "column_range_after": {side: ratio(profile) for side, profile in symmetric.items()},
        "tilt_removed_range": {side: ratio(profiles[side] / symmetric[side]) for side in profiles},
        "normalization": (
            f"percentile {scale_percentile:g} = 1" if scale_percentile is not None else "mean = 1"
        ),
        "scale": scales,
    }
    return corrected, report


def write_flat_array(
    flatfield: np.ndarray,
    channel_name: str,
    side: str,
    results_folder: PathLike,
) -> str:
    """
    Writes a flatfield array as the tif of one laser side of one channel.

    Parameters
    ----------
    flatfield: np.ndarray
        Full-resolution flatfield, shape (height, width).
    channel_name: str
        Channel name used in the file name.
    side: str
        Laser side, as in laser_tiles.json.
    results_folder: PathLike
        Folder where the tif file is written.

    Returns
    -------
    str
        Path of the written file.
    """
    output_path = str(
        Path(results_folder).joinpath(f"estimated_flat_laser_{channel_name}_side_{side}.tif")
    )
    tif.imwrite(output_path, np.asarray(flatfield, dtype=np.float32))

    return output_path


def write_flat(
    flatfield_path: PathLike,
    channel_name: str,
    side: str,
    results_folder: PathLike,
) -> str:
    """
    Writes the flatfield tif of one laser side of one channel. The
    flatfield is used for all the tiles acquired with that side.

    Parameters
    ----------
    flatfield_path: PathLike
        Path to the full-resolution flatfield (.npy) from the package.
    channel_name: str
        Channel name used in the file name.
    side: str
        Laser side, as in laser_tiles.json.
    results_folder: PathLike
        Folder where the tif file is written.

    Returns
    -------
    str
        Path of the written file.
    """
    return write_flat_array(np.load(flatfield_path), channel_name, side, results_folder)


def write_dark(
    darkfield_path: PathLike,
    channel_name: str,
    side: str,
    results_folder: PathLike,
) -> str:
    """
    Writes the darkfield tif of one laser side of one channel: the
    darkfield the package subtracted to estimate the flatfield. It is
    the microscope darkfield, or the one rebuilt from the darkest tiles
    when the darkfield matters and the rebuilt one passed its checks.
    The flatfield is valid only with this darkfield.

    Parameters
    ----------
    darkfield_path: PathLike
        Path to the full-resolution darkfield (.npy) from the package.
    channel_name: str
        Channel name used in the file name.
    side: str
        Laser side, as in laser_tiles.json.
    results_folder: PathLike
        Folder where the tif file is written.

    Returns
    -------
    str
        Path of the written file.
    """
    darkfield = np.load(darkfield_path).astype(np.float32)
    output_path = str(
        Path(results_folder).joinpath(f"estimated_dark_laser_{channel_name}_side_{side}.tif")
    )
    tif.imwrite(output_path, darkfield)

    return output_path
