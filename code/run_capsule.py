"""
Run file for flatfield estimation
"""

import argparse
import json
import logging
import os
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from aind_data_schema.components.identifiers import Code
from aind_data_schema.core.processing import DataProcess, ProcessName, ProcessStage
from aind_flatfield_correction.core.basicpy.config import get_cpu_limit
from aind_smartspim_flatfield_estimation import estimation, utils
from aind_smartspim_flatfield_estimation.__init__ import (
    __maintainers__,
    __pipeline_name__,
    __pipeline_version__,
    __title__,
    __url__,
    __version__,
)
from log_schema import setup_logging

logger = logging.getLogger(__name__)

# Defaults of the capsule inputs. See parse_args.
# Microscope darkfield, relative to the data folder. The flats are valid
# only with the darkfield written next to them (estimated_dark_laser_*),
# which is this file unless the package rebuilt it from the darkest tiles.
DEFAULT_DARKFIELD_RELATIVE_PATH = "derivatives/DarkMaster_cropped.tif"
# Zarr multiscale level used for the fit.
DEFAULT_PYRAMID_LEVEL = 2
# Budget of the parameter search PER CALL, that is per channel and laser
# side (calls run one after the other). The package skips the search
# when its projected cost is more than half of this (60 min). The
# search is mandatory here.
DEFAULT_SEARCH_BUDGET_MINUTES = 120.0


# Seconds between CPU/RAM samples stored in processing.json for this step.
# Keep large: every sample adds 360 B to the file (target < 100 KB total).
RESOURCE_MONITOR_INTERVAL_SECONDS = 300.0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parses the inputs of the capsule.

    Parameters
    -----------
    argv: Optional[List[str]]
        Arguments to parse. Default: sys.argv[1:]

    Returns
    -----------
    argparse.Namespace
        Namespace with darkfield_relative_path, pyramid_level,
        search_budget_minutes and the CorrectionOptions fields.
    """
    defaults = estimation.CorrectionOptions()
    parser = argparse.ArgumentParser(description="Flatfield estimation for SmartSPIM datasets")
    parser.add_argument(
        "--darkfield-relative-path",
        default=DEFAULT_DARKFIELD_RELATIVE_PATH,
        help="Microscope darkfield, relative to the data folder. "
        f"Default: {DEFAULT_DARKFIELD_RELATIVE_PATH}",
    )
    parser.add_argument(
        "--pyramid-level",
        type=int,
        default=DEFAULT_PYRAMID_LEVEL,
        help=f"Zarr multiscale level used for the fit. Default: {DEFAULT_PYRAMID_LEVEL}",
    )
    parser.add_argument(
        "--search-budget-minutes",
        type=float,
        default=DEFAULT_SEARCH_BUDGET_MINUTES,
        help="Budget of the parameter search of each channel and laser side. "
        "The package skips the search if its projected cost is more than half of it. "
        f"Default: {DEFAULT_SEARCH_BUDGET_MINUTES:g}",
    )

    parser.add_argument(
        "--scale-flatfield",
        action=argparse.BooleanOptionalAction,
        default=defaults.scale_flatfield,
        help="Save the flatfield with its --scale-percentile at 1 instead of its mean, "
        "so the correction almost only brightens. Default: on",
    )
    parser.add_argument(
        "--scale-percentile",
        type=float,
        default=defaults.scale_percentile,
        help=f"Percentile of the flatfield mapped to 1, in (0, 100]. "
        f"Default: {defaults.scale_percentile:g}",
    )
    parser.add_argument(
        "--drop-concentrated-planes",
        action=argparse.BooleanOptionalAction,
        default=defaults.drop_concentrated_planes,
        help="Drop the bright planes with one dominant bright region before the fit, "
        "only when the pre-fit check finds concentrated signal. Default: on",
    )
    parser.add_argument(
        "--darkmap-when-dark-matters",
        action=argparse.BooleanOptionalAction,
        default=defaults.darkmap_when_dark_matters,
        help="Rebuild the darkfield from the darkest tiles when the pre-fit check finds "
        "that the darkfield matters, and use it if it passes its checks. Default: on",
    )
    parser.add_argument(
        "--share-column-profile",
        action=argparse.BooleanOptionalAction,
        default=defaults.share_column_profile,
        help="Give the flats of both laser sides of a channel the same left-to-right "
        "profile (geometric mean of the sides'), keeping each side's top-to-bottom "
        "shape. Removes the tissue-layout slope a one-side fit learns. Default: on",
    )
    parser.add_argument(
        "--column-profile-method",
        choices=estimation.COLUMN_PROFILE_METHODS,
        default=defaults.column_profile_method,
        help="How --share-column-profile removes the tissue-layout tilt: 'symmetric' keeps the "
        "symmetric part of each side's own left-to-right profile (works per side); 'mirror' "
        "uses the geometric mean of the sides' profiles (needs two sides). "
        f"Default: {defaults.column_profile_method}",
    )
    parser.add_argument(
        "--darkmap-n-tiles",
        type=int,
        default=defaults.darkmap_n_tiles,
        help=f"Number of darkest tiles the darkfield is rebuilt from. "
        f"Default: {defaults.darkmap_n_tiles}",
    )

    args = parser.parse_args(argv)

    if not 0 < args.scale_percentile <= 100:
        parser.error("--scale-percentile must be in (0, 100]")

    if args.darkmap_n_tiles < 1:
        parser.error("--darkmap-n-tiles must be 1 or greater")

    if args.pyramid_level < 0:
        parser.error("--pyramid-level must be 0 or greater")

    if args.search_budget_minutes <= 0:
        parser.error("--search-budget-minutes must be greater than 0")

    return args


def save_dict_as_json(filename: str, dictionary: dict) -> None:
    """
    Saves a dictionary as a json file.

    Parameters
    ------------------------

    filename: str
        Name of the json file.

    dictionary: dict
        Dictionary that will be saved as json.

    """

    if dictionary is None:
        dictionary = {}

    with open(filename, "w") as json_file:
        json.dump(dictionary, json_file, indent=4)


def validate_capsule_inputs(input_elements: List[str]) -> List[str]:
    """
    Validates input elemts for a capsule in
    Code Ocean.

    Parameters
    -----------
    input_elements: List[str]
        Input elements for the capsule. This
        could be sets of files or folders.

    Returns
    -----------
    List[str]
        List of missing files
    """

    missing_inputs = []
    for required_input_element in input_elements:
        required_input_element = Path(required_input_element)

        if not required_input_element.exists():
            missing_inputs.append(str(required_input_element))

    return missing_inputs


def get_channel(channel_config_path: Path) -> Tuple[str, str]:
    """
    Gets the channel name and the folder with its tiles.

    Parameters
    -----------
    channel_config_path: Path
        Either a preprocess_<channel>.json file with the keys
        input_data and channel, or a Ex_*_Em_* folder.

    Returns
    -----------
    Tuple[str, str]
        Channel name and path to the channel folder.
    """
    channel_name = channel_config_path.stem
    channel_path = str(channel_config_path)

    if channel_config_path.suffix == ".json":
        channel_config = utils.read_json_as_dict(filepath=channel_config_path)
        channel_name = channel_config.get("channel")
        input_data = channel_config.get("input_data")

        if not channel_name or not input_data:
            raise ValueError(
                f"{channel_config_path} must have the keys 'channel' and 'input_data'."
            )

        channel_path = f"{input_data}/{channel_name}"

    return channel_name, channel_path


def summarize_darkmap(darkmap: Optional[dict]) -> Optional[dict]:
    """
    Keeps the darkfield rebuild decision of the package sidecar, without
    the per-tile details, for processing.json.

    Parameters
    -----------
    darkmap: Optional[dict]
        The "darkmap" record of the package sidecar.

    Returns
    -----------
    Optional[dict]
        enabled, applied, passed, reason, used, failed and the warnings of
        the rebuilt darkfield's checks. None without a record.
    """
    if darkmap is None:
        return None

    summary = {
        key: darkmap[key]
        for key in ("enabled", "applied", "passed", "reason", "used", "failed")
        if key in darkmap
    }
    if "report" in darkmap:
        summary["warnings"] = (darkmap["report"] or {}).get("warnings", [])

    return summary


def update_output_parameters(data_process: DataProcess, **values) -> None:
    """
    Adds or replaces keys of a processing record's output_parameters.

    Parameters
    -----------
    data_process: DataProcess
        Processing record to update.

    values:
        Keys and values to set.
    """
    parameters = data_process.output_parameters
    current = parameters.model_dump() if hasattr(parameters, "model_dump") else dict(parameters)
    data_process.output_parameters = {**current, **values}


def share_channel_column_profile(
    channel_sides: List[Tuple[str, DataProcess, estimation.EstimationReport, Path]],
    channel_name: str,
    results_folder: Path,
    options: estimation.CorrectionOptions,
) -> None:
    """
    Removes the tissue-layout tilt from the column (left-to-right) profile
    of the flats of the laser sides of one channel and rewrites their tifs
    (estimation.share_column_profile, options.column_profile_method:
    "symmetric" works per side, "mirror" needs two sides).

    The per-side tifs written by estimate_channel_side are replaced by
    the result of estimation.share_column_profile; the package's per-side
    flatfields stay in the estimation folders. The decision is recorded
    in each side's processing record (output_parameters column_profile).

    Parameters
    -----------
    channel_sides: List[Tuple[str, DataProcess, EstimationReport, Path]]
        Side, processing record, package report and full-resolution
        flatfield (.npy) of each finished side of the channel.

    channel_name: str
        Channel name used in the file names.

    results_folder: Path
        Capsule results folder.

    options: CorrectionOptions
        share_column_profile turns the step on; column_profile_method
        chooses it; scale_percentile is the percentile mapped to 1 again
        when the package scaled the flats.
    """
    method = options.column_profile_method
    if not options.share_column_profile:
        record = {"applied": False, "reason": "--no-share-column-profile"}
    elif not channel_sides:
        record = {"applied": False, "reason": "no laser side has tiles"}
    elif method == "mirror" and len(channel_sides) < 2:
        record = {"applied": False, "reason": "only one laser side has tiles (mirror needs two)"}
    else:
        record = None

    if record is not None:
        for _, data_process, _, _ in channel_sides:
            update_output_parameters(data_process, column_profile=record)
        return

    scaled = all(report.flatfield_scaled for _, _, report, _ in channel_sides)
    flats = {side: np.load(path) for side, _, _, path in channel_sides}
    shared, report = estimation.share_column_profile(
        flats, scale_percentile=options.scale_percentile if scaled else None, method=method
    )
    for side, data_process, _, _ in channel_sides:
        output_flat = estimation.write_flat_array(shared[side], channel_name, side, results_folder)
        update_output_parameters(data_process, flatfield_paths=[output_flat], column_profile=report)
        data_process.notes = (data_process.notes or "") + (
            f". Tissue-layout tilt removed from the column profile ({method}; left-to-right "
            f"range {report['column_range_before'][side]:.2f} -> "
            f"{report['column_range_after'][side]:.2f}, tilt "
            f"{report['tilt_removed_range'][side]:.2f})"
        )
    logger.info(
        f"Removed the tissue-layout tilt from the column profiles of channel {channel_name} "
        f"({method}, sides {report['sides']})",
        extra={"channel": channel_name, "column_profile": report},
    )


def estimate_channel_side(
    channel_config_path: Path,
    side: str,
    tile_ids: List[str],
    darkfield_path: Path,
    results_folder: Path,
    cpu_count: int,
    pyramid_level: int,
    search_budget_minutes: float,
    options: estimation.CorrectionOptions = estimation.CorrectionOptions(),
) -> Tuple[DataProcess, estimation.EstimationReport, str]:
    """
    Estimates the flatfield of one laser side of one channel and
    writes its flatfield tif and the darkfield tif it was estimated with.

    Parameters
    -----------
    channel_config_path: Path
        Channel configuration. See get_channel.

    side: str
        Laser side, as in laser_tiles.json.

    tile_ids: List[str]
        Ids (<X>_<Y>) of the tiles acquired with this side.

    darkfield_path: Path
        Path to the microscope darkfield.

    results_folder: Path
        Capsule results folder.

    cpu_count: int
        Number of cores available to the capsule.

    pyramid_level: int
        Zarr multiscale level used for the fit.

    search_budget_minutes: float
        Budget of the parameter search of this call.

    options: CorrectionOptions
        Scaling, plane filter and darkfield rebuild options.

    Returns
    -----------
    Tuple[DataProcess, EstimationReport, str]
        Provenance, report from the package and the channel name
        with its side, for example Ex_488_Em_525_side_0.
    """
    channel_name, channel_path = get_channel(channel_config_path)
    label = f"{channel_name}_side_{side}"
    logger.info(f"Computing flats for channel: {channel_name}, side: {side}")

    # One folder per side: the package overwrites its run log
    # (metadata/estimation.log) in the output folder.
    estimation_folder = results_folder.joinpath(
        "flatfield_estimation", channel_name, f"side_{side}"
    )

    start_time = datetime.now(timezone.utc)
    resource_monitor = utils.ResourceMonitor(
        interval_seconds=RESOURCE_MONITOR_INTERVAL_SECONDS
    ).start()

    try:
        estimation.run_estimate(
            estimation.build_estimate_argv(
                channel_path=channel_path,
                darkfield_path=str(darkfield_path),
                output_folder=str(estimation_folder),
                output_name=label,
                pyramid_level=pyramid_level,
                max_search_minutes=search_budget_minutes,
                tile_pattern=estimation.build_tile_pattern(tile_ids),
                options=options,
            )
        )
    finally:
        resource_monitor.stop()

    end_time = datetime.now(timezone.utc)

    report = estimation.read_estimation_report(
        estimation_folder.joinpath(f"flatfield_{label}.json")
    )
    output_flat = estimation.write_flat(
        flatfield_path=estimation_folder.joinpath(f"flatfield_{label}_level0.npy"),
        channel_name=channel_name,
        side=side,
        results_folder=results_folder,
    )
    # The flatfield is valid only with the darkfield it was estimated with.
    output_dark = estimation.write_dark(
        darkfield_path=estimation_folder.joinpath(f"darkfield_{label}_level0.npy"),
        channel_name=channel_name,
        side=side,
        results_folder=results_folder,
    )

    notes = f"Flatfield estimation for channel {channel_name}, side {side}"
    if report.suspicious:
        notes += f". SUSPICIOUS FLATFIELD: {'; '.join(report.guard_reasons)}"
        logger.warning(
            f"Suspicious flatfield for channel {channel_name}, side {side}",
            extra={"channel": channel_name, "side": side, "reasons": report.guard_reasons},
        )
    if report.search_skipped:
        notes += f". PARAMETER SEARCH SKIPPED: {report.search_reason}"
    if report.darkfield_replaced:
        notes += (
            ". DARKFIELD REBUILT FROM THE DARKEST TILES: the flatfield must be applied "
            f"with {Path(output_dark).name}, not with {Path(darkfield_path).name}"
        )
        logger.warning(
            f"Darkfield rebuilt from the darkest tiles for channel {channel_name}, side {side}",
            extra={"channel": channel_name, "side": side, "darkfield_path": output_dark},
        )
    if report.darkfield_rebuild_failed:
        reason = (report.sidecar.get("darkmap") or {}).get("reason")
        notes += f". DARKFIELD MATTERS BUT THE REBUILT ONE FAILED ITS CHECKS: {reason}"
        logger.warning(
            f"The darkfield matters but the rebuilt one failed its checks for channel "
            f"{channel_name}, side {side}; the microscope darkfield is kept",
            extra={"channel": channel_name, "side": side, "reason": reason},
        )
    if options.scale_flatfield and not report.flatfield_scaled:
        reason = (report.sidecar.get("scaling") or {}).get("reason")
        notes += f". FLATFIELD NOT SCALED: {reason}"
        logger.warning(
            f"The flatfield was not scaled for channel {channel_name}, side {side}",
            extra={"channel": channel_name, "side": side, "reason": reason},
        )
    if report.planes_dropped:
        notes += f". {report.planes_dropped} PLANES WITH CONCENTRATED SIGNAL DROPPED"
        logger.warning(
            f"Dropped {report.planes_dropped} planes with concentrated signal "
            f"for channel {channel_name}, side {side}",
            extra={"channel": channel_name, "side": side},
        )

    data_process = DataProcess(
        process_type=ProcessName.IMAGE_FLAT_FIELD_CORRECTION,
        name=f"Flatfield estimation - {label}",
        stage=ProcessStage.PROCESSING,
        code=Code(url=__url__, name=__title__, version=__version__),
        experimenters=__maintainers__,
        pipeline_name=__pipeline_name__,
        start_date_time=start_time,
        end_date_time=end_time,
        output_path=str(results_folder),
        output_parameters={
            "flatfield_paths": [output_flat],
            "darkfield_paths": [output_dark],
            "input_location": channel_path,
            "side": side,
            "n_tiles": len(tile_ids),
            "darkfield_path": str(darkfield_path),
            "correction_options": asdict(options),
            "estimation_folder": str(estimation_folder),
            "flatfield_params": report.params,
            "basic_config": report.sidecar.get("basic_config"),
            "search": report.sidecar.get("search"),
            "flatfield_stats": report.sidecar.get("flatfield_stats"),
            "scaling": report.sidecar.get("scaling"),
            "checks": report.sidecar.get("checks"),
            "plane_filter": report.sidecar.get("plane_filter"),
            # Summary only: the full record (checks before the rebuild, the
            # darkest plane of every tile) is in the package sidecar.
            "darkmap": summarize_darkmap(report.sidecar.get("darkmap")),
            "sidecar_path": str(estimation_folder.joinpath(f"flatfield_{label}.json")),
            "pyramid_level": report.sidecar.get("pyramid_level"),
            "duration_seconds": (end_time - start_time).total_seconds(),
        },
        resources=resource_monitor.to_resource_usage(cpu_cores=int(cpu_count)),
        notes=notes,
    )

    return data_process, report, label


def run_estimation(
    data_folder: Path,
    results_folder: Path,
    darkfield_relative_path: str = DEFAULT_DARKFIELD_RELATIVE_PATH,
    pyramid_level: int = DEFAULT_PYRAMID_LEVEL,
    search_budget_minutes: float = DEFAULT_SEARCH_BUDGET_MINUTES,
    options: estimation.CorrectionOptions = estimation.CorrectionOptions(),
) -> None:
    """
    Estimates the flatfields of every laser side of every channel
    of the dataset.

    All the outputs are written before a skipped parameter search
    raises an error. A suspicious flatfield is only logged and flagged
    in the processing notes. This way the outputs
    can be inspected.

    Parameters
    -----------
    data_folder: Path
        Capsule data folder.

    results_folder: Path
        Capsule results folder.

    darkfield_relative_path: str
        Microscope darkfield, relative to the data folder.

    pyramid_level: int
        Zarr multiscale level used for the fit.

    search_budget_minutes: float
        Budget of the parameter search of each channel and laser side.

    options: CorrectionOptions
        Scaling, plane filter and darkfield rebuild options.

    Raises
    -----------
    ValueError:
        If a required input is missing.

    FileNotFoundError:
        If there are no channel configuration files.

    SearchSkippedError:
        If the package did not run the parameter search.
    """
    darkfield_path = data_folder.joinpath(darkfield_relative_path)

    # It is assumed that these files will be in the data folder
    missing_files = validate_capsule_inputs(
        [
            f"{data_folder}/metadata.json",
            f"{data_folder}/data_description.json",
            str(darkfield_path),
        ]
    )

    if len(missing_files):
        msg = f"We miss the following files in the capsule input: {missing_files}"
        raise ValueError(msg)

    # Dispatcher generates preprocess_{channel_name}.json files
    # These are split to instantiate a single machine per channel
    channel_config_paths = list(data_folder.glob("preprocess_*.json"))

    if not channel_config_paths:
        logger.warning("No preprocess_*.json configs found, searching for Ex_*_Em_* configs...")
        channel_config_paths = list(data_folder.glob("Ex_*_Em_*"))

    if not channel_config_paths:
        raise FileNotFoundError(
            f"No channel configuration files found in {data_folder}. "
            "Expected files matching 'preprocess_*.json' or 'Ex_*_Em_*'."
        )

    metadata_folder = results_folder.joinpath("metadata")
    utils.create_folder(str(metadata_folder))

    laser_sides = utils.get_col_rows_per_laser(
        metadata_json_path=data_folder.joinpath("metadata.json")
    )
    logger.info(
        f"Computed tile layout for {len(laser_sides)} lasers",
        extra={"lasers": list(laser_sides.keys())},
    )
    save_dict_as_json(
        filename=str(results_folder.joinpath("laser_tiles.json")),
        dictionary=laser_sides,
    )

    cpu_count = get_cpu_limit()
    data_processes = []
    search_skipped = {}

    try:
        for channel_config_path in channel_config_paths:
            channel_name, _ = get_channel(channel_config_path)
            channel_sides = []
            for side, tile_ids in sorted(laser_sides.items()):
                if not tile_ids:
                    logger.warning(f"Laser side {side} has no tiles, skipping its flatfield")
                    continue

                data_process, report, label = estimate_channel_side(
                    channel_config_path=channel_config_path,
                    side=side,
                    tile_ids=tile_ids,
                    darkfield_path=darkfield_path,
                    results_folder=results_folder,
                    cpu_count=cpu_count,
                    pyramid_level=pyramid_level,
                    search_budget_minutes=search_budget_minutes,
                    options=options,
                )
                data_processes.append(data_process)
                channel_sides.append(
                    (
                        side,
                        data_process,
                        report,
                        results_folder.joinpath(
                            "flatfield_estimation",
                            channel_name,
                            f"side_{side}",
                            f"flatfield_{label}_level0.npy",
                        ),
                    )
                )

                if report.search_skipped:
                    search_skipped[label] = report.search_reason

            share_channel_column_profile(channel_sides, channel_name, results_folder, options)
    finally:
        # Keeps the provenance of the flatfields that finished
        if data_processes:
            utils.generate_processing(
                data_processes=data_processes,
                dest_processing=metadata_folder,
                pipeline_name=__pipeline_name__,
                pipeline_version=__pipeline_version__,
                pipeline_url="https://github.com/AllenNeuralDynamics/aind-smartspim-pipeline",
            )

    if not data_processes:
        raise ValueError(f"No laser side has tiles in {data_folder}/metadata.json")

    if search_skipped:
        logger.error(f"Parameter search skipped: {search_skipped}")

    if search_skipped:
        raise estimation.SearchSkippedError(search_skipped)


def main(argv: Optional[List[str]] = None):
    """
    Main function

    Parameters
    -----------
    argv: Optional[List[str]]
        Command-line arguments. Default: sys.argv[1:]
    """
    args = parse_args(argv)
    options = estimation.CorrectionOptions(
        scale_flatfield=args.scale_flatfield,
        scale_percentile=args.scale_percentile,
        drop_concentrated_planes=args.drop_concentrated_planes,
        darkmap_when_dark_matters=args.darkmap_when_dark_matters,
        darkmap_n_tiles=args.darkmap_n_tiles,
        share_column_profile=args.share_column_profile,
        column_profile_method=args.column_profile_method,
    )

    setup_logging(
        model={
            "pipeline_name": __pipeline_name__,
            "process_name": __title__,
            "software_name": __title__,
            "software_version": __version__,
        }
    )

    stage_start_time = time.monotonic()
    data_folder = Path(os.path.abspath("../data"))
    results_folder = Path(os.path.abspath("../results"))

    dataset_name = utils.read_json_as_dict(
        filepath=data_folder.joinpath("data_description.json")
    ).get("name")

    try:
        logger.info(
            "Flatfield estimation started",
            extra={
                "event_type": "stage_start",
                "dataset_name": dataset_name,
                "data_folder": str(data_folder),
                "results_folder": str(results_folder),
                "pyramid_level": args.pyramid_level,
                "search_budget_minutes": args.search_budget_minutes,
                "darkfield_relative_path": args.darkfield_relative_path,
                "correction_options": asdict(options),
            },
        )

        run_estimation(
            data_folder=data_folder,
            results_folder=results_folder,
            darkfield_relative_path=args.darkfield_relative_path,
            pyramid_level=args.pyramid_level,
            search_budget_minutes=args.search_budget_minutes,
            options=options,
        )

        logger.info(
            "Flatfield estimation completed",
            extra={
                "event_type": "stage_complete",
                "dataset_name": dataset_name,
                "duration_seconds": round(time.monotonic() - stage_start_time, 3),
            },
        )
    except Exception as e:
        logger.error(
            "Flatfield estimation failed",
            exc_info=True,
            extra={
                "event_type": "stage_failure",
                "error": f"{type(e).__name__}: {e}",
                "dataset_name": dataset_name,
                "duration_seconds": round(time.monotonic() - stage_start_time, 3),
            },
        )
        raise


if __name__ == "__main__":
    main()
