# aind-smartspim-flatfield-estimation

![support](https://img.shields.io/badge/support-supported-brightgreen)

Retrospective flatfield estimation for SmartSPIM light-sheet microscopy data. When the microscope does not supply a measured flatfield, this capsule estimates one from the acquired tiles.

The estimation itself is done by the [aind-flatfield-correction](https://github.com/AllenNeuralDynamics/aind-flatfield-correction) package (BaSiCPy based). This repository only does the SmartSPIM specific work: it reads the capsule inputs, calls the package for each channel, writes the flatfield files that the SmartSPIM destripe capsule reads, and writes the AIND processing metadata.

A separate flatfield is computed for each channel (laser) and each laser side that has tiles. One flatfield file `estimated_flat_laser_<channel>_side_<side>.tif` is written per channel and side, with the darkfield it was estimated with, `estimated_dark_laser_<channel>_side_<side>.tif`. The flatfield is valid only with that darkfield.

---

## How it works

```
preprocess_<channel>.json ──► channel folder (s3://.../<channel> or local)
                                   │
                                   ▼
        destripe.DestripedStackLoader (capsule), per laser side
        - evenly spaced planes over the middle 60% of Z of each tile (every chunk of the middle is read)
        - destriped at level 0 with the destripe capsule's filter
        - block mean down to pyramid level 2
                                   │
derivatives/DarkMaster_cropped.tif ┤
                                   ▼
        aind-flatfield-correction (joint fit + parameter search)
        - destriped planes at pyramid level 2, darkfield subtracted before the fit
        - pre-fit checks: does the darkfield matter? is the signal concentrated?
        - darkfield matters: rebuilt from the darkest tiles, used if it passes its checks
        - concentrated signal: bright planes with one dominant region dropped
        - search for smoothness_flatfield (mandatory); fallback smoothness 5
        - plausibility check, flatfield scaled (99.9th percentile = 1), validation figures
                                   │
        then each side's flat loses the tissue-layout tilt of its left-to-right (column)
        profile (only the profile's symmetric part is kept); each keeps its own
        top-to-bottom shape
                                   │
                                   ▼
        flatfield_/darkfield_<channel>_side_<side>_level0.npy + flatfield_<channel>_side_<side>.json
                                   │
          ┌────────────────────────┼────────────────────────┐
          ▼                        ▼                        ▼
 estimated_flat_laser_…tif  estimated_dark_laser_…tif  metadata/processing.json
```

**Why one flat per side, with a symmetric column profile.** SmartSPIM has one camera and one detection objective, but each tile is lit by one of two light sheets (side 0 or side 1), each with its own cylindrical lenses and tunable lens. The sheet's profile across its height differs between the two arms, so the top-to-bottom shape of the illumination differs by side: neighbouring raw tiles disagree in their top/bottom overlaps by 14% on one side and 25% on the other (SmartSPIM_758435, 639 nm). Along the sheet's propagation, left to right, the swept focus keeps the illumination even and the camera vignetting is shared, so the true left-to-right profile is the same for both sides (raw left/right overlaps agree within 2-5%). A flat fitted on one side's 14 tiles cannot separate that profile from the tissue layout of those tiles: side 0 tiles see background on their left and tissue on their right, side 1 tiles the mirror image. Each side's flat then learns an opposite left-to-right slope (up to 1.5x across the tile), which the correction turns into 10-35% seams between neighbouring tiles. The camera vignetting is symmetric about the centre of the field, while the layout tilt is one-way, so `estimation.share_column_profile` replaces each side's column profile c(x) by its symmetric part, sqrt(c(x) c(W-1-x)): in log, the mean of the profile and its mirror image, where the tilt cancels. Each side keeps its own row profile and 2-D detail, and needs no other side. On four SmartSPIM datasets (16 channels) the seams between neighbouring tiles went from 26% median with the per-side flats to 3.3% (6.6% worst), the level of the raw tiles (3.1% / 5.5%). The symmetric part cannot keep a real one-sided left-to-right falloff (an off-centre optical axis), and it does not remove a symmetric layout bias (tissue more often in the centre of one side's field than at its edges), which shows as a difference between the two sides' left-to-right profiles after the correction. `--no-share-column-profile` keeps the per-side flats. The production capsule (v0.0.x) avoided the seams differently: it fitted one flat on all tiles and wrote it for both sides, which also averaged away the real top-to-bottom difference.

The flatfield is scaled so that its 99.9th percentile, not its mean, is 1: dividing by it brightens the dim edges of the tile and leaves the bright centre unchanged. When the package rebuilds the darkfield from the darkest tiles, `estimated_dark_laser_…tif` is that darkfield instead of `DarkMaster_cropped.tif`, and the destripe capsule must subtract it when it applies the flatfield. The `processing.json` notes and a warning say when this happened, when the darkfield mattered but the rebuilt one failed its checks (the microscope darkfield is then kept), when planes with concentrated signal were dropped, and when the flatfield could not be scaled. `processing.json` keeps a summary of the darkfield decision; the full record is in the package sidecar (`sidecar_path`).

**Why the fit is on destriped planes.** The destripe capsule applies the flatfield to destriped images, `(destriped − dark) / flat`, so the flat is fitted on images processed the same way. `destripe.DestripedStackLoader` is handed to the package as its stack loader. For each tile it reads the fitting planes at full resolution (level 0), destripes each plane with `aind_smartspim_destripe.filtering.filter_stripes` using the destripe capsule's settings (no-cells sigma 128, cells sigma 64, `microscope_high_int` 2500, no shadow correction, stored as uint16), and block-averages it down to `--pyramid-level`. The package then subtracts the darkfield and fits as before. The destriping runs at full resolution because the filter settings (sigma in pixels) are those of full-resolution planes. The planes are the ones the package fits on raw tiles (`tiles.pick_z_planes`: evenly spaced over the middle 60% of Z). A full-resolution zarr chunk is 128 planes deep, so this reads every chunk of the middle of each tile: on SmartSPIM_777271 (21 chunks per tile, 14 tiles per side) about 4 minutes per side. Version 1.4.0 took the planes from 4 chunks only, to read less; the planes of one chunk are near-copies (neighbouring planes correlated 0.985 instead of 0.76–0.80), and the fit lost the left-to-right falloff of the flat (side 0 of 488 and 561). The confirmation and the plausibility check then rejected the smooth winners and the package fell back to its smoothness, which gave blotchy flats. With evenly spaced planes the destriped flat matches the flat fitted on raw tiles (correlation 0.999 at smoothness 10 and 5). The settings are written to `processing.json` (`fit_input`). The package sidecar names the loader (`stack_loader`). `--no-destripe-before-fit` fits on the raw tiles, as before version 1.4.0. Known effect, from the dev test: the filter bends the bottom overlap rows of each tile (the steep bottom falloff of the illumination looks like a stripe to it), and a flat fitted on destriped tiles keeps that bend.

### When the capsule fails

The capsule writes all its outputs first. Then it raises an error, so you can inspect the results. It raises:

| Error | Cause |
|---|---|
| `SearchSkippedError` | The package did not run the parameter search (`over_budget` or `all_candidates_failed`). The search is mandatory. |

Every channel and side runs before the error is raised. A suspicious flatfield (the package plausibility check failed) does not raise. It is logged as a warning and written in the `processing.json` notes.

---

## Repository layout

```
aind-smartspim-flatfield-estimation/
├── code/
│   ├── run_capsule.py                          # Entry point (Code Ocean capsule)
│   ├── aind_smartspim_flatfield_estimation/
│   │   ├── destripe.py                         # Destriped fitting planes (stack loader for the package)
│   │   ├── estimation.py                       # Package arguments, sidecar report, flatfield tifs, errors
│   │   └── utils.py                            # Metadata, folders, resource monitor, processing.json
│   └── tests/
│       ├── test_destripe.py
│       ├── test_estimation.py
│       ├── test_run_capsule.py
│       └── test_utils.py
└── environment/
    └── Dockerfile_local                        # Container definition
```

---

## Requirements

Python 3.10 or 3.11. The estimation dependencies (BaSiCPy, jax, numpy, zarr, dask, boto3) are pinned by `aind-flatfield-correction`. This repository adds:

| Package | Version |
|---------|---------|
| aind-flatfield-correction | `dev` branch (see `pyproject.toml`): the capsule follows the package development branch |
| aind-smartspim-destripe | pinned git commit (see `pyproject.toml`); the destriping filter |
| PyWavelets, scikit-image, scipy | needed by aind-smartspim-destripe, which does not declare them |
| aind-data-schema | 2.8.0 |
| aind-data-schema-models | >=5.7.1,<6 |
| log-schema | 0.2.10.dev1 |

---

## Installation

**User install** (run from the repository root):

```bash
pip install -e .
```

**Development install** (includes linters, test runners, and documentation tools):

```bash
pip install -e .[dev]
```

> **Note:** BaSiCPy requires JAX. On machines without AVX support, build `jaxlib` from source or use the Docker image provided in `environment/`.

---

## Running the pipeline

### Code Ocean capsule

The pipeline is designed to run as a Code Ocean capsule. Place the following files in the capsule's `/data` folder:

| File | Description |
|------|-------------|
| `metadata.json` | Tile configuration (X/Y positions, laser sides) |
| `data_description.json` | Dataset metadata |
| `derivatives/DarkMaster_cropped.tif` | Microscope darkfield. Subtracted before the fit, unless the package rebuilds the darkfield from the darkest tiles. The darkfield to subtract with the flats is `estimated_dark_laser_<channel>_side_<side>.tif`. |
| `preprocess_<channel>.json` | Per-channel config with `input_data` and `channel` keys |

Then execute:

```bash
python run_capsule.py
```

Results are written to `/results/`:

```
results/
├── estimated_flat_laser_<channel>_side_<side>.tif  # read by the destripe capsule
├── estimated_dark_laser_<channel>_side_<side>.tif  # darkfield the flatfield was estimated with
├── laser_tiles.json                              # tile-to-side mapping
├── flatfield_estimation/<channel>/side_<side>/     # package products
│   ├── flatfield_<channel>_side_<side>.npy / _level0.npy  # the package's per-side flat, before the symmetric column profile
│   ├── darkfield_<channel>_side_<side>.npy / _level0.npy
│   ├── darkfield_<channel>_side_<side>_failed.npy / _failed_level0.npy  # only when a darkfield was rebuilt: the one set aside
│   ├── flatfield_<channel>_side_<side>.json       # parameters, checks, plane filter, darkmap, scaling, search report, guard verdict, provenance
│   ├── metadata/estimation.log                   # package run log
│   ├── metadata/tiles_<channel>_side_<side>.json # per-tile manifest of the fit
│   └── <channel>_side_<side>/*.png               # validation figures (always written)
└── metadata/
    └── processing.json                           # AIND provenance record
```

Review the validation figures before you use a flatfield on a whole dataset.

### Local / S3 usage

`preprocess_<channel>.json` supports both local paths and S3 URIs:

```json
{
    "input_data": "s3://my-bucket/my-dataset",
    "channel": "Ex_488_Em_525"
}
```

For local data, set `input_data` to an absolute directory path containing `<col>_<row>.zarr` folders.

> **Note:** The package lists S3 tiles with an unsigned client. S3 input must be in a public bucket.

---

## Key parameters

These are inputs of `run_capsule.py` (`python run_capsule.py --pyramid-level 3`). The `code/run` script forwards its arguments. They are passed to `estimation.build_estimate_argv`. The tiles of each laser side are selected with a pattern from `estimation.build_tile_pattern`.

| Input | Default | Description |
|-------|---------|-------------|
| `--pyramid-level` | `2` | Zarr multiscale level used for the fit |
| `--search-budget-minutes` | `120` | `--max-search-minutes` of each call (channel and laser side). The package skips the search if the projected cost is more than half of this. |
| `--darkfield-relative-path` | `derivatives/DarkMaster_cropped.tif` | Microscope darkfield, relative to the data folder |
| `--scale-flatfield` / `--no-scale-flatfield` | on | Scale the flatfield so its `--scale-percentile` is 1, so the correction almost only brightens |
| `--scale-percentile` | `99.9` | Percentile of the flatfield mapped to 1, in (0, 100] |
| `--drop-concentrated-planes` / `--no-drop-concentrated-planes` | on | Drop the bright planes with one dominant bright region, only when the pre-fit check finds concentrated signal |
| `--darkmap-when-dark-matters` / `--no-darkmap-when-dark-matters` | on | Rebuild the darkfield from the darkest tiles when the pre-fit check finds that the darkfield matters; it is used only if it passes its own checks |
| `--darkmap-n-tiles` | `12` | Number of darkest tiles the darkfield is rebuilt from |
| `--share-column-profile` / `--no-share-column-profile` | on | Remove the tissue-layout tilt from each laser side's left-to-right profile (keep its symmetric part), keeping each side's top-to-bottom shape (capsule-side, not passed to the package) |
| `--destripe-before-fit` / `--no-destripe-before-fit` | on | Fit on planes destriped at level 0 with the destripe capsule's filter, then block-averaged to `--pyramid-level` (capsule-side, passed to the package as its stack loader) |
| `--smoothness-flatfield` | `5` | Fallback smoothness, passed as `--basic-config '{"smoothness_flatfield": 5.0}'`. The package uses it when the search winner does not hold up on more planes or fails the plausibility check. It is also the incumbent every search candidate must beat, and the reference of the check that rejects an over-smoothed flat. The package default, 1, gave blotchy flats on SmartSPIM_777271 (side 0 of 488 and 561 with destriped input); the best SmartSPIM flats are at 4 to 10. |

The last eight are grouped in `estimation.CorrectionOptions`; the first five and the smoothness go to the package as arguments. They, `--method fit` and `--upsample` (the capsule reads the full-resolution flatfield and darkfield) are always passed explicitly, so a change of a package default does not change the capsule.

`TILE_PATTERN` in `estimation.py` (`\.zarr$`) is only the default that selects every zarr when no side pattern is given.

The package defaults are used for the rest (`ladmap` solver, 2000 planes in total across all tiles). See the package README for its options and for the pre-fit checks.

---

## Public API

### `estimation.py`

```python
build_estimate_argv(channel_path, darkfield_path, output_folder, output_name, pyramid_level, max_search_minutes, validate=True, tile_pattern=TILE_PATTERN, options=CorrectionOptions())
```
Builds the package command-line arguments. `--validate` is on by default. `--skip-search` is never added. The scaling, plane filter and darkfield rebuild options come from `options`.

```python
run_estimate(argv, stack_loader=None)
```
Runs the package estimation. `stack_loader` replaces the package's reading of the fitting planes (see `destripe.py`).

```python
read_estimation_report(sidecar_path)
```
Reads the package sidecar and returns the plausibility verdict and the search verdict. `darkfield_replaced`, `darkfield_rebuild_failed`, `flatfield_scaled` and `planes_dropped` say whether the darkfield was rebuilt, whether a rebuild failed its checks, whether the flatfield was scaled and how many planes were dropped.

```python
write_flat(flatfield_path, channel_name, side, results_folder)
```
Writes `estimated_flat_laser_<channel>_side_<side>.tif` (float32) for one channel and laser side.

```python
share_column_profile(flats, scale_percentile=None)
```
Replaces each side's column profile c_s(x) by its symmetric part S_s(x) = sqrt(c_s(x) c_s(W-1-x)) (`flat_s * S_s(x) / c_s(x)`), then maps `scale_percentile` (or the mean) to 1 again. Works per side. Returns the new flats and a report (column ranges before and after, tilt removed per side).

```python
write_dark(darkfield_path, channel_name, side, results_folder)
```
Writes `estimated_dark_laser_<channel>_side_<side>.tif` (float32): the darkfield the package subtracted for that channel and laser side.

### `destripe.py`

```python
DestripedStackLoader(n_workers=None)
```
Stack loader with the signature of the package's `tiles.load_fit_stack`. It returns the same `FitStack` at the estimation level, before the darkfield subtraction, made of destriped planes. One worker process per tile; `None` chooses the count from the CPUs and the available memory. `describe()` returns the settings recorded in `processing.json`.

```python
destripe_plane(plane)
block_mean(plane, factor, shape)
```
The destripe capsule's filter on one plane, and the downsampling. The planes are chosen with the package's `tiles.pick_z_planes`.

### `utils.py`

```python
get_col_rows_per_laser(metadata_json_path)
```
Parses a SmartSPIM metadata JSON and returns `{"0": [col_row, ...], "1": [...]}` mapping each laser side to its tile identifiers.

```python
ResourceMonitor, generate_processing, read_json_as_dict, create_folder
```
Helpers for the AIND processing record and file handling.

---

## Contributing

### Linters and testing

Run all checks from the `code/` directory:

```bash
# Unit tests with coverage
coverage run -m unittest discover && coverage report

# Docstring coverage
interrogate .

# Style checks
flake8 .

# Auto-format
black .
isort .
```

> The tests do not run the package estimation. They replace it with a fake that writes the same files. The suite needs `aind-data-schema`, `aind-data-schema-models`, `numpy`, `tifffile`, `psutil` and the `aind_flatfield_correction.core.basicpy.config` module. `log_schema` is stubbed.

### Pull requests

For internal contributors: create a branch. For external contributors: fork the repository and open a pull request from the fork.

Commit messages follow [Angular](https://github.com/angular/angular/blob/main/CONTRIBUTING.md#commit) style:

```
<type>(<scope>): <short summary>
```

| Type | When to use |
|------|-------------|
| `build` | Build tools or external dependencies |
| `ci` | CI configuration |
| `docs` | Documentation only |
| `feat` | New feature |
| `fix` | Bug fix |
| `perf` | Performance improvement |
| `refactor` | Code change that is neither a fix nor a feature |
| `test` | Adding or correcting tests |

### Generating documentation

```bash
# Generate RST source files
sphinx-apidoc -o doc_template/source/ src

# Build HTML
sphinx-build -b html doc_template/source/ doc_template/build/html
```

See the [Sphinx installation guide](https://www.sphinx-doc.org/en/master/usage/installation.html) for setup instructions.

---

## License

[MIT](LICENSE) — Allen Institute for Neural Dynamics
