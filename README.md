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
derivatives/DarkMaster_cropped.tif ┤
                                   ▼
        aind-flatfield-correction (joint fit + parameter search)
        - tiles at pyramid level 2, darkfield subtracted before the fit
        - pre-fit checks: does the darkfield matter? is the signal concentrated?
        - darkfield matters: rebuilt from the darkest tiles, used if it passes its checks
        - concentrated signal: bright planes with one dominant region dropped
        - search for smoothness_flatfield (mandatory)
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

**Why one flat per side, with a shared column profile.** SmartSPIM has one camera and one detection objective, but each tile is lit by one of two light sheets (side 0 or side 1), each with its own cylindrical lenses and tunable lens. The sheet's profile across its height differs between the two arms, so the top-to-bottom shape of the illumination differs by side: neighbouring raw tiles disagree in their top/bottom overlaps by 14% on one side and 25% on the other (SmartSPIM_758435, 639 nm). Along the sheet's propagation, left to right, the swept focus keeps the illumination even and the camera vignetting is shared, so the true left-to-right profile is the same for both sides (raw left/right overlaps agree within 2-5%). A flat fitted on one side's 14 tiles cannot separate that profile from the tissue layout of those tiles: side 0 tiles see background on their left and tissue on their right, side 1 tiles the mirror image. Each side's flat then learns an opposite left-to-right slope (up to 1.5x across the tile), which the correction turns into 10-35% seams between neighbouring tiles. The camera vignetting is symmetric about the centre of the field, while the layout tilt is one-way, so `estimation.share_column_profile` replaces each side's column profile c(x) by its symmetric part, sqrt(c(x) c(W-1-x)): in log, the mean of the profile and its mirror image, where the tilt cancels. Each side keeps its own row profile and 2-D detail, and needs no other side. On four SmartSPIM datasets (16 channels) this left 3.3% median / 6.6% worst seams between neighbouring tiles (raw tiles 3.1% / 5.5%), against 4.1% / 17% for the geometric mean of the two sides' profiles (`--column-profile-method mirror`, which needs both sides' layouts to be exact mirror images) and 3.3% / 22.5% for a profile from one extra fit on all tiles. The symmetric part cannot keep a real one-sided left-to-right falloff (an off-centre optical axis); on SmartSPIM_758435 that cost 1-2.5 points against the pooled profile. `--no-share-column-profile` keeps the per-side flats. The production capsule (v0.0.x) avoided the seams differently: it fitted one flat on all tiles and wrote it for both sides, which also averaged away the real top-to-bottom difference.

The flatfield is scaled so that its 99.9th percentile, not its mean, is 1: dividing by it brightens the dim edges of the tile and leaves the bright centre unchanged. When the package rebuilds the darkfield from the darkest tiles, `estimated_dark_laser_…tif` is that darkfield instead of `DarkMaster_cropped.tif`, and the destripe capsule must subtract it when it applies the flatfield. The `processing.json` notes and a warning say when this happened, when the darkfield mattered but the rebuilt one failed its checks (the microscope darkfield is then kept), when planes with concentrated signal were dropped, and when the flatfield could not be scaled. `processing.json` keeps a summary of the darkfield decision; the full record is in the package sidecar (`sidecar_path`).

The flatfield is estimated on the raw (not destriped) tiles. The destripe capsule applies it after destriping.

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
│   │   ├── estimation.py                       # Package arguments, sidecar report, flatfield tifs, errors
│   │   └── utils.py                            # Metadata, folders, resource monitor, processing.json
│   └── tests/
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
| aind-flatfield-correction | pinned git commit (see `pyproject.toml`) |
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
│   ├── flatfield_<channel>_side_<side>.npy / _level0.npy  # the package's per-side flat, before the shared column profile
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
| `--share-column-profile` / `--no-share-column-profile` | on | Remove the tissue-layout tilt from the laser sides' left-to-right profiles, keeping each side's top-to-bottom shape (capsule-side, not passed to the package) |
| `--column-profile-method` | `symmetric` | `symmetric`: keep the symmetric part of each side's own profile; `mirror`: the geometric mean of the sides' profiles (needs two sides) |

The last seven are grouped in `estimation.CorrectionOptions`; the first five go to the package. They, `--method fit` and `--upsample` (the capsule reads the full-resolution flatfield and darkfield) are always passed explicitly, so a change of a package default does not change the capsule.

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
run_estimate(argv)
```
Runs the package estimation.

```python
read_estimation_report(sidecar_path)
```
Reads the package sidecar and returns the plausibility verdict and the search verdict. `darkfield_replaced`, `darkfield_rebuild_failed`, `flatfield_scaled` and `planes_dropped` say whether the darkfield was rebuilt, whether a rebuild failed its checks, whether the flatfield was scaled and how many planes were dropped.

```python
write_flat(flatfield_path, channel_name, side, results_folder)
```
Writes `estimated_flat_laser_<channel>_side_<side>.tif` (float32) for one channel and laser side.

```python
share_column_profile(flats, scale_percentile=None, method="symmetric")
```
Replaces each side's column profile c_s(x) (`flat_s / c_s(x) * shared_s(x)`): `symmetric`, shared_s = sqrt(c_s(x) c_s(W-1-x)), works per side; `mirror`, the geometric mean of the sides' profiles. Then maps `scale_percentile` (or the mean) to 1 again. Returns the new flats and a report (method, column ranges before and after, tilt removed per side).

```python
write_dark(darkfield_path, channel_name, side, results_folder)
```
Writes `estimated_dark_laser_<channel>_side_<side>.tif` (float32): the darkfield the package subtracted for that channel and laser side.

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
