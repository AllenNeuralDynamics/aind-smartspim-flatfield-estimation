"""Tests for the capsule entry point"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import tifffile as tif

# log_schema is only available inside the capsule image
sys.modules.setdefault("log_schema", MagicMock())

import run_capsule  # noqa: E402
from aind_smartspim_flatfield_estimation import destripe, estimation  # noqa: E402

RESOURCES_DIR = Path(__file__).resolve().parent / "resources"


def make_sidecar(suspicious=False, reasons=None, search_reason=None, chose_baseline=False):
    """Builds a sidecar like the one the package writes"""
    return {
        "suspicious": suspicious,
        "guard": {"ok": not suspicious, "reasons": reasons or []},
        "search": {"reason": search_reason, "chose_baseline": chose_baseline},
        "params": {"smoothness_flatfield": 2.0},
        "basic_config": {"fitting_mode": "ladmap"},
        "flatfield_stats": {"std": 0.1},
        "pyramid_level": 2,
        "scaling": {"applied": True, "scale": 1.2},
        "plane_filter": {"enabled": True, "applied": False},
        "darkmap": {"enabled": True, "applied": False},
    }


class FakePackage:
    """
    Replaces estimation.run_estimate. It writes the files that the
    package writes, with a sidecar chosen per channel.
    """

    def __init__(self, sidecars=None, fail_on=None):
        self.sidecars = sidecars or {}
        self.fail_on = fail_on
        self.calls = []
        self.stack_loaders = []

    def __call__(self, argv, stack_loader=None):
        output_name = argv[argv.index("--output-name") + 1]
        output_folder = Path(argv[argv.index("--output-folder") + 1])
        self.calls.append(argv)
        self.stack_loaders.append(stack_loader)

        channel = output_name.rsplit("_side_", 1)[0]
        if channel == self.fail_on:
            raise RuntimeError("solver failed")

        output_folder.mkdir(parents=True, exist_ok=True)
        # Opposite left-to-right slopes per side, like a tissue-layout bias.
        side_number = int(output_name.rsplit("_side_", 1)[1])
        slope = np.linspace(0.8, 1.2, 4) if side_number == 0 else np.linspace(1.2, 0.8, 4)
        rows = np.linspace(0.9, 1.1, 6) if side_number == 0 else np.linspace(0.7, 1.0, 6)
        np.save(
            output_folder.joinpath(f"flatfield_{output_name}_level0.npy"),
            (rows[:, None] * slope[None, :]).astype(np.float32),
        )
        # Side-dependent, to tell the darkfields of the sides apart.
        side = int(output_name.rsplit("_side_", 1)[1])
        np.save(
            output_folder.joinpath(f"darkfield_{output_name}_level0.npy"),
            np.full((6, 4), 90.0 + side, dtype=np.float32),
        )
        sidecar = self.sidecars.get(output_name) or self.sidecars.get(channel) or make_sidecar()
        output_folder.joinpath(f"flatfield_{output_name}.json").write_text(json.dumps(sidecar))


class TestRunEstimation(unittest.TestCase):
    """Tests for the channel loop"""

    def setUp(self):
        """Creates the capsule data and results folders"""
        self.root = Path(tempfile.mkdtemp(prefix="unittest_"))
        self.data = self.root.joinpath("data")
        self.results = self.root.joinpath("results")
        self.data.mkdir()
        self.results.mkdir()

        shutil.copy(RESOURCES_DIR / "metadata.json", self.data / "metadata.json")
        self.data.joinpath("data_description.json").write_text(json.dumps({"name": "dataset"}))
        self.data.joinpath("derivatives").mkdir()
        tif.imwrite(self.data / "derivatives" / "DarkMaster_cropped.tif", np.zeros((4, 4)))

    def tearDown(self):
        """Removes the temporary folders"""
        shutil.rmtree(self.root, ignore_errors=True)

    def add_channel(self, channel):
        """Adds the configuration file of a channel"""
        self.data.joinpath(f"preprocess_{channel}.json").write_text(
            json.dumps({"input_data": "s3://bucket/dataset", "channel": channel})
        )

    def run_with(self, fake):
        """Runs the capsule logic with the package replaced"""
        with patch.object(estimation, "run_estimate", fake):
            run_capsule.run_estimation(self.data, self.results)

    def data_processes(self):
        """Reads the data processes written in processing.json"""
        processing = json.loads(self.results.joinpath("metadata", "processing.json").read_text())
        return processing["data_processes"]

    def side_record(self, side):
        """The column_profile record of one side's data process"""
        process = next(p for p in self.data_processes() if p["name"].endswith(f"side_{side}"))
        return process["output_parameters"]["column_profile"]

    def assert_outputs_written(self, channel):
        """Checks the files that the destripe capsule needs"""
        flats = list(self.results.glob(f"estimated_flat_laser_{channel}*.tif"))
        self.assertEqual([p.name for p in flats], [f"estimated_flat_laser_{channel}_side_0.tif"])
        darks = list(self.results.glob(f"estimated_dark_laser_{channel}*.tif"))
        self.assertEqual([p.name for p in darks], [f"estimated_dark_laser_{channel}_side_0.tif"])
        self.assertTrue(self.results.joinpath("laser_tiles.json").exists())
        self.assertTrue(self.results.joinpath("metadata", "processing.json").exists())

    def test_missing_darkfield_fails_before_any_fit(self):
        """Tests that a missing DarkMaster stops the run early"""
        self.add_channel("ch_a")
        self.data.joinpath("derivatives", "DarkMaster_cropped.tif").unlink()
        fake = FakePackage()

        with self.assertRaises(ValueError) as context:
            self.run_with(fake)

        self.assertIn("DarkMaster_cropped.tif", str(context.exception))
        self.assertEqual(fake.calls, [])

    def test_no_channel_configuration(self):
        """Tests that a dataset without channels raises an error"""
        with self.assertRaises(FileNotFoundError):
            self.run_with(FakePackage())

    def test_clean_run_for_one_channel(self):
        """Tests a run where everything passes"""
        self.add_channel("ch_a")

        self.run_with(FakePackage())

        self.assert_outputs_written("ch_a")
        self.assertEqual(len(self.data_processes()), 1)
        notes = self.data_processes()[0]["notes"]
        self.assertTrue(notes.startswith("Flatfield estimation for channel ch_a, side 0"))
        for flag in ("SUSPICIOUS", "SKIPPED", "REBUILT", "FAILED", "DROPPED", "NOT SCALED"):
            self.assertNotIn(flag, notes)

    def test_two_channels_call_the_package_twice(self):
        """Tests the package gets one folder per channel"""
        self.add_channel("ch_a")
        self.add_channel("ch_b")
        fake = FakePackage()

        self.run_with(fake)

        folders = sorted(argv[argv.index("--output-folder") + 1] for argv in fake.calls)
        self.assertEqual(
            folders,
            [
                str(self.results / "flatfield_estimation" / "ch_a" / "side_0"),
                str(self.results / "flatfield_estimation" / "ch_b" / "side_0"),
            ],
        )
        for argv in fake.calls:
            self.assertIn("--validate", argv)
            self.assertNotIn("--skip-search", argv)
            self.assertEqual(
                argv[argv.index("--darkfield-image") + 1],
                str(self.data / "derivatives" / "DarkMaster_cropped.tif"),
            )
        self.assertEqual(len(self.data_processes()), 2)

    def test_the_fit_is_on_destriped_planes_by_default(self):
        """Tests that the package gets the destriping loader and that it is recorded"""
        self.add_channel("ch_a")
        fake = FakePackage()

        self.run_with(fake)

        self.assertIsInstance(fake.stack_loaders[0], destripe.DestripedStackLoader)
        fit_input = self.data_processes()[0]["output_parameters"]["fit_input"]
        self.assertTrue(fit_input["destriped"])
        self.assertEqual(fit_input["no_cells_config"]["sigma"], 128)
        self.assertEqual(
            fit_input["z_sampling"], "aind_flatfield_correction.core.basicpy.tiles.pick_z_planes"
        )

    def test_destriping_can_be_turned_off(self):
        """Tests that without destriping the package reads the tiles as they are"""
        self.add_channel("ch_a")
        fake = FakePackage()

        with patch.object(estimation, "run_estimate", fake):
            run_capsule.run_estimation(
                self.data,
                self.results,
                options=estimation.CorrectionOptions(destripe_before_fit=False),
            )

        self.assertEqual(fake.stack_loaders, [None])
        fit_input = self.data_processes()[0]["output_parameters"]["fit_input"]
        self.assertEqual(fit_input, {"destriped": False})

    def test_error_in_the_package_is_raised(self):
        """Tests that a package failure is not hidden"""
        self.add_channel("ch_a")

        with self.assertRaises(RuntimeError) as context:
            self.run_with(FakePackage(fail_on="ch_a"))

        self.assertIn("solver failed", str(context.exception))

    def test_package_that_writes_no_sidecar(self):
        """Tests that a package run without a sidecar is an error"""
        self.add_channel("ch_a")

        with self.assertRaises(FileNotFoundError):
            with patch.object(estimation, "run_estimate", lambda argv, stack_loader=None: None):
                run_capsule.run_estimation(self.data, self.results)

    def test_suspicious_flatfield_is_logged_not_raised(self):
        """Tests that a suspicious flatfield is flagged and the run continues"""
        self.add_channel("ch_a")
        fake = FakePackage({"ch_a": make_sidecar(suspicious=True, reasons=["std too low"])})

        with self.assertLogs(run_capsule.logger, level="WARNING"):
            self.run_with(fake)

        self.assert_outputs_written("ch_a")
        self.assertIn("std too low", self.data_processes()[0]["notes"])

    def test_one_suspicious_channel_does_not_stop_the_others(self):
        """Tests that every channel runs before the error is raised"""
        self.add_channel("ch_a")
        self.add_channel("ch_b")
        fake = FakePackage({"ch_a": make_sidecar(suspicious=True, reasons=["span too low"])})

        self.run_with(fake)

        self.assertEqual(len(fake.calls), 2)
        self.assert_outputs_written("ch_a")
        self.assert_outputs_written("ch_b")
        self.assertEqual(len(self.data_processes()), 2)

    def test_skipped_search_writes_outputs_then_raises(self):
        """Tests the write-then-fail policy for a skipped search"""
        self.add_channel("ch_a")
        fake = FakePackage({"ch_a": make_sidecar(search_reason="over_budget")})

        with self.assertRaises(estimation.SearchSkippedError) as context:
            self.run_with(fake)

        self.assertEqual(context.exception.reason_by_channel, {"ch_a_side_0": "over_budget"})
        self.assert_outputs_written("ch_a")
        self.assertIn("over_budget", self.data_processes()[0]["notes"])

    def test_all_candidates_failed_raises(self):
        """Tests that a search without valid candidates is an error"""
        self.add_channel("ch_a")
        fake = FakePackage({"ch_a": make_sidecar(search_reason="all_candidates_failed")})

        with self.assertRaises(estimation.SearchSkippedError):
            self.run_with(fake)

    def test_search_that_kept_the_baseline_does_not_raise(self):
        """Tests that choosing the baseline smoothness is a valid search"""
        self.add_channel("ch_a")

        self.run_with(FakePackage({"ch_a": make_sidecar(chose_baseline=True)}))

        self.assert_outputs_written("ch_a")

    def test_suspicious_and_skipped_search_still_raises_for_the_search(self):
        """Tests that only the skipped search fails the run"""
        self.add_channel("ch_a")
        fake = FakePackage(
            {
                "ch_a": make_sidecar(
                    suspicious=True, reasons=["std too low"], search_reason="over_budget"
                )
            }
        )

        with self.assertRaises(estimation.SearchSkippedError):
            self.run_with(fake)

        note = self.data_processes()[0]["notes"]
        self.assertIn("std too low", note)
        self.assertIn("over_budget", note)

    def test_processing_is_written_when_a_later_channel_fails(self):
        """Tests that finished channels keep their provenance"""
        self.add_channel("ch_a")
        self.add_channel("ch_b")
        fake = FakePackage()

        def fail_second(argv, stack_loader=None):
            # glob order is not guaranteed, so fail whichever runs second
            if fake.calls:
                raise RuntimeError("solver failed")
            fake(argv, stack_loader)

        with self.assertRaises(RuntimeError):
            self.run_with(fail_second)

        self.assertEqual(len(self.data_processes()), 1)


class TestPerSide(TestRunEstimation):
    """Tests for the one flatfield per laser side policy"""

    def use_two_sides(self):
        """Replaces the metadata with tiles in both sides"""
        tiles = [
            {"Side": "0", "X": "1", "Y": "2"},
            {"Side": "0", "X": "3", "Y": "4"},
            {"Side": "1", "X": "5", "Y": "6"},
        ]
        self.data.joinpath("metadata.json").write_text(json.dumps({"tile_config": tiles}))

    def pattern_of(self, argv):
        """Gets the tile pattern of a package call"""
        return argv[argv.index("--tile-pattern") + 1]

    def test_both_sides_get_their_own_flat_and_tiles(self):
        """Tests one package call and one tif per side, with disjoint tiles"""
        self.use_two_sides()
        self.add_channel("ch_a")
        fake = FakePackage()

        self.run_with(fake)

        self.assertEqual(len(fake.calls), 2)
        names = sorted(p.name for p in self.results.glob("estimated_flat_laser_*.tif"))
        self.assertEqual(
            names,
            ["estimated_flat_laser_ch_a_side_0.tif", "estimated_flat_laser_ch_a_side_1.tif"],
        )
        patterns = {self.pattern_of(call) for call in fake.calls}
        self.assertEqual(len(patterns), 2)
        side_0 = next(p for p in patterns if "1_2" in p)
        side_1 = next(p for p in patterns if "5_6" in p)
        self.assertIn("3_4", side_0)
        self.assertNotIn("5_6", side_0)
        self.assertNotIn("1_2", side_1)
        self.assertEqual(len(self.data_processes()), 2)

    def test_defaults_reach_the_package(self):
        """Tests that the default inputs are the ones passed to the package"""
        self.add_channel("ch_a")
        fake = FakePackage()

        self.run_with(fake)

        argv = fake.calls[0]
        self.assertEqual(
            argv[argv.index("--pyramid-level") + 1], str(run_capsule.DEFAULT_PYRAMID_LEVEL)
        )
        self.assertEqual(
            argv[argv.index("--max-search-minutes") + 1],
            str(run_capsule.DEFAULT_SEARCH_BUDGET_MINUTES),
        )

    def test_custom_inputs_reach_the_package(self):
        """Tests pyramid level, search budget and darkfield path as inputs"""
        self.add_channel("ch_a")
        self.data.joinpath("derivatives", "Other.tif").write_bytes(
            self.data.joinpath("derivatives", "DarkMaster_cropped.tif").read_bytes()
        )
        self.data.joinpath("derivatives", "DarkMaster_cropped.tif").unlink()
        fake = FakePackage()

        with patch.object(estimation, "run_estimate", fake):
            run_capsule.run_estimation(
                self.data,
                self.results,
                darkfield_relative_path="derivatives/Other.tif",
                pyramid_level=1,
                search_budget_minutes=90,
            )

        argv = fake.calls[0]
        self.assertEqual(argv[argv.index("--pyramid-level") + 1], "1")
        self.assertEqual(argv[argv.index("--max-search-minutes") + 1], "90")
        self.assertTrue(argv[argv.index("--darkfield-image") + 1].endswith("derivatives/Other.tif"))

    def test_each_side_has_its_own_package_folder(self):
        """Tests that the package run logs of the sides do not overwrite each other"""
        self.use_two_sides()
        self.add_channel("ch_a")
        fake = FakePackage()

        self.run_with(fake)

        folders = {call[call.index("--output-folder") + 1] for call in fake.calls}
        self.assertEqual(len(folders), 2)
        self.assertTrue(all(Path(f).parent.name == "ch_a" for f in folders))

    def test_side_without_tiles_is_skipped(self):
        """Tests that an empty side does not call the package"""
        self.add_channel("ch_a")
        fake = FakePackage()

        self.run_with(fake)

        self.assertEqual(len(fake.calls), 1)
        self.assertFalse(self.results.joinpath("estimated_flat_laser_ch_a_side_1.tif").exists())

    def test_both_sides_get_their_own_dark(self):
        """Tests one darkfield tif per side, from the package darkfield of that side"""
        self.use_two_sides()
        self.add_channel("ch_a")

        self.run_with(FakePackage())

        names = sorted(p.name for p in self.results.glob("estimated_dark_laser_*.tif"))
        self.assertEqual(
            names,
            ["estimated_dark_laser_ch_a_side_0.tif", "estimated_dark_laser_ch_a_side_1.tif"],
        )
        for side in (0, 1):
            written = tif.imread(self.results / f"estimated_dark_laser_ch_a_side_{side}.tif")
            np.testing.assert_allclose(written, np.full((6, 4), 90.0 + side))
        outputs = [process["output_parameters"] for process in self.data_processes()]
        self.assertEqual(
            [Path(o["darkfield_paths"][0]).name for o in outputs],
            ["estimated_dark_laser_ch_a_side_0.tif", "estimated_dark_laser_ch_a_side_1.tif"],
        )

    def test_correction_options_reach_the_package_per_side(self):
        """Tests that every side gets the same options"""
        self.use_two_sides()
        self.add_channel("ch_a")
        fake = FakePackage()
        options = estimation.CorrectionOptions(
            scale_percentile=99.5, drop_concentrated_planes=False, darkmap_n_tiles=6
        )

        with patch.object(estimation, "run_estimate", fake):
            run_capsule.run_estimation(self.data, self.results, options=options)

        self.assertEqual(len(fake.calls), 2)
        for argv in fake.calls:
            self.assertIn("--scale-flatfield", argv)
            self.assertEqual(argv[argv.index("--scale-percentile") + 1], "99.5")
            self.assertNotIn("--drop-concentrated-planes", argv)
            self.assertIn("--darkmap-when-dark-matters", argv)
            self.assertEqual(argv[argv.index("--darkmap-n-tiles") + 1], "6")
        recorded = self.data_processes()[0]["output_parameters"]["correction_options"]
        self.assertEqual(recorded["scale_percentile"], 99.5)
        self.assertFalse(recorded["drop_concentrated_planes"])

    def test_default_correction_options_are_on(self):
        """Tests that the capsule turns on scaling, plane filter and darkfield rebuild"""
        self.add_channel("ch_a")
        fake = FakePackage()

        self.run_with(fake)

        argv = fake.calls[0]
        self.assertIn("--scale-flatfield", argv)
        self.assertIn("--drop-concentrated-planes", argv)
        self.assertIn("--darkmap-when-dark-matters", argv)

    def test_rebuilt_darkfield_is_flagged(self):
        """Tests the note and warning when the package used a rebuilt darkfield"""
        self.add_channel("ch_a")
        sidecar = {
            **make_sidecar(),
            "darkmap": {
                "enabled": True,
                "applied": True,
                "passed": True,
                "checks_before": {"dark_matters": True},
                "report": {"warnings": [], "darkest_plane_per_tile": {"1_2": 90.1}},
                "used": {"source": "darkmap"},
            },
            "plane_filter": {"enabled": True, "applied": True, "n_dropped": 8},
            "scaling": {"applied": True, "scale": 1.3},
            "checks": {"dark_matters": True},
        }

        with self.assertLogs(run_capsule.logger, level="WARNING") as logs:
            self.run_with(FakePackage({"ch_a": sidecar}))

        self.assertTrue(any("Darkfield rebuilt" in line for line in logs.output))
        process = self.data_processes()[0]
        self.assertIn("DARKFIELD REBUILT FROM THE DARKEST TILES", process["notes"])
        self.assertIn("estimated_dark_laser_ch_a_side_0.tif", process["notes"])
        self.assertIn("8 PLANES WITH CONCENTRATED SIGNAL DROPPED", process["notes"])
        outputs = process["output_parameters"]
        self.assertTrue(outputs["darkmap"]["applied"])
        self.assertEqual(outputs["darkmap"]["used"], {"source": "darkmap"})
        self.assertEqual(outputs["darkmap"]["warnings"], [])
        self.assertNotIn("checks_before", outputs["darkmap"])
        self.assertNotIn("report", outputs["darkmap"])
        self.assertTrue(outputs["sidecar_path"].endswith("flatfield_ch_a_side_0.json"))
        self.assertEqual(outputs["plane_filter"]["n_dropped"], 8)
        self.assertEqual(outputs["scaling"]["scale"], 1.3)
        self.assertTrue(outputs["checks"]["dark_matters"])

    def test_darkmap_that_failed_is_flagged_but_not_as_used(self):
        """Tests the note and warning when the darkfield matters but the rebuild failed"""
        self.add_channel("ch_a")
        reason = "the darkfield rebuilt from the darkest tiles failed its checks: light"
        sidecar = {
            **make_sidecar(),
            "darkmap": {"applied": False, "passed": False, "reason": reason},
        }

        with self.assertLogs(run_capsule.logger, level="WARNING") as logs:
            self.run_with(FakePackage({"ch_a": sidecar}))

        self.assertTrue(any("failed its checks" in line for line in logs.output))
        process = self.data_processes()[0]
        self.assertNotIn("DARKFIELD REBUILT FROM", process["notes"])
        self.assertIn("REBUILT ONE FAILED ITS CHECKS", process["notes"])
        self.assertIn(reason, process["notes"])
        self.assertFalse(process["output_parameters"]["darkmap"]["passed"])

    def test_a_side_that_cannot_be_corrected_keeps_its_flat(self):
        """Tests a non-positive package flat: kept, recorded, the run goes on"""
        self.use_two_sides()
        self.add_channel("ch_a")

        class BadSideOne(FakePackage):
            def __call__(self, argv, stack_loader=None):
                super().__call__(argv, stack_loader)
                name = argv[argv.index("--output-name") + 1]
                if name.endswith("_side_1"):
                    folder = Path(argv[argv.index("--output-folder") + 1])
                    flat = np.load(folder / f"flatfield_{name}_level0.npy")
                    flat[0, 0] = 0
                    np.save(folder / f"flatfield_{name}_level0.npy", flat)

        with self.assertLogs(run_capsule.logger, level="WARNING"):
            self.run_with(BadSideOne())

        np.testing.assert_allclose(self.flat_tif("1"), self.package_flat("1"))
        self.assertFalse(self.side_record("1")["applied"])
        self.assertIn("not finite and positive", self.side_record("1")["reason"])
        columns = self.flat_tif("0").mean(axis=0)
        np.testing.assert_allclose(columns, columns[::-1], rtol=1e-5)
        self.assertTrue(self.side_record("0")["applied"])

    def test_each_side_uses_its_own_scaling(self):
        """Tests a scaled side (99.9th percentile = 1) next to an unscaled one (mean = 1)"""
        self.use_two_sides()
        self.add_channel("ch_a")
        sidecars = {
            "ch_a_side_0": make_sidecar(),
            "ch_a_side_1": {**make_sidecar(), "scaling": {"applied": False, "reason": "min <= 0"}},
        }

        self.run_with(FakePackage(sidecars))

        self.assertAlmostEqual(float(np.percentile(self.flat_tif("0"), 99.9)), 1.0, places=5)
        self.assertAlmostEqual(float(self.flat_tif("1").mean()), 1.0, places=5)
        self.assertEqual(self.side_record("0")["normalization"], "percentile 99.9 = 1")
        self.assertEqual(self.side_record("1")["normalization"], "mean = 1")

    def test_flatfield_that_could_not_be_scaled_is_flagged(self):
        """Tests the note and warning when scaling was asked for but not applied"""
        self.add_channel("ch_a")
        sidecar = {
            **make_sidecar(),
            "scaling": {"applied": False, "reason": "flatfield min <= 0"},
        }

        with self.assertLogs(run_capsule.logger, level="WARNING") as logs:
            self.run_with(FakePackage({"ch_a": sidecar}))

        self.assertTrue(any("not scaled" in line for line in logs.output))
        self.assertIn("FLATFIELD NOT SCALED: flatfield min <= 0", self.data_processes()[0]["notes"])

    def test_scaling_turned_off_is_not_flagged(self):
        """Tests that an unscaled flatfield is expected with --no-scale-flatfield"""
        self.add_channel("ch_a")
        sidecar = {**make_sidecar(), "scaling": {"applied": False}}

        with patch.object(estimation, "run_estimate", FakePackage({"ch_a": sidecar})):
            run_capsule.run_estimation(
                self.data,
                self.results,
                options=estimation.CorrectionOptions(scale_flatfield=False),
            )

        self.assertNotIn("NOT SCALED", self.data_processes()[0]["notes"])
        self.assertAlmostEqual(float(self.flat_tif("0").mean()), 1.0, places=5)

    def flat_tif(self, side):
        """Reads the flatfield tif of channel ch_a"""
        return tif.imread(self.results / f"estimated_flat_laser_ch_a_side_{side}.tif")

    def package_flat(self, side):
        """Reads the package's full-resolution flatfield of channel ch_a"""
        return np.load(
            self.results
            / "flatfield_estimation"
            / "ch_a"
            / f"side_{side}"
            / f"flatfield_ch_a_side_{side}_level0.npy"
        )

    def test_both_sides_lose_their_tilt(self):
        """Tests that each side's tilt is removed and each keeps its rows"""
        self.use_two_sides()
        self.add_channel("ch_a")

        self.run_with(FakePackage())

        for side in "01":
            rows = self.flat_tif(side).mean(axis=1)
            expected = self.package_flat(side).mean(axis=1)
            np.testing.assert_allclose(rows / rows.mean(), expected / expected.mean(), rtol=1e-5)
            self.assertAlmostEqual(float(np.percentile(self.flat_tif(side), 99.9)), 1.0, places=5)
        for process in self.data_processes():
            record = process["output_parameters"]["column_profile"]
            self.assertTrue(record["applied"])
            self.assertEqual(record["sides"], [process["name"][-1]])
            self.assertIn("Tissue-layout tilt removed", process["notes"])

    def test_sharing_can_be_turned_off(self):
        """Tests that --no-share-column-profile keeps the package flats"""
        self.use_two_sides()
        self.add_channel("ch_a")

        with patch.object(estimation, "run_estimate", FakePackage()):
            run_capsule.run_estimation(
                self.data,
                self.results,
                options=estimation.CorrectionOptions(share_column_profile=False),
            )

        for side in "01":
            np.testing.assert_allclose(self.flat_tif(side), self.package_flat(side))
        for process in self.data_processes():
            self.assertFalse(process["output_parameters"]["column_profile"]["applied"])

    def test_one_side_gets_its_symmetric_profile(self):
        """Tests that one laser side alone loses its tilt (symmetric method)"""
        self.add_channel("ch_a")

        self.run_with(FakePackage())

        columns = self.flat_tif("0").mean(axis=0)
        np.testing.assert_allclose(columns, columns[::-1], rtol=1e-5)
        package = self.package_flat("0").mean(axis=0)
        self.assertGreater(abs(np.log(package[-1] / package[0])), 0.1)
        record = self.data_processes()[0]["output_parameters"]["column_profile"]
        self.assertTrue(record["applied"])
        self.assertEqual(record["sides"], ["0"])

    def test_the_symmetric_profile_is_per_side(self):
        """Tests that each side's flat becomes left-right symmetric"""
        self.use_two_sides()
        self.add_channel("ch_a")

        self.run_with(FakePackage())

        for side in "01":
            columns = self.flat_tif(side).mean(axis=0)
            np.testing.assert_allclose(columns, columns[::-1], rtol=1e-5)
            record = self.side_record(side)
            self.assertIn("symmetric", record["method"])
            self.assertGreater(record["tilt_removed_range"][side], 1.1)

    def test_two_channels_two_sides_call_the_package_four_times(self):
        """Tests the channel by side loop"""
        self.use_two_sides()
        self.add_channel("ch_a")
        self.add_channel("ch_b")
        fake = FakePackage()

        self.run_with(fake)

        self.assertEqual(len(fake.calls), 4)


class TestGetChannel(unittest.TestCase):
    """Tests for reading the channel configuration"""

    def test_json_configuration(self):
        """Tests a preprocess json with S3 input"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).joinpath("preprocess_Ex_488_Em_525.json")
            path.write_text(
                json.dumps({"input_data": "s3://bucket/dataset", "channel": "Ex_488_Em_525"})
            )

            name, channel_path = run_capsule.get_channel(path)

        self.assertEqual(name, "Ex_488_Em_525")
        self.assertEqual(channel_path, "s3://bucket/dataset/Ex_488_Em_525")

    def test_folder_configuration(self):
        """Tests a channel folder in the data folder"""
        name, channel_path = run_capsule.get_channel(Path("/data/Ex_488_Em_525"))

        self.assertEqual(name, "Ex_488_Em_525")
        self.assertEqual(channel_path, "/data/Ex_488_Em_525")


class TestGetChannelValidation(unittest.TestCase):
    """Tests for incomplete channel configuration files"""

    def test_json_without_channel_raises(self):
        """Tests that a json without keys does not become the path None/None"""
        folder = Path(tempfile.mkdtemp(prefix="unittest_"))
        config = folder.joinpath("preprocess_x.json")
        config.write_text(json.dumps({"input_data": "s3://bucket/data"}))

        with self.assertRaises(ValueError):
            run_capsule.get_channel(config)

        shutil.rmtree(folder, ignore_errors=True)


class TestParseArgs(unittest.TestCase):
    """Tests for the capsule inputs"""

    def test_defaults(self):
        """Tests the values without arguments"""
        args = run_capsule.parse_args([])

        self.assertEqual(args.darkfield_relative_path, "derivatives/DarkMaster_cropped.tif")
        self.assertEqual(args.pyramid_level, 2)
        self.assertEqual(args.search_budget_minutes, run_capsule.DEFAULT_SEARCH_BUDGET_MINUTES)
        self.assertTrue(args.scale_flatfield)
        self.assertEqual(args.scale_percentile, 99.9)
        self.assertTrue(args.drop_concentrated_planes)
        self.assertTrue(args.darkmap_when_dark_matters)
        self.assertEqual(args.darkmap_n_tiles, 12)
        self.assertTrue(args.share_column_profile)
        self.assertFalse(run_capsule.parse_args(["--no-share-column-profile"]).share_column_profile)
        self.assertTrue(args.destripe_before_fit)
        self.assertFalse(run_capsule.parse_args(["--no-destripe-before-fit"]).destripe_before_fit)
        self.assertEqual(args.smoothness_flatfield, 5.0)

    def test_correction_options_can_be_turned_off(self):
        """Tests the --no- forms and custom values"""
        args = run_capsule.parse_args(
            [
                "--no-scale-flatfield",
                "--no-drop-concentrated-planes",
                "--no-darkmap-when-dark-matters",
                "--scale-percentile",
                "99",
                "--darkmap-n-tiles",
                "4",
                "--smoothness-flatfield",
                "7.5",
            ]
        )

        self.assertFalse(args.scale_flatfield)
        self.assertFalse(args.drop_concentrated_planes)
        self.assertFalse(args.darkmap_when_dark_matters)
        self.assertEqual(args.scale_percentile, 99.0)
        self.assertEqual(args.darkmap_n_tiles, 4)
        self.assertEqual(args.smoothness_flatfield, 7.5)

    def test_custom_values(self):
        """Tests that the inputs are parsed"""
        args = run_capsule.parse_args(
            [
                "--darkfield-relative-path",
                "derivatives/Dark.tif",
                "--pyramid-level",
                "3",
                "--search-budget-minutes",
                "60",
            ]
        )

        self.assertEqual(args.darkfield_relative_path, "derivatives/Dark.tif")
        self.assertEqual(args.pyramid_level, 3)
        self.assertEqual(args.search_budget_minutes, 60.0)

    def test_invalid_values_exit(self):
        """Tests that invalid inputs are rejected before any work"""
        for bad in (
            ["--pyramid-level", "-1"],
            ["--search-budget-minutes", "0"],
            ["--scale-percentile", "0"],
            ["--scale-percentile", "100.5"],
            ["--darkmap-n-tiles", "0"],
            ["--smoothness-flatfield", "0"],
            ["--smoothness-flatfield", "-1"],
        ):
            with self.subTest(bad=bad):
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    run_capsule.parse_args(bad)


class TestMain(unittest.TestCase):
    """Tests for the logging of the stages"""

    def test_failure_is_logged_and_raised(self):
        """Tests that a failure logs stage_failure and is raised again"""
        with patch.object(run_capsule, "run_estimation", side_effect=RuntimeError("boom")):
            with patch.object(run_capsule.logger, "error") as mock_error:
                with self.assertRaises(RuntimeError):
                    run_capsule.main([])

        self.assertEqual(mock_error.call_args.kwargs["extra"]["event_type"], "stage_failure")

    def test_success_is_logged(self):
        """Tests that a clean run logs stage_complete"""
        with patch.object(run_capsule, "run_estimation"):
            with patch.object(run_capsule.logger, "info") as mock_info:
                run_capsule.main([])

        events = [
            call.kwargs.get("extra", {}).get("event_type") for call in mock_info.call_args_list
        ]
        self.assertIn("stage_start", events)
        self.assertIn("stage_complete", events)

    def test_correction_options_reach_the_run(self):
        """Tests that the parsed options are the ones passed to run_estimation"""
        with patch.object(run_capsule, "run_estimation") as mock_run:
            run_capsule.main(
                [
                    "--no-darkmap-when-dark-matters",
                    "--darkmap-n-tiles",
                    "5",
                    "--smoothness-flatfield",
                    "6",
                ]
            )

        options = mock_run.call_args.kwargs["options"]
        self.assertTrue(options.share_column_profile)
        self.assertFalse(options.darkmap_when_dark_matters)
        self.assertEqual(options.darkmap_n_tiles, 5)
        self.assertEqual(options.smoothness_flatfield, 6.0)
        self.assertTrue(options.scale_flatfield)


if __name__ == "__main__":
    unittest.main()
