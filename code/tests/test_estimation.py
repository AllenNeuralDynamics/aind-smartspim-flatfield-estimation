"""Tests for the layer between the capsule and aind-flatfield-correction"""

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import tifffile as tif
from aind_smartspim_flatfield_estimation import estimation


def make_sidecar(suspicious=False, reasons=None, search_reason=None):
    """Builds a sidecar like the one the package writes"""
    return {
        "suspicious": suspicious,
        "guard": {"ok": not suspicious, "reasons": reasons or []},
        "search": {"reason": search_reason, "chose_baseline": False},
        "params": {"smoothness_flatfield": 2.0},
        "scaling": {"applied": True, "scale": 1.2},
        "plane_filter": {"enabled": True, "applied": False},
        "darkmap": {"enabled": True, "applied": False},
    }


class TestBuildEstimateArgv(unittest.TestCase):
    """Tests for the package arguments"""

    def build(self, **kwargs):
        """Builds the arguments with fixed values"""
        return estimation.build_estimate_argv(
            channel_path="s3://bucket/dataset/Ex_488_Em_525",
            darkfield_path="/data/derivatives/DarkMaster_cropped.tif",
            output_folder="/results/flatfield_estimation/Ex_488_Em_525",
            output_name="Ex_488_Em_525",
            **{"pyramid_level": 2, "max_search_minutes": 480, **kwargs},
        )

    def value_of(self, argv, flag):
        """Gets the value that follows a flag"""
        return argv[argv.index(flag) + 1]

    def test_validate_is_on_by_default(self):
        """Tests the validation figures are written by default"""
        self.assertIn("--validate", self.build())

    def test_validate_can_be_turned_off(self):
        """Tests that validate=False removes the flag"""
        self.assertNotIn("--validate", self.build(validate=False))

    def test_smartspim_settings(self):
        """Tests the settings that belong to SmartSPIM"""
        argv = self.build()

        self.assertEqual(argv[0], "s3://bucket/dataset/Ex_488_Em_525")
        self.assertEqual(self.value_of(argv, "--pyramid-level"), "2")
        self.assertEqual(self.value_of(argv, "--tile-pattern"), r"\.zarr$")
        self.assertEqual(
            self.value_of(argv, "--darkfield-image"),
            "/data/derivatives/DarkMaster_cropped.tif",
        )
        self.assertEqual(self.value_of(argv, "--output-name"), "Ex_488_Em_525")
        self.assertEqual(self.value_of(argv, "--method"), "fit")

    def test_pyramid_level_and_budget_come_from_the_caller(self):
        """Tests that the settings are arguments, not constants of the module"""
        argv = self.build(pyramid_level=3, max_search_minutes=120)

        self.assertEqual(self.value_of(argv, "--pyramid-level"), "3")
        self.assertEqual(self.value_of(argv, "--max-search-minutes"), "120")
        self.assertFalse(hasattr(estimation, "PYRAMID_LEVEL"))
        self.assertFalse(hasattr(estimation, "SEARCH_BUDGET_MINUTES"))

    def test_search_cannot_be_skipped(self):
        """Tests that the arguments never skip the parameter search"""
        self.assertNotIn("--skip-search", self.build())
        self.assertNotIn("--skip-search", self.build(validate=False))
        self.assertNotIn("--skip-search", self.build(pyramid_level=3))


class TestCorrectionOptions(unittest.TestCase):
    """Tests for the scaling, plane filter and darkfield rebuild arguments"""

    def build(self, **kwargs):
        """Builds the arguments with fixed values"""
        return estimation.build_estimate_argv(
            channel_path="s3://bucket/dataset/Ex_488_Em_525",
            darkfield_path="/data/derivatives/DarkMaster_cropped.tif",
            output_folder="/results/flatfield_estimation/Ex_488_Em_525",
            output_name="Ex_488_Em_525",
            pyramid_level=2,
            max_search_minutes=120,
            **kwargs,
        )

    def test_every_option_is_passed_explicitly_and_on_by_default(self):
        """Tests that a change of a package default does not change the capsule"""
        argv = self.build()

        self.assertIn("--upsample", argv)
        self.assertIn("--scale-flatfield", argv)
        self.assertEqual(argv[argv.index("--scale-percentile") + 1], "99.9")
        self.assertIn("--drop-concentrated-planes", argv)
        self.assertIn("--darkmap-when-dark-matters", argv)
        self.assertEqual(argv[argv.index("--darkmap-n-tiles") + 1], "12")
        self.assertEqual(
            json.loads(argv[argv.index("--basic-config") + 1]), {"smoothness_flatfield": 5.0}
        )
        # Capsule-side: never reaches the package.
        self.assertFalse(any("column" in flag for flag in argv))

    def test_options_can_be_turned_off(self):
        """Tests the arguments with every option off"""
        argv = self.build(
            options=estimation.CorrectionOptions(
                scale_flatfield=False,
                drop_concentrated_planes=False,
                darkmap_when_dark_matters=False,
            )
        )

        self.assertIn("--no-scale-flatfield", argv)
        self.assertNotIn("--scale-flatfield", argv)
        self.assertNotIn("--drop-concentrated-planes", argv)
        self.assertNotIn("--darkmap-when-dark-matters", argv)

    def test_the_fallback_smoothness_can_be_changed(self):
        """Tests that a custom smoothness is the only key sent in --basic-config"""
        argv = self.build(options=estimation.CorrectionOptions(smoothness_flatfield=8))

        self.assertEqual(
            json.loads(argv[argv.index("--basic-config") + 1]), {"smoothness_flatfield": 8.0}
        )

    def test_the_package_merges_the_smoothness_over_its_solver_defaults(self):
        """Tests that only the smoothness changes in the configuration the package fits with"""
        from aind_flatfield_correction.core.basicpy.cli import build_parser
        from aind_flatfield_correction.core.basicpy.config import BASIC_CONFIG, load_basic_config

        args = build_parser().parse_args(self.build())
        config = load_basic_config(args.basic_config)

        self.assertEqual(config, {**BASIC_CONFIG, "smoothness_flatfield": 5.0})

    def test_defaults_are_the_package_defaults(self):
        """Tests that the percentile and tile count follow the package"""
        from aind_flatfield_correction.core.basicpy.config import (
            DARKMAP_N_TILES,
            FLAT_SCALE_PERCENTILE,
        )

        defaults = estimation.CorrectionOptions()
        self.assertEqual(defaults.scale_percentile, FLAT_SCALE_PERCENTILE)
        self.assertEqual(defaults.darkmap_n_tiles, DARKMAP_N_TILES)

    def test_the_package_parser_accepts_the_arguments(self):
        """Tests the flag names against the package command line"""
        from aind_flatfield_correction.core.basicpy.cli import build_parser

        options = estimation.CorrectionOptions(scale_percentile=99.5, darkmap_n_tiles=6)
        for argv in (
            self.build(options=options),
            self.build(
                options=estimation.CorrectionOptions(
                    scale_flatfield=False,
                    drop_concentrated_planes=False,
                    darkmap_when_dark_matters=False,
                )
            ),
        ):
            with self.subTest(argv=argv):
                args = build_parser().parse_args(argv)
                self.assertEqual(args.method, "fit")
                self.assertTrue(args.validate)
                self.assertFalse(args.skip_search)
                self.assertTrue(args.upsample)

        args = build_parser().parse_args(self.build(options=options))
        self.assertTrue(args.scale_flatfield)
        self.assertEqual(args.scale_percentile, 99.5)
        self.assertTrue(args.drop_concentrated_planes)
        self.assertTrue(args.darkmap_when_dark_matters)
        self.assertEqual(args.darkmap_n_tiles, 6)


class TestRunEstimate(unittest.TestCase):
    """Tests for the call to the package"""

    def test_calls_package_main_with_arguments(self):
        """Tests that the arguments go to the package unchanged"""
        fake_module = MagicMock()

        with patch.dict(
            "sys.modules",
            {"aind_flatfield_correction.core.basicpy.cli": fake_module},
        ):
            estimation.run_estimate(["a", "b"])

        fake_module.main.assert_called_once_with(["a", "b"], stack_loader=None)

    def test_passes_the_stack_loader_to_the_package(self):
        """Tests that a stack loader reaches the package main"""
        fake_module = MagicMock()
        loader = object()

        with patch.dict(
            "sys.modules",
            {"aind_flatfield_correction.core.basicpy.cli": fake_module},
        ):
            estimation.run_estimate(["a"], stack_loader=loader)

        fake_module.main.assert_called_once_with(["a"], stack_loader=loader)


class TestRunEstimateExit(unittest.TestCase):
    """Tests for SystemExit raised by the package"""

    def run_with_exit(self, code):
        """Runs run_estimate with a package that exits with the code"""
        fake_module = MagicMock()
        fake_module.main.side_effect = SystemExit(code)
        with patch.dict(
            "sys.modules",
            {"aind_flatfield_correction.core.basicpy.cli": fake_module},
        ):
            estimation.run_estimate(["a"])

    def test_bad_arguments_become_an_exception(self):
        """Tests that argparse exits are catchable as Exception"""
        with self.assertRaises(estimation.FlatfieldEstimationError):
            self.run_with_exit(2)

    def test_clean_exit_is_not_an_error(self):
        """Tests that exit code 0 or None is accepted"""
        self.run_with_exit(0)
        self.run_with_exit(None)


class TestReadEstimationReport(unittest.TestCase):
    """Tests for reading the package sidecar"""

    def setUp(self):
        """Creates a temporary folder"""
        self.folder = Path(tempfile.mkdtemp(prefix="unittest_"))

    def tearDown(self):
        """Removes the temporary folder"""
        shutil.rmtree(self.folder, ignore_errors=True)

    def write_sidecar(self, sidecar):
        """Writes a sidecar and returns its path"""
        path = self.folder.joinpath("flatfield_ch.json")
        path.write_text(json.dumps(sidecar))
        return path

    def test_clean_sidecar(self):
        """Tests a flatfield that passed and a search that ran"""
        report = estimation.read_estimation_report(self.write_sidecar(make_sidecar()))

        self.assertFalse(report.suspicious)
        self.assertEqual(report.guard_reasons, [])
        self.assertIsNone(report.search_reason)
        self.assertFalse(report.search_skipped)
        self.assertEqual(report.params, {"smoothness_flatfield": 2.0})

    def test_suspicious_sidecar(self):
        """Tests that the guard reasons are returned"""
        sidecar = make_sidecar(suspicious=True, reasons=["std 0.01 < floor 0.03"])
        report = estimation.read_estimation_report(self.write_sidecar(sidecar))

        self.assertTrue(report.suspicious)
        self.assertEqual(report.guard_reasons, ["std 0.01 < floor 0.03"])

    def test_skipped_search(self):
        """Tests that a skipped search is reported"""
        sidecar = make_sidecar(search_reason="over_budget")
        report = estimation.read_estimation_report(self.write_sidecar(sidecar))

        self.assertTrue(report.search_skipped)
        self.assertEqual(report.search_reason, "over_budget")

    def test_search_that_kept_the_baseline_is_not_skipped(self):
        """Tests that choosing the baseline smoothness is a valid search"""
        sidecar = make_sidecar()
        sidecar["search"]["chose_baseline"] = True
        report = estimation.read_estimation_report(self.write_sidecar(sidecar))

        self.assertFalse(report.search_skipped)

    def test_suspicious_and_skipped_search(self):
        """Tests that both problems are reported together"""
        sidecar = make_sidecar(
            suspicious=True, reasons=["span too low"], search_reason="all_candidates_failed"
        )
        report = estimation.read_estimation_report(self.write_sidecar(sidecar))

        self.assertTrue(report.suspicious)
        self.assertTrue(report.search_skipped)
        self.assertEqual(report.search_reason, "all_candidates_failed")

    def test_sidecar_without_search_section(self):
        """Tests a sidecar where the search value is null"""
        sidecar = make_sidecar()
        sidecar["search"] = None
        report = estimation.read_estimation_report(self.write_sidecar(sidecar))

        self.assertFalse(report.search_skipped)

    def test_missing_sidecar(self):
        """Tests that a missing sidecar raises an error"""
        with self.assertRaises(FileNotFoundError):
            estimation.read_estimation_report(self.folder.joinpath("missing.json"))


class TestWriteSideFlats(unittest.TestCase):
    """Tests for the flatfield tif files"""

    def setUp(self):
        """Creates a temporary folder and a flatfield"""
        self.folder = Path(tempfile.mkdtemp(prefix="unittest_"))
        self.flatfield = np.random.rand(8, 6).astype(np.float64) + 0.5
        self.flatfield_path = self.folder.joinpath("flatfield_ch_level0.npy")
        np.save(self.flatfield_path, self.flatfield)

    def tearDown(self):
        """Removes the temporary folder"""
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_file_name_has_channel_and_side(self):
        """Tests the file name of one side"""
        path = estimation.write_flat(self.flatfield_path, "Ex_488_Em_525", "1", self.folder)

        self.assertEqual(Path(path).name, "estimated_flat_laser_Ex_488_Em_525_side_1.tif")
        self.assertTrue(Path(path).exists())

    def test_file_is_float32_with_the_same_values(self):
        """Tests the dtype, shape and values of the written flatfield"""
        written = tif.imread(estimation.write_flat(self.flatfield_path, "ch", "0", self.folder))

        self.assertEqual(written.dtype, np.float32)
        self.assertEqual(written.shape, self.flatfield.shape)
        np.testing.assert_allclose(written, self.flatfield, rtol=1e-6)


class TestWriteSideDarks(unittest.TestCase):
    """Tests for the darkfield tif files"""

    def setUp(self):
        """Creates a temporary folder and a darkfield"""
        self.folder = Path(tempfile.mkdtemp(prefix="unittest_"))
        self.darkfield = np.random.rand(8, 6).astype(np.float64) + 90.0
        self.darkfield_path = self.folder.joinpath("darkfield_ch_level0.npy")
        np.save(self.darkfield_path, self.darkfield)

    def tearDown(self):
        """Removes the temporary folder"""
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_file_name_has_channel_and_side(self):
        """Tests the file name of one side"""
        path = estimation.write_dark(self.darkfield_path, "Ex_488_Em_525", "1", self.folder)

        self.assertEqual(Path(path).name, "estimated_dark_laser_Ex_488_Em_525_side_1.tif")

    def test_file_is_float32_with_the_same_values(self):
        """Tests the dtype, shape and values of the written darkfield"""
        written = tif.imread(estimation.write_dark(self.darkfield_path, "ch", "0", self.folder))

        self.assertEqual(written.dtype, np.float32)
        np.testing.assert_allclose(written, self.darkfield, rtol=1e-6)


class TestReportCorrections(unittest.TestCase):
    """Tests for the darkfield and plane filter verdicts of the report"""

    def report(self, **sidecar):
        """Builds a report from a sidecar"""
        return estimation.EstimationReport(
            suspicious=False, guard_reasons=[], search_reason=None, params={}, sidecar=sidecar
        )

    def test_without_the_keys_nothing_was_corrected(self):
        """Tests a sidecar without darkmap and plane_filter"""
        report = self.report()

        self.assertFalse(report.darkfield_replaced)
        self.assertFalse(report.darkfield_rebuild_failed)
        self.assertFalse(report.flatfield_scaled)
        self.assertEqual(report.planes_dropped, 0)

    def test_rebuild_failed_only_when_the_darkmap_did_not_pass(self):
        """Tests that a darkmap not tried, or used, is not a failed rebuild"""
        self.assertTrue(self.report(darkmap={"passed": False}).darkfield_rebuild_failed)
        self.assertFalse(self.report(darkmap={"passed": True}).darkfield_rebuild_failed)
        self.assertFalse(self.report(darkmap={"enabled": True}).darkfield_rebuild_failed)

    def test_flatfield_scaled(self):
        """Tests the scaling verdict"""
        self.assertTrue(self.report(scaling={"applied": True}).flatfield_scaled)
        self.assertFalse(self.report(scaling={"applied": False}).flatfield_scaled)

    def test_darkfield_replaced_only_when_applied(self):
        """Tests that a darkmap that failed its checks did not replace the darkfield"""
        self.assertTrue(self.report(darkmap={"applied": True}).darkfield_replaced)
        self.assertFalse(
            self.report(darkmap={"applied": False, "passed": False}).darkfield_replaced
        )

    def test_planes_dropped_only_when_applied(self):
        """Tests the number of planes the filter dropped"""
        self.assertEqual(
            self.report(plane_filter={"applied": True, "n_dropped": 8}).planes_dropped, 8
        )
        self.assertEqual(
            self.report(plane_filter={"enabled": True, "applied": False}).planes_dropped, 0
        )


def synthetic_side_flats(height=160, width=200, bias=0.6):
    """
    Flats of two laser sides with the same true column profile, their own
    row profiles, and a mirrored tissue-layout slope in each.

    Returns the two flats, the true column profile and the true row profiles.
    """
    x = np.linspace(-1, 1, width)
    y = np.linspace(-1, 1, height)
    columns = 1 - 0.1 * x**2
    rows = {"0": 1 - 0.2 * y**2, "1": 1 - 0.4 * (y - 0.1) ** 2}
    slope = {"0": np.exp(bias * x / 2), "1": np.exp(-bias * x / 2)}
    flats = {s: rows[s][:, None] * columns[None, :] * slope[s][None, :] for s in "01"}
    return flats, columns, rows


class TestShareColumnProfile(unittest.TestCase):
    """Tests for the symmetric left-to-right profile of the laser sides' flats"""

    def normalized(self, profile):
        """Profile divided by its mean"""
        return profile / profile.mean()

    def test_the_layout_tilt_cancels(self):
        """Tests that every side gets the true (symmetric) column profile back"""
        flats, columns, _ = synthetic_side_flats()

        shared, _ = estimation.share_column_profile(flats)

        for side in "01":
            np.testing.assert_allclose(
                self.normalized(shared[side].mean(axis=0)), self.normalized(columns), rtol=1e-5
            )

    def test_each_side_keeps_its_row_profile(self):
        """Tests that the top-to-bottom shape of each side is unchanged"""
        flats, _, rows = synthetic_side_flats()

        shared, _ = estimation.share_column_profile(flats)

        for side in "01":
            np.testing.assert_allclose(
                self.normalized(shared[side].mean(axis=1)), self.normalized(rows[side]), rtol=1e-5
            )

    def test_the_two_dimensional_detail_is_kept(self):
        """Tests that only a function of the column multiplies each flat"""
        flats, _, _ = synthetic_side_flats()
        flats["0"][40:50, 60:70] *= 1.2

        shared, _ = estimation.share_column_profile(flats)

        ratio = shared["0"] / flats["0"]
        np.testing.assert_allclose(ratio.std(axis=0), 0, atol=1e-6)

    def test_normalization(self):
        """Tests the percentile and the mean normalizations"""
        flats, _, _ = synthetic_side_flats()

        by_percentile, report = estimation.share_column_profile(flats, scale_percentile=99.9)
        by_mean, _ = estimation.share_column_profile(flats)

        for side in "01":
            self.assertAlmostEqual(float(np.percentile(by_percentile[side], 99.9)), 1.0, places=5)
            self.assertAlmostEqual(float(by_mean[side].mean()), 1.0, places=5)
            self.assertEqual(by_percentile[side].dtype, np.float32)
        self.assertEqual(report["normalization"], "percentile 99.9 = 1")

    def test_report(self):
        """Tests that the report shows the tilt removed"""
        flats, _, _ = synthetic_side_flats()

        _, report = estimation.share_column_profile(flats)

        self.assertTrue(report["applied"])
        self.assertEqual(report["sides"], ["0", "1"])
        self.assertIn("symmetric", report["method"])
        for side in "01":
            self.assertGreater(
                report["column_range_before"][side], report["column_range_after"][side]
            )
            # bias 0.6 across the field: exp(0.6) between the two edges
            self.assertAlmostEqual(report["tilt_removed_range"][side], np.exp(0.6), places=5)

    def test_the_tilt_removed_is_not_the_range_before(self):
        """Tests tilt_removed_range on a profile whose range is not only the tilt"""
        flats, _, _ = synthetic_side_flats(bias=0.4)
        x = np.linspace(-1, 1, flats["0"].shape[1])
        flats["0"] = flats["0"] * (1 - 0.3 * x**2)[None, :]  # deeper symmetric falloff

        _, report = estimation.share_column_profile({"0": flats["0"]})

        self.assertAlmostEqual(report["tilt_removed_range"]["0"], np.exp(0.4), places=5)
        self.assertNotAlmostEqual(
            report["tilt_removed_range"]["0"], report["column_range_before"]["0"], places=2
        )

    def test_symmetric_works_with_one_side(self):
        """Tests that one side alone gets its true column profile back"""
        flats, columns, rows = synthetic_side_flats()

        shared, report = estimation.share_column_profile({"0": flats["0"]})

        np.testing.assert_allclose(
            self.normalized(shared["0"].mean(axis=0)), self.normalized(columns), rtol=1e-5
        )
        np.testing.assert_allclose(
            self.normalized(shared["0"].mean(axis=1)), self.normalized(rows["0"]), rtol=1e-5
        )
        self.assertEqual(report["sides"], ["0"])

    def test_symmetric_does_not_need_exactly_mirrored_sides(self):
        """Tests sides whose tilts differ: both get their true column profile back"""
        flats, columns, _ = synthetic_side_flats()
        x = np.linspace(-1, 1, flats["1"].shape[1])
        flats["1"] = flats["1"] * np.exp(0.2 * x)[None, :]  # side 1 tilt weaker than side 0's

        shared, _ = estimation.share_column_profile(flats)

        for side in "01":
            np.testing.assert_allclose(
                self.normalized(shared[side].mean(axis=0)), self.normalized(columns), rtol=1e-5
            )

    def test_symmetric_cannot_keep_an_asymmetric_falloff(self):
        """Tests the limit: a real one-sided falloff is removed with the tilt"""
        flats, columns, _ = synthetic_side_flats(bias=0)
        x = np.linspace(-1, 1, flats["0"].shape[1])
        lopsided = columns * np.exp(0.1 * x)
        flats = {"0": flats["0"] / columns[None, :] * lopsided[None, :]}

        shared, _ = estimation.share_column_profile(flats)

        np.testing.assert_allclose(
            self.normalized(shared["0"].mean(axis=0)), self.normalized(columns), rtol=1e-5
        )

    def test_invalid_inputs_raise(self):
        """Tests no flat, different shapes and non-positive flats"""
        flats, _, _ = synthetic_side_flats()
        cases = [
            {},
            {"0": flats["0"], "1": flats["1"][:, :-1]},
            {"0": flats["0"], "1": flats["1"] * 0},
            {"0": flats["0"], "1": np.where(flats["1"] > 0.9, np.nan, flats["1"])},
        ]
        for case in cases:
            with self.subTest(sides=sorted(case)):
                with self.assertRaises(ValueError):
                    estimation.share_column_profile(case)


class TestBuildTilePattern(unittest.TestCase):
    """Tests for the tile selection regex"""

    def test_matches_only_the_given_tiles(self):
        """Tests the pattern against real tile folder names"""
        pattern = re.compile(estimation.build_tile_pattern(["345020_229180", "409820_177340"]))

        self.assertTrue(pattern.search("345020_229180.ome.zarr"))
        self.assertTrue(pattern.search("409820_177340.ome.zarr"))
        self.assertFalse(pattern.search("345020_151420.ome.zarr"))
        # No partial matches of an id inside a longer name
        self.assertFalse(pattern.search("1345020_229180.ome.zarr"))
        self.assertFalse(pattern.search("345020_2291800.ome.zarr"))

    def test_no_tiles_raises(self):
        """Tests that an empty side cannot build a pattern"""
        with self.assertRaises(ValueError):
            estimation.build_tile_pattern([])


class TestErrors(unittest.TestCase):
    """Tests for the error messages"""

    def test_search_skipped_error_names_channel_and_reason(self):
        """Tests the error message has the channel and the reason"""
        error = estimation.SearchSkippedError({"ch_a": "over_budget"})

        self.assertIn("ch_a", str(error))
        self.assertIn("over_budget", str(error))
        self.assertIsInstance(error, estimation.FlatfieldEstimationError)


if __name__ == "__main__":
    unittest.main()


class TestStrictSidecar(unittest.TestCase):
    """Tests for the validation of the sidecar"""

    def setUp(self):
        """Creates a temporary folder"""
        self.folder = Path(tempfile.mkdtemp(prefix="unittest_"))
        self.path = self.folder.joinpath("flatfield_ch.json")

    def tearDown(self):
        """Removes the temporary folder"""
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_renamed_suspicious_key_raises(self):
        """Tests that a missing key is not read as not suspicious"""
        sidecar = make_sidecar()
        sidecar["flagged"] = sidecar.pop("suspicious")
        self.path.write_text(json.dumps(sidecar))

        with self.assertRaises(ValueError) as context:
            estimation.read_estimation_report(self.path)

        self.assertIn("suspicious", str(context.exception))

    def test_missing_correction_keys_raise(self):
        """Tests that a renamed scaling, plane filter or darkmap record is not read as fine"""
        for key in ("scaling", "plane_filter", "darkmap"):
            with self.subTest(key=key):
                sidecar = make_sidecar()
                sidecar.pop(key)
                self.path.write_text(json.dumps(sidecar))

                with self.assertRaises(ValueError) as context:
                    estimation.read_estimation_report(self.path)

                self.assertIn(key, str(context.exception))

    def test_null_guard_is_accepted(self):
        """Tests a sidecar with guard set to null"""
        sidecar = make_sidecar()
        sidecar["guard"] = None
        self.path.write_text(json.dumps(sidecar))

        report = estimation.read_estimation_report(self.path)

        self.assertEqual(report.guard_reasons, [])
