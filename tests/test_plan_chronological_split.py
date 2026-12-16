import csv
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.generate_bitstamp_windows import (
    CANONICAL_COLUMNS,
    DEFAULT_WINDOW_SIZE,
    FOUR_HOURS_SECONDS,
    MANIFEST_COLUMNS,
)
from src.plan_chronological_split import (
    ASSIGNMENTS_FILENAME,
    BOUNDARIES_FILENAME,
    COUNTS_FILENAME,
    REPORT_FILENAME,
    SplitPlanningError,
    plan_chronological_split,
    split_row_boundaries,
)


def build_candles(count):
    first_timestamp = 1_600_000_000
    first_timestamp -= first_timestamp % FOUR_HOURS_SECONDS
    candles = []
    for index in range(count):
        timestamp = first_timestamp + index * FOUR_HOURS_SECONDS
        candles.append(
            {
                "timestamp_open": str(timestamp),
                "timestamp_close": str(timestamp + FOUR_HOURS_SECONDS),
                "datetime_utc": datetime.fromtimestamp(
                    timestamp,
                    tz=timezone.utc,
                ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "symbol": "BTCUSD",
                "base_asset": "BTC",
                "quote_asset": "USD",
                "market_type": "spot",
                "venue": "bitstamp",
                "provider": "bitstamp",
                "timeframe": "4h",
                "is_complete": "True",
                "open": "100",
                "high": "101",
                "low": "99",
                "close": "100",
                "volume_base": "1",
            }
        )
    return candles


class TestChronologicalSplitPlanner(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.canonical_path = self.root / "data" / "canonical.csv"
        self.manifest_path = self.root / "data" / "windows.csv"
        self.output_directory = self.root / "data" / "chronological_validation"
        self.canonical_path.parent.mkdir(parents=True)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_inputs(self, row_count, intervals):
        candles = build_candles(row_count)
        with self.canonical_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as canonical_file:
            writer = csv.DictWriter(
                canonical_file,
                fieldnames=CANONICAL_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(candles)
        canonical_sha256 = hashlib.sha256(
            self.canonical_path.read_bytes()
        ).hexdigest()
        manifest_rows = []
        for index, (start, end) in enumerate(intervals):
            manifest_rows.append(
                {
                    "manifest_schema_version": "1",
                    "window_id": f"synthetic-window-{index}",
                    "source_dataset_path": "data/canonical.csv",
                    "source_dataset_sha256": canonical_sha256,
                    "symbol": "BTCUSD",
                    "base_asset": "BTC",
                    "quote_asset": "USD",
                    "market_type": "spot",
                    "venue": "bitstamp",
                    "provider": "bitstamp",
                    "timeframe": "4h",
                    "window_size": str(DEFAULT_WINDOW_SIZE),
                    "stride": "1",
                    "source_start_row": str(start),
                    "source_end_row_exclusive": str(end),
                    "candle_count": str(end - start),
                    "start_timestamp_open": candles[start]["timestamp_open"],
                    "last_timestamp_open": candles[end - 1]["timestamp_open"],
                    "end_timestamp_close": candles[end - 1]["timestamp_close"],
                }
            )
        with self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            writer = csv.DictWriter(
                manifest_file,
                fieldnames=MANIFEST_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(manifest_rows)
        return canonical_sha256

    def run_planner(self):
        return plan_chronological_split(
            self.canonical_path,
            self.manifest_path,
            self.output_directory,
            self.root,
        )

    def read_assignments(self):
        with (self.output_directory / ASSIGNMENTS_FILENAME).open(
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            return list(csv.DictReader(assignments_file))

    def test_integer_floor_boundaries(self):
        self.assertEqual(split_row_boundaries(7), (4, 5))
        self.assertEqual(split_row_boundaries(0), (0, 0))
        with self.assertRaises(ValueError):
            split_row_boundaries(True)

    def test_small_synthetic_dataset_has_correct_boundaries_and_empty_counts(self):
        canonical_sha256 = self.write_inputs(7, [])
        result = self.run_planner()

        self.assertEqual(result["canonical_row_count"], 7)
        self.assertEqual(
            [
                result["partitions"][name]["end_row_exclusive"]
                for name in ("TRAIN", "VALIDATION", "TEST")
            ],
            [4, 5, 7],
        )
        self.assertEqual(result["counts"]["total_windows"], 0)
        self.assertTrue(result["counts"]["all_windows_accounted_for"])
        self.assertEqual(
            result["provenance"]["canonical_dataset_sha256"],
            canonical_sha256,
        )

    def test_whole_windows_boundary_crossings_and_exact_60_candle_intervals(self):
        intervals = [
            (0, 60),
            (220, 280),
            (280, 340),
            (250, 310),
            (310, 370),
            (340, 400),
        ]
        canonical_sha256 = self.write_inputs(400, intervals)
        result = self.run_planner()
        assignments = self.read_assignments()

        self.assertEqual(
            [row["partition"] for row in assignments],
            [
                "TRAIN",
                "TRAIN",
                "VALIDATION",
                "BOUNDARY_CROSSING",
                "BOUNDARY_CROSSING",
                "TEST",
            ],
        )
        self.assertEqual(
            [result["partitions"][name]["end_row_exclusive"] for name in (
                "TRAIN",
                "VALIDATION",
                "TEST",
            )],
            [280, 340, 400],
        )
        self.assertEqual(assignments[0]["source_start_row"], "0")
        self.assertEqual(assignments[-1]["source_end_row_exclusive"], "400")
        self.assertEqual(
            {
                row["window_id"]
                for row in assignments
                if row["partition"] == "BOUNDARY_CROSSING"
            },
            {"synthetic-window-3", "synthetic-window-4"},
        )
        self.assertEqual(
            [int(row["source_end_row_exclusive"]) - int(row["source_start_row"])
             for row in assignments],
            [60] * len(intervals),
        )
        self.assertEqual(
            result["partitions"]["VALIDATION"]["start_timestamp_open"],
            datetime.fromtimestamp(
                int(build_candles(400)[280]["timestamp_open"]),
                tz=timezone.utc,
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        self.assertEqual(
            len({row["window_id"] for row in assignments}),
            len(intervals),
        )
        self.assertEqual(result["counts"]["train"], 2)
        self.assertEqual(result["counts"]["validation"], 1)
        self.assertEqual(result["counts"]["test"], 1)
        self.assertEqual(result["counts"]["boundary_crossing"], 2)
        self.assertEqual(result["counts"]["total_windows"], len(intervals))
        self.assertEqual(result["counts"]["assigned_windows"], 4)
        self.assertTrue(result["counts"]["all_windows_accounted_for"])
        self.assertEqual(
            {row["source_dataset_sha256"] for row in assignments},
            {canonical_sha256},
        )

    def test_outputs_include_manifest_provenance_counts_and_report(self):
        self.write_inputs(400, [(0, 60), (280, 340), (340, 400)])
        manifest_sha256 = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()
        result = self.run_planner()

        with (self.output_directory / BOUNDARIES_FILENAME).open(
            encoding="utf-8"
        ) as boundaries_file:
            boundaries = json.load(boundaries_file)
        with (self.output_directory / COUNTS_FILENAME).open(
            encoding="utf-8"
        ) as counts_file:
            counts = json.load(counts_file)
        report = (self.output_directory / REPORT_FILENAME).read_text(
            encoding="utf-8"
        )

        self.assertEqual(
            boundaries["provenance"]["manifest_sha256"],
            manifest_sha256,
        )
        self.assertEqual(
            boundaries["provenance"]["canonical_dataset_sha256"],
            result["provenance"]["canonical_dataset_sha256"],
        )
        self.assertEqual(counts["total_windows"], 3)
        self.assertTrue(counts["all_windows_accounted_for"])
        self.assertIn("This report records row-based split boundaries", report)
        self.assertIn("BOUNDARY_CROSSING", report)

    def test_manifest_with_non_60_candle_range_is_rejected(self):
        self.write_inputs(400, [(0, 59)])

        with self.assertRaisesRegex(SplitPlanningError, "60-candle"):
            self.run_planner()

    def test_input_provenance_mismatch_is_rejected(self):
        self.write_inputs(400, [(0, 60)])
        content = self.manifest_path.read_text(encoding="utf-8")
        self.manifest_path.write_text(
            content.replace("data/canonical.csv", "data/other.csv"),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(SplitPlanningError, "source path"):
            self.run_planner()


if __name__ == "__main__":
    unittest.main()
