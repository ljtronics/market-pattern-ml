import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analyze_cluster_outcomes import (
    ClusterOutcomeError,
    analyze_cluster_outcomes,
)


FOUR_HOURS_SECONDS = 14_400
WINDOW_SIZE = 60
N_CLUSTERS = 8
CANONICAL_FIELDS = ["timestamp_open", "timestamp_close", "close"]
MANIFEST_FIELDS = [
    "window_id",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
    "window_size",
    "start_timestamp_open",
    "last_timestamp_open",
    "end_timestamp_close",
]
ASSIGNMENT_FIELDS = [
    "window_id",
    "cluster",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
]


class TestAnalyzeClusterOutcomes(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.canonical_path = self.root / "canonical.csv"
        self.manifest_path = self.root / "manifest.csv"
        self.assignments_path = self.root / "assignments.csv"
        self.experiment_path = self.root / "experiment.json"
        self.output_directory = self.root / "outputs"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_candles(self, count=80, closes=None, omitted_timestamps=()):
        closes = closes or {}
        with self.canonical_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as canonical_file:
            writer = csv.DictWriter(canonical_file, fieldnames=CANONICAL_FIELDS)
            writer.writeheader()
            for index in range(count):
                timestamp_open = 1_000_000 + index * FOUR_HOURS_SECONDS
                if timestamp_open in omitted_timestamps:
                    continue
                writer.writerow(
                    {
                        "timestamp_open": timestamp_open,
                        "timestamp_close": timestamp_open + FOUR_HOURS_SECONDS,
                        "close": closes.get(index, 100.0),
                    }
                )

    def write_inputs(self, windows, clusters=None):
        self.window_count = len(windows)
        clusters = clusters or [0] * len(windows)
        source_hash = hashlib.sha256(self.canonical_path.read_bytes()).hexdigest()
        manifest_rows = []
        assignment_rows = []
        for (window_id, start, end), cluster in zip(windows, clusters):
            manifest_rows.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": str(self.canonical_path.resolve()),
                    "source_dataset_sha256": source_hash,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "window_size": WINDOW_SIZE,
                    "start_timestamp_open": (
                        1_000_000 + start * FOUR_HOURS_SECONDS
                    ),
                    "last_timestamp_open": (
                        1_000_000 + (end - 1) * FOUR_HOURS_SECONDS
                    ),
                    "end_timestamp_close": (
                        1_000_000 + end * FOUR_HOURS_SECONDS
                    ),
                }
            )
            assignment_rows.append(
                {
                    "window_id": window_id,
                    "cluster": cluster,
                    "source_dataset_path": str(self.canonical_path.resolve()),
                    "source_dataset_sha256": source_hash,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                }
            )

        with self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(manifest_rows)
        with self.assignments_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            writer = csv.DictWriter(
                assignments_file,
                fieldnames=ASSIGNMENT_FIELDS,
            )
            writer.writeheader()
            writer.writerows(assignment_rows)

        manifest_hash = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
        experiment = {
            "experiment": "normalized_ohlc_kmeans_baseline",
            "settings": {"n_clusters": N_CLUSTERS, "random_state": 42},
            "input": {
                "windows_processed": len(windows),
                "manifest_path": str(self.manifest_path.resolve()),
                "manifest_sha256": manifest_hash,
                "source_dataset_path": str(self.canonical_path.resolve()),
                "source_dataset_sha256": source_hash,
            },
            "assignments_path": self.assignments_path.name,
        }
        self.experiment_path.write_text(
            json.dumps(experiment),
            encoding="utf-8",
        )

    def run_analysis(self):
        with patch(
            "src.analyze_cluster_outcomes.EXPECTED_WINDOWS",
            self.window_count,
        ):
            return analyze_cluster_outcomes(
                self.assignments_path,
                self.manifest_path,
                self.canonical_path,
                self.experiment_path,
                self.output_directory,
            )

    def test_exact_hand_calculated_returns_use_future_offsets(self):
        self.write_candles(
            count=70,
            closes={59: 100.0, 60: 110.0, 61: 205.0, 62: 90.0, 65: 125.0},
        )
        self.write_inputs([("w0", 0, WINDOW_SIZE)])

        report = self.run_analysis()

        with (self.output_directory / "window_outcomes.csv").open(
            newline="",
            encoding="utf-8",
        ) as output_file:
            row = next(csv.DictReader(output_file))
        self.assertAlmostEqual(float(row["return_1_candle"]), 0.1)
        self.assertAlmostEqual(float(row["return_3_candle"]), -0.1)
        self.assertAlmostEqual(float(row["return_6_candle"]), 0.25)
        self.assertEqual(report["observation_counts"]["1_candle"]["valid"], 1)

    def test_missing_candle_interval_excludes_only_crossing_horizons(self):
        self.write_candles(
            count=72,
            closes={59: 100.0, 60: 105.0},
            omitted_timestamps={1_000_000 + 61 * FOUR_HOURS_SECONDS},
        )
        self.write_inputs([("w0", 0, WINDOW_SIZE)])

        report = self.run_analysis()

        self.assertEqual(report["observation_counts"]["1_candle"]["valid"], 1)
        self.assertEqual(report["observation_counts"]["3_candle"]["valid"], 0)
        self.assertEqual(
            report["observation_counts"]["3_candle"]["excluded_by_reason"],
            {"end_of_dataset": 0, "missing_h4_interval": 1},
        )
        with (self.output_directory / "window_outcomes.csv").open(
            newline="",
            encoding="utf-8",
        ) as output_file:
            row = next(csv.DictReader(output_file))
        self.assertEqual(row["exclusion_reason_3_candle"], "missing_h4_interval")

    def test_end_of_dataset_exclusions_are_counted_per_horizon(self):
        self.write_candles(
            count=63,
            closes={59: 100.0, 60: 101.0, 62: 103.0},
        )
        self.write_inputs([("w0", 0, WINDOW_SIZE)])

        report = self.run_analysis()

        self.assertEqual(report["observation_counts"]["1_candle"]["valid"], 1)
        self.assertEqual(report["observation_counts"]["3_candle"]["valid"], 1)
        self.assertEqual(report["observation_counts"]["6_candle"]["valid"], 0)
        self.assertEqual(
            report["observation_counts"]["6_candle"]["excluded_by_reason"],
            {"end_of_dataset": 1, "missing_h4_interval": 0},
        )

    def test_cluster_aggregation_reports_descriptive_statistics(self):
        self.write_candles(
            count=75,
            closes={
                59: 100.0,
                60: 110.0,
                62: 200.0,
                63: 180.0,
                65: 160.0,
                68: 140.0,
            },
        )
        self.write_inputs(
            [("first", 0, 60), ("second", 3, 63)],
            clusters=[2, 2],
        )

        report = self.run_analysis()

        summary = next(
            row
            for row in report["cluster_summary"]
            if row["cluster"] == 2 and row["horizon_candles"] == 1
        )
        self.assertEqual(summary["valid_observations"], 2)
        self.assertEqual(summary["excluded_end_of_dataset"], 0)
        self.assertAlmostEqual(summary["mean_return"], 0.0)
        self.assertAlmostEqual(summary["median_return"], 0.0)
        self.assertAlmostEqual(summary["positive_return_percentage"], 50.0)
        self.assertAlmostEqual(
            summary["population_standard_deviation"],
            0.1,
        )
        empty_cluster = next(
            row
            for row in report["cluster_summary"]
            if row["cluster"] == 7 and row["horizon_candles"] == 1
        )
        self.assertEqual(empty_cluster["valid_observations"], 0)
        self.assertIsNone(empty_cluster["mean_return"])

    def test_assignment_provenance_must_match_accepted_experiment(self):
        self.write_candles(count=70)
        self.write_inputs([("w0", 0, WINDOW_SIZE)])
        with self.assignments_path.open(
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            rows = list(csv.DictReader(assignments_file))
        rows[0]["source_dataset_sha256"] = "not-the-source-checksum"
        with self.assignments_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            writer = csv.DictWriter(assignments_file, fieldnames=ASSIGNMENT_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        with self.assertRaisesRegex(ClusterOutcomeError, "Assignment provenance"):
            self.run_analysis()

        self.assertFalse(self.output_directory.exists())


if __name__ == "__main__":
    unittest.main()
