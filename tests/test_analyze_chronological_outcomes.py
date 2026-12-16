import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analyze_chronological_outcomes import (
    ChronologicalOutcomeError,
    _describe,
    analyze_chronological_outcomes,
)


FOUR_HOURS_SECONDS = 14_400
WINDOW_SIZE = 60
CLUSTERS = 8
CSV_FIELDS = [
    "window_id",
    "partition",
    "cluster",
    "source_start_row",
    "source_end_row_exclusive",
    "source_dataset_path",
    "source_dataset_sha256",
]


class TestAnalyzeChronologicalOutcomes(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.canonical_path = self.root / "canonical.csv"
        self.boundaries_path = self.root / "split_boundaries.json"
        self.training_path = self.root / "training_assignments.csv"
        self.validation_path = self.root / "validation_assignments.csv"
        self.training_experiment_path = self.root / "training_experiment.json"
        self.training_centroids_path = self.root / "training_centroids.json"
        self.validation_cluster_counts_path = (
            self.root / "validation_cluster_counts.json"
        )
        self.heldout_metadata_path = (
            self.root / "heldout_assignment_metadata.json"
        )
        self.output_directory = self.root / "outputs"
        self.train_end = 70
        self.validation_end = 140
        self.canonical_row_count = 170
        self._write_candles()
        self._write_inputs(
            [(f"train-{index}", index, 60 + index, index % CLUSTERS)
             for index in range(3)],
            [("validation-0", 70, 130, 0)],
        )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _write_candles(self, closes=None, omitted_rows=(), invalid_rows=()):
        closes = closes or {}
        with self.canonical_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as canonical_file:
            writer = csv.DictWriter(
                canonical_file,
                fieldnames=["timestamp_open", "timestamp_close", "close"],
            )
            writer.writeheader()
            for row in range(self.canonical_row_count):
                if row in omitted_rows:
                    continue
                timestamp_open = 1_000_000 + row * FOUR_HOURS_SECONDS
                writer.writerow(
                    {
                        "timestamp_open": timestamp_open,
                        "timestamp_close": (
                            timestamp_open + FOUR_HOURS_SECONDS
                        ),
                        "close": (
                            "not-a-price"
                            if row in invalid_rows
                            else closes.get(row, 100.0)
                        ),
                    }
                )

    def _assignment_rows(self, windows, partition):
        source_hash = hashlib.sha256(self.canonical_path.read_bytes()).hexdigest()
        return [
            {
                "window_id": window_id,
                "partition": partition,
                "cluster": cluster,
                "source_start_row": start,
                "source_end_row_exclusive": end,
                "source_dataset_path": "data/processed/bitstamp_btcusd_4h.csv",
                "source_dataset_sha256": source_hash,
            }
            for window_id, start, end, cluster in windows
        ]

    def _write_assignment_file(self, path, rows, validation=False):
        fields = (
            [
                "window_id",
                "cluster",
                "nearest_distance",
                "source_start_row",
                "source_end_row_exclusive",
                "source_dataset_path",
                "source_dataset_sha256",
            ]
            if validation
            else CSV_FIELDS
        )
        with path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                if validation:
                    row = {**row, "nearest_distance": "0.1"}
                    row.pop("partition")
                writer.writerow(row)

    def _write_inputs(self, training, validation):
        train_rows = self._assignment_rows(training, "TRAIN")
        validation_rows = self._assignment_rows(validation, "VALIDATION")
        self._write_assignment_file(self.training_path, train_rows)
        self._write_assignment_file(
            self.validation_path,
            validation_rows,
            validation=True,
        )
        canonical_hash = hashlib.sha256(
            self.canonical_path.read_bytes()
        ).hexdigest()
        split_assignment_hash = "recorded-split-assignment-hash"
        boundaries = {
            "split_planner": "chronological_window_split",
            "canonical_row_count": self.canonical_row_count,
            "partitions": {
                "TRAIN": {"start_row": 0, "end_row_exclusive": self.train_end},
                "VALIDATION": {
                    "start_row": self.train_end,
                    "end_row_exclusive": self.validation_end,
                },
            },
            "counts": {
                "train": len(training),
                "validation": len(validation),
            },
            "provenance": {
                "canonical_dataset_path": (
                    "data/processed/bitstamp_btcusd_4h.csv"
                ),
                "canonical_dataset_sha256": canonical_hash,
                "manifest_sha256": "manifest-hash",
            },
        }
        self.boundaries_path.write_text(
            json.dumps(boundaries),
            encoding="utf-8",
        )
        boundary_hash = hashlib.sha256(
            self.boundaries_path.read_bytes()
        ).hexdigest()

        training_hash = hashlib.sha256(
            self.training_path.read_bytes()
        ).hexdigest()
        training_cluster_counts = [
            {
                "cluster": cluster,
                "window_count": sum(row["cluster"] == cluster for row in train_rows),
            }
            for cluster in range(CLUSTERS)
        ]
        validation_cluster_counts = [
            {
                "cluster": cluster,
                "window_count": sum(
                    row["cluster"] == cluster for row in validation_rows
                ),
            }
            for cluster in range(CLUSTERS)
        ]
        self.training_centroids_path.write_text(
            "frozen training centroids\n",
            encoding="utf-8",
        )
        centroid_hash = hashlib.sha256(
            self.training_centroids_path.read_bytes()
        ).hexdigest()
        training_experiment = {
            "experiment": "chronological_training_only_kmeans",
            "fit_scope": "TRAIN windows only",
            "input": {
                "canonical_dataset_path": (
                    "data/processed/bitstamp_btcusd_4h.csv"
                ),
                "canonical_dataset_sha256": canonical_hash,
                "split_boundaries_sha256": boundary_hash,
                "split_assignments_sha256": split_assignment_hash,
                "split_assignments_path": (
                    "data/processed/chronological_validation/"
                    "window_assignments.csv"
                ),
                "training_assignments_sha256": training_hash,
                "manifest_sha256": "manifest-hash",
                "centroids_sha256": centroid_hash,
            },
            "settings": {"n_clusters": CLUSTERS, "random_state": 42},
            "outputs": {
                "assignments": self.training_path.name,
                "centroids": self.training_centroids_path.name,
            },
            "cluster_counts": training_cluster_counts,
        }
        self.training_experiment_path.write_text(
            json.dumps(training_experiment),
            encoding="utf-8",
        )
        self.validation_cluster_counts_path.write_text(
            json.dumps(
                {
                    "partition": "VALIDATION",
                    "window_count": len(validation),
                    "cluster_counts": validation_cluster_counts,
                }
            ),
            encoding="utf-8",
        )

    def run_analysis(self):
        return analyze_chronological_outcomes(
            canonical_dataset_path=self.canonical_path,
            split_boundaries_path=self.boundaries_path,
            training_assignments_path=self.training_path,
            validation_assignments_path=self.validation_path,
            training_experiment_path=self.training_experiment_path,
            training_centroids_path=self.training_centroids_path,
            validation_cluster_counts_path=(
                self.validation_cluster_counts_path
            ),
            output_directory=self.output_directory,
        )

    def test_exact_horizon_offsets_and_hand_calculated_returns(self):
        self._write_candles(
            closes={60: 200.0, 61: 999.0, 62: 250.0, 64: 999.0, 65: 150.0}
        )
        self._write_inputs(
            [("train-final-60", 0, 60, 2)],
            [("validation-0", 70, 130, 0)],
        )

        self.run_analysis()

        with (self.output_directory / "training_window_outcomes.csv").open(
            newline="",
            encoding="utf-8",
        ) as outcomes_file:
            outcome = next(csv.DictReader(outcomes_file))
        self.assertAlmostEqual(float(outcome["return_1_candle"]), 1.0)
        self.assertAlmostEqual(float(outcome["return_3_candle"]), 1.5)
        self.assertAlmostEqual(float(outcome["return_6_candle"]), 0.5)
        self.assertEqual(outcome["exclusion_reason_3_candle"], "")

    def test_partition_boundary_excludes_outcome_before_reading_other_partition(self):
        self._write_candles(closes={69: 110.0, 70: 9999.0})
        self._write_inputs(
            [("train-edge", 9, 69, 0)],
            [("validation-0", 70, 130, 0)],
        )

        report = self.run_analysis()

        with (self.output_directory / "training_window_outcomes.csv").open(
            newline="",
            encoding="utf-8",
        ) as outcomes_file:
            outcome = next(csv.DictReader(outcomes_file))
        self.assertAlmostEqual(float(outcome["return_1_candle"]), 0.1)
        self.assertEqual(outcome["exclusion_reason_3_candle"], "partition_boundary")
        train_exclusions = report["exclusions"]["counts"]["TRAIN"]["3_candle"]
        self.assertEqual(train_exclusions["excluded_by_reason"]["partition_boundary"], 1)

    def test_missing_h4_interval_excludes_only_crossing_horizon(self):
        self._write_candles()
        with self.canonical_path.open(newline="", encoding="utf-8") as input_file:
            rows = list(csv.DictReader(input_file))
        for row_index in range(62, len(rows)):
            rows[row_index]["timestamp_open"] = str(
                int(rows[row_index]["timestamp_open"]) + FOUR_HOURS_SECONDS
            )
            rows[row_index]["timestamp_close"] = str(
                int(rows[row_index]["timestamp_close"]) + FOUR_HOURS_SECONDS
            )
        with self.canonical_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=["timestamp_open", "timestamp_close", "close"],
            )
            writer.writeheader()
            writer.writerows(rows)
        self._write_inputs(
            [("train-gap", 0, 60, 0)],
            [("validation-0", 70, 130, 0)],
        )

        report = self.run_analysis()

        with (self.output_directory / "training_window_outcomes.csv").open(
            newline="",
            encoding="utf-8",
        ) as outcomes_file:
            outcome = next(csv.DictReader(outcomes_file))
        self.assertIsNotNone(outcome["return_1_candle"])
        self.assertEqual(
            outcome["exclusion_reason_3_candle"],
            "missing_h4_interval",
        )
        self.assertEqual(
            report["exclusions"]["counts"]["TRAIN"]["3_candle"]
            ["excluded_by_reason"]["missing_h4_interval"],
            1,
        )

    def test_end_of_partition_horizon_handling(self):
        self._write_inputs(
            [("train-end", 9, 69, 0)],
            [("validation-end", 80, 140, 1)],
        )

        self.run_analysis()

        with (self.output_directory / "training_window_outcomes.csv").open(
            newline="",
            encoding="utf-8",
        ) as outcomes_file:
            training = next(csv.DictReader(outcomes_file))
        with (self.output_directory / "validation_window_outcomes.csv").open(
            newline="",
            encoding="utf-8",
        ) as outcomes_file:
            validation = next(csv.DictReader(outcomes_file))
        self.assertNotEqual(training["exclusion_reason_1_candle"], "partition_boundary")
        self.assertEqual(training["exclusion_reason_3_candle"], "partition_boundary")
        self.assertEqual(
            validation["exclusion_reason_1_candle"],
            "partition_boundary",
        )

    def test_invalid_source_close_is_counted_once_per_horizon(self):
        self._write_candles(invalid_rows={60})
        self._write_inputs(
            [("train-invalid", 0, 60, 0)],
            [("validation-0", 70, 130, 0)],
        )

        report = self.run_analysis()

        reason_counts = report["exclusions"]["counts"]["TRAIN"]["1_candle"][
            "excluded_by_reason"
        ]
        self.assertEqual(reason_counts["invalid_or_unavailable_source_data"], 1)
        self.assertEqual(sum(reason_counts.values()), 1)

    def test_cluster_aggregation_includes_empty_and_small_clusters(self):
        self._write_candles(closes={62: 110.0, 63: 90.0})
        self._write_inputs(
            [
                ("train-a", 0, 60, 2),
                ("train-b", 1, 61, 2),
            ],
            [("validation-small", 70, 130, 2)],
        )

        report = self.run_analysis()

        summary = next(
            row
            for row in report["summaries"]
            if row["partition"] == "TRAIN"
            and row["cluster"] == 2
            and row["horizon_candles"] == 3
        )
        self.assertEqual(summary["valid_observations"], 2)
        self.assertAlmostEqual(summary["mean_return"], 0.0)
        self.assertAlmostEqual(summary["median_return"], 0.0)
        self.assertAlmostEqual(summary["positive_return_percentage"], 50.0)
        self.assertAlmostEqual(
            summary["population_standard_deviation"],
            0.1,
        )
        self.assertIsNotNone(summary["trimmed_mean_5pct_return"])
        empty = next(
            row
            for row in report["summaries"]
            if row["partition"] == "VALIDATION"
            and row["cluster"] == 4
            and row["horizon_candles"] == 1
        )
        self.assertEqual(empty["valid_observations"], 0)
        self.assertIsNone(empty["mean_return"])
        comparison = next(
            row
            for row in report["comparisons"]
            if row["cluster"] == 2 and row["horizon_candles"] == 1
        )
        self.assertTrue(comparison["small_validation_sample"])

    def test_statistic_definitions_match_accepted_robustness_analysis(self):
        stats = _describe([1.0, 2.0, 3.0, 4.0, 100.0])

        self.assertEqual(stats["valid_observations"], 5)
        self.assertEqual(stats["mean_return"], 22.0)
        self.assertEqual(stats["median_return"], 3.0)
        self.assertAlmostEqual(stats["population_standard_deviation"], 39.0128, places=3)
        self.assertAlmostEqual(stats["trimmed_mean_5pct_return"], 22.0)
        self.assertAlmostEqual(stats["percentile_5_return"], 1.2)
        self.assertAlmostEqual(stats["percentile_95_return"], 80.8)
        trimmed = _describe([float(value) for value in range(20)])
        self.assertAlmostEqual(trimmed["trimmed_mean_5pct_return"], 9.5)
        empty = _describe([])
        self.assertEqual(empty["valid_observations"], 0)
        self.assertIsNone(empty["percentile_95_return"])

    def test_provenance_hashes_are_reported_and_mismatches_rejected(self):
        report = self.run_analysis()
        provenance = report["metadata"]["provenance"]
        self.assertEqual(
            provenance["training_assignments_sha256"],
            hashlib.sha256(self.training_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            provenance["training_centroids_sha256"],
            hashlib.sha256(self.training_centroids_path.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            provenance["validation_cluster_counts_sha256"],
            hashlib.sha256(
                self.validation_cluster_counts_path.read_bytes()
            ).hexdigest(),
        )
        self.assertFalse(provenance["task_3a_split_assignments_file_opened"])

        with self.validation_path.open(
            newline="",
            encoding="utf-8",
        ) as input_file:
            rows = list(csv.DictReader(input_file))
        rows[0]["source_dataset_sha256"] = "incorrect"
        with self.validation_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=[
                    "window_id",
                    "cluster",
                    "nearest_distance",
                    "source_start_row",
                    "source_end_row_exclusive",
                    "source_dataset_path",
                    "source_dataset_sha256",
                ],
            )
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(
            ChronologicalOutcomeError,
            "assignment provenance",
        ):
            self.run_analysis()

    def test_frozen_centroid_hash_mismatch_is_rejected(self):
        self.training_centroids_path.write_text(
            "modified centroids\n",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            ChronologicalOutcomeError,
            "Task 3B/VALIDATION metadata",
        ):
            self.run_analysis()

    def test_test_assignments_and_test_candles_are_not_loaded(self):
        test_assignments = self.root / "test_assignments.csv"
        test_assignments.write_text("not,a,valid,assignment\n", encoding="utf-8")
        self._write_candles(invalid_rows={145})
        self._write_inputs(
            [("train-0", 0, 60, 0)],
            [("validation-0", 70, 130, 0)],
        )
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if Path(path).resolve() == test_assignments.resolve():
                raise AssertionError("TEST assignments must never be opened")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            report = self.run_analysis()

        self.assertFalse(report["metadata"]["isolation"]["test_assignments_loaded"])
        self.assertFalse(report["metadata"]["isolation"]["test_candles_parsed"])
        self.assertFalse(report["metadata"]["isolation"]["test_outcomes_calculated"])
        self.assertEqual(
            report["metadata"]["provenance"][
                "canonical_rows_parsed_through_exclusive"
            ],
            self.validation_end,
        )

    def test_analysis_does_not_load_combined_heldout_metadata(self):
        self.assertFalse(self.heldout_metadata_path.exists())
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if Path(path).resolve() == self.heldout_metadata_path.resolve():
                raise AssertionError(
                    "Combined heldout metadata must never be opened"
                )
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            report = self.run_analysis()

        self.assertEqual(
            report["metadata"]["partition_window_counts"]["VALIDATION"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
