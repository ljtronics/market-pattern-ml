import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.assign_chronological_windows import (
    ASSIGNMENT_METADATA_FILENAME,
    ASSIGNMENT_REPORT_FILENAME,
    TEST_ASSIGNMENTS_FILENAME,
    TEST_COUNTS_FILENAME,
    VALIDATION_ASSIGNMENTS_FILENAME,
    VALIDATION_COUNTS_FILENAME,
    HeldoutAssignmentError,
    assign_heldout_windows,
    euclidean_distances,
    nearest_centroid,
)


class TestAssignChronologicalWindows(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.normalized_path = self.root / "normalized.jsonl"
        self.assignments_path = self.root / "window_assignments.csv"
        self.boundaries_path = self.root / "split_boundaries.json"
        self.manifest_path = self.root / "windows.csv"
        self.centroids_path = self.root / "training_centroids.json"
        self.experiment_path = self.root / "training_experiment.json"
        self.output_directory = self.root / "chronological_validation"
        self.write_inputs()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def window(self, value):
        return [[value, value + 0.1, value - 0.1, value] for _ in range(60)]

    def write_inputs(self, invalid_validation=False):
        canonical_path = "data/canonical.csv"
        canonical_sha256 = "a" * 64
        assignment_rows = []
        normalized_rows = []
        manifest_rows = []

        for index in range(16):
            window_id = f"train-{index}"
            start = index * 2
            end = start + 60
            assignment_rows.append(
                {
                    "window_id": window_id,
                    "partition": "TRAIN",
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "window_size": 60,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                }
            )
            normalized_rows.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "normalized_ohlc": self.window(float(index % 8)),
                }
            )
            manifest_rows.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "window_size": 60,
                }
            )

        heldout = (
            ("validation-1", "VALIDATION", 700),
            ("test-1", "TEST", 850),
            ("crossing-1", "BOUNDARY_CROSSING", 650),
        )
        for window_id, partition, start in heldout:
            end = start + 60
            assignment_rows.append(
                {
                    "window_id": window_id,
                    "partition": partition,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "window_size": 60,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                }
            )
            value = 100.0 if partition != "VALIDATION" else 2.0
            normalized_rows.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "normalized_ohlc": (
                        [[float("nan")] * 4 for _ in range(60)]
                        if invalid_validation and partition == "VALIDATION"
                        else self.window(value)
                    ),
                }
            )
            manifest_rows.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "window_size": 60,
                }
            )

        with self.assignments_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as output:
            writer = csv.DictWriter(
                output,
                fieldnames=[
                    "window_id",
                    "partition",
                    "source_start_row",
                    "source_end_row_exclusive",
                    "window_size",
                    "source_dataset_path",
                    "source_dataset_sha256",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(assignment_rows)

        self.normalized_path.write_text(
            "".join(
                json.dumps(row, allow_nan=True, separators=(",", ":")) + "\n"
                for row in normalized_rows
            ),
            encoding="utf-8",
        )
        with self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as output:
            writer = csv.DictWriter(
                output,
                fieldnames=[
                    "window_id",
                    "source_dataset_path",
                    "source_dataset_sha256",
                    "source_start_row",
                    "source_end_row_exclusive",
                    "window_size",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(manifest_rows)

        centroids = {
            "shape": [8, 240],
            "feature_order": ["open", "high", "low", "close"],
            "flattening_order": "candle-major; each candle is open, high, low, close",
            "centroids": [
                {
                    "cluster": cluster,
                    "coordinates": [float(cluster)] * 240,
                }
                for cluster in range(8)
            ],
        }
        self.centroids_path.write_text(
            json.dumps(centroids, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )
        centroids_sha256 = hashlib.sha256(
            self.centroids_path.read_bytes()
        ).hexdigest()

        manifest_sha256 = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()
        metadata = {
            "split_planner": "chronological_window_split",
            "canonical_row_count": 1000,
            "partitions": {
                "TRAIN": {
                    "start_row": 0,
                    "end_row_exclusive": 700,
                },
                "VALIDATION": {
                    "start_row": 700,
                    "end_row_exclusive": 850,
                },
                "TEST": {
                    "start_row": 850,
                    "end_row_exclusive": 1000,
                },
            },
            "counts": {
                "total_windows": len(assignment_rows),
                "assigned_windows": len(assignment_rows) - 1,
                "boundary_crossing": 1,
                "train": 16,
                "validation": 1,
                "test": 1,
                "all_windows_accounted_for": True,
            },
            "provenance": {
                "canonical_dataset_path": canonical_path,
                "canonical_dataset_sha256": canonical_sha256,
                "manifest_path": "data/windows.csv",
                "manifest_sha256": manifest_sha256,
            },
        }
        self.boundaries_path.write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )
        experiment = {
            "experiment": "chronological_training_only_kmeans",
            "fit_scope": "TRAIN windows only",
            "input": {
                "centroids_sha256": centroids_sha256,
            },
            "centroid_shape": [8, 240],
            "settings": {
                "n_clusters": 8,
            },
        }
        self.experiment_path.write_text(
            json.dumps(experiment),
            encoding="utf-8",
        )

    def run_assignment(self):
        return assign_heldout_windows(
            self.normalized_path,
            self.assignments_path,
            self.boundaries_path,
            self.centroids_path,
            self.experiment_path,
            self.manifest_path,
            self.output_directory,
            self.root,
        )

    def test_partition_selection_and_exact_counts(self):
        self.run_assignment()
        with (self.output_directory / VALIDATION_ASSIGNMENTS_FILENAME).open(
            newline="", encoding="utf-8"
        ) as validation_file:
            validation = list(csv.DictReader(validation_file))
        with (self.output_directory / TEST_ASSIGNMENTS_FILENAME).open(
            newline="", encoding="utf-8"
        ) as test_file:
            test = list(csv.DictReader(test_file))
        self.assertEqual(len(validation), 1)
        self.assertEqual(len(test), 1)
        self.assertEqual({row["partition"] for row in validation}, {"VALIDATION"})
        self.assertEqual({row["partition"] for row in test}, {"TEST"})
        self.assertNotIn("crossing-1", {row["window_id"] for row in validation + test})
        self.assertNotIn("train-0", {row["window_id"] for row in validation + test})

    def test_feature_order_nearest_assignment_and_ties(self):
        centroids = np.asarray(
            [[0.0] * 240, [1.0] * 240] + [[3.0] * 240 for _ in range(6)],
            dtype=np.float64,
        )
        features = np.asarray([[0.0] * 240, [1.0] * 240], dtype=np.float64)
        distances = euclidean_distances(features, centroids)
        labels, nearest = nearest_centroid(features, centroids)
        self.assertTrue(np.array_equal(labels, np.asarray([0, 1])))
        self.assertTrue(np.isfinite(distances).all())
        self.assertTrue(np.isfinite(nearest).all())

        tie_features = np.asarray([[0.5] * 240], dtype=np.float64)
        tie_labels, _ = nearest_centroid(tie_features, centroids)
        self.assertEqual(int(tie_labels[0]), 0)

    def test_clear_tiny_difference_and_independent_nearest_assignment(self):
        features = np.asarray(
            [[1.0] * 240, [1.0000001] * 240],
            dtype=np.float64,
        )
        centroids = np.asarray(
            [[1.0] * 240, [1.000001] * 240] + [[2.0] * 240 for _ in range(6)],
            dtype=np.float64,
        )
        labels, nearest = nearest_centroid(features, centroids)
        distances = euclidean_distances(features, centroids)
        independent_labels = np.asarray(
            [int(np.argmin(row)) for row in distances]
        )
        self.assertTrue(np.array_equal(labels, independent_labels))
        self.assertEqual(int(labels[0]), 0)
        self.assertTrue(all(np.isfinite(nearest)))

    def test_empty_and_invalid_inputs_rejected(self):
        with self.assertRaises(HeldoutAssignmentError):
            nearest_centroid(np.asarray([]).reshape(0, 240), np.ones((8, 240)))
        with self.assertRaises(HeldoutAssignmentError):
            euclidean_distances(
                np.asarray([[float("nan")] * 240]),
                np.ones((8, 240)),
            )

    def test_invalid_validation_features_rejected(self):
        self.write_inputs(invalid_validation=True)
        with self.assertRaisesRegex(HeldoutAssignmentError, "Invalid normalized JSON"):
            self.run_assignment()

    def test_repeated_runs_are_deterministic_and_centroids_unchanged(self):
        centroid_before = self.centroids_path.read_bytes()
        training_assignment = (
            self.root / "training_assignments.csv"
        )
        training_assignment.write_text("unchanged\n", encoding="utf-8")
        training_before = training_assignment.read_bytes()

        self.run_assignment()
        names = (
            VALIDATION_ASSIGNMENTS_FILENAME,
            TEST_ASSIGNMENTS_FILENAME,
            VALIDATION_COUNTS_FILENAME,
            TEST_COUNTS_FILENAME,
            ASSIGNMENT_METADATA_FILENAME,
            ASSIGNMENT_REPORT_FILENAME,
        )
        first = {
            name: (self.output_directory / name).read_bytes()
            for name in names
        }
        self.run_assignment()

        self.assertEqual(
            first,
            {name: (self.output_directory / name).read_bytes() for name in names},
        )
        self.assertEqual(self.centroids_path.read_bytes(), centroid_before)
        self.assertEqual(training_assignment.read_bytes(), training_before)

    def test_no_centroid_update_or_output_accounting_errors(self):
        result = self.run_assignment()
        self.assertFalse(result["assignment"]["centroids_modified"])
        self.assertFalse(result["assignment"]["kmeans_fit_called"])
        self.assertFalse(result["assignment"]["future_returns_calculated"])
        for partition in ("validation", "test"):
            counts = result["cluster_counts"][partition]
            self.assertEqual(len(counts), 8)
            self.assertTrue(all(0 <= item["cluster"] < 8 for item in counts))


if __name__ == "__main__":
    unittest.main()
