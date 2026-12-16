import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.cluster import KMeans

from src.cluster_normalized_windows import KMEANS_SETTINGS
from src.fit_chronological_kmeans import (
    ChronologicalClusteringError,
    TRAINING_ASSIGNMENTS_FILENAME,
    TRAINING_CENTROIDS_FILENAME,
    TRAINING_COUNTS_FILENAME,
    TRAINING_EXPERIMENT_FILENAME,
    TRAINING_REPORT_FILENAME,
    _finite_window,
    fit_chronological_kmeans,
)


def normalized_window(value):
    return [
        [value + 0.1, value + 0.2, value + 0.3, value + 0.4]
        for _ in range(60)
    ]


class TestFitChronologicalKMeans(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.dataset_path = self.root / "normalized.jsonl"
        self.assignments_path = self.root / "window_assignments.csv"
        self.boundaries_path = self.root / "split_boundaries.json"
        self.output_directory = self.root / "chronological_validation"
        self.training_ids = []
        self.write_inputs()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_inputs(self, invalid_heldout=False):
        self.training_ids = []
        canonical_path = "data/canonical.csv"
        canonical_sha256 = "a" * 64
        rows = []
        dataset_records = []
        for index in range(16):
            window_id = f"train-{index}"
            start = index * 2
            group = index // 2
            self.training_ids.append(window_id)
            rows.append(
                {
                    "window_id": window_id,
                    "partition": "TRAIN",
                    "source_start_row": start,
                    "source_end_row_exclusive": start + 60,
                    "window_size": 60,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                }
            )
            dataset_records.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                    "source_start_row": start,
                    "source_end_row_exclusive": start + 60,
                    "normalized_ohlc": normalized_window(float(group)),
                }
            )

        non_training = (
            ("validation-1", "VALIDATION", 700),
            ("test-1", "TEST", 850),
            ("crossing-1", "BOUNDARY_CROSSING", 650),
        )
        for window_id, partition, start in non_training:
            rows.append(
                {
                    "window_id": window_id,
                    "partition": partition,
                    "source_start_row": start,
                    "source_end_row_exclusive": start + 60,
                    "window_size": 60,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                }
            )
            dataset_records.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": canonical_path,
                    "source_dataset_sha256": canonical_sha256,
                    "source_start_row": start,
                    "source_end_row_exclusive": start + 60,
                    "normalized_ohlc": (
                        "must not be loaded as a feature"
                        if invalid_heldout
                        else normalized_window(100.0)
                    ),
                }
            )

        with self.assignments_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            writer = csv.DictWriter(
                assignments_file,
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
            writer.writerows(rows)
        self.dataset_path.write_text(
            "".join(
                json.dumps(record, separators=(",", ":"), allow_nan=False)
                + "\n"
                for record in dataset_records
            ),
            encoding="utf-8",
        )
        metadata = {
            "split_planner": "chronological_window_split",
            "canonical_row_count": 1000,
            "partitions": {
                "TRAIN": {"start_row": 0, "end_row_exclusive": 700},
                "VALIDATION": {"start_row": 700, "end_row_exclusive": 850},
                "TEST": {"start_row": 850, "end_row_exclusive": 1000},
            },
            "counts": {
                "total_windows": len(rows),
                "assigned_windows": len(self.training_ids) + 2,
                "boundary_crossing": 1,
                "train": len(self.training_ids),
                "validation": 1,
                "test": 1,
                "all_windows_accounted_for": True,
            },
            "provenance": {
                "canonical_dataset_path": canonical_path,
                "canonical_dataset_sha256": canonical_sha256,
                "manifest_path": "data/windows.csv",
                "manifest_sha256": "b" * 64,
            },
        }
        self.boundaries_path.write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )

    def run_fit(self):
        return fit_chronological_kmeans(
            self.dataset_path,
            self.assignments_path,
            self.boundaries_path,
            self.output_directory,
            self.root,
        )

    def test_only_training_assignments_are_fitted_and_heldout_features_skipped(self):
        self.write_inputs(invalid_heldout=True)
        result = self.run_fit()

        with (self.output_directory / TRAINING_ASSIGNMENTS_FILENAME).open(
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            assignments = list(csv.DictReader(assignments_file))
        self.assertEqual(
            {row["window_id"] for row in assignments},
            set(self.training_ids),
        )
        self.assertEqual({row["partition"] for row in assignments}, {"TRAIN"})
        self.assertEqual(len(assignments), 16)
        self.assertEqual(result["training_window_count"], 16)
        self.assertEqual(
            result["leakage_safeguards"]["validation_windows_used_for_fit"],
            0,
        )
        self.assertEqual(
            result["leakage_safeguards"]["test_windows_used_for_fit"],
            0,
        )
        self.assertEqual(
            result["leakage_safeguards"][
                "boundary_crossing_windows_used_for_fit"
            ],
            0,
        )

    def test_exact_kmeans_configuration_is_reused(self):
        with patch(
            "src.fit_chronological_kmeans.KMeans",
            wraps=KMeans,
        ) as constructor:
            self.run_fit()

        constructor.assert_called_once_with(**KMEANS_SETTINGS)

    def test_feature_flattening_is_candle_major_open_high_low_close(self):
        values = [[0.11, 0.22, 0.33, 0.44], [0.55, 0.66, 0.77, 0.88]]
        values.extend([[1.0, 1.0, 1.0, 1.0] for _ in range(58)])

        flattened = _finite_window({"normalized_ohlc": values}, 1)

        self.assertEqual(
            flattened[:8],
            [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.88],
        )

    def test_centroids_assignments_counts_and_provenance_are_valid(self):
        normalized_sha256 = hashlib.sha256(
            self.dataset_path.read_bytes()
        ).hexdigest()
        assignments_sha256 = hashlib.sha256(
            self.assignments_path.read_bytes()
        ).hexdigest()
        boundaries_sha256 = hashlib.sha256(
            self.boundaries_path.read_bytes()
        ).hexdigest()
        result = self.run_fit()

        with (self.output_directory / TRAINING_CENTROIDS_FILENAME).open(
            encoding="utf-8"
        ) as centroids_file:
            centroids = json.load(centroids_file)
        with (self.output_directory / TRAINING_COUNTS_FILENAME).open(
            encoding="utf-8"
        ) as counts_file:
            counts = json.load(counts_file)
        with (self.output_directory / TRAINING_ASSIGNMENTS_FILENAME).open(
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            assignments = list(csv.DictReader(assignments_file))

        self.assertEqual(centroids["shape"], [8, 240])
        self.assertEqual(len(centroids["centroids"]), 8)
        self.assertTrue(
            all(
                len(item["coordinates"]) == 240
                and all(math.isfinite(value) for value in item["coordinates"])
                for item in centroids["centroids"]
            )
        )
        self.assertEqual(len(assignments), 16)
        self.assertTrue(
            all(0 <= int(row["cluster"]) < 8 for row in assignments)
        )
        self.assertEqual(
            sum(item["window_count"] for item in counts["cluster_counts"]),
            16,
        )
        self.assertEqual(
            result["input"]["normalized_dataset_sha256"],
            normalized_sha256,
        )
        self.assertEqual(
            result["input"]["split_assignments_sha256"],
            assignments_sha256,
        )
        self.assertEqual(
            result["input"]["split_boundaries_sha256"],
            boundaries_sha256,
        )
        self.assertEqual(
            result["features"]["normalization"],
            "Reuse accepted per-window first-candle-close normalized values; "
            "no normalization recalculated.",
        )

    def test_normalized_window_provenance_mismatch_is_rejected(self):
        lines = self.dataset_path.read_text(encoding="utf-8").splitlines()
        record = json.loads(lines[0])
        record["source_dataset_sha256"] = "c" * 64
        lines[0] = json.dumps(record, separators=(",", ":"))
        self.dataset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with self.assertRaisesRegex(
            ChronologicalClusteringError,
            "source_dataset_sha256",
        ):
            self.run_fit()

    def test_repeated_seed_42_fit_produces_identical_artifacts(self):
        self.run_fit()
        filenames = (
            TRAINING_ASSIGNMENTS_FILENAME,
            TRAINING_CENTROIDS_FILENAME,
            TRAINING_COUNTS_FILENAME,
            TRAINING_EXPERIMENT_FILENAME,
            TRAINING_REPORT_FILENAME,
        )
        first = {
            name: (self.output_directory / name).read_bytes()
            for name in filenames
        }

        self.run_fit()

        self.assertEqual(
            first,
            {
                name: (self.output_directory / name).read_bytes()
                for name in filenames
            },
        )


if __name__ == "__main__":
    unittest.main()
