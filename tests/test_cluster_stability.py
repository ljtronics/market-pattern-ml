import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.cluster_normalized_windows import N_CLUSTERS
from src.cluster_stability import (
    RANDOM_SEEDS,
    cluster_stability,
)


class TestClusterStability(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.dataset_path = self.root / "normalized.jsonl"
        self.manifest_path = self.root / "manifest.csv"
        self.output_directory = self.root / "stability"
        self.entries = []
        source_hash = "a" * 64
        fields = [
            "window_id",
            "source_dataset_path",
            "source_dataset_sha256",
            "source_start_row",
            "source_end_row_exclusive",
            "window_size",
        ]
        with self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=fields)
            writer.writeheader()
            for cluster in range(N_CLUSTERS):
                for repeat in range(2):
                    window_id = f"window-{cluster}-{repeat}"
                    start = len(self.entries)
                    values = [
                        [float(cluster)] * 4 for _ in range(60)
                    ]
                    self.entries.append(
                        {
                            "window_id": window_id,
                            "start": start,
                            "values": values,
                        }
                    )
                    writer.writerow(
                        {
                            "window_id": window_id,
                            "source_dataset_path": "data/canonical.csv",
                            "source_dataset_sha256": source_hash,
                            "source_start_row": start,
                            "source_end_row_exclusive": start + 60,
                            "window_size": 60,
                        }
                    )
        with self.dataset_path.open("w", encoding="utf-8") as dataset_file:
            for item in self.entries:
                dataset_file.write(
                    json.dumps(
                        {
                            "window_id": item["window_id"],
                            "source_dataset_path": "data/canonical.csv",
                            "source_dataset_sha256": source_hash,
                            "source_start_row": item["start"],
                            "source_end_row_exclusive": item["start"] + 60,
                            "normalized_ohlc": item["values"],
                        }
                    )
                    + "\n"
                )

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_seed_labels_are_compared_permutation_independently(self):
        original = np.repeat(np.arange(N_CLUSTERS), 2)
        permutation = np.array([4, 2, 7, 0, 6, 1, 3, 5])
        constructed_models = []
        labels_by_seed = iter(
            [
                original,
                permutation[original],
                original,
                permutation[original],
                original,
            ]
        )

        class FakeKMeans:
            def __init__(self, *, random_state, **settings):
                self.random_state = random_state
                self.settings = settings
                constructed_models.append((random_state, settings))

            def fit_predict(self, matrix):
                self.asserted_shape = matrix.shape
                return next(labels_by_seed)

        with patch("src.cluster_stability.KMeans", FakeKMeans):
            summary = cluster_stability(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

        self.assertEqual(len(summary.pairwise_ari), 10)
        self.assertEqual(set(summary.pairwise_ari.values()), {1.0})
        self.assertEqual(summary.mean_ari, 1.0)
        self.assertEqual(summary.minimum_ari, 1.0)
        self.assertEqual(summary.maximum_ari, 1.0)
        self.assertEqual(
            [seed for seed, _ in constructed_models],
            list(RANDOM_SEEDS),
        )
        self.assertTrue(
            all(
                settings
                == {
                    "n_clusters": 8,
                    "n_init": 10,
                    "max_iter": 300,
                    "tol": 1e-4,
                    "init": "k-means++",
                    "algorithm": "lloyd",
                }
                for _, settings in constructed_models
            )
        )

    def test_pairwise_ari_and_report_use_known_nontrivial_scores(self):
        labels_by_seed = iter(
            [
                np.array([2, 7, 3, 0, 6, 4, 3, 6, 5, 0, 4, 7, 1, 1, 2, 5]),
                np.array([0, 7, 1, 7, 3, 1, 4, 3, 6, 0, 5, 6, 4, 2, 2, 5]),
                np.array([2, 7, 4, 6, 5, 0, 4, 5, 3, 6, 3, 7, 2, 1, 0, 1]),
                np.array([2, 6, 7, 0, 0, 6, 5, 7, 1, 3, 4, 2, 4, 3, 1, 5]),
                np.array([6, 5, 0, 2, 6, 0, 3, 5, 7, 1, 4, 7, 4, 3, 2, 1]),
            ]
        )

        class FakeKMeans:
            def __init__(self, *, random_state, **settings):
                self.random_state = random_state

            def fit_predict(self, matrix):
                return next(labels_by_seed)

        expected_pairwise_ari = {
            "42-43": 1 / 16,
            "42-44": 13 / 28,
            "42-45": -1 / 14,
            "42-46": -1 / 14,
            "43-44": 1 / 16,
            "43-45": -1 / 14,
            "43-46": 11 / 56,
            "44-45": -1 / 14,
            "44-46": -1 / 14,
            "45-46": 1 / 16,
        }
        expected_summary = {
            "mean": 0.04910714285714286,
            "minimum": -1 / 14,
            "maximum": 13 / 28,
        }

        with patch("src.cluster_stability.KMeans", FakeKMeans):
            summary = cluster_stability(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

        self.assertEqual(summary.pairwise_ari, expected_pairwise_ari)
        self.assertEqual(summary.mean_ari, expected_summary["mean"])
        self.assertEqual(summary.minimum_ari, expected_summary["minimum"])
        self.assertEqual(summary.maximum_ari, expected_summary["maximum"])

        report = json.loads(summary.report_path.read_text(encoding="utf-8"))
        self.assertEqual(
            report["pairwise_adjusted_rand_index"],
            [
                {
                    "seed_a": int(pair.split("-")[0]),
                    "seed_b": int(pair.split("-")[1]),
                    "ari": score,
                }
                for pair, score in expected_pairwise_ari.items()
            ],
        )
        self.assertEqual(report["ari_summary"], expected_summary)

    def test_saves_seed_assignments_sizes_and_pairwise_report(self):
        summary = cluster_stability(
            self.dataset_path,
            self.manifest_path,
            self.output_directory,
        )
        report = json.loads(summary.report_path.read_text(encoding="utf-8"))

        self.assertEqual(summary.windows_processed, len(self.entries))
        self.assertEqual(set(summary.cluster_sizes), set(RANDOM_SEEDS))
        self.assertEqual(
            {
                seed: sum(summary.cluster_sizes[seed].values())
                for seed in RANDOM_SEEDS
            },
            {seed: len(self.entries) for seed in RANDOM_SEEDS},
        )
        self.assertEqual(len(report["pairwise_adjusted_rand_index"]), 10)
        self.assertEqual(report["input"]["outcome_data_used"], False)
        for seed in RANDOM_SEEDS:
            assignments_path = self.output_directory / (
                f"assignments_seed_{seed}.csv"
            )
            with assignments_path.open(
                newline="",
                encoding="utf-8",
            ) as assignments_file:
                assignments = list(csv.DictReader(assignments_file))
            self.assertEqual(len(assignments), len(self.entries))
            self.assertEqual(
                sum(summary.cluster_sizes[seed].values()),
                len(self.entries),
            )
            self.assertEqual(
                sum(
                    1
                    for row in assignments
                    if int(row["cluster"]) in range(N_CLUSTERS)
                ),
                len(self.entries),
            )


if __name__ == "__main__":
    unittest.main()
