import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sklearn.cluster import KMeans
from src.cluster_normalized_windows import (
    N_CLUSTERS,
    ClusteringError,
    _finite_window,
    cluster_normalized_windows,
)


class TestClusterNormalizedWindows(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.dataset_path = self.root / "normalized.jsonl"
        self.manifest_path = self.root / "manifest.csv"
        self.output_directory = self.root / "clustering"
        self.entries = []

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_data(self, entries=None):
        if entries is not None:
            self.entries = entries
        source_hash = "a" * 64
        with self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            fields = [
                "window_id",
                "source_dataset_path",
                "source_dataset_sha256",
                "source_start_row",
                "source_end_row_exclusive",
                "window_size",
            ]
            writer = csv.DictWriter(manifest_file, fieldnames=fields)
            writer.writeheader()
            for item in self.entries:
                writer.writerow(
                    {
                        "window_id": item["window_id"],
                        "source_dataset_path": "data/canonical.csv",
                        "source_dataset_sha256": source_hash,
                        "source_start_row": item["start"],
                        "source_end_row_exclusive": item["start"] + 60,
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
                        },
                        allow_nan=True,
                    )
                    + "\n"
                )

    def clustered_groups(self):
        entries = []
        for group in range(N_CLUSTERS):
            for repeat in range(2):
                window_id = f"window-{group}-{repeat}"
                value = float(group)
                window = [[value, value, value, value] for _ in range(60)]
                entries.append(
                    {
                        "window_id": window_id,
                        "start": len(entries),
                        "values": window,
                    }
                )
        self.write_data(entries)
        return cluster_normalized_windows(
            self.dataset_path,
            self.manifest_path,
            self.output_directory,
        )

    def test_flattening_preserves_candle_and_ohlc_field_order(self):
        candles = [
            [101, 108, 97, 103],
            [201, 214, 195, 206],
        ] + [[0, 0, 0, 0] for _ in range(58)]

        flattened = _finite_window({"normalized_ohlc": candles}, 1)

        self.assertEqual(
            flattened[:8],
            [101.0, 108.0, 97.0, 103.0, 201.0, 214.0, 195.0, 206.0],
        )

    def test_kmeans_receives_required_week_3_task_1_settings(self):
        self.write_data(
            [
                {
                    "window_id": f"window-{group}-{repeat}",
                    "start": group * 2 + repeat,
                    "values": [
                        [float(group), float(group), float(group), float(group)]
                        for _ in range(60)
                    ],
                }
                for group in range(N_CLUSTERS)
                for repeat in range(2)
            ]
        )
        with patch(
            "src.cluster_normalized_windows.KMeans",
            wraps=KMeans,
        ) as kmeans_constructor:
            cluster_normalized_windows(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

        kmeans_constructor.assert_called_once_with(
            n_clusters=8,
            random_state=42,
            n_init=10,
            max_iter=300,
            tol=0.0001,
            init="k-means++",
            algorithm="lloyd",
        )

    def test_clusters_all_inputs_and_writes_auditable_shapes_and_counts(self):
        summary = self.clustered_groups()

        with summary.assignments_path.open(
            newline="",
            encoding="utf-8",
        ) as assignments_file:
            assignments = list(csv.DictReader(assignments_file))
        report = json.loads(summary.report_path.read_text(encoding="utf-8"))

        self.assertEqual(summary.windows_processed, 16)
        self.assertEqual(len(assignments), 16)
        self.assertEqual(
            {row["window_id"] for row in assignments},
            {item["window_id"] for item in self.entries},
        )
        self.assertTrue(
            all(0 <= int(row["cluster"]) < N_CLUSTERS for row in assignments)
        )
        self.assertEqual(sum(summary.cluster_sizes.values()), 16)
        self.assertEqual(len(report["clusters"]), N_CLUSTERS)
        self.assertEqual(
            sum(cluster["window_count"] for cluster in report["clusters"]),
            16,
        )
        for cluster in report["clusters"]:
            self.assertEqual(len(cluster["centroid_ohlc"]), 60)
            self.assertTrue(
                all(len(candle) == 4 for candle in cluster["centroid_ohlc"])
            )
            self.assertEqual(
                cluster["distinct_non_overlapping_episode_count"],
                len(cluster["non_overlapping_episode_window_ids"]),
            )
            self.assertTrue(
                all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    for candle in cluster["centroid_ohlc"]
                    for value in candle
                )
            )
        self.assertTrue(
            all(
                row["source_dataset_sha256"] == "a" * 64
                and int(row["source_end_row_exclusive"])
                - int(row["source_start_row"])
                == 60
                for row in assignments
            )
        )

    def test_same_seed_produces_identical_assignments_and_report(self):
        first = self.clustered_groups()
        first_assignments = first.assignments_path.read_bytes()
        first_report = first.report_path.read_bytes()
        second = cluster_normalized_windows(
            self.dataset_path,
            self.manifest_path,
            self.output_directory,
        )

        self.assertEqual(first_assignments, second.assignments_path.read_bytes())
        self.assertEqual(first_report, second.report_path.read_bytes())

    def test_non_finite_or_wrong_shape_input_is_rejected(self):
        entries = [
            {
                "window_id": "bad",
                "start": 0,
                "values": [[float("nan"), 1.0, 1.0, 1.0]]
                + [[1.0, 1.0, 1.0, 1.0] for _ in range(59)],
            }
        ]
        self.write_data(entries)

        with self.assertRaises(ClusteringError):
            cluster_normalized_windows(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

        entries[0]["values"] = [[1.0, 1.0, 1.0] for _ in range(60)]
        self.write_data(entries)
        with self.assertRaises(ClusteringError):
            cluster_normalized_windows(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

    def test_missing_duplicate_or_misprovenanced_windows_are_rejected(self):
        self.clustered_groups()
        lines = self.dataset_path.read_text(encoding="utf-8").splitlines()
        self.dataset_path.write_text("\n".join(lines[:-1]) + "\n")
        with self.assertRaises(ClusteringError):
            cluster_normalized_windows(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

        self.dataset_path.write_text(lines[0] + "\n" + lines[0] + "\n")
        with self.assertRaises(ClusteringError):
            cluster_normalized_windows(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

        record = json.loads(lines[0])
        record["source_dataset_sha256"] = "b" * 64
        self.dataset_path.write_text(json.dumps(record) + "\n")
        with self.assertRaises(ClusteringError):
            cluster_normalized_windows(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

    def test_fewer_windows_than_clusters_are_rejected(self):
        entries = [
            {
                "window_id": f"short-{index}",
                "start": index,
                "values": [
                    [float(index), float(index), float(index), float(index)]
                    for _ in range(60)
                ],
            }
            for index in range(N_CLUSTERS - 1)
        ]
        self.write_data(entries)

        with self.assertRaisesRegex(ClusteringError, "at least 8"):
            cluster_normalized_windows(
                self.dataset_path,
                self.manifest_path,
                self.output_directory,
            )

    def test_inputs_are_not_modified_and_dataset_hash_is_recorded(self):
        self.clustered_groups()
        dataset_hash = hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()
        manifest_hash = hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()

        summary = cluster_normalized_windows(
            self.dataset_path,
            self.manifest_path,
            self.output_directory,
        )
        report = json.loads(summary.report_path.read_text(encoding="utf-8"))

        self.assertEqual(
            hashlib.sha256(self.dataset_path.read_bytes()).hexdigest(),
            dataset_hash,
        )
        self.assertEqual(
            hashlib.sha256(self.manifest_path.read_bytes()).hexdigest(),
            manifest_hash,
        )
        self.assertEqual(
            report["input"]["normalized_dataset_sha256"],
            dataset_hash,
        )


if __name__ == "__main__":
    unittest.main()
