from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.characterize_clusters import (
    CharacterizationError,
    characterize_clusters,
)


def candle_window(
    first_open: float,
    first_high: float,
    first_low: float,
    first_close: float,
    last_close: float,
) -> list[list[float]]:
    values = [[1.0, 1.0, 1.0, 1.0] for _ in range(60)]
    values[0] = [first_open, first_high, first_low, first_close]
    values[-1] = [last_close, last_close, last_close, last_close]
    return values


class TestCharacterizeClusters(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.assignments_path = self.root / "assignments.csv"
        self.manifest_path = self.root / "manifest.csv"
        self.dataset_path = self.root / "normalized.jsonl"
        self.output_directory = self.root / "task3"
        self.source_hash = "a" * 64
        self.records = [
            {
                "window_id": "window-2011",
                "cluster": 0,
                "start": 0,
                "timestamp": int(
                    datetime(2011, 12, 31, tzinfo=timezone.utc).timestamp()
                ),
                "values": candle_window(0.8, 1.2, 0.7, 1.0, 1.2),
            },
            {
                "window_id": "window-2012",
                "cluster": 0,
                "start": 1,
                "timestamp": int(
                    datetime(2012, 1, 1, tzinfo=timezone.utc).timestamp()
                ),
                "values": candle_window(0.5, 0.9, 0.4, 0.8, 0.6),
            },
        ]
        self.records.extend(
            {
                "window_id": f"window-cluster-{cluster}",
                "cluster": cluster,
                "start": cluster + 1,
                "timestamp": int(
                    datetime(2012 + cluster, 1, 1, tzinfo=timezone.utc).timestamp()
                ),
                "values": candle_window(1.0, 1.1, 0.9, 1.0, 1.0),
            }
            for cluster in range(1, 8)
        )
        self.write_inputs()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_inputs(self):
        assignment_fields = [
            "window_id",
            "cluster",
            "source_dataset_path",
            "source_dataset_sha256",
            "source_start_row",
            "source_end_row_exclusive",
        ]
        manifest_fields = [
            "window_id",
            "source_dataset_path",
            "source_dataset_sha256",
            "source_start_row",
            "source_end_row_exclusive",
            "start_timestamp_open",
        ]
        with self.assignments_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as assignment_file, self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            assignment_writer = csv.DictWriter(
                assignment_file,
                fieldnames=assignment_fields,
            )
            manifest_writer = csv.DictWriter(
                manifest_file,
                fieldnames=manifest_fields,
            )
            assignment_writer.writeheader()
            manifest_writer.writeheader()
            for item in self.records:
                shared = {
                    "window_id": item["window_id"],
                    "source_dataset_path": "data/canonical.csv",
                    "source_dataset_sha256": self.source_hash,
                    "source_start_row": item["start"],
                    "source_end_row_exclusive": item["start"] + 60,
                }
                assignment_writer.writerow(
                    {**shared, "cluster": item["cluster"]}
                )
                manifest_writer.writerow(
                    {**shared, "start_timestamp_open": item["timestamp"]}
                )
        with self.dataset_path.open("w", encoding="utf-8") as dataset_file:
            for item in self.records:
                dataset_file.write(
                    json.dumps(
                        {
                            "window_id": item["window_id"],
                            "source_dataset_path": "data/canonical.csv",
                            "source_dataset_sha256": self.source_hash,
                            "source_start_row": item["start"],
                            "source_end_row_exclusive": item["start"] + 60,
                            "normalized_ohlc": item["values"],
                        }
                    )
                    + "\n"
                )

    def run_characterization(self):
        return characterize_clusters(
            self.assignments_path,
            self.dataset_path,
            self.manifest_path,
            self.output_directory,
        )

    def test_metrics_and_calendar_year_distribution_use_normalized_ohlc(self):
        report_path = self.run_characterization()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        cluster = report["clusters"][0]

        self.assertEqual(cluster["window_count"], 2)
        self.assertAlmostEqual(
            cluster["percent_of_total_windows"],
            2 / 9 * 100,
        )
        self.assertAlmostEqual(cluster["mean_window_price_change_percent"], 35.0)
        self.assertAlmostEqual(cluster["median_window_price_change_percent"], 35.0)
        self.assertAlmostEqual(
            cluster["mean_intrawindow_price_range_percent"],
            91.25,
        )
        self.assertAlmostEqual(
            cluster["mean_candle_body_size_percent"],
            0.7083333333333333,
        )
        self.assertEqual(
            cluster["year_distribution"],
            [
                {
                    "year_utc": 2011,
                    "window_count": 1,
                    "percent_of_cluster_windows": 50.0,
                },
                {
                    "year_utc": 2012,
                    "window_count": 1,
                    "percent_of_cluster_windows": 50.0,
                },
            ],
        )
        self.assertTrue(report["methods"]["percentage_metrics_valid"])
        self.assertFalse(report["methods"]["model_retrained"])
        self.assertFalse(report["methods"]["future_returns_or_outcome_labels_used"])
        self.assertEqual(len(report["clusters"]), 8)

    def test_mean_and_median_window_returns_are_calculated_separately(self):
        self.records.append(
            {
                "window_id": "window-2013",
                "cluster": 0,
                "start": 540,
                "timestamp": int(
                    datetime(2013, 1, 1, tzinfo=timezone.utc).timestamp()
                ),
                "values": candle_window(1.0, 1.4, 0.9, 1.0, 1.4),
            }
        )
        self.write_inputs()

        report_path = self.run_characterization()
        cluster = json.loads(report_path.read_text(encoding="utf-8"))["clusters"][0]
        expected_mean = (50.0 + 20.0 + 40.0) / 3
        expected_median = 40.0

        self.assertNotEqual(expected_mean, expected_median)
        self.assertAlmostEqual(
            cluster["mean_window_price_change_percent"],
            expected_mean,
        )
        self.assertAlmostEqual(
            cluster["median_window_price_change_percent"],
            expected_median,
        )

    def test_inconsistent_assignment_provenance_is_rejected(self):
        with self.assignments_path.open(encoding="utf-8") as assignment_file:
            rows = list(csv.DictReader(assignment_file))
        rows[0]["source_start_row"] = "20"
        rows[0]["source_end_row_exclusive"] = "80"
        with self.assignments_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as assignment_file:
            writer = csv.DictWriter(assignment_file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        with self.assertRaisesRegex(CharacterizationError, "source_start_row"):
            self.run_characterization()

    def test_missing_and_invalid_normalized_windows_are_rejected(self):
        self.dataset_path.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(CharacterizationError, "missing"):
            self.run_characterization()

        self.write_inputs()
        self.records[0]["values"][0][0] = float("nan")
        self.write_inputs()
        with self.assertRaises(CharacterizationError):
            self.run_characterization()


if __name__ == "__main__":
    unittest.main()
