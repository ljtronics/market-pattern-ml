import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.build_comparison_cohort import (
    CohortVerificationError,
    deterministic_query_ids,
    verify_feature_matrix,
    verify_ordered_ids,
)


class TestBuildComparisonCohort(unittest.TestCase):
    def test_exact_ordered_id_agreement(self):
        ids = ["a", "b", "c"]
        verify_ordered_ids(ids, ids, ids)
        with self.assertRaisesRegex(CohortVerificationError, "exact order"):
            verify_ordered_ids(["a", "b"], ["b", "a"])

    def test_missing_ids_are_explicit(self):
        with self.assertRaisesRegex(CohortVerificationError, "different window counts"):
            verify_ordered_ids(["a", "b"], ["a"])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(CohortVerificationError, "Duplicate"):
            verify_ordered_ids(["a", "a"], ["a", "a"])

    def test_incorrect_order_against_assignment_is_rejected(self):
        with self.assertRaisesRegex(CohortVerificationError, "chronological"):
            verify_ordered_ids(["a", "b"], ["a", "b"], ["b", "a"])

    def test_feature_dimensions_and_nonfinite_values(self):
        verify_feature_matrix(np.zeros((2, 240)), 240, "240D")
        verify_feature_matrix(np.zeros((2, 16)), 16, "16D")
        with self.assertRaisesRegex(CohortVerificationError, "shape"):
            verify_feature_matrix(np.zeros((2, 239)), 240, "240D")
        with self.assertRaisesRegex(CohortVerificationError, "non-finite"):
            verify_feature_matrix(
                np.asarray([[np.nan] * 16]),
                16,
                "16D",
            )

    def test_partition_mismatches_and_test_exclusion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latents.csv"
            columns = ["window_id", "partition"] + [
                f"latent_{index:02d}" for index in range(16)
            ]
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output, lineterminator="\n")
                writer.writerow(columns)
                writer.writerow(["test-id", "TEST"] + [0.0] * 16)
            from src.build_comparison_cohort import _read_latent_csv

            with self.assertRaisesRegex(CohortVerificationError, "another partition"):
                _read_latent_csv(path, "TRAIN", ["test-id"])

    def test_deterministic_queries_are_sorted_and_partition_bounded(self):
        ids = {
            "TRAIN": [f"train-{index:02d}" for index in range(300)],
            "VALIDATION": [f"validation-{index:02d}" for index in range(10)],
        }
        first = deterministic_query_ids(ids)
        second = deterministic_query_ids(ids)
        self.assertEqual(first, second)
        self.assertEqual(len(first["TRAIN"]), 256)
        self.assertEqual(len(first["VALIDATION"]), 10)
        self.assertEqual(first["TRAIN"], sorted(first["TRAIN"]))
        self.assertEqual(first["VALIDATION"], sorted(first["VALIDATION"]))
        self.assertEqual(len(set(first["TRAIN"]) & set(ids["VALIDATION"])), 0)

    def test_partition_mismatches_and_test_windows_are_rejected(self):
        from src.build_comparison_cohort import _partition_assignments

        boundaries = {
            "partitions": {
                "TRAIN": {},
                "VALIDATION": {},
                "TEST": {},
            }
        }
        assignments = [
            {
                "window_id": "train",
                "partition": "TRAIN",
                "source_start_row": 0,
                "source_end_row_exclusive": 60,
                "window_size": 60,
            },
        ]
        with self.assertRaisesRegex(CohortVerificationError, "count"):
            _partition_assignments(assignments, boundaries)

        bad_assignments = list(assignments)
        bad_assignments.append(
            {
                "window_id": "test",
                "partition": "TEST",
                "source_start_row": 28441,
                "source_end_row_exclusive": 28501,
                "window_size": 60,
            }
        )
        with self.assertRaisesRegex(CohortVerificationError, "count"):
            _partition_assignments(bad_assignments, boundaries)

    def test_canonical_source_mapping_uses_manifest_bounds_and_final_timestamp(self):
        from src.build_comparison_cohort import _canonical_mapping

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = root / "canonical.csv"
            with canonical.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["timestamp_open", "timestamp_close"],
                    lineterminator="\n",
                )
                writer.writeheader()
                for index in range(28441):
                    writer.writerow(
                        {
                            "timestamp_open": str(index),
                            "timestamp_close": str(index + 1),
                        }
                    )
            manifest = {
                "w": {
                    "source_start_row": "0",
                    "source_end_row_exclusive": "60",
                    "candle_count": "60",
                    "start_timestamp_open": "0",
                    "last_timestamp_open": "59",
                    "end_timestamp_close": "60",
                }
            }
            selected = {
                "TRAIN": [
                    {
                        "window_id": "w",
                        "source_start_row": 0,
                        "source_end_row_exclusive": 60,
                    }
                ],
                "VALIDATION": [],
            }
            rows = _canonical_mapping(canonical, manifest, selected)
            self.assertEqual(rows[0]["canonical_start_row"], 0)
            self.assertEqual(rows[0]["canonical_end_row_exclusive"], 60)
            self.assertEqual(
                rows[0]["final_candle_utc_timestamp"],
                "1970-01-01T00:01:00Z",
            )


if __name__ == "__main__":
    unittest.main()
