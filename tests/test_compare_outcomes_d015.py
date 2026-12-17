import csv
import math
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.compare_outcomes_d015 import (
    OutcomeComparisonError,
    apply_model_assignments,
    effective_rank,
    load_reconstruction_mse,
    validate_240d_outcome_mapping,
    validate_exact_ids,
    verify_benchmark_equality,
)
from src.evaluate_frozen_protocol import _describe, _sample_category, _select_disjoint
from src.train_autoencoder import load_best_checkpoint


class TestD015OutcomeComparison(unittest.TestCase):
    def test_shared_cohort_alignment_requires_exact_order(self):
        validate_exact_ids(["a", "b"], ["a", "b"], "cohort")
        with self.assertRaisesRegex(OutcomeComparisonError, "cohort order"):
            validate_exact_ids(["b", "a"], ["a", "b"], "cohort")
        with self.assertRaisesRegex(OutcomeComparisonError, "Duplicate"):
            validate_exact_ids(["a", "a"], ["a", "a"], "cohort")

    def test_assignment_to_outcome_mapping_preserves_outcome_values(self):
        outcomes = {
            "TRAIN": [
                {"window_id": "a", "cluster": 7, "return_6_candle": 0.1},
                {"window_id": "b", "cluster": 6, "return_6_candle": -0.2},
            ],
            "VALIDATION": [
                {"window_id": "v", "cluster": 5, "return_6_candle": 0.3}
            ],
        }
        assignments = {
            "TRAIN": (["a", "b"], np.asarray([1, 0])),
            "VALIDATION": (["v"], np.asarray([4])),
        }
        mapped = apply_model_assignments(outcomes, assignments)
        self.assertEqual([row["cluster"] for row in mapped["TRAIN"]], [1, 0])
        self.assertEqual(mapped["TRAIN"][0]["return_6_candle"], 0.1)
        self.assertEqual(mapped["VALIDATION"][0]["cluster"], 4)
        self.assertEqual(outcomes["TRAIN"][0]["cluster"], 7)

    def test_240d_assignment_outcome_mapping_must_match(self):
        outcomes = {
            "TRAIN": [{"window_id": "a", "cluster": 2}],
            "VALIDATION": [{"window_id": "v", "cluster": 3}],
        }
        assignments = {
            "TRAIN": (["a"], np.asarray([2])),
            "VALIDATION": (["v"], np.asarray([3])),
        }
        validate_240d_outcome_mapping(outcomes, assignments)
        assignments["VALIDATION"] = (["v"], np.asarray([4]))
        with self.assertRaisesRegex(OutcomeComparisonError, "clusters disagree"):
            validate_240d_outcome_mapping(outcomes, assignments)

    def test_exact_d013_statistics_and_empty_cluster(self):
        values = [float(value) for value in range(20)] + [100.0]
        rows = [
            {
                "return_1_candle": value,
                "exclusion_reason_1_candle": None,
                "final_timestamp_open": index,
            }
            for index, value in enumerate(values)
        ]
        stats = _describe(rows, 1)
        self.assertEqual(stats["valid_observations"], 21)
        self.assertAlmostEqual(stats["mean_return"], math.fsum(values) / 21)
        self.assertEqual(stats["median_return"], 10.0)
        self.assertEqual(stats["trimmed_mean_5pct_return"], 10.0)
        self.assertAlmostEqual(
            stats["positive_return_percentage"], 20 / 21 * 100
        )
        self.assertAlmostEqual(
            stats["population_standard_deviation"], statistics.pstdev(values)
        )
        self.assertAlmostEqual(
            stats["p05_return"], np.quantile(values, 0.05, method="linear")
        )
        self.assertAlmostEqual(
            stats["p95_return"], np.quantile(values, 0.95, method="linear")
        )
        empty = _describe([], 1)
        self.assertEqual(empty["valid_observations"], 0)
        self.assertIsNone(empty["mean_return"])
        self.assertIsNone(empty["p95_return"])

    def test_empty_and_small_cluster_categories_are_exact(self):
        self.assertEqual(_sample_category(0), "EMPTY")
        self.assertEqual(_sample_category(29), "VERY SMALL")
        self.assertEqual(_sample_category(30), "SMALL")
        self.assertEqual(_sample_category(99), "SMALL")
        self.assertEqual(_sample_category(100), "STANDARD")

    def test_label_independence_does_not_remap_or_reorder(self):
        outcomes = {
            "TRAIN": [
                {"window_id": "a", "cluster": 0},
                {"window_id": "b", "cluster": 1},
            ],
            "VALIDATION": [],
        }
        first = apply_model_assignments(
            outcomes,
            {
                "TRAIN": (["a", "b"], np.asarray([3, 2])),
                "VALIDATION": ([], np.asarray([], dtype=np.int64)),
            },
        )
        second = apply_model_assignments(
            outcomes,
            {
                "TRAIN": (["a", "b"], np.asarray([3, 2])),
                "VALIDATION": ([], np.asarray([], dtype=np.int64)),
            },
        )
        self.assertEqual(first, second)
        self.assertEqual([row["cluster"] for row in first["TRAIN"]], [3, 2])

    def test_overlap_selection_is_within_cluster_and_deterministic(self):
        rows = [
            {"window_id": "a", "source_start_row": 0,
             "source_end_row_exclusive": 60},
            {"window_id": "b", "source_start_row": 1,
             "source_end_row_exclusive": 61},
            {"window_id": "c", "source_start_row": 60,
             "source_end_row_exclusive": 120},
            {"window_id": "d", "source_start_row": 120,
             "source_end_row_exclusive": 180},
        ]
        selected = _select_disjoint(rows)
        self.assertEqual(
            [row["window_id"] for row in selected], ["a", "c", "d"]
        )
        self.assertEqual(
            [row["window_id"] for row in _select_disjoint(rows)],
            ["a", "c", "d"],
        )

    def test_effective_rank_uses_covariance_eigenvalues(self):
        matrix = np.asarray(
            [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]
        )
        rank, normalized = effective_rank(matrix)
        self.assertAlmostEqual(rank, 2.0)
        self.assertAlmostEqual(normalized, 1.0)
        with self.assertRaisesRegex(OutcomeComparisonError, "invalid"):
            effective_rank(np.asarray([[1.0, 2.0]]))

    def test_reconstruction_baseline_and_selected_epoch(self):
        reconstruction = load_reconstruction_mse()
        self.assertEqual(
            reconstruction["identity_240D_baseline"]["reconstruction_mse"],
            0.0,
        )
        self.assertEqual(reconstruction["selected_epoch"], 23)
        self.assertGreater(
            reconstruction["TRAIN"]["reconstruction_mse"], 0.0
        )
        self.assertGreater(
            reconstruction["VALIDATION"]["reconstruction_mse"], 0.0
        )

    def test_reconstruction_uses_restored_checkpoint_not_epoch_training_loss(self):
        directory = Path(__file__).parents[1] / "data" / "processed" / "autoencoder_16"
        _, metadata = load_best_checkpoint(directory / "best_checkpoint.pt")
        with (directory / "training_history.csv").open(
            newline="", encoding="utf-8"
        ) as input_file:
            selected = next(
                row for row in csv.DictReader(input_file)
                if int(row["epoch"]) == metadata["best_epoch"]
            )
        reconstruction = load_reconstruction_mse()
        train_mse = reconstruction["TRAIN"]["reconstruction_mse"]
        self.assertNotEqual(
            float(selected["training_reconstruction_mse"]),
            metadata["final_training_mse"],
        )
        self.assertEqual(train_mse, metadata["final_training_mse"])
        self.assertEqual(
            reconstruction["VALIDATION"]["reconstruction_mse"],
            metadata["final_validation_mse"],
        )

    def test_reconstruction_rejects_invalid_checkpoint_metrics(self):
        with patch(
            "src.compare_outcomes_d015.load_best_checkpoint",
            return_value=(None, {
                "best_epoch": 23,
                "final_training_mse": float("nan"),
                "final_validation_mse": 0.1,
            }),
        ):
            with self.assertRaisesRegex(OutcomeComparisonError, "TRAIN.*invalid"):
                load_reconstruction_mse()

    def test_benchmark_equality_reuses_accepted_d013_outputs(self):
        path = (
            Path(__file__).parents[1]
            / "data"
            / "processed"
            / "chronological_validation"
            / "task_3e_a"
            / "partition_benchmarks.csv"
        )
        with path.open(newline="", encoding="utf-8") as input_file:
            rows = list(csv.DictReader(input_file))
        accepted = [
            row for row in rows if row["benchmark_type"] == "partition_overall"
        ]
        converted = []
        for row in accepted:
            converted.append(
                {
                    "partition": row["partition"],
                    "horizon_candles": int(row["horizon_candles"]),
                    "benchmark_type": "partition_overall",
                    "membership_count": int(row["membership_count"]),
                    "valid_observations": int(row["valid_observations"]),
                    "excluded_observations": int(
                        row["excluded_observations"]
                    ),
                    "mean_return": float(row["mean_return"]),
                    "median_return": float(row["median_return"]),
                    "trimmed_mean_5pct_return": float(
                        row["trimmed_mean_5pct_return"]
                    ),
                    "positive_return_percentage": float(
                        row["positive_return_percentage"]
                    ),
                    "population_standard_deviation": float(
                        row["population_standard_deviation"]
                    ),
                    "p05_return": float(row["p05_return"]),
                    "p25_return": float(row["p25_return"]),
                    "p50_return": float(row["p50_return"]),
                    "p75_return": float(row["p75_return"]),
                    "p95_return": float(row["p95_return"]),
                    "first_timestamp_utc": row["first_timestamp_utc"],
                    "final_timestamp_utc": row["final_timestamp_utc"],
                    "excluded_partition_boundary": int(
                        row["excluded_partition_boundary"]
                    ),
                    "excluded_missing_h4_interval": int(
                        row["excluded_missing_h4_interval"]
                    ),
                    "excluded_invalid_or_unavailable_source_data": int(
                        row["excluded_invalid_or_unavailable_source_data"]
                    ),
                }
            )
        verification = verify_benchmark_equality(
            {
                "240D": {"benchmarks": converted},
                "16D": {"benchmarks": converted},
            }
        )
        self.assertEqual(len(verification), 12)
        self.assertTrue(all(row["verified"] for row in verification))

    def test_input_provenance_hash_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.bin"
            path.write_bytes(b"accepted")
            from src.compare_outcomes_d015 import _sha256

            first = _sha256(path)
            path.write_bytes(b"changed")
            second = _sha256(path)
        self.assertEqual(len(first), 64)
        self.assertNotEqual(first, second)

    def test_test_isolation_keeps_only_train_and_validation(self):
        from src.compare_outcomes_d015 import load_accepted_d013_outcomes
        from src.compare_representations_d015 import _load_cohort
        from src.compare_outcomes_d015 import COHORT_DIRECTORY

        cohort, _ = _load_cohort(COHORT_DIRECTORY)
        outcomes = load_accepted_d013_outcomes(cohort)
        self.assertEqual(set(outcomes), {"TRAIN", "VALIDATION"})
        self.assertEqual(len(outcomes["TRAIN"]), 22006)
        self.assertEqual(len(outcomes["VALIDATION"]), 4665)


if __name__ == "__main__":
    unittest.main()
