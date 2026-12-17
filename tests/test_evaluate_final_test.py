import unittest

from src.analyze_chronological_outcomes import Assignment, Candle, HORIZONS
from src.evaluate_final_test import (
    CANONICAL_RELATIVE_PATH,
    FinalTestEvaluationError,
    _comparison_rows,
    _test_outcomes,
    _test_partition_summaries,
    _verify_test_assignments,
)
from src.evaluate_frozen_protocol import _describe, _sample_category


CANONICAL_HASH = "frozen-canonical-hash"


def _row(
    window_id,
    cluster,
    start,
    end,
    timestamp,
    returns,
):
    result = {
        "partition": "TEST",
        "window_id": window_id,
        "cluster": cluster,
        "source_start_row": start,
        "source_end_row_exclusive": end,
        "final_timestamp_open": timestamp,
    }
    for horizon in HORIZONS:
        result[f"return_{horizon}_candle"] = returns.get(horizon)
        result[f"exclusion_reason_{horizon}_candle"] = (
            None if horizon in returns else "partition_boundary"
        )
    return result


def _candles(count):
    return [
        Candle(index * 14_400, 100.0 + index, True)
        for index in range(count)
    ]


class TestFinalTestOutcomeCalculation(unittest.TestCase):
    def test_exact_future_offsets_and_close_to_close_returns(self):
        outcomes = _test_outcomes(
            [Assignment("TEST", "frozen-window", 5, 2, 5)],
            _candles(12),
            12,
        )

        outcome = outcomes[0]
        self.assertEqual(outcome["cluster"], 5)
        self.assertAlmostEqual(outcome["return_1_candle"], 1 / 104)
        self.assertAlmostEqual(outcome["return_3_candle"], 3 / 104)
        self.assertAlmostEqual(outcome["return_6_candle"], 6 / 104)
        self.assertEqual(outcome["final_timestamp_utc"], "1970-01-01T16:00:00Z")

    def test_partition_boundary_excludes_targets_beyond_test(self):
        outcomes = _test_outcomes(
            [Assignment("TEST", "boundary", 0, 3, 9)],
            _candles(14),
            10,
        )

        self.assertIsNotNone(outcomes[0]["return_1_candle"])
        self.assertIsNone(outcomes[0]["return_3_candle"])
        self.assertEqual(
            outcomes[0]["exclusion_reason_3_candle"], "partition_boundary"
        )
        self.assertIsNone(outcomes[0]["return_6_candle"])
        self.assertEqual(
            outcomes[0]["exclusion_reason_6_candle"], "partition_boundary"
        )

    def test_missing_h4_interval_excludes_horizon_crossing_gap(self):
        candles = _candles(12)
        candles[4] = Candle(4 * 14_400 + 14_400, 104.0, True)
        outcomes = _test_outcomes(
            [Assignment("TEST", "gap", 0, 0, 3)],
            candles,
            12,
        )

        self.assertIsNotNone(outcomes[0]["return_1_candle"])
        self.assertIsNone(outcomes[0]["return_3_candle"])
        self.assertEqual(
            outcomes[0]["exclusion_reason_3_candle"], "missing_h4_interval"
        )
        self.assertIsNone(outcomes[0]["return_6_candle"])
        self.assertEqual(
            outcomes[0]["exclusion_reason_6_candle"], "missing_h4_interval"
        )

    def test_d013_statistics_use_trimmed_mean_population_sd_and_type_7(self):
        rows = [
            _row(
                f"window-{value:02}",
                0,
                value * 60,
                value * 60 + 60,
                value,
                {6: float(value)},
            )
            for value in range(20)
        ]

        stats = _describe(rows, 6)

        self.assertEqual(stats["valid_observations"], 20)
        self.assertEqual(stats["excluded_observations"], 0)
        self.assertEqual(stats["mean_return"], 9.5)
        self.assertEqual(stats["median_return"], 9.5)
        self.assertEqual(stats["trimmed_mean_5pct_return"], 9.5)
        self.assertEqual(stats["positive_return_percentage"], 95.0)
        self.assertAlmostEqual(stats["population_standard_deviation"], (33.25) ** 0.5)
        self.assertAlmostEqual(stats["p05_return"], 0.95)
        self.assertAlmostEqual(stats["p25_return"], 4.75)
        self.assertEqual(stats["p50_return"], 9.5)
        self.assertAlmostEqual(stats["p75_return"], 14.25)
        self.assertAlmostEqual(stats["p95_return"], 18.05)


class TestFinalTestSummaries(unittest.TestCase):
    def test_empty_and_small_clusters_keep_null_statistics(self):
        rows = [
            _row("small", 2, 0, 60, 10, {1: 0.1, 3: -0.1, 6: 0.2})
        ]
        result = _test_partition_summaries(rows)
        summaries = {
            (row["cluster"], row["horizon_candles"]): row
            for row in result["summaries"]
        }

        self.assertEqual(summaries[(2, 6)]["membership_count"], 1)
        self.assertEqual(summaries[(2, 6)]["sample_category"], "VERY SMALL")
        self.assertEqual(summaries[(2, 6)]["mean_return"], 0.2)
        self.assertEqual(summaries[(0, 6)]["membership_count"], 0)
        self.assertEqual(summaries[(0, 6)]["sample_category"], "EMPTY")
        self.assertIsNone(summaries[(0, 6)]["mean_return"])
        self.assertEqual(_sample_category(29), "VERY SMALL")
        self.assertEqual(_sample_category(30), "SMALL")
        self.assertEqual(_sample_category(99), "SMALL")
        self.assertEqual(_sample_category(100), "STANDARD")
        self.assertEqual(
            next(
                row["d013_sample_label"]
                for row in result["small_clusters"]
                if row["cluster"] == 2 and row["horizon_candles"] == 6
            ),
            "insufficient observations",
        )

    def test_partition_and_cluster_benchmarks_use_same_valid_rows(self):
        rows = [
            _row("a", 0, 0, 60, 100, {1: 0.1, 3: 0.3, 6: 0.5}),
            _row("b", 1, 60, 120, 200, {1: -0.1, 3: -0.3, 6: -0.5}),
        ]
        result = _test_partition_summaries(rows)
        benchmarks = {
            (row["benchmark_type"], row["cluster"], row["horizon_candles"]): row
            for row in result["benchmarks"]
        }

        overall = benchmarks[("partition_overall", None, 6)]
        cluster_zero = benchmarks[("cluster_conditioned", 0, 6)]
        self.assertEqual(overall["valid_observations"], 2)
        self.assertEqual(overall["mean_return"], 0.0)
        self.assertEqual(cluster_zero["valid_observations"], 1)
        self.assertEqual(cluster_zero["mean_return"], 0.5)

    def test_overlap_selection_is_cluster_local_and_deterministic(self):
        rows = [
            _row("b", 0, 0, 60, 100, {1: 0.1, 3: 0.1, 6: 0.1}),
            _row("a", 0, 1, 61, 101, {1: -0.1, 3: -0.1, 6: -0.1}),
            _row("next", 0, 60, 120, 200, {1: 0.2, 3: 0.2, 6: 0.2}),
            _row("other-cluster", 1, 1, 61, 101, {1: 0.4, 3: 0.4, 6: 0.4}),
        ]

        first = _test_partition_summaries(rows)
        second = _test_partition_summaries(list(reversed(rows)))
        selected = {
            (row["cluster"], row["horizon_candles"]): row["selected_count"]
            for row in first["overlap"]
        }
        self.assertEqual(selected[(0, 6)], 2)
        self.assertEqual(selected[(1, 6)], 1)
        self.assertEqual(first["overlap"], second["overlap"])
        self.assertEqual(first["summaries"], second["summaries"])

    def test_comparisons_keep_frozen_classification_and_report_test_deltas(self):
        summaries = []
        benchmarks = []
        accepted = []
        for partition, mean, rate in (
            ("TRAIN", 0.0, 50.0),
            ("VALIDATION", -0.01, 45.0),
            ("TEST", 0.02, 60.0),
        ):
            for cluster in range(8):
                for horizon in HORIZONS:
                    summaries.append(
                        {
                            "partition": partition,
                            "cluster": str(cluster),
                            "horizon_candles": str(horizon),
                            "valid_observations": "30",
                            "mean_return": str(mean),
                            "median_return": str(mean),
                            "trimmed_mean_5pct_return": str(mean),
                            "positive_return_percentage": str(rate),
                            "extreme_return_sensitivity": "False",
                        }
                    )
                for horizon in HORIZONS:
                    benchmarks.append(
                        {
                            "partition": partition,
                            "benchmark_type": "partition_overall",
                            "cluster": "",
                            "horizon_candles": str(horizon),
                            "mean_return": "0.0",
                            "positive_return_percentage": "50.0",
                        }
                    )
        for cluster in range(8):
            for horizon in HORIZONS:
                accepted.append(
                    {
                        "cluster": str(cluster),
                        "horizon_candles": str(horizon),
                        "historical_classification": (
                            "stable historical behaviour"
                            if horizon == 6
                            else ""
                        ),
                    }
                )

        comparisons = _comparison_rows(summaries, benchmarks, accepted)
        row = next(
            item
            for item in comparisons
            if item["cluster"] == 0 and item["horizon_candles"] == 6
        )

        self.assertEqual(
            row["historical_classification_train_validation"],
            "stable historical behaviour",
        )
        self.assertAlmostEqual(row["test_minus_training_mean"], 0.02)
        self.assertAlmostEqual(row["test_minus_validation_mean"], 0.03)
        self.assertTrue(row["test_mean_sign_reverses_validation"])
        self.assertTrue(row["test_large_partition_benchmark_difference"])


class TestFrozenTestAssignmentIntegrity(unittest.TestCase):
    def _fixture(self):
        window_id = f"{CANONICAL_HASH}:4h:60:1000"
        assignment = {
            "window_id": window_id,
            "partition": "TEST",
            "cluster": "3",
            "source_start_row": "60",
            "source_end_row_exclusive": "120",
            "source_dataset_path": CANONICAL_RELATIVE_PATH,
            "source_dataset_sha256": CANONICAL_HASH,
        }
        split_row = {
            "window_id": window_id,
            "partition": "TEST",
            "source_start_row": "60",
            "source_end_row_exclusive": "120",
            "source_dataset_path": CANONICAL_RELATIVE_PATH,
            "source_dataset_sha256": CANONICAL_HASH,
        }
        manifest_row = {
            "window_id": window_id,
            "source_start_row": "60",
            "source_end_row_exclusive": "120",
            "source_dataset_path": CANONICAL_RELATIVE_PATH,
            "source_dataset_sha256": CANONICAL_HASH,
            "start_timestamp_open": "1000",
        }
        split = {
            "partitions": {"TEST": {"start_row": 60, "end_row_exclusive": 120}},
            "counts": {"test": 1},
        }
        cluster_counts = {
            "partition": "TEST",
            "window_count": 1,
            "cluster_counts": [
                {"cluster": cluster, "window_count": int(cluster == 3)}
                for cluster in range(8)
            ],
        }
        return (
            assignment,
            split_row,
            {window_id: manifest_row},
            split,
            cluster_counts,
        )

    def test_assignment_integrity_preserves_existing_cluster_label(self):
        assignment, split_row, manifest, split, counts = self._fixture()

        result = _verify_test_assignments(
            [assignment],
            [split_row],
            manifest,
            CANONICAL_HASH,
            split,
            counts,
        )

        self.assertEqual(result, [Assignment("TEST", assignment["window_id"], 3, 60, 120)])

    def test_assignment_provenance_mismatch_stops_evaluation(self):
        assignment, split_row, manifest, split, counts = self._fixture()
        assignment["source_dataset_sha256"] = "different-source"

        with self.assertRaises(FinalTestEvaluationError):
            _verify_test_assignments(
                [assignment],
                [split_row],
                manifest,
                CANONICAL_HASH,
                split,
                counts,
            )

    def test_missing_or_duplicate_test_membership_is_rejected(self):
        assignment, split_row, manifest, split, counts = self._fixture()

        with self.assertRaises(FinalTestEvaluationError):
            _verify_test_assignments(
                [],
                [split_row],
                manifest,
                CANONICAL_HASH,
                split,
                counts,
            )
        with self.assertRaises(FinalTestEvaluationError):
            _verify_test_assignments(
                [assignment, assignment],
                [split_row],
                manifest,
                CANONICAL_HASH,
                split,
                counts,
            )


if __name__ == "__main__":
    unittest.main()
