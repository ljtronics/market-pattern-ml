import csv
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from src.analyze_chronological_outcomes import HORIZONS
from src.evaluate_frozen_protocol import (
    INPUT_PATHS,
    _describe,
    _evaluate,
    _sample_category,
    _select_disjoint,
    _sensitive,
    evaluate_frozen_protocol,
)


CANONICAL_PATH = "data/processed/bitstamp_btcusd_4h.csv"
CANONICAL_HASH = "frozen-canonical-hash"


def _outcome(
    partition,
    window_id,
    cluster,
    start,
    end,
    timestamp,
    values,
):
    row = {
        "partition": partition,
        "window_id": window_id,
        "cluster": cluster,
        "source_start_row": start,
        "source_end_row_exclusive": end,
        "final_timestamp_open": timestamp,
    }
    for horizon in HORIZONS:
        row[f"return_{horizon}_candle"] = values.get(horizon)
        row[f"exclusion_reason_{horizon}_candle"] = (
            None if horizon in values else "partition_boundary"
        )
    return row


def _write_csv(path, rows):
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class TestFrozenEvaluationStatistics(unittest.TestCase):
    def test_primary_secondary_statistics_and_empty_values(self):
        rows = [
            _outcome(
                "TRAIN",
                f"row-{index}",
                0,
                index * 60,
                (index * 60) + 60,
                1_000 + index,
                {horizon: value for horizon in HORIZONS},
            )
            for index, value in enumerate((1.0, 2.0, 3.0, 4.0, 100.0))
        ]
        rows.append(
            _outcome(
                "TRAIN",
                "excluded",
                0,
                300,
                360,
                2_000,
                {1: 0.1, 3: 0.1},
            )
        )
        stats = _describe(rows, 6)

        self.assertEqual(stats["valid_observations"], 5)
        self.assertEqual(stats["excluded_observations"], 1)
        self.assertEqual(stats["excluded_partition_boundary"], 1)
        self.assertEqual(stats["mean_return"], 22.0)
        self.assertEqual(stats["median_return"], 3.0)
        self.assertEqual(stats["trimmed_mean_5pct_return"], 22.0)
        self.assertEqual(stats["positive_return_percentage"], 100.0)
        self.assertAlmostEqual(stats["population_standard_deviation"], 39.0128, 3)
        self.assertAlmostEqual(stats["p05_return"], 1.2)
        self.assertEqual(stats["p25_return"], 2.0)
        self.assertEqual(stats["p50_return"], 3.0)
        self.assertEqual(stats["p75_return"], 4.0)
        self.assertAlmostEqual(stats["p95_return"], 80.8)
        self.assertEqual(
            stats["first_timestamp_utc"],
            datetime.fromtimestamp(1000, timezone.utc).isoformat().replace(
                "+00:00", "Z"
            ),
        )
        self.assertEqual(_describe(rows, 1)["valid_observations"], 6)
        self.assertEqual(_describe(rows, 3)["valid_observations"], 6)

        empty = _describe([], 6)
        self.assertEqual(empty["valid_observations"], 0)
        self.assertIsNone(empty["mean_return"])
        self.assertIsNone(empty["final_timestamp_utc"])

    def test_partition_benchmarks_small_categories_and_empty_clusters(self):
        train = [
            _outcome("TRAIN", "a", 0, 0, 60, 1000, {1: 0.1, 3: 0.2, 6: 0.3}),
            _outcome("TRAIN", "b", 0, 60, 120, 2000, {1: -0.1, 3: 0.0, 6: 0.1}),
        ]
        validation = [
            _outcome(
                "VALIDATION", "c", 0, 120, 180, 3000,
                {1: 0.2, 3: 0.1, 6: -0.2},
            )
        ]
        result = _evaluate({"TRAIN": train, "VALIDATION": validation})

        benchmark = next(
            row
            for row in result["benchmarks"]
            if row["partition"] == "TRAIN"
            and row["benchmark_type"] == "partition_overall"
            and row["horizon_candles"] == 6
        )
        self.assertEqual(benchmark["valid_observations"], 2)
        self.assertEqual(benchmark["mean_return"], 0.2)
        cluster_benchmark = next(
            row
            for row in result["benchmarks"]
            if row["partition"] == "TRAIN"
            and row["benchmark_type"] == "cluster_conditioned"
            and row["cluster"] == 0
            and row["horizon_candles"] == 6
        )
        self.assertEqual(cluster_benchmark["mean_return"], 0.2)
        cluster_summary = next(
            row
            for row in result["summaries"]
            if row["partition"] == "TRAIN"
            and row["cluster"] == 0
            and row["horizon_candles"] == 6
        )
        self.assertEqual(cluster_summary["membership_count"], 2)
        self.assertEqual(cluster_summary["cluster_share_percentage"], 100.0)
        self.assertEqual(cluster_summary["sample_category"], "VERY SMALL")
        empty = next(
            row
            for row in result["summaries"]
            if row["partition"] == "VALIDATION"
            and row["cluster"] == 7
            and row["horizon_candles"] == 6
        )
        self.assertEqual(empty["membership_count"], 0)
        self.assertEqual(empty["sample_category"], "EMPTY")
        self.assertIsNone(empty["mean_return"])
        self.assertEqual(
            [_sample_category(count) for count in (0, 1, 29, 30, 99, 100)],
            ["EMPTY", "VERY SMALL", "VERY SMALL", "SMALL", "SMALL", "STANDARD"],
        )

    def test_greedy_selection_is_deterministic_and_uses_half_open_ranges(self):
        rows = [
            {"window_id": "z", "source_start_row": 0, "source_end_row_exclusive": 60},
            {"window_id": "a", "source_start_row": 0, "source_end_row_exclusive": 60},
            {"window_id": "overlap", "source_start_row": 59, "source_end_row_exclusive": 119},
            {"window_id": "boundary", "source_start_row": 60, "source_end_row_exclusive": 120},
            {"window_id": "later", "source_start_row": 120, "source_end_row_exclusive": 180},
        ]

        selected = _select_disjoint(rows)

        self.assertEqual(
            [row["window_id"] for row in selected],
            ["a", "boundary", "later"],
        )
        self.assertEqual(
            [row["window_id"] for row in _select_disjoint(list(reversed(rows)))],
            ["a", "boundary", "later"],
        )

    def test_calendar_year_uses_final_candle_utc_timestamp(self):
        timestamp = int(
            datetime(2021, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp()
        )
        row = _outcome("TRAIN", "year-boundary", 0, 0, 60, timestamp, {6: 0.01})
        result = _evaluate({"TRAIN": [row], "VALIDATION": []})
        annual = next(
            item
            for item in result["annual"]
            if item["partition"] == "TRAIN"
            and item["cluster"] == 0
            and item["horizon_candles"] == 6
        )
        self.assertEqual(annual["year"], 2021)
        self.assertEqual(annual["valid_observations"], 1)

    def test_descriptive_historical_and_extreme_sensitivity_classifications(self):
        def make_cluster(partition, cluster, count, value_for_index):
            return [
                _outcome(
                    partition,
                    f"{partition}-{cluster}-{index}",
                    cluster,
                    index * 60,
                    index * 60 + 60,
                    1_600_000_000 + index,
                    {horizon: value_for_index(index) for horizon in HORIZONS},
                )
                for index in range(count)
            ]

        stable_result = _evaluate(
            {
                "TRAIN": make_cluster("TRAIN", 0, 30, lambda _: 0.01),
                "VALIDATION": make_cluster(
                    "VALIDATION", 0, 30, lambda _: 0.01
                ),
            }
        )
        stable = next(
            row
            for row in stable_result["comparisons"]
            if row["cluster"] == 0 and row["horizon_candles"] == 6
        )
        unstable_result = _evaluate(
            {
                "TRAIN": make_cluster("TRAIN", 0, 30, lambda _: 0.02),
                "VALIDATION": make_cluster(
                    "VALIDATION", 0, 30, lambda _: -0.02
                ),
            }
        )
        unstable = next(
            row
            for row in unstable_result["comparisons"]
            if row["cluster"] == 0 and row["horizon_candles"] == 6
        )
        sensitive_data = make_cluster(
            "TRAIN",
            0,
            100,
            lambda index: 1.0 if index == 99 else 0.0,
        )
        sensitive_result = _evaluate(
            {
                "TRAIN": sensitive_data,
                "VALIDATION": [
                    _outcome(
                        "VALIDATION",
                        f"validation-{index}",
                        0,
                        index * 60,
                        index * 60 + 60,
                        1_700_000_000 + index,
                        {horizon: 0.01 for horizon in HORIZONS},
                    )
                    for index in range(30)
                ],
            }
        )
        sensitive = next(
            row
            for row in sensitive_result["comparisons"]
            if row["cluster"] == 0 and row["horizon_candles"] == 6
        )
        benchmark_data = {
            "TRAIN": make_cluster("TRAIN", 0, 30, lambda _: 0.2)
            + make_cluster("TRAIN", 1, 30, lambda _: -0.2),
            "VALIDATION": make_cluster(
                "VALIDATION", 0, 30, lambda _: 0.2
            )
            + make_cluster("VALIDATION", 1, 30, lambda _: -0.2),
        }
        benchmark_result = _evaluate(benchmark_data)
        large_difference = next(
            row
            for row in benchmark_result["comparisons"]
            if row["cluster"] == 0 and row["horizon_candles"] == 6
        )
        self.assertEqual(
            stable["historical_classification"],
            "stable historical behaviour",
        )
        self.assertEqual(
            unstable["historical_classification"],
            "unstable historical behaviour",
        )
        self.assertTrue(sensitive["extreme_return_sensitivity"])
        self.assertTrue(
            large_difference["large_partition_benchmark_difference"]
        )
        self.assertTrue(
            _sensitive(
                {
                    "mean_return": 0.01,
                    "trimmed_mean_5pct_return": 0.0,
                    "median_return": 0.0,
                }
            )
        )


class TestFrozenEvaluationIntegration(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.output = self.root / "task_3e_a"
        self.paths = {
            name: self.root / path.name for name, path in INPUT_PATHS.items()
        }
        self._make_inputs()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _make_inputs(self):
        train_specs = [
            ("train-a", 0, 0, 60, 1_609_459_200, {1: 0.1, 3: 0.2, 6: 0.3}),
            ("train-b", 0, 60, 120, 1_640_995_200, {1: -0.1, 3: 0.1}),
        ]
        validation_specs = [
            ("validation-a", 0, 120, 180, 1_704_067_200, {1: 0.2, 3: 0.1, 6: 0.2})
        ]
        for partition, key, specs in (
            ("TRAIN", "training_assignments", train_specs),
            ("VALIDATION", "validation_assignments", validation_specs),
        ):
            assignment_rows = [
                {
                    "window_id": window_id,
                    **({"partition": partition} if partition == "TRAIN" else {}),
                    "cluster": cluster,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "source_dataset_path": CANONICAL_PATH,
                    "source_dataset_sha256": CANONICAL_HASH,
                }
                for window_id, cluster, start, end, _, _ in specs
            ]
            _write_csv(self.paths[key], assignment_rows)
            outcome_rows = [
                _outcome(partition, window_id, cluster, start, end, timestamp, values)
                for window_id, cluster, start, end, timestamp, values in specs
            ]
            _write_csv(
                self.paths[
                    "training_outcomes"
                    if partition == "TRAIN"
                    else "validation_outcomes"
                ],
                outcome_rows,
            )

        manifest_rows = []
        for _, _, start, end, timestamp, _ in train_specs + validation_specs:
            window_id = next(
                spec[0]
                for spec in train_specs + validation_specs
                if spec[2] == start
            )
            manifest_rows.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": CANONICAL_PATH,
                    "source_dataset_sha256": CANONICAL_HASH,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "last_timestamp_open": timestamp,
                }
            )
        _write_csv(self.paths["canonical_window_manifest"], manifest_rows)
        metadata_provenance = {
            "canonical_dataset_path": CANONICAL_PATH,
            "canonical_dataset_sha256": CANONICAL_HASH,
            "training_assignments_sha256": hashlib.sha256(
                self.paths["training_assignments"].read_bytes()
            ).hexdigest(),
            "validation_assignments_sha256": hashlib.sha256(
                self.paths["validation_assignments"].read_bytes()
            ).hexdigest(),
            "manifest_sha256_recorded_by_task_3a": hashlib.sha256(
                self.paths["canonical_window_manifest"].read_bytes()
            ).hexdigest(),
            "split_boundaries_path": "accepted/split_boundaries.json",
            "split_boundaries_sha256": "accepted-split-hash",
        }
        self.paths["accepted_outcome_metadata"].write_text(
            json.dumps(
                {
                    "analysis": (
                        "chronological_training_validation_post_window_outcomes"
                    ),
                    "provenance": metadata_provenance,
                }
            ),
            encoding="utf-8",
        )
        self.paths["decisions"].write_text(
            "## D013 - Final Out-of-Sample Outcome Evaluation Protocol\n",
            encoding="utf-8",
        )
        self.paths["architecture"].write_text("D013 evaluation\n", encoding="utf-8")

    def test_provenance_outputs_test_isolation_and_repeatability(self):
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path.name.startswith("test_"):
                raise AssertionError("TEST-specific input was accessed")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", guarded_open):
            result = evaluate_frozen_protocol(self.output, self.paths)
            first_hashes = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.output.iterdir()
            }
            repeated = evaluate_frozen_protocol(self.output, self.paths)
        second_hashes = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.output.iterdir()
        }

        self.assertEqual(first_hashes, second_hashes)
        self.assertEqual(result["metadata"], repeated["metadata"])
        self.assertEqual(result["metadata"]["protocol_version"], "D013")
        self.assertEqual(
            result["metadata"]["partition_window_counts"],
            {"TRAIN": 2, "VALIDATION": 1},
        )
        self.assertFalse(result["metadata"]["isolation"]["test_candles_read"])
        self.assertEqual(
            result["metadata"]["provenance"]["training_assignments"]["sha256"],
            hashlib.sha256(
                self.paths["training_assignments"].read_bytes()
            ).hexdigest(),
        )
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            {
                "partition_benchmarks.csv",
                "cluster_evaluation_summaries.csv",
                "training_validation_comparisons.csv",
                "small_cluster_classifications.csv",
                "overlap_sensitivity.csv",
                "calendar_year_summaries.csv",
                "protocol_metadata.json",
                "evaluation_report.md",
            },
        )


if __name__ == "__main__":
    unittest.main()
