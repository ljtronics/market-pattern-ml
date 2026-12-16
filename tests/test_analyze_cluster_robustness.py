import hashlib
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.analyze_cluster_robustness import (
    EXPECTED_WINDOWS,
    ClusterRobustnessError,
    _annual_distribution,
    _describe_returns,
    _non_overlapping_summary,
    _markdown_report,
    _outcome_is_available,
    _outlier_summary,
    _percentile_type_7,
    _select_non_overlapping,
    _trimmed_mean,
    _verify_task1_provenance,
)
from src.analyze_temporal_robustness import N_CLUSTERS, RANDOM_SEED


class TestAnnualClusterDistribution(unittest.TestCase):
    def test_uses_final_candle_utc_year_and_cluster_membership_percentages(self):
        timestamps = [
            int(datetime(year, 12, 31, 23, tzinfo=timezone.utc).timestamp())
            for year in (2020, 2020, 2021)
        ]
        rows = [
            {"final_timestamp_open": timestamp, "cluster": cluster}
            for timestamp, cluster in zip(timestamps, (0, 0, 0))
        ]

        annual, concentration = _annual_distribution(rows)

        year_2020 = next(
            row for row in annual
            if row["cluster"] == 0 and row["year"] == 2020
        )
        self.assertEqual(year_2020["window_count"], 2)
        self.assertAlmostEqual(year_2020["percentage_of_cluster"], 200 / 3)
        self.assertEqual(concentration[0]["most_concentrated_year"], 2020)
        self.assertAlmostEqual(
            concentration[0]["most_concentrated_year_percentage"],
            200 / 3,
        )
        self.assertAlmostEqual(
            next(
                row for row in annual
                if row["cluster"] == 0 and row["year"] == 2021
            )["percentage_of_cluster"],
            100 / 3,
        )

    def test_empty_annual_input_has_no_concentration_year(self):
        annual, concentration = _annual_distribution([])
        self.assertEqual(annual, [])
        self.assertEqual(len(concentration), N_CLUSTERS)
        self.assertIsNone(concentration[0]["most_concentrated_year"])
        self.assertIsNone(
            concentration[0]["most_concentrated_year_percentage"]
        )


class TestOutlierStatistics(unittest.TestCase):
    def test_five_percent_trimming_is_deterministic(self):
        values = list(range(20))
        self.assertEqual(_trimmed_mean(values), 9.5)
        self.assertEqual(_trimmed_mean(list(reversed(values))), 9.5)
        self.assertEqual(_trimmed_mean([1.0, 3.0]), 2.0)

    def test_type_seven_percentiles_use_linear_interpolation(self):
        values = list(range(1, 11))
        self.assertAlmostEqual(_percentile_type_7(values, 0.05), 1.45)
        self.assertAlmostEqual(_percentile_type_7(values, 0.95), 9.55)
        self.assertIsNone(_percentile_type_7([], 0.5))

    def test_small_and_empty_groups_have_explicit_statistics(self):
        small = _describe_returns([-0.1])
        self.assertEqual(small["valid_count"], 1)
        self.assertEqual(small["original_mean_return"], -0.1)
        self.assertEqual(small["percentile_5_return"], -0.1)
        self.assertEqual(small["positive_return_percentage"], 0.0)

        empty_rows = _outlier_summary([])
        self.assertEqual(len(empty_rows), N_CLUSTERS * 3)
        self.assertTrue(all(row["valid_count"] == 0 for row in empty_rows))
        self.assertTrue(
            all(row["original_mean_return"] is None for row in empty_rows)
        )
        non_overlapping = _non_overlapping_summary([], empty_rows)
        self.assertTrue(
            all(row["non_overlapping_count"] == 0 for row in non_overlapping)
        )
        self.assertTrue(
            all(
                row["non_overlapping_mean_return"] is None
                for row in non_overlapping
            )
        )


class TestNonOverlappingSelection(unittest.TestCase):
    @staticmethod
    def observation(start, timestamp):
        return {
            "window_id": str(start),
            "source_start_row": start,
            "source_end_row_exclusive": start + 60,
            "final_timestamp_open": timestamp,
        }

    def test_selection_is_chronological_and_includes_full_horizon(self):
        rows = [
            self.observation(63, 4),
            self.observation(61, 3),
            self.observation(0, 1),
        ]
        selected_one = _select_non_overlapping(rows, 1)
        self.assertEqual(
            [row["source_start_row"] for row in selected_one],
            [0, 61],
        )
        selected_three = _select_non_overlapping(rows, 3)
        self.assertEqual(
            [row["source_start_row"] for row in selected_three],
            [0, 63],
        )

    def test_horizon_boundaries_and_missing_h4_intervals(self):
        continuous = [index * 14_400 for index in range(5)]
        self.assertTrue(_outcome_is_available(continuous, 1, 1))
        self.assertTrue(_outcome_is_available(continuous, 1, 4))
        self.assertFalse(_outcome_is_available(continuous, 2, 4))

        with_gap = [0, 14_400, 43_200, 57_600, 72_000]
        self.assertTrue(_outcome_is_available(with_gap, 3, 1))
        self.assertFalse(_outcome_is_available(with_gap, 2, 2))
        self.assertFalse(_outcome_is_available(with_gap, 5, 1))

    def test_report_clarifies_cluster_and_horizon_scope(self):
        report = {
            "provenance": {"windows_processed": 0},
            "results": {
                "annual_concentration": [],
                "outlier_sensitivity": [],
                "non_overlapping_summary": [],
            },
            "limitations": [],
        }

        markdown = _markdown_report(report)

        self.assertIn(
            "Selection is performed independently within each cluster and horizon.",
            markdown,
        )
        self.assertIn(
            "Selected observations from different clusters may overlap chronologically",
            markdown,
        )
        self.assertIn(
            "counts summed across clusters are not globally non-overlapping or independent",
            markdown,
        )


class TestTask1InputProvenance(unittest.TestCase):
    def test_accepts_matching_hashes_and_rejects_changed_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {}
            hashes = {}
            provenance = {
                "random_state": RANDOM_SEED,
                "n_clusters": N_CLUSTERS,
                "windows_processed": EXPECTED_WINDOWS,
                "assignments_retrained": False,
                "clustering_fit_scope": "full_historical_dataset",
            }
            path_fields = {
                "assignments": ("assignments_path", "assignments_sha256"),
                "manifest": ("manifest_path", "manifest_sha256"),
                "canonical_dataset": (
                    "canonical_dataset_path",
                    "canonical_dataset_sha256",
                ),
                "experiment": ("experiment_path", "experiment_sha256"),
            }
            for key, (path_field, hash_field) in path_fields.items():
                path = root / f"{key}.csv"
                path.write_text(key, encoding="utf-8")
                paths[key] = path
                hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                provenance[path_field] = path.resolve().as_posix()
                provenance[hash_field] = hashes[key]
            report = {
                "analysis": "descriptive_cluster_conditioned_post_window_returns",
                "provenance": provenance,
            }

            _verify_task1_provenance(report, paths, hashes)

            hashes["assignments"] = "changed"
            with self.assertRaisesRegex(
                ClusterRobustnessError,
                "provenance does not match assignments",
            ):
                _verify_task1_provenance(report, paths, hashes)


if __name__ == "__main__":
    unittest.main()
