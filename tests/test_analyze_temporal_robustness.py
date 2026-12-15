import json
import math
import tempfile
import unittest
from pathlib import Path

from src.analyze_temporal_robustness import (
    EXPECTED_WINDOWS,
    analyze_temporal_robustness,
    jensen_shannon_distance,
)
from src.generate_bitstamp_windows import PROJECT_ROOT


class TestJensenShannonDistance(unittest.TestCase):
    def test_identical_distributions_have_zero_distance(self):
        self.assertAlmostEqual(
            jensen_shannon_distance([4, 0, 3], [8, 0, 6]),
            0.0,
        )

    def test_disjoint_distributions_have_unit_base_two_distance(self):
        self.assertAlmostEqual(
            jensen_shannon_distance([1, 0], [0, 1]),
            1.0,
        )

    def test_known_asymmetric_example_matches_independent_value(self):
        self.assertAlmostEqual(
            jensen_shannon_distance([1, 0], [1, 1]),
            math.sqrt(0.31127812445913283),
            places=14,
        )

    def test_zero_count_clusters_are_valid(self):
        self.assertAlmostEqual(
            jensen_shannon_distance([10, 0, 0, 5], [10, 0, 5, 0]),
            jensen_shannon_distance([2, 0, 0, 1], [2, 0, 1, 0]),
        )

    def test_invalid_or_empty_distributions_are_rejected(self):
        for first, second in (
            ([], []),
            ([0, 0], [1, 0]),
            ([1], [1, 2]),
            ([1, -1], [1, 1]),
            ([float("nan")], [1]),
        ):
            with self.subTest(first=first, second=second):
                with self.assertRaises(ValueError):
                    jensen_shannon_distance(first, second)


class TestTemporalRobustnessWithAcceptedData(unittest.TestCase):
    def test_real_accepted_assignments_and_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "task_4"
            report = analyze_temporal_robustness(output_directory=output)
        results = report["results"]
        annual = results["annual_distributions"]
        self.assertEqual(sum(row["total_windows"] for row in annual), 31_513)
        self.assertEqual(results["overall"]["total_windows"], EXPECTED_WINDOWS)

        accepted = json.loads(
            (
                PROJECT_ROOT
                / "data"
                / "processed"
                / "kmeans_k8"
                / "experiment.json"
            ).read_text(encoding="utf-8")
        )
        expected_totals = {
            int(item["cluster"]): int(item["window_count"])
            for item in accepted["clusters"]
        }
        self.assertEqual(
            {
                int(cluster): int(count)
                for cluster, count in results["overall"]["cluster_counts"].items()
            },
            expected_totals,
        )
        for row in annual:
            self.assertAlmostEqual(
                sum(row["cluster_percentages"].values()),
                100.0,
                places=10,
            )
            self.assertEqual(
                row["distinct_clusters_represented"],
                sum(count > 0 for count in row["cluster_counts"].values()),
            )
            for cluster, count in row["cluster_counts"].items():
                expected_percentage = (count / row["total_windows"]) * 100
                with self.subTest(year=row["year"], cluster=cluster):
                    self.assertAlmostEqual(
                        row["cluster_percentages"][cluster],
                        expected_percentage,
                        places=12,
                    )
        self.assertTrue(
            any(
                len(
                    {
                        count
                        for count in row["cluster_counts"].values()
                        if count > 0
                    }
                )
                > 1
                for row in annual
            )
        )
        self.assertTrue(
            any(
                count == 0
                for row in annual
                for count in row["cluster_counts"].values()
            )
        )
        self.assertEqual(report["provenance"]["random_state"], 42)
        self.assertFalse(report["method"]["outcomes_or_predictive_labels_used"])
        self.assertEqual(
            report["provenance"]["manifest_sha256"],
            accepted["input"]["manifest_sha256"],
        )

    def test_outputs_are_saved_in_a_separate_directory(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "task_4"
            analyze_temporal_robustness(output_directory=output)
            self.assertTrue((output / "annual_distribution.csv").is_file())
            self.assertTrue((output / "cluster_concentration.csv").is_file())
            self.assertTrue((output / "temporal_robustness.json").is_file())
            self.assertTrue((output / "report.md").is_file())


if __name__ == "__main__":
    unittest.main()
