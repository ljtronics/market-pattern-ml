import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.compare_clustering_d015 import (
    ComparisonError,
    _input_hashes,
    _read_240d_assignments,
    adjusted_rand_index,
    assign_nearest_centroids,
    compactness_summary,
    contingency_table,
    evaluate_seed_stability,
    fit_kmeans,
    membership_summary,
    validate_representation_ids,
)


class TestD015ClusteringComparison(unittest.TestCase):
    def test_exact_shared_cohort_alignment_is_required(self):
        validate_representation_ids(["a", "b"], ["a", "b"], ["a", "b"])
        with self.assertRaisesRegex(ComparisonError, "misaligned"):
            validate_representation_ids(["a", "b"], ["b", "a"], ["a", "b"])
        with self.assertRaisesRegex(ComparisonError, "cohort order"):
            validate_representation_ids(["a", "b"], ["a", "b"], ["b", "a"])

    def test_kmeans_configuration_and_centroid_dimensions_are_exact(self):
        matrix = np.asarray(
            [[0.0, 0.0], [0.1, 0.1], [2.0, 2.0], [2.1, 2.1],
             [4.0, 4.0], [4.1, 4.1], [6.0, 6.0], [6.1, 6.1]],
            dtype=np.float64,
        )
        model, labels = fit_kmeans(matrix, 42)
        params = model.get_params()
        self.assertEqual(params["n_clusters"], 8)
        self.assertEqual(params["random_state"], 42)
        self.assertEqual(params["n_init"], 10)
        self.assertEqual(params["max_iter"], 300)
        self.assertEqual(params["tol"], 0.0001)
        self.assertEqual(params["init"], "k-means++")
        self.assertEqual(params["algorithm"], "lloyd")
        self.assertEqual(model.cluster_centers_.shape, (8, 2))
        self.assertEqual(labels.shape, (8,))

    def test_fit_uses_train_only_and_validation_assignment_is_frozen(self):
        train = np.asarray(
            [[0.0], [0.1], [2.0], [2.1], [4.0], [4.1], [6.0], [6.1]],
            dtype=np.float64,
        )
        validation = np.asarray([[0.05], [2.05], [4.05], [6.05]])
        model, _ = fit_kmeans(train, 42)
        centers_before = model.cluster_centers_.copy()
        labels, distances = assign_nearest_centroids(
            validation, model.cluster_centers_
        )
        self.assertEqual(labels.shape, (4,))
        self.assertEqual(distances.shape, (4,))
        np.testing.assert_array_equal(model.cluster_centers_, centers_before)
        model_again, _ = fit_kmeans(train, 42)
        np.testing.assert_array_equal(model.cluster_centers_, model_again.cluster_centers_)

    def test_nearest_centroid_tie_uses_lowest_cluster_id(self):
        matrix = np.asarray([[0.0], [1.0]])
        centroids = np.asarray(
            [[-1.0], [1.0], [3.0], [5.0], [7.0], [9.0], [11.0], [13.0]]
        )
        labels, distances = assign_nearest_centroids(matrix, centroids)
        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_array_equal(distances, [1.0, 0.0])

    def test_validation_assignment_loader_skips_test_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "validation_assignments.csv"
            fields = [
                "window_id",
                "partition",
                "cluster",
                "nearest_distance",
                "source_start_row",
                "source_end_row_exclusive",
                "source_dataset_sha256",
            ]
            rows = [
                ["v1", "VALIDATION", "0", "1.0", "60", "120",
                 "caf5b3ca9992255a1961b76cb85565bfab09e408acb5c9326b9c6a05c8515c4c"],
                ["v2", "VALIDATION", "1", "2.0", "61", "121",
                 "caf5b3ca9992255a1961b76cb85565bfab09e408acb5c9326b9c6a05c8515c4c"],
                ["test", "TEST", "7", "9.0", "120", "180",
                 "caf5b3ca9992255a1961b76cb85565bfab09e408acb5c9326b9c6a05c8515c4c"],
            ]
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(fields)
                writer.writerows(rows)
            ids, labels, distances = _read_240d_assignments(
                path,
                "VALIDATION",
                ["v1", "v2"],
                np.asarray([60, 61]),
                np.asarray([120, 121]),
            )
        self.assertEqual(ids, ["v1", "v2"])
        np.testing.assert_array_equal(labels, [0, 1])
        np.testing.assert_array_equal(distances, [1.0, 2.0])

    def test_membership_summary_reports_counts_shares_empty_and_small(self):
        labels = np.asarray([0] * 99 + [1] + [0], dtype=np.int64)
        summary = membership_summary(labels, "TRAIN")
        self.assertEqual(summary["window_count"], 101)
        self.assertEqual(summary["clusters"][0]["count"], 100)
        self.assertEqual(summary["clusters"][1]["count"], 1)
        self.assertEqual(summary["empty_clusters"], list(range(2, 8)))
        self.assertEqual(summary["small_clusters"], list(range(1, 8)))
        self.assertAlmostEqual(summary["clusters"][0]["percentage"], 99.009900990099)

    def test_ari_is_label_invariant_and_independently_calculated(self):
        labels_a = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
        labels_b = np.asarray([0, 0, 1, 1, 2, 2, 3, 3])
        table = contingency_table(labels_a, labels_b)
        self.assertEqual(table.shape, (8, 8))
        self.assertEqual(adjusted_rand_index(table), 1.0)
        permuted = np.asarray([3, 3, 2, 2, 1, 1, 0, 0])
        permuted_table = contingency_table(labels_a, permuted)
        self.assertAlmostEqual(adjusted_rand_index(permuted_table), 1.0)

    def test_compactness_calculates_inertia_and_dimensionless_ratios(self):
        matrix = np.asarray([[0.0], [0.0], [2.0], [2.0]])
        labels = np.asarray([0, 0, 1, 1])
        centroids = np.asarray(
            [[0.0], [2.0], [4.0], [6.0], [8.0], [10.0], [12.0], [14.0]]
        )
        summary = compactness_summary(matrix, labels, centroids)
        self.assertEqual(summary["overall_inertia"], 0.0)
        self.assertEqual(summary["mean_squared_distance_per_feature"], 0.0)
        self.assertEqual(summary["within_ss_fraction_of_total_ss"], 0.0)
        self.assertEqual(summary["clusters"][0]["within_cluster_squared_distance_sum"], 0.0)
        self.assertEqual(summary["clusters"][1]["cluster_mean_squared_distance"], 0.0)

    def test_seed_stability_reports_pairwise_train_and_validation_ari(self):
        train = np.asarray(
            [[0.0], [0.1], [2.0], [2.1], [4.0], [4.1], [6.0], [6.1]],
            dtype=np.float64,
        )
        validation = np.asarray([[0.05], [2.05], [4.05], [6.05]])
        result = evaluate_seed_stability(train, validation)
        self.assertEqual(len(result["pairwise"]), 10)
        self.assertEqual(result["seeds"], [42, 43, 44, 45, 46])
        self.assertIn("mean", result["train_summary"])
        self.assertIn("median", result["train_summary"])
        self.assertIn("minimum", result["train_summary"])
        self.assertIn("maximum", result["train_summary"])
        self.assertIn("mean", result["validation_summary"])

    def test_input_hashes_are_stable_and_detect_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohort = root / "cohort"
            latent = root / "latent"
            chronological = root / "chronological"
            cohort.mkdir()
            latent.mkdir()
            chronological.mkdir()
            checkpoint = root / "checkpoint.pt"
            for path in (
                cohort / "shared_cohort_manifest.csv",
                cohort / "source_provenance.csv",
                cohort / "deterministic_query_ids.json",
                cohort / "provenance.json",
                cohort / "partition_counts.json",
                latent / "train_latent_vectors.csv",
                latent / "validation_latent_vectors.csv",
                latent / "extraction_metadata.json",
                checkpoint,
                chronological / "training_assignments.csv",
                chronological / "validation_assignments.csv",
                chronological / "training_centroids.json",
                chronological / "training_experiment.json",
                chronological / "heldout_assignment_metadata.json",
            ):
                path.write_bytes(b"accepted")
            first = _input_hashes(cohort, latent, checkpoint, chronological)
            second = _input_hashes(cohort, latent, checkpoint, chronological)
            self.assertEqual(first, second)
            checkpoint.write_bytes(b"changed")
            changed = _input_hashes(cohort, latent, checkpoint, chronological)
            self.assertNotEqual(first["checkpoint"], changed["checkpoint"])


if __name__ == "__main__":
    unittest.main()
