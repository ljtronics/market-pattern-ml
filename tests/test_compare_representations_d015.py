import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.compare_representations_d015 import (
    Cohort,
    ComparisonError,
    _read_normalized_features,
    eligible_candidate_indices,
    greedy_top_k,
    intervals_overlap,
    jaccard_overlap,
    nearest_to_median_ratio,
    source_gap,
    spearman_rank_correlation,
    validate_accepted_queries,
    validate_representation_ids,
)


class TestD015SimilarityComparison(unittest.TestCase):
    def test_shared_representation_ids_must_match_exact_order(self):
        validate_representation_ids(["a", "b"], ["a", "b"], ["a", "b"])
        with self.assertRaisesRegex(ComparisonError, "misaligned"):
            validate_representation_ids(["a", "b"], ["b", "a"], ["a", "b"])
        with self.assertRaisesRegex(ComparisonError, "Duplicate"):
            validate_representation_ids(["a", "a"], ["a", "a"], ["a", "a"])

    def test_accepted_queries_are_reused_without_reordering_or_regeneration(self):
        ids = {"TRAIN": ["a", "b", "c"], "VALIDATION": ["v1", "v2"]}
        accepted = {"TRAIN": ["a", "b", "c"], "VALIDATION": ["v1", "v2"]}
        first = validate_accepted_queries(accepted, ids)
        second = validate_accepted_queries(accepted, ids)
        self.assertEqual(first, accepted)
        self.assertEqual(second, accepted)
        with self.assertRaisesRegex(ComparisonError, "unique, sorted"):
            validate_accepted_queries(
                {"TRAIN": ["c", "b", "a"], "VALIDATION": ["v2", "v1"]}, ids
            )

    def test_self_matches_and_half_open_source_overlaps_are_excluded(self):
        starts = np.asarray([0, 1, 60, 120])
        ends = starts + 60
        eligible = eligible_candidate_indices(2, starts, ends)
        self.assertEqual(eligible.tolist(), [0, 3])
        self.assertTrue(intervals_overlap(0, 60, 59, 119))
        self.assertFalse(intervals_overlap(0, 60, 60, 120))

    def test_greedy_top_ten_uses_distance_then_id_and_disjoint_ranges(self):
        ids = ["b", "a", "c", "d"]
        distances = np.asarray([1.0, 1.0, 1.1, 1.2])
        starts = np.asarray([0, 100, 50, 200])
        ends = starts + 60
        selected_ids, selected_distances = greedy_top_k(
            ids, distances, starts, ends, k=3
        )
        self.assertEqual(selected_ids, ["a", "b", "d"])
        self.assertEqual(selected_distances, [1.0, 1.0, 1.2])

    def test_greedy_selection_expands_past_overlapping_nearest_candidates(self):
        ids = [f"candidate-{index:03d}" for index in range(80)]
        distances = np.arange(80, dtype=np.float64)
        starts = np.asarray([0] * 64 + [60, 120])
        ends = starts + 60
        selected_ids, _ = greedy_top_k(ids, distances, starts, ends, k=3)
        self.assertEqual(
            selected_ids,
            ["candidate-000", "candidate-064", "candidate-065"],
        )

    def test_temporal_gap_excludes_under_boundary_and_keeps_equal_boundary(self):
        starts = np.asarray([0, 60, 119, 120, 121, 240])
        ends = starts + 60
        # Query [120, 180): previous gap 60 for [0, 60), and 0 for [60, 120).
        self.assertEqual(source_gap(0, 60, 120, 180), 60)
        self.assertEqual(source_gap(59, 119, 120, 180), 1)
        eligible = eligible_candidate_indices(
            3, starts, ends, temporal_gap=60
        )
        self.assertEqual(eligible.tolist(), [0, 5])

    def test_jaccard_is_set_based_and_handles_empty_union(self):
        self.assertAlmostEqual(jaccard_overlap(["a", "b"], ["b", "c"]), 1 / 3)
        self.assertEqual(jaccard_overlap(["a", "b"], ["b", "a"]), 1.0)
        self.assertIsNone(jaccard_overlap([], []))

    def test_spearman_uses_average_ties_and_requires_aligned_full_universe(self):
        rho = spearman_rank_correlation(
            ["a", "b", "c", "d"],
            np.asarray([1.0, 1.0, 2.0, 3.0]),
            ["a", "b", "c", "d"],
            np.asarray([1.0, 1.0, 2.0, 3.0]),
        )
        self.assertAlmostEqual(rho, 1.0)
        inverse = spearman_rank_correlation(
            ["a", "b", "c"],
            np.asarray([1.0, 2.0, 3.0]),
            ["a", "b", "c"],
            np.asarray([3.0, 2.0, 1.0]),
        )
        self.assertAlmostEqual(inverse, -1.0)
        with self.assertRaisesRegex(ComparisonError, "misaligned"):
            spearman_rank_correlation(
                ["a", "b"], np.asarray([1.0, 2.0]), ["a"], np.asarray([1.0])
            )
        with self.assertRaisesRegex(ComparisonError, "full candidate universe"):
            spearman_rank_correlation(
                ["a", "b"], np.asarray([1.0]), ["a", "b"], np.asarray([1.0, 2.0])
            )

    def test_missing_neighbours_are_not_assigned_arbitrary_ranks(self):
        with self.assertRaisesRegex(ComparisonError, "candidate universes are misaligned"):
            spearman_rank_correlation(
                ["a", "b", "c"], np.asarray([0.1, 0.2, 0.3]),
                ["a", "b"], np.asarray([0.1, 0.2]),
            )

    def test_nearest_to_median_distance_ratio_handles_empty_and_zero_median(self):
        self.assertAlmostEqual(
            nearest_to_median_ratio(np.asarray([2.0, 4.0, 6.0])), 0.5
        )
        self.assertIsNone(nearest_to_median_ratio(np.asarray([])))
        self.assertIsNone(nearest_to_median_ratio(np.asarray([0.0, 0.0, 1.0])))

    def test_normalized_loader_stops_before_test_feature_values(self):
        cohort = Cohort(
            ids=("train", "validation"),
            partitions=("TRAIN", "VALIDATION"),
            starts=np.asarray([0, 60]),
            ends=np.asarray([60, 120]),
            ids_by_partition={
                "TRAIN": ("train",),
                "VALIDATION": ("validation",),
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalized.jsonl"

            def record(window_id, start, end, values):
                return {
                    "window_id": window_id,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "source_dataset_sha256": "source-hash",
                    "normalized_ohlc": values,
                }

            accepted = [
                record("train", 0, 60, [[1.0, 1.0, 1.0, 1.0]] * 60),
                record("validation", 60, 120, [[1.0, 1.0, 1.0, 1.0]] * 60),
            ]
            with path.open("w", encoding="utf-8") as output:
                for item in accepted:
                    output.write(json.dumps(item) + "\n")
                output.write(
                    '{"window_id":"test","source_start_row":120,'
                    '"source_end_row_exclusive":180,"normalized_ohlc":BROKEN\n'
                )
            matrix, digest, byte_count = _read_normalized_features(
                path, cohort, maximum_selected_start=60
            )
        self.assertEqual(matrix.shape, (2, 240))
        self.assertEqual(matrix[0, 0], 1.0)
        self.assertEqual(matrix[1, 239], 1.0)
        self.assertEqual(len(digest), 64)
        self.assertGreater(byte_count, 0)

    def test_repeated_retrieval_is_deterministic(self):
        ids = ["z", "a", "m"]
        starts = np.asarray([0, 60, 120])
        ends = starts + 60
        vectors = np.asarray([[0.0], [1.0], [-1.0]])

        def retrieve():
            candidates = eligible_candidate_indices(1, starts, ends)
            distances = np.linalg.norm(vectors[candidates] - vectors[1], axis=1)
            return greedy_top_k(
                [ids[int(index)] for index in candidates],
                distances,
                starts[candidates],
                ends[candidates],
            )

        self.assertEqual(retrieve(), retrieve())


if __name__ == "__main__":
    unittest.main()
