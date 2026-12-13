import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.search_historical_patterns import search_historical_patterns


MANIFEST_FIELDS = [
    "window_id",
    "source_start_row",
    "source_end_row_exclusive",
    "start_timestamp_open",
    "end_timestamp_close",
]


def window_with_offset(offset):
    window = [[1.0, 1.0, 1.0, 1.0] for _ in range(60)]
    window[0][0] += offset
    return window


class TestSearchHistoricalPatterns(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.dataset_path = self.root / "normalized.jsonl"
        self.manifest_path = self.root / "manifest.csv"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_data(self, entries):
        with self.manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            writer = csv.DictWriter(manifest_file, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for window_id, start, values in entries:
                writer.writerow(
                    {
                        "window_id": window_id,
                        "source_start_row": start,
                        "source_end_row_exclusive": start + 60,
                        "start_timestamp_open": start * 14400,
                        "end_timestamp_close": (start + 60) * 14400,
                    }
                )

        with self.dataset_path.open("w", encoding="utf-8") as dataset_file:
            for window_id, start, values in entries:
                dataset_file.write(
                    json.dumps(
                        {
                            "window_id": window_id,
                            "source_start_row": start,
                            "source_end_row_exclusive": start + 60,
                            "normalized_ohlc": values,
                        },
                        allow_nan=True,
                    )
                )
                dataset_file.write("\n")

    def search(self, query_id="query", top_n=10, distinct_matches=False):
        return search_historical_patterns(
            query_id,
            self.dataset_path,
            self.manifest_path,
            top_n,
            distinct_matches,
        )

    def test_query_itself_is_excluded(self):
        self.write_data([("query", 100, window_with_offset(0.0))])

        result = self.search()

        self.assertEqual(result.matches, ())
        self.assertEqual(result.overlapping_candidates_excluded, 0)

    def test_overlapping_windows_are_excluded_but_adjacent_are_eligible(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("overlap", 101, window_with_offset(0.1)),
                ("adjacent", 160, window_with_offset(0.2)),
            ]
        )

        result = self.search(distinct_matches=True)

        self.assertEqual(result.overlapping_candidates_excluded, 1)
        self.assertEqual([match.window_id for match in result.matches], ["adjacent"])
        self.assertEqual(result.overlapping_matches_skipped, 0)

    def test_non_overlapping_candidates_remain_eligible(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("before", 40, window_with_offset(0.1)),
                ("after", 160, window_with_offset(0.2)),
            ]
        )

        result = self.search(distinct_matches=True)

        self.assertEqual(
            {match.window_id for match in result.matches},
            {"before", "after"},
        )
        self.assertEqual(result.overlapping_matches_skipped, 0)

    def test_default_search_still_returns_overlapping_historical_candidates(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("first", 300, window_with_offset(0.1)),
                ("overlap", 301, window_with_offset(0.2)),
            ]
        )

        result = self.search()

        self.assertEqual(
            [match.window_id for match in result.matches],
            ["first", "overlap"],
        )
        self.assertEqual(result.overlapping_matches_skipped, 0)

    def test_results_are_ordered_by_ascending_distance(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("far", 300, window_with_offset(0.3)),
                ("near", 400, window_with_offset(0.1)),
                ("middle", 500, window_with_offset(0.2)),
            ]
        )

        result = self.search()

        self.assertEqual(
            [match.window_id for match in result.matches],
            ["near", "middle", "far"],
        )
        self.assertEqual(
            [match.distance for match in result.matches],
            sorted(match.distance for match in result.matches),
        )

    def test_equal_distances_are_tied_by_window_id(self):
        pattern = window_with_offset(0.25)
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("tie-z", 300, pattern),
                ("tie-a", 400, pattern),
            ]
        )

        result = self.search()

        self.assertEqual(
            [match.window_id for match in result.matches],
            ["tie-a", "tie-z"],
        )

    def test_top_n_limits_results(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("one", 300, window_with_offset(0.1)),
                ("two", 400, window_with_offset(0.2)),
                ("three", 500, window_with_offset(0.3)),
            ]
        )

        result = self.search(top_n=2)

        self.assertEqual([match.rank for match in result.matches], [1, 2])
        self.assertEqual(
            [match.window_id for match in result.matches],
            ["one", "two"],
        )

    def test_top_n_larger_than_eligible_count_returns_available_matches(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("only", 300, window_with_offset(0.1)),
            ]
        )

        result = self.search(top_n=10)

        self.assertEqual([match.window_id for match in result.matches], ["only"])

    def test_distinct_matches_keep_best_candidate_from_overlapping_ranges(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("best", 300, window_with_offset(0.1)),
                ("overlap", 301, window_with_offset(0.2)),
                ("separate", 400, window_with_offset(0.3)),
            ]
        )

        result = self.search(distinct_matches=True)

        self.assertEqual(
            [match.window_id for match in result.matches],
            ["best", "separate"],
        )
        self.assertEqual(result.overlapping_matches_skipped, 1)

    def test_distinct_greedy_selection_respects_distance_ranking(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("a-mid", 300, window_with_offset(0.2)),
                ("z-best", 301, window_with_offset(0.1)),
                ("far", 400, window_with_offset(0.3)),
            ]
        )

        result = self.search(distinct_matches=True)

        self.assertEqual(
            [match.window_id for match in result.matches],
            ["z-best", "far"],
        )
        self.assertEqual(result.overlapping_matches_skipped, 1)

    def test_distinct_ties_choose_window_id_deterministically(self):
        pattern = window_with_offset(0.25)
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("tie-z", 301, pattern),
                ("tie-a", 300, pattern),
            ]
        )

        result = self.search(distinct_matches=True)

        self.assertEqual([match.window_id for match in result.matches], ["tie-a"])
        self.assertEqual(result.overlapping_matches_skipped, 1)

    def test_top_n_limits_distinct_results_and_counts_skipped_overlaps(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("first", 300, window_with_offset(0.1)),
                ("overlap", 301, window_with_offset(0.2)),
                ("second", 400, window_with_offset(0.3)),
                ("third", 500, window_with_offset(0.4)),
            ]
        )

        result = self.search(top_n=2, distinct_matches=True)

        self.assertEqual([match.rank for match in result.matches], [1, 2])
        self.assertEqual(
            [match.window_id for match in result.matches],
            ["first", "second"],
        )
        self.assertEqual(result.overlapping_matches_skipped, 1)

    def test_zero_top_n_returns_no_distinct_matches(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("candidate", 300, window_with_offset(0.1)),
            ]
        )

        result = self.search(top_n=0, distinct_matches=True)

        self.assertEqual(result.matches, ())
        self.assertEqual(result.overlapping_matches_skipped, 0)

    def test_fewer_distinct_matches_than_top_n_returns_available(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("only", 300, window_with_offset(0.1)),
                ("overlap-a", 301, window_with_offset(0.2)),
                ("overlap-b", 302, window_with_offset(0.3)),
            ]
        )

        result = self.search(top_n=5, distinct_matches=True)

        self.assertEqual([match.window_id for match in result.matches], ["only"])
        self.assertEqual(result.overlapping_matches_skipped, 2)

    def test_unknown_window_id_fails_clearly(self):
        self.write_data([("known", 100, window_with_offset(0.0))])

        with self.assertRaisesRegex(ValueError, "unknown window_id: missing"):
            self.search("missing")

    def test_non_finite_candidate_fails_safely(self):
        invalid_candidate = window_with_offset(0.1)
        invalid_candidate[10][2] = float("inf")
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("candidate", 300, invalid_candidate),
            ]
        )

        with self.assertRaises(ValueError):
            self.search()

    def test_malformed_and_non_finite_query_fail_safely(self):
        for reason, invalid_window in (
            ("wrong candle count", window_with_offset(0.0)[:-1]),
            ("non-finite query", window_with_offset(0.0)),
        ):
            if reason == "non-finite query":
                invalid_window[0][0] = float("nan")
            with self.subTest(reason=reason):
                self.write_data(
                    [
                        ("query", 100, invalid_window),
                        ("candidate", 300, window_with_offset(0.1)),
                    ]
                )
                with self.assertRaises(ValueError):
                    self.search()

    def test_controlled_pattern_returns_expected_nearest_match_and_metadata(self):
        self.write_data(
            [
                ("query", 100, window_with_offset(0.0)),
                ("nearest", 300, window_with_offset(0.01)),
                ("farther", 400, window_with_offset(0.2)),
            ]
        )

        result = self.search()
        nearest = result.matches[0]

        self.assertEqual(nearest.window_id, "nearest")
        self.assertEqual(nearest.rank, 1)
        self.assertAlmostEqual(nearest.distance, 0.01)
        self.assertEqual(nearest.source_start_row, 300)
        self.assertEqual(nearest.source_end_row_exclusive, 360)
        self.assertEqual(nearest.start_timestamp_open, 300 * 14400)
        self.assertEqual(nearest.end_timestamp_close, 360 * 14400)
        self.assertFalse(hasattr(nearest, "normalized_ohlc"))


if __name__ == "__main__":
    unittest.main()
