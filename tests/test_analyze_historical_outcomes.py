import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.analyze_historical_outcomes import (
    analyze_match_outcomes,
    search_with_historical_outcomes,
)
from src.search_historical_patterns import (
    PatternMatch,
    PatternSearchResult,
)


FOUR_HOURS_SECONDS = 14400
CANONICAL_FIELDS = ["timestamp_open", "timestamp_close", "close"]


def make_match(
    rank=1,
    window_id="historical",
    start_row=2,
    end_row=62,
    distance=0.25,
):
    start_timestamp = 1_000_000 + (start_row * FOUR_HOURS_SECONDS)
    return PatternMatch(
        rank=rank,
        window_id=window_id,
        distance=distance,
        source_start_row=start_row,
        source_end_row_exclusive=end_row,
        start_timestamp_open=start_timestamp,
        end_timestamp_close=(
            1_000_000 + (end_row * FOUR_HOURS_SECONDS)
        ),
    )


class TestAnalyzeHistoricalOutcomes(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.dataset_path = Path(self.temporary_directory.name) / "candles.csv"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_candles(self, count=120, closes=None, omitted_rows=()):
        closes = closes or {}
        with self.dataset_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as dataset_file:
            writer = csv.DictWriter(dataset_file, fieldnames=CANONICAL_FIELDS)
            writer.writeheader()
            for row_index in range(count):
                if row_index in omitted_rows:
                    continue
                timestamp_open = 1_000_000 + (
                    row_index * FOUR_HOURS_SECONDS
                )
                writer.writerow(
                    {
                        "timestamp_open": timestamp_open,
                        "timestamp_close": timestamp_open
                        + FOUR_HOURS_SECONDS,
                        "close": closes.get(row_index, 100.0),
                    }
                )

    def outcome(self, match=None):
        result = analyze_match_outcomes(
            (match or make_match(),),
            self.dataset_path,
        )
        return result[0]

    def test_24_hour_return_uses_sixth_future_candle(self):
        self.write_candles(closes={61: 200.0, 67: 220.0, 68: 250.0})

        outcome = self.outcome()

        self.assertAlmostEqual(outcome.return_24h, 0.1)

    def test_3_day_return_uses_eighteenth_future_candle(self):
        self.write_candles(closes={61: 200.0, 79: 240.0, 80: 260.0})

        outcome = self.outcome()

        self.assertAlmostEqual(outcome.return_3d, 0.2)

    def test_7_day_return_uses_forty_second_future_candle(self):
        self.write_candles(closes={61: 200.0, 103: 180.0, 104: 150.0})

        outcome = self.outcome()

        self.assertAlmostEqual(outcome.return_7d, -0.1)

    def test_all_returns_use_matched_windows_final_close(self):
        self.write_candles(
            closes={2: 50.0, 61: 200.0, 67: 220.0, 79: 240.0, 103: 180.0}
        )

        outcome = self.outcome()

        self.assertEqual(outcome.matched_final_close, 200.0)
        self.assertAlmostEqual(outcome.return_24h, 0.1)
        self.assertAlmostEqual(outcome.return_3d, 0.2)
        self.assertAlmostEqual(outcome.return_7d, -0.1)

    def test_outcome_report_preserves_selected_match_order_and_ranks(self):
        first = make_match(rank=1, window_id="first", distance=0.1)
        second = make_match(
            rank=2,
            window_id="second",
            start_row=70,
            end_row=130,
            distance=0.2,
        )
        self.write_candles(count=180, closes={61: 500.0, 129: 1.0})

        outcomes = analyze_match_outcomes((first, second), self.dataset_path)

        self.assertEqual(
            [(item.rank, item.window_id, item.distance) for item in outcomes],
            [(1, "first", 0.1), (2, "second", 0.2)],
        )
        self.assertGreater(outcomes[1].return_24h, outcomes[0].return_24h)

    def test_search_is_completed_before_outcome_analysis(self):
        selected = PatternSearchResult(
            matches=(make_match(),),
            overlapping_candidates_excluded=7,
            overlapping_matches_skipped=3,
        )
        calls = []

        def fake_search(*args, **kwargs):
            calls.append("search")
            return selected

        def fake_analyze(matches, canonical_path):
            calls.append("analyze")
            self.assertIs(matches, selected.matches)
            return ()

        with (
            patch(
                "src.analyze_historical_outcomes.search_historical_patterns",
                side_effect=fake_search,
            ),
            patch(
                "src.analyze_historical_outcomes.analyze_match_outcomes",
                side_effect=fake_analyze,
            ),
        ):
            result = search_with_historical_outcomes(
                "query",
                canonical_dataset_path=self.dataset_path,
            )

        self.assertEqual(calls, ["search", "analyze"])
        self.assertIs(result.search_result, selected)
        self.assertEqual(result.search_result.matches, selected.matches)

    def test_changing_future_closes_does_not_change_selected_matches(self):
        manifest_path = Path(self.temporary_directory.name) / "manifest.csv"
        normalized_path = Path(self.temporary_directory.name) / "windows.jsonl"
        entries = [
            ("query", 200, 1.0),
            ("match-a", 0, 1.01),
            ("match-b", 70, 1.02),
        ]
        with manifest_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            fields = [
                "window_id",
                "source_start_row",
                "source_end_row_exclusive",
                "start_timestamp_open",
                "end_timestamp_close",
            ]
            writer = csv.DictWriter(manifest_file, fieldnames=fields)
            writer.writeheader()
            for window_id, start, _ in entries:
                end = start + 60
                writer.writerow(
                    {
                        "window_id": window_id,
                        "source_start_row": start,
                        "source_end_row_exclusive": end,
                        "start_timestamp_open": (
                            1_000_000 + start * FOUR_HOURS_SECONDS
                        ),
                        "end_timestamp_close": (
                            1_000_000 + end * FOUR_HOURS_SECONDS
                        ),
                    }
                )
        with normalized_path.open("w", encoding="utf-8") as dataset_file:
            for window_id, start, value in entries:
                dataset_file.write(
                    json.dumps(
                        {
                            "window_id": window_id,
                            "source_start_row": start,
                            "source_end_row_exclusive": start + 60,
                            "normalized_ohlc": [
                                [value, value, value, value] for _ in range(60)
                            ],
                        }
                    )
                    + "\n"
                )

        self.write_candles(count=302, closes={59: 100.0, 65: 200.0})
        first_result = search_with_historical_outcomes(
            "query",
            dataset_path=normalized_path,
            manifest_path=manifest_path,
            canonical_dataset_path=self.dataset_path,
            top_n=2,
            distinct_matches=True,
        )
        self.write_candles(
            count=302,
            closes={59: 100.0, 65: 50.0, 129: 100.0, 135: 900.0},
        )
        second_result = search_with_historical_outcomes(
            "query",
            dataset_path=normalized_path,
            manifest_path=manifest_path,
            canonical_dataset_path=self.dataset_path,
            top_n=2,
            distinct_matches=True,
        )

        self.assertEqual(
            first_result.search_result.matches,
            second_result.search_result.matches,
        )
        self.assertNotEqual(
            first_result.outcomes,
            second_result.outcomes,
        )

    def test_gap_makes_only_horizons_crossing_it_unavailable(self):
        gap_row = 70
        closes = {61: 200.0, 67: 220.0, 79: 240.0, 103: 180.0}
        self.write_candles(
            closes=closes,
        )
        with self.dataset_path.open(newline="", encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        rows[gap_row]["timestamp_open"] = str(
            int(rows[gap_row]["timestamp_open"]) + FOUR_HOURS_SECONDS
        )
        rows[gap_row]["timestamp_close"] = str(
            int(rows[gap_row]["timestamp_close"]) + FOUR_HOURS_SECONDS
        )
        with self.dataset_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as dataset_file:
            writer = csv.DictWriter(dataset_file, fieldnames=CANONICAL_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

        outcome = self.outcome()

        self.assertAlmostEqual(outcome.return_24h, 0.1)
        self.assertIsNone(outcome.return_3d)
        self.assertIsNone(outcome.return_7d)

    def test_insufficient_end_of_dataset_marks_only_unavailable_horizons(self):
        self.write_candles(count=71, closes={61: 200.0, 67: 220.0})

        outcome = self.outcome()

        self.assertAlmostEqual(outcome.return_24h, 0.1)
        self.assertIsNone(outcome.return_3d)
        self.assertIsNone(outcome.return_7d)

    def test_missing_candle_is_not_skipped_to_reach_future_offset(self):
        self.write_candles(
            count=120,
            closes={61: 200.0, 67: 220.0},
            omitted_rows={62},
        )

        outcome = self.outcome()

        self.assertIsNone(outcome.return_24h)
        self.assertIsNone(outcome.return_3d)
        self.assertIsNone(outcome.return_7d)


if __name__ == "__main__":
    unittest.main()
