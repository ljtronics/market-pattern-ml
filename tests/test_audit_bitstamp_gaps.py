import unittest
from datetime import datetime, timezone

from src.audit_bitstamp_gaps import (
    find_missing_candles,
    format_utc,
    summarize_gaps,
)


def timestamp(hours):
    return int(
        datetime(
            2024,
            1,
            1,
            tzinfo=timezone.utc,
        ).timestamp()
    ) + hours * 60 * 60


class TestBitstampGapAudit(unittest.TestCase):
    def test_single_missing_candle(self):
        records = find_missing_candles(
            [timestamp(0), timestamp(8)]
        )

        self.assertEqual(len(records), 1)
        self.assertEqual(
            records[0].missing_timestamp,
            timestamp(4),
        )
        self.assertEqual(records[0].previous_timestamp, timestamp(0))
        self.assertEqual(records[0].next_timestamp, timestamp(8))
        self.assertEqual(records[0].consecutive_missing, 1)

    def test_multiple_consecutive_missing_candles(self):
        records = find_missing_candles(
            [timestamp(0), timestamp(16)]
        )

        self.assertEqual(
            [record.missing_timestamp for record in records],
            [timestamp(4), timestamp(8), timestamp(12)],
        )
        self.assertTrue(
            all(record.previous_timestamp == timestamp(0) for record in records)
        )
        self.assertTrue(
            all(record.next_timestamp == timestamp(16) for record in records)
        )
        self.assertTrue(
            all(record.consecutive_missing == 3 for record in records)
        )

    def test_multiple_separate_gap_episodes(self):
        records = find_missing_candles(
            [
                timestamp(0),
                timestamp(8),
                timestamp(12),
                timestamp(24),
            ]
        )

        self.assertEqual(
            [
                (
                    record.missing_timestamp,
                    record.previous_timestamp,
                    record.next_timestamp,
                    record.consecutive_missing,
                )
                for record in records
            ],
            [
                (timestamp(4), timestamp(0), timestamp(8), 1),
                (timestamp(16), timestamp(12), timestamp(24), 2),
                (timestamp(20), timestamp(12), timestamp(24), 2),
            ],
        )
        summary = summarize_gaps(records)
        self.assertEqual(summary.total_gaps, 3)
        self.assertEqual(summary.number_of_gap_episodes, 2)
        self.assertEqual(summary.longest_consecutive_gap, 2)
        self.assertEqual(summary.first_gap, format_utc(timestamp(4)))
        self.assertEqual(summary.last_gap, format_utc(timestamp(20)))

    def test_no_gaps(self):
        records = find_missing_candles(
            [
                timestamp(0),
                timestamp(4),
                timestamp(8),
            ]
        )

        self.assertEqual(records, [])
        summary = summarize_gaps(records)
        self.assertEqual(summary.total_gaps, 0)
        self.assertEqual(summary.number_of_gap_episodes, 0)
        self.assertEqual(summary.longest_consecutive_gap, 0)
        self.assertEqual(summary.first_gap, "N/A")
        self.assertEqual(summary.last_gap, "N/A")


if __name__ == "__main__":
    unittest.main()
