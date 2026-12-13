import csv
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.download_bitstamp_history import (
    CSV_COLUMNS,
    FOUR_HOURS_SECONDS,
    canonical_rows,
    combine_chunks,
    duplicate_timestamps,
    filter_requested_range,
    latest_completed_boundary,
    remove_exact_duplicates,
    write_csv,
)


def candle(
    timestamp,
    open_price="100.00000001",
    high_price="200.00000002",
    low_price="50.00000003",
    close_price="150.00000004",
    volume="10.00000005",
):
    return {
        "timestamp": str(timestamp),
        "open": open_price,
        "high": high_price,
        "low": low_price,
        "close": close_price,
        "volume": volume,
    }


class TestBitstampHistoryDownloader(unittest.TestCase):

    def test_requested_range_filtering(self):
        candles = [
            candle(0),
            candle(FOUR_HOURS_SECONDS),
            candle(2 * FOUR_HOURS_SECONDS),
            candle(3 * FOUR_HOURS_SECONDS),
        ]

        filtered = filter_requested_range(
            candles,
            FOUR_HOURS_SECONDS,
            3 * FOUR_HOURS_SECONDS,
        )

        self.assertEqual(
            [int(item["timestamp"]) for item in filtered],
            [FOUR_HOURS_SECONDS, 2 * FOUR_HOURS_SECONDS],
        )

    def test_chunks_are_combined_chronologically(self):
        chunks = [
            [candle(2 * FOUR_HOURS_SECONDS)],
            [candle(0), candle(FOUR_HOURS_SECONDS)],
        ]

        combined = combine_chunks(chunks)

        self.assertEqual(
            [int(item["timestamp"]) for item in combined],
            [0, FOUR_HOURS_SECONDS, 2 * FOUR_HOURS_SECONDS],
        )

    def test_duplicate_detection_precedes_exact_deduplication(self):
        first = candle(FOUR_HOURS_SECONDS)
        identical = candle(FOUR_HOURS_SECONDS)
        conflicting = candle(FOUR_HOURS_SECONDS, close_price="151")
        candles = [first, identical, conflicting]

        self.assertEqual(
            duplicate_timestamps(candles),
            [FOUR_HOURS_SECONDS],
        )

        deduplicated = remove_exact_duplicates(candles)
        self.assertEqual(len(deduplicated), 2)
        self.assertEqual(
            duplicate_timestamps(deduplicated),
            [FOUR_HOURS_SECONDS],
        )

    def test_canonical_csv_schema_and_precision(self):
        row = canonical_rows([candle(FOUR_HOURS_SECONDS)])[0]

        self.assertEqual(
            CSV_COLUMNS,
            [
                "timestamp_open",
                "timestamp_close",
                "datetime_utc",
                "symbol",
                "base_asset",
                "quote_asset",
                "market_type",
                "venue",
                "provider",
                "timeframe",
                "is_complete",
                "open",
                "high",
                "low",
                "close",
                "volume_base",
            ],
        )
        self.assertEqual(list(row), CSV_COLUMNS)
        self.assertEqual(row["timestamp_open"], FOUR_HOURS_SECONDS)
        self.assertEqual(
            row["timestamp_close"],
            row["timestamp_open"] + FOUR_HOURS_SECONDS,
        )
        self.assertEqual(row["datetime_utc"], "1970-01-01T04:00:00Z")
        self.assertEqual(row["symbol"], "BTCUSD")
        self.assertEqual(row["base_asset"], "BTC")
        self.assertEqual(row["quote_asset"], "USD")
        self.assertEqual(row["market_type"], "spot")
        self.assertEqual(row["venue"], "bitstamp")
        self.assertEqual(row["provider"], "bitstamp")
        self.assertEqual(row["timeframe"], "4h")
        self.assertIs(row["is_complete"], True)
        self.assertEqual(row["open"], "100.00000001")
        self.assertEqual(row["volume_base"], "10.00000005")

    def test_zero_and_negative_prices_are_rejected(self):
        start = 0
        end = FOUR_HOURS_SECONDS
        cases = [
            candle(0, "0", "0", "0", "0"),
            candle(0, "-1", "-1", "-1", "-1"),
        ]

        with tempfile.TemporaryDirectory() as directory:
            for index, item in enumerate(cases):
                with self.subTest(open_price=item["open"]):
                    output_path = Path(directory) / f"prices-{index}.csv"
                    with self.assertRaises(ValueError):
                        write_csv(
                            [item],
                            output_path,
                            start_timestamp=start,
                            end_timestamp=end,
                        )
                    self.assertFalse(output_path.exists())

    def test_unsafe_integrity_findings_block_csv_writing(self):
        start = 0
        end = 2 * FOUR_HOURS_SECONDS
        complete = candle(0)
        unsafe_cases = [
            [candle(1)],
            [
                complete,
                candle(0, close_price="151"),
            ],
            [candle(0, high_price="99")],
            [candle(0, volume="-1")],
            [{**complete, "is_complete": False}],
        ]

        with tempfile.TemporaryDirectory() as directory:
            for index, items in enumerate(unsafe_cases):
                with self.subTest(index=index):
                    output_path = Path(directory) / f"unsafe-{index}.csv"
                    output_path.write_text("existing output", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        write_csv(
                            items,
                            output_path,
                            start_timestamp=start,
                            end_timestamp=end,
                        )
                    self.assertEqual(
                        output_path.read_text(encoding="utf-8"),
                        "existing output",
                    )

    def test_missing_candles_do_not_block_csv_writing(self):
        items = [candle(0), candle(2 * FOUR_HOURS_SECONDS)]
        end = 3 * FOUR_HOURS_SECONDS

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "gapped.csv"
            write_csv(
                items,
                output_path,
                start_timestamp=0,
                end_timestamp=end,
            )

            with output_path.open(newline="", encoding="utf-8") as csv_file:
                reader = csv.DictReader(csv_file)
                rows = list(reader)

        self.assertEqual(list(reader.fieldnames), CSV_COLUMNS)
        self.assertEqual(
            [int(row["timestamp_open"]) for row in rows],
            [0, 2 * FOUR_HOURS_SECONDS],
        )
        self.assertTrue(all(row["is_complete"] == "True" for row in rows))

    def test_latest_completed_four_hour_boundary(self):
        now = datetime(2024, 1, 1, 10, 37, tzinfo=timezone.utc)

        boundary = latest_completed_boundary(now)

        expected = int(
            datetime(2024, 1, 1, 8, tzinfo=timezone.utc).timestamp()
        )
        self.assertEqual(boundary, expected)
        self.assertEqual(boundary % FOUR_HOURS_SECONDS, 0)


if __name__ == "__main__":
    unittest.main()
