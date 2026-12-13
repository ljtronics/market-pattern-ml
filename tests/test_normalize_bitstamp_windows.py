import csv
import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.download_bitstamp_history import FOUR_HOURS_SECONDS
from src.generate_bitstamp_windows import (
    CANONICAL_COLUMNS,
    DEFAULT_WINDOW_SIZE,
    generate_manifest,
)
from src.normalize_bitstamp_windows import (
    generate_normalized_windows,
    normalize_window,
)


def candle(timestamp, index=0, **overrides):
    row = {
        "timestamp_open": str(timestamp),
        "timestamp_close": str(timestamp + FOUR_HOURS_SECONDS),
        "datetime_utc": datetime.fromtimestamp(
            timestamp,
            tz=timezone.utc,
        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbol": "BTCUSD",
        "base_asset": "BTC",
        "quote_asset": "USD",
        "market_type": "spot",
        "venue": "bitstamp",
        "provider": "bitstamp",
        "timeframe": "4h",
        "is_complete": "True",
        "open": str(100 + index),
        "high": str(102 + index),
        "low": str(99 + index),
        "close": str(101 + index),
        "volume_base": "10",
    }
    row.update(overrides)
    return row


def write_canonical(path, candles):
    with path.open("w", newline="", encoding="utf-8") as source_file:
        writer = csv.DictWriter(source_file, fieldnames=CANONICAL_COLUMNS)
        writer.writeheader()
        writer.writerows(candles)


class TestNormalizeBitstampWindows(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.canonical_path = self.root / "data" / "canonical.csv"
        self.manifest_path = self.root / "data" / "windows.csv"
        self.output_path = self.root / "data" / "normalized.jsonl"
        self.canonical_path.parent.mkdir(parents=True)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def build_manifest(self, candles):
        write_canonical(self.canonical_path, candles)
        return generate_manifest(
            self.canonical_path,
            self.manifest_path,
            DEFAULT_WINDOW_SIZE,
            self.root,
        )

    def read_output(self):
        return [
            json.loads(line)
            for line in self.output_path.read_text(encoding="utf-8").splitlines()
        ]

    def test_first_candle_close_normalizes_to_one(self):
        result = normalize_window(
            [
                {"open": "90", "high": "110", "low": "80", "close": "100"},
                {"open": "100", "high": "120", "low": "95", "close": "115"},
            ]
        )

        self.assertEqual(result[0]["normalized_close"], 1.0)

    def test_all_ohlc_values_use_the_same_first_close_denominator(self):
        result = normalize_window(
            [
                {"open": "80", "high": "120", "low": "70", "close": "100"},
                {"open": "90", "high": "150", "low": "85", "close": "125"},
            ]
        )

        self.assertEqual(
            result,
            [
                {
                    "normalized_open": 0.8,
                    "normalized_high": 1.2,
                    "normalized_low": 0.7,
                    "normalized_close": 1.0,
                },
                {
                    "normalized_open": 0.9,
                    "normalized_high": 1.5,
                    "normalized_low": 0.85,
                    "normalized_close": 1.25,
                },
            ],
        )

    def test_equivalent_shapes_at_different_price_levels_match(self):
        shape = [
            {"open": "80", "high": "120", "low": "70", "close": "100"},
            {"open": "90", "high": "150", "low": "85", "close": "125"},
        ]
        scaled_shape = [
            {field: str(int(value) * 1000) for field, value in item.items()}
            for item in shape
        ]

        self.assertEqual(
            normalize_window(shape),
            normalize_window(scaled_shape),
        )

    def test_candle_ohlc_geometry_is_preserved(self):
        source = [
            {"open": "90", "high": "120", "low": "80", "close": "100"},
            {"open": "100", "high": "150", "low": "95", "close": "125"},
        ]
        normalized = normalize_window(source)

        for item in normalized:
            self.assertGreaterEqual(
                item["normalized_high"],
                item["normalized_open"],
            )
            self.assertGreaterEqual(
                item["normalized_high"],
                item["normalized_close"],
            )
            self.assertLessEqual(
                item["normalized_low"],
                item["normalized_open"],
            )
            self.assertLessEqual(
                item["normalized_low"],
                item["normalized_close"],
            )
            self.assertGreaterEqual(
                item["normalized_high"],
                item["normalized_low"],
            )

    def test_values_outside_window_do_not_affect_its_representation(self):
        candles = [
            candle(index * FOUR_HOURS_SECONDS, index)
            for index in range(DEFAULT_WINDOW_SIZE + 1)
        ]
        self.build_manifest(candles)
        generate_normalized_windows(
            self.canonical_path,
            self.manifest_path,
            self.output_path,
            self.root,
        )
        first_window_before = self.read_output()[0]["normalized_ohlc"]

        candles[-1]["open"] = "900000"
        candles[-1]["high"] = "900002"
        candles[-1]["low"] = "899999"
        candles[-1]["close"] = "900001"
        self.build_manifest(candles)
        generate_normalized_windows(
            self.canonical_path,
            self.manifest_path,
            self.output_path,
            self.root,
        )

        self.assertEqual(
            first_window_before,
            self.read_output()[0]["normalized_ohlc"],
        )

    def test_invalid_or_non_positive_reference_values_fail_safely(self):
        for value in ("0", "-1", "NaN", "Infinity", "-Infinity", "invalid"):
            with self.subTest(reference_close=value):
                with self.assertRaises(ValueError):
                    normalize_window(
                        [
                            {
                                "open": "10",
                                "high": "12",
                                "low": "8",
                                "close": value,
                            }
                        ]
                    )

    def test_non_finite_or_invalid_ohlc_values_fail_safely(self):
        for value in ("NaN", "Infinity", "invalid"):
            with self.subTest(open=value):
                with self.assertRaises(ValueError):
                    normalize_window(
                        [
                            {
                                "open": value,
                                "high": "12",
                                "low": "8",
                                "close": "10",
                            }
                        ]
                    )

    def test_output_is_deterministic_and_keeps_window_provenance(self):
        candles = [
            candle(index * FOUR_HOURS_SECONDS, index)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        self.build_manifest(candles)
        canonical_hash = hashlib.sha256(
            self.canonical_path.read_bytes()
        ).hexdigest()
        manifest_hash = hashlib.sha256(
            self.manifest_path.read_bytes()
        ).hexdigest()

        summary = generate_normalized_windows(
            self.canonical_path,
            self.manifest_path,
            self.output_path,
            self.root,
        )
        first_output = self.output_path.read_bytes()
        record = self.read_output()[0]
        generate_normalized_windows(
            self.canonical_path,
            self.manifest_path,
            self.output_path,
            self.root,
        )

        self.assertEqual(first_output, self.output_path.read_bytes())
        self.assertEqual(summary.windows_processed, 1)
        self.assertEqual(summary.candles_processed, DEFAULT_WINDOW_SIZE)
        self.assertEqual(record["window_id"].split(":")[-1], "0")
        self.assertEqual(
            record["source_dataset_sha256"],
            canonical_hash,
        )
        self.assertEqual(record["source_start_row"], 0)
        self.assertEqual(
            record["source_end_row_exclusive"],
            DEFAULT_WINDOW_SIZE,
        )
        self.assertEqual(len(record["normalized_ohlc"]), DEFAULT_WINDOW_SIZE)
        self.assertEqual(len(record["normalized_ohlc"][0]), 4)
        self.assertEqual(record["normalized_ohlc"][0][3], 1.0)
        self.assertEqual(
            hashlib.sha256(self.canonical_path.read_bytes()).hexdigest(),
            canonical_hash,
        )
        self.assertEqual(
            hashlib.sha256(self.manifest_path.read_bytes()).hexdigest(),
            manifest_hash,
        )


if __name__ == "__main__":
    unittest.main()
