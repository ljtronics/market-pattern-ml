import csv
import hashlib
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.download_bitstamp_history import CSV_COLUMNS, FOUR_HOURS_SECONDS
from src.generate_bitstamp_windows import (
    CANONICAL_COLUMNS,
    DEFAULT_WINDOW_SIZE,
    MANIFEST_COLUMNS,
    generate_manifest,
)


def candle(timestamp, **overrides):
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
        "open": "100",
        "high": "200",
        "low": "50",
        "close": "150",
        "volume_base": "10",
    }
    row.update(overrides)
    return row


def write_source(path, candles, columns=CANONICAL_COLUMNS):
    with path.open("w", newline="", encoding="utf-8") as source_file:
        writer = csv.DictWriter(source_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {column: row.get(column, "") for column in columns}
            for row in candles
        )


class TestBitstampPatternWindows(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.input_path = self.root / "data" / "canonical.csv"
        self.output_path = self.root / "data" / "windows.csv"
        self.input_path.parent.mkdir(parents=True)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def generate(self, candles, window_size=DEFAULT_WINDOW_SIZE):
        write_source(self.input_path, candles)
        return generate_manifest(
            self.input_path,
            self.output_path,
            window_size,
            self.root,
        )

    def read_manifest(self):
        with self.output_path.open(
            newline="",
            encoding="utf-8",
        ) as manifest_file:
            reader = csv.DictReader(manifest_file)
            rows = list(reader)
            return reader.fieldnames, rows

    def test_canonical_schema_matches_week_one_schema_and_order(self):
        self.assertEqual(CANONICAL_COLUMNS, CSV_COLUMNS)

    def test_fewer_than_window_size_produces_header_only_manifest(self):
        summary = self.generate(
            [
                candle(index * FOUR_HOURS_SECONDS)
                for index in range(DEFAULT_WINDOW_SIZE - 1)
            ]
        )

        fieldnames, rows = self.read_manifest()
        self.assertEqual(summary.windows_generated, 0)
        self.assertEqual(summary.valid_runs_detected, 1)
        self.assertEqual(fieldnames, MANIFEST_COLUMNS)
        self.assertEqual(rows, [])

    def test_exact_window_size_produces_one_window(self):
        summary = self.generate(
            [
                candle(index * FOUR_HOURS_SECONDS)
                for index in range(DEFAULT_WINDOW_SIZE)
            ]
        )

        _, rows = self.read_manifest()
        self.assertEqual(summary.windows_generated, 1)
        self.assertEqual(rows[0]["candle_count"], str(DEFAULT_WINDOW_SIZE))
        self.assertEqual(rows[0]["source_start_row"], "0")
        self.assertEqual(
            rows[0]["source_end_row_exclusive"],
            str(DEFAULT_WINDOW_SIZE),
        )

    def test_window_size_plus_one_slides_by_one_candle(self):
        self.generate(
            [
                candle(index * FOUR_HOURS_SECONDS)
                for index in range(DEFAULT_WINDOW_SIZE + 1)
            ]
        )

        _, rows = self.read_manifest()
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            [row["source_start_row"] for row in rows],
            ["0", "1"],
        )
        self.assertEqual(
            [row["source_end_row_exclusive"] for row in rows],
            [str(DEFAULT_WINDOW_SIZE), str(DEFAULT_WINDOW_SIZE + 1)],
        )

    def test_configurable_size_and_default_size(self):
        candles = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE + 1)
        ]
        self.generate(candles, window_size=3)
        _, configurable_rows = self.read_manifest()
        self.assertEqual(len(configurable_rows), len(candles) - 2)
        self.assertEqual(configurable_rows[0]["window_size"], "3")

        self.generate(candles)
        _, default_rows = self.read_manifest()
        self.assertEqual(DEFAULT_WINDOW_SIZE, 60)
        self.assertEqual(len(default_rows), 2)

    def test_non_positive_and_non_integer_window_sizes_are_rejected(self):
        for invalid_size in (0, -1, 1.5, True):
            with self.subTest(window_size=invalid_size):
                with self.assertRaises(ValueError):
                    generate_manifest(
                        self.input_path,
                        self.output_path,
                        invalid_size,
                        self.root,
                    )

    def test_manifest_has_deterministic_identity_and_metadata(self):
        candles = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        source_bytes_path = self.input_path
        self.generate(candles)
        _, first_rows = self.read_manifest()
        self.generate(candles)
        _, second_rows = self.read_manifest()

        row = first_rows[0]
        source_hash = hashlib.sha256(source_bytes_path.read_bytes()).hexdigest()
        self.assertEqual(first_rows, second_rows)
        self.assertEqual(row["manifest_schema_version"], "1")
        self.assertEqual(row["source_dataset_path"], "data/canonical.csv")
        self.assertEqual(row["source_dataset_sha256"], source_hash)
        self.assertEqual(
            row["window_id"],
            f"{source_hash}:4h:{DEFAULT_WINDOW_SIZE}:0",
        )
        self.assertEqual(row["stride"], "1")
        self.assertEqual(row["timeframe"], "4h")
        self.assertEqual(row["symbol"], "BTCUSD")

    def test_manifest_is_chronologically_ordered(self):
        candles = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE + 4)
        ]
        self.generate(candles, window_size=3)

        _, rows = self.read_manifest()
        starts = [int(row["start_timestamp_open"]) for row in rows]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(
            starts,
            [index * FOUR_HOURS_SECONDS for index in range(len(starts))],
        )

    def test_manifest_bounds_and_exclusive_close_are_correct(self):
        candles = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        self.generate(candles)

        _, rows = self.read_manifest()
        row = rows[0]
        self.assertEqual(row["start_timestamp_open"], "0")
        self.assertEqual(
            row["last_timestamp_open"],
            str((DEFAULT_WINDOW_SIZE - 1) * FOUR_HOURS_SECONDS),
        )
        self.assertEqual(
            row["end_timestamp_close"],
            str(DEFAULT_WINDOW_SIZE * FOUR_HOURS_SECONDS),
        )
        self.assertEqual(
            int(row["end_timestamp_close"])
            - int(row["start_timestamp_open"]),
            DEFAULT_WINDOW_SIZE * FOUR_HOURS_SECONDS,
        )

    def test_single_and_multiple_gaps_split_valid_runs(self):
        first_run = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        second_start = (DEFAULT_WINDOW_SIZE + 1) * FOUR_HOURS_SECONDS
        second_run = [
            candle(second_start + index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        third_start = (2 * DEFAULT_WINDOW_SIZE + 3) * FOUR_HOURS_SECONDS
        third_run = [
            candle(third_start + index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]

        summary = self.generate(first_run + second_run + third_run)

        _, rows = self.read_manifest()
        self.assertEqual(summary.valid_runs_detected, 3)
        self.assertEqual(summary.windows_generated, 3)
        self.assertEqual(
            [int(row["start_timestamp_open"]) for row in rows],
            [0, second_start, third_start],
        )

    def test_no_window_crosses_gap_and_runs_on_both_sides_are_kept(self):
        first_run = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE + 2)
        ]
        second_start = (DEFAULT_WINDOW_SIZE + 3) * FOUR_HOURS_SECONDS
        second_run = [
            candle(second_start + index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE + 1)
        ]

        summary = self.generate(first_run + second_run)

        _, rows = self.read_manifest()
        self.assertEqual(summary.valid_runs_detected, 2)
        self.assertEqual(summary.windows_generated, 5)
        for row in rows:
            start = int(row["source_start_row"])
            end = int(row["source_end_row_exclusive"])
            self.assertFalse(start < len(first_run) < end)
        self.assertEqual(
            [row["source_start_row"] for row in rows],
            ["0", "1", "2", "62", "63"],
        )

    def test_invalid_rows_break_runs_without_bridging(self):
        invalid_cases = {
            "invalid_ohlc": {"high": "99"},
            "non_finite_price": {"open": "NaN"},
            "non_positive_price": {"open": "0"},
            "negative_volume": {"volume_base": "-1"},
            "incomplete": {"is_complete": "False"},
        }

        for case, overrides in invalid_cases.items():
            with self.subTest(case=case):
                rows = [
                    candle(index * FOUR_HOURS_SECONDS)
                    for index in range(121)
                ]
                rows[60].update(overrides)
                summary = self.generate(rows)

                _, manifest_rows = self.read_manifest()
                self.assertEqual(summary.valid_runs_detected, 2)
                self.assertEqual(summary.windows_generated, 2)
                self.assertEqual(
                    [row["source_start_row"] for row in manifest_rows],
                    ["0", "61"],
                )
                self.assertEqual(summary.invalid_candles, 1)

    def test_misaligned_timestamp_breaks_run(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(121)
        ]
        rows[60] = candle(60 * FOUR_HOURS_SECONDS + 1)

        summary = self.generate(rows)

        _, manifest_rows = self.read_manifest()
        self.assertEqual(summary.valid_runs_detected, 2)
        self.assertEqual(summary.windows_generated, 2)
        self.assertIn("misaligned_timestamp", summary.invalid_reasons)
        self.assertEqual(
            [row["source_start_row"] for row in manifest_rows],
            ["0", "61"],
        )

    def test_invalid_timestamp_close_and_datetime_break_runs(self):
        for field, value in (
            ("timestamp_close", str(60 * FOUR_HOURS_SECONDS)),
            ("datetime_utc", "wrong"),
        ):
            with self.subTest(field=field):
                rows = [
                    candle(index * FOUR_HOURS_SECONDS)
                    for index in range(121)
                ]
                rows[60][field] = value
                summary = self.generate(rows)

                _, manifest_rows = self.read_manifest()
                self.assertEqual(summary.valid_runs_detected, 2)
                self.assertEqual(summary.windows_generated, 2)
                self.assertEqual(
                    [row["source_start_row"] for row in manifest_rows],
                    ["0", "61"],
                )

    def test_duplicate_timestamps_fail_without_replacing_output(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        rows[10] = candle(9 * FOUR_HOURS_SECONDS)
        self.output_path.write_text("existing output", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Duplicate timestamp_open"):
            self.generate(rows)

        self.assertEqual(
            self.output_path.read_text(encoding="utf-8"),
            "existing output",
        )

    def test_non_monotonic_timestamps_fail_without_reordering(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        rows[10] = candle(8 * FOUR_HOURS_SECONDS)

        with self.assertRaisesRegex(ValueError, "Non-monotonic timestamp_open"):
            self.generate(rows)
        self.assertFalse(self.output_path.exists())

    def test_malformed_timestamps_fail_generation(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        rows[5]["timestamp_open"] = "not-a-timestamp"

        with self.assertRaisesRegex(ValueError, "Malformed timestamp_open"):
            self.generate(rows)
        self.assertFalse(self.output_path.exists())

    def test_malformed_csv_quoting_fails_without_replacing_output(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        write_source(self.input_path, rows)

        source_lines = self.input_path.read_text(encoding="utf-8").splitlines()
        source_lines[11] = source_lines[11].replace(
            ",100,200,50,150,10",
            ',"100"x,200,50,150,10',
            1,
        )
        self.input_path.write_text(
            "\n".join(source_lines) + "\n",
            encoding="utf-8",
        )
        self.output_path.write_text("existing manifest", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Malformed canonical CSV"):
            generate_manifest(
                self.input_path,
                self.output_path,
                DEFAULT_WINDOW_SIZE,
                self.root,
            )

        self.assertEqual(
            self.output_path.read_text(encoding="utf-8"),
            "existing manifest",
        )

    def test_missing_columns_fail_generation(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        write_source(
            self.input_path,
            rows,
            columns=[column for column in CANONICAL_COLUMNS if column != "close"],
        )

        with self.assertRaisesRegex(ValueError, "columns or column order"):
            generate_manifest(
                self.input_path,
                self.output_path,
                DEFAULT_WINDOW_SIZE,
                self.root,
            )
        self.assertFalse(self.output_path.exists())

    def test_mixed_provenance_fails_generation(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE)
        ]
        rows[5]["venue"] = "other"

        with self.assertRaisesRegex(ValueError, "Unexpected or mixed venue"):
            self.generate(rows)
        self.assertFalse(self.output_path.exists())

    def test_manifest_reconstructs_exact_rows_and_contains_no_ohlcv(self):
        rows = [
            candle(index * FOUR_HOURS_SECONDS)
            for index in range(DEFAULT_WINDOW_SIZE + 1)
        ]
        write_source(self.input_path, rows)
        input_hash_before = hashlib.sha256(self.input_path.read_bytes()).hexdigest()
        summary = generate_manifest(
            self.input_path,
            self.output_path,
            DEFAULT_WINDOW_SIZE,
            self.root,
        )

        fieldnames, manifest_rows = self.read_manifest()
        with self.input_path.open(
            newline="",
            encoding="utf-8",
        ) as source_file:
            source_rows = list(csv.DictReader(source_file))

        row = manifest_rows[0]
        start = int(row["source_start_row"])
        end = int(row["source_end_row_exclusive"])
        reconstructed = source_rows[start:end]
        self.assertEqual(len(reconstructed), DEFAULT_WINDOW_SIZE)
        self.assertEqual(
            [int(item["timestamp_open"]) for item in reconstructed],
            [
                int(reconstructed[0]["timestamp_open"])
                + index * FOUR_HOURS_SECONDS
                for index in range(DEFAULT_WINDOW_SIZE)
            ],
        )
        self.assertEqual(row["source_dataset_sha256"], input_hash_before)
        self.assertEqual(summary.source_dataset_sha256, input_hash_before)
        self.assertNotIn("open", fieldnames)
        self.assertNotIn("high", fieldnames)
        self.assertNotIn("low", fieldnames)
        self.assertNotIn("close", fieldnames)
        self.assertNotIn("volume_base", fieldnames)
        self.assertEqual(
            hashlib.sha256(self.input_path.read_bytes()).hexdigest(),
            input_hash_before,
        )

    def test_custom_source_outside_project_root_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "inside the project root"):
            generate_manifest(
                self.input_path,
                self.output_path,
                DEFAULT_WINDOW_SIZE,
                self.root / "different-root",
            )

    def test_manifest_output_cannot_overwrite_canonical_input(self):
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            generate_manifest(
                self.input_path,
                self.input_path,
                DEFAULT_WINDOW_SIZE,
                self.root,
            )


if __name__ == "__main__":
    unittest.main()
