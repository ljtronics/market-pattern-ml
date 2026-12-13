import json
import math
import unittest
from pathlib import Path

from src.normalize_bitstamp_windows import OHLC_FIELDS, normalize_window
from src.pattern_similarity import WINDOW_SIZE, euclidean_distance


NORMALIZED_DATASET = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h_normalized_windows.jsonl"
)


def repeated_window(candle):
    return [list(candle) for _ in range(WINDOW_SIZE)]


class TestPatternSimilarity(unittest.TestCase):
    def test_identical_patterns_have_zero_distance(self):
        window = repeated_window((1.0, 1.1, 0.9, 1.0))

        self.assertEqual(euclidean_distance(window, window), 0.0)

    def test_distance_is_symmetric(self):
        window_a = repeated_window((1.0, 1.1, 0.9, 1.0))
        window_b = repeated_window((1.01, 1.12, 0.88, 1.02))

        self.assertEqual(
            euclidean_distance(window_a, window_b),
            euclidean_distance(window_b, window_a),
        )

    def test_distance_uses_every_candle_and_ohlc_coordinate(self):
        window_a = [
            [float(candle_index * 4 + field_index) for field_index in range(4)]
            for candle_index in range(WINDOW_SIZE)
        ]
        window_b = [[value + 1.0 for value in candle] for candle in window_a]
        window_b[0][0] += 1.0
        window_b[17][2] += 2.0
        window_b[59][3] += 3.0

        # 237 coordinates differ by 1; the selected coordinates differ by 2, 3, and 4.
        self.assertAlmostEqual(
            euclidean_distance(window_a, window_b),
            math.sqrt(237 + 2**2 + 3**2 + 4**2),
        )

    def test_similar_pattern_is_closer_than_a_different_pattern(self):
        reference = repeated_window((1.0, 1.1, 0.9, 1.0))
        similar = repeated_window((1.01, 1.11, 0.91, 1.01))
        different = repeated_window((1.5, 1.6, 1.4, 1.5))

        self.assertLess(
            euclidean_distance(reference, similar),
            euclidean_distance(reference, different),
        )

    def test_price_scaled_windows_have_zero_distance_after_normalization(self):
        source = [
            {
                "open": str(100 + index),
                "high": str(103 + index),
                "low": str(98 + index),
                "close": str(101 + index),
            }
            for index in range(WINDOW_SIZE)
        ]
        scaled_source = [
            {field: str(int(value) * 1000) for field, value in candle.items()}
            for candle in source
        ]

        def normalized_values(candles):
            return [
                [candle[f"normalized_{field}"] for field in OHLC_FIELDS]
                for candle in normalize_window(candles)
            ]

        normalized = normalized_values(source)
        normalized_at_other_price = normalized_values(scaled_source)
        self.assertEqual(
            euclidean_distance(normalized, normalized_at_other_price),
            0.0,
        )

    def test_incorrect_window_or_candle_sizes_fail_safely(self):
        valid = repeated_window((1.0, 1.1, 0.9, 1.0))
        with self.assertRaises(ValueError):
            euclidean_distance(valid[:-1], valid[:-1])
        with self.assertRaises(ValueError):
            euclidean_distance(valid, valid[:-1])
        with self.assertRaises(ValueError):
            euclidean_distance(None, valid)

        malformed_candle = [list(candle) for candle in valid]
        malformed_candle[10] = [1.0, 1.1, 0.9]
        with self.assertRaises(ValueError):
            euclidean_distance(valid, malformed_candle)
        malformed_candle[10] = None
        with self.assertRaises(ValueError):
            euclidean_distance(valid, malformed_candle)

    def test_non_numeric_and_non_finite_values_fail_safely(self):
        for invalid_value in (float("nan"), float("inf"), float("-inf"), "1.0"):
            with self.subTest(value=invalid_value):
                window = repeated_window((1.0, 1.1, 0.9, 1.0))
                window[0][0] = invalid_value
                with self.assertRaises(ValueError):
                    euclidean_distance(window, repeated_window((1.0, 1.1, 0.9, 1.0)))

    def test_deterministic_results(self):
        window_a = repeated_window((1.0, 1.1, 0.9, 1.0))
        window_b = repeated_window((1.01, 1.12, 0.88, 1.02))

        first_result = euclidean_distance(window_a, window_b)
        self.assertEqual(first_result, euclidean_distance(window_a, window_b))

    def test_real_normalized_windows_have_finite_distance(self):
        with NORMALIZED_DATASET.open(encoding="utf-8") as dataset:
            first = json.loads(next(dataset))["normalized_ohlc"]
            second = json.loads(next(dataset))["normalized_ohlc"]

        self.assertEqual(len(first), WINDOW_SIZE)
        self.assertEqual(len(second), WINDOW_SIZE)
        self.assertEqual(euclidean_distance(first, first), 0.0)
        distance = euclidean_distance(first, second)
        self.assertTrue(math.isfinite(distance))
        self.assertGreater(distance, 0.0)


if __name__ == "__main__":
    unittest.main()
