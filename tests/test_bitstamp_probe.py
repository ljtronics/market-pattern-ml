import unittest

from src.bitstamp_probe import (
    FOUR_HOURS_SECONDS,
    validate_data,
)


def candle(
    timestamp,
    open_price="100",
    high_price="200",
    low_price="50",
    close_price="150",
    volume="10",
):
    """
    Helper for constructing test candles.
    """

    return {
        "timestamp": timestamp,
        "open": open_price,
        "high": high_price,
        "low": low_price,
        "close": close_price,
        "volume": volume,
    }


class TestBitstampProbe(unittest.TestCase):

    def test_negative_volume(self):
        data = [
            candle(
                14400,
                volume="-10",
            )
        ]

        result = validate_data(
            data,
            14400,
            28800,
        )

        self.assertEqual(
            result["negative_volumes"],
            [14400],
        )

    def test_invalid_ohlc_relationship(self):
        data = [
            candle(
                14400,
                open_price="100",
                high_price="50",
                low_price="200",
                close_price="150",
            )
        ]

        result = validate_data(
            data,
            14400,
            28800,
        )

        self.assertEqual(
            result["invalid_ohlc"],
            [14400],
        )

    def test_duplicate_timestamps(self):
        data = [
            candle(14400),
            candle(14400),
        ]

        result = validate_data(
            data,
            14400,
            28800,
        )

        self.assertEqual(
            result["duplicate_timestamps"],
            [14400],
        )

    def test_missing_candles(self):
        start = 14400
        end = 43200

        # Expected timestamps:
        # 14400
        # 28800
        #
        # We intentionally provide only 14400.

        data = [
            candle(14400),
        ]

        result = validate_data(
            data,
            start,
            end,
            FOUR_HOURS_SECONDS,
        )

        self.assertEqual(
            result["missing_timestamps"],
            [28800],
        )

    def test_misaligned_timestamps(self):
        data = [
            candle(14399),
        ]

        result = validate_data(
            data,
            14400,
            28800,
        )

        self.assertEqual(
            result["misaligned_timestamps"],
            [14399],
        )

    def test_out_of_bounds_timestamp(self):
        data = [
            candle(0),
        ]

        result = validate_data(
            data,
            14400,
            28800,
        )

        self.assertEqual(
            result["out_of_bounds_timestamps"],
            [0],
        )

    def test_valid_two_candle_sequence(self):
        data = [
            candle(14400),
            candle(28800),
        ]

        result = validate_data(
            data,
            14400,
            43200,
        )

        self.assertEqual(
            result["negative_volumes"],
            [],
        )

        self.assertEqual(
            result["invalid_ohlc"],
            [],
        )

        self.assertEqual(
            result["duplicate_timestamps"],
            [],
        )

        self.assertEqual(
            result["missing_timestamps"],
            [],
        )

        self.assertEqual(
            result["misaligned_timestamps"],
            [],
        )

        self.assertEqual(
            result["out_of_bounds_timestamps"],
            [],
        )


if __name__ == "__main__":
    unittest.main()