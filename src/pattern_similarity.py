from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Real


WINDOW_SIZE = 60
OHLC_FIELD_COUNT = 4


def _flatten_window(window: Sequence[Sequence[Real]]) -> list[float]:
    if (
        not isinstance(window, Sequence)
        or isinstance(window, (str, bytes))
        or len(window) != WINDOW_SIZE
    ):
        raise ValueError(f"window must contain exactly {WINDOW_SIZE} candles")

    flattened: list[float] = []
    for candle_index, candle in enumerate(window):
        if (
            not isinstance(candle, Sequence)
            or isinstance(candle, (str, bytes))
            or len(candle) != OHLC_FIELD_COUNT
        ):
            raise ValueError(
                f"candle {candle_index} must contain exactly "
                f"{OHLC_FIELD_COUNT} OHLC values"
            )
        for value in candle:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError("window values must be real numbers")
            try:
                numeric_value = float(value)
            except OverflowError as exc:
                raise ValueError("window values must be finite") from exc
            if not math.isfinite(numeric_value):
                raise ValueError("window values must be finite")
            flattened.append(numeric_value)
    return flattened


def euclidean_distance(
    window_a: Sequence[Sequence[Real]],
    window_b: Sequence[Sequence[Real]],
) -> float:
    """Return Euclidean distance between two normalized 60-candle OHLC windows."""
    vector_a = _flatten_window(window_a)
    vector_b = _flatten_window(window_b)
    distance = math.hypot(
        *(value_a - value_b for value_a, value_b in zip(vector_a, vector_b))
    )
    if not math.isfinite(distance):
        raise ValueError("distance is not finite for these window values")
    return distance
