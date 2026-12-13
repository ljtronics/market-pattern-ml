import csv
import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import requests


BITSTAMP_URL = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
FOUR_HOURS_SECONDS = 14400
REQUEST_LIMIT = 1000
START_TIMESTAMP = int(
    datetime(2011, 9, 1, tzinfo=timezone.utc).timestamp()
)
CSV_COLUMNS = [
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
]
METADATA = {
    "symbol": "BTCUSD",
    "base_asset": "BTC",
    "quote_asset": "USD",
    "market_type": "spot",
    "venue": "bitstamp",
    "provider": "bitstamp",
    "timeframe": "4h",
}
OUTPUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h.csv"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def latest_completed_boundary(now=None):
    """Return the exclusive end timestamp at the latest completed 4h candle."""
    if now is None:
        now = datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    current_timestamp = int(now.timestamp())
    return (current_timestamp // FOUR_HOURS_SECONDS) * FOUR_HOURS_SECONDS


def filter_requested_range(candles, start_timestamp, end_timestamp):
    """Keep only candles whose open timestamps are in [start, end)."""
    return [
        candle
        for candle in candles
        if start_timestamp <= int(candle["timestamp"]) < end_timestamp
    ]


def fetch_ohlc_chunk(start_timestamp, end_timestamp):
    params = {
        "step": FOUR_HOURS_SECONDS,
        "limit": REQUEST_LIMIT,
        "start": start_timestamp,
        "end": end_timestamp,
        "exclude_current_candle": "true",
    }
    response = requests.get(BITSTAMP_URL, params=params, timeout=30)
    response.raise_for_status()
    candles = response.json().get("data", {}).get("ohlc", [])
    return filter_requested_range(candles, start_timestamp, end_timestamp)


def combine_chunks(chunks):
    """Combine candle chunks and sort them by open timestamp."""
    candles = [candle for chunk in chunks for candle in chunk]
    return sorted(candles, key=lambda candle: int(candle["timestamp"]))


def fetch_history(start_timestamp, end_timestamp, fetch_chunk=None):
    """Fetch bounded chunks chronologically, filtering each response."""
    if fetch_chunk is None:
        fetch_chunk = fetch_ohlc_chunk

    chunk_width = FOUR_HOURS_SECONDS * REQUEST_LIMIT
    chunks = []
    chunk_start = start_timestamp

    while chunk_start < end_timestamp:
        chunk_end = min(chunk_start + chunk_width, end_timestamp)
        response_candles = fetch_chunk(chunk_start, chunk_end)
        chunks.append(
            filter_requested_range(
                response_candles,
                chunk_start,
                chunk_end,
            )
        )
        chunk_start = chunk_end

    return combine_chunks(chunks)


def duplicate_timestamps(candles):
    seen = set()
    duplicates = set()

    for candle in candles:
        timestamp = int(candle["timestamp"])
        if timestamp in seen:
            duplicates.add(timestamp)
        seen.add(timestamp)

    return sorted(duplicates)


def remove_exact_duplicates(candles):
    """Remove repeated identical records, retaining conflicting duplicates."""
    unique = []
    seen = set()

    for candle in candles:
        key = tuple(sorted(candle.items()))
        if key not in seen:
            seen.add(key)
            unique.append(candle)

    return unique


def validate_complete_dataset(
    candles,
    start_timestamp,
    end_timestamp,
    step=FOUR_HOURS_SECONDS,
):
    timestamps = [int(candle["timestamp"]) for candle in candles]
    result = {
        "missing_timestamps": [],
        "misaligned_timestamps": [],
        "duplicate_timestamps": duplicate_timestamps(candles),
        "invalid_ohlc": [],
        "non_finite_values": [],
        "non_positive_prices": [],
        "negative_volumes": [],
        "incomplete_timestamps": [],
        "out_of_bounds_timestamps": [],
    }

    result["misaligned_timestamps"] = [
        timestamp for timestamp in timestamps if timestamp % step != 0
    ]
    result["out_of_bounds_timestamps"] = [
        timestamp
        for timestamp in timestamps
        if timestamp < start_timestamp or timestamp >= end_timestamp
    ]

    expected_timestamps = set(range(start_timestamp, end_timestamp, step))
    actual_timestamps = set(timestamps)
    result["missing_timestamps"] = sorted(expected_timestamps - actual_timestamps)

    for candle in candles:
        timestamp = int(candle["timestamp"])
        if (
            candle.get("is_complete", True) is not True
            or timestamp + step > end_timestamp
        ):
            result["incomplete_timestamps"].append(timestamp)
        try:
            open_price = Decimal(str(candle["open"]))
            high_price = Decimal(str(candle["high"]))
            low_price = Decimal(str(candle["low"]))
            close_price = Decimal(str(candle["close"]))
            volume = Decimal(str(candle["volume"]))
            values_are_finite = all(
                value.is_finite()
                for value in (
                    open_price,
                    high_price,
                    low_price,
                    close_price,
                    volume,
                )
            )
        except (InvalidOperation, TypeError, ValueError):
            result["non_finite_values"].append(timestamp)
            continue

        if not values_are_finite:
            result["non_finite_values"].append(timestamp)
            continue
        if any(
            price <= 0
            for price in (open_price, high_price, low_price, close_price)
        ):
            result["non_positive_prices"].append(timestamp)
        if not (
            high_price >= open_price
            and high_price >= close_price
            and low_price <= open_price
            and low_price <= close_price
            and high_price >= low_price
        ):
            result["invalid_ohlc"].append(timestamp)
        if volume < 0:
            result["negative_volumes"].append(timestamp)

    return result


def format_utc(timestamp):
    return datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc,
    ).strftime("%Y-%m-%d %H:%M:%S UTC")


def canonical_rows(candles):
    rows = []
    for candle in candles:
        timestamp = int(candle["timestamp"])
        row = {
            "timestamp_open": timestamp,
            "timestamp_close": timestamp + FOUR_HOURS_SECONDS,
            "datetime_utc": datetime.fromtimestamp(
                timestamp,
                tz=timezone.utc,
            ).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **METADATA,
            "is_complete": True,
            "open": candle["open"],
            "high": candle["high"],
            "low": candle["low"],
            "close": candle["close"],
            "volume_base": candle["volume"],
        }
        rows.append(row)
    return rows


def write_csv(
    candles,
    output_path=OUTPUT_PATH,
    start_timestamp=START_TIMESTAMP,
    end_timestamp=None,
):
    if end_timestamp is None:
        end_timestamp = latest_completed_boundary()
    candles = remove_exact_duplicates(candles)
    findings = validate_complete_dataset(
        candles,
        start_timestamp,
        end_timestamp,
    )
    blocking_findings = (
        "misaligned_timestamps",
        "duplicate_timestamps",
        "invalid_ohlc",
        "non_finite_values",
        "non_positive_prices",
        "negative_volumes",
        "incomplete_timestamps",
        "out_of_bounds_timestamps",
    )
    unsafe = {
        name: findings[name]
        for name in blocking_findings
        if findings[name]
    }
    if unsafe:
        raise ValueError(f"Refusing to write unsafe dataset: {unsafe}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(canonical_rows(candles))


def print_audit(candles, findings, detected_duplicates):
    timestamps = [int(candle["timestamp"]) for candle in candles]
    earliest = format_utc(timestamps[0]) if timestamps else "N/A"
    latest = format_utc(timestamps[-1]) if timestamps else "N/A"
    unresolved_duplicates = set(findings["duplicate_timestamps"])
    resolved_duplicate_count = len(
        set(detected_duplicates) - unresolved_duplicates
    )
    duplicate_count = len(set(detected_duplicates) | unresolved_duplicates)

    print(f"TOTAL CANDLES: {len(candles)}")
    print(f"EARLIEST: {earliest}")
    print(f"LATEST: {latest}")
    print(
        f"DUPLICATES: {duplicate_count} "
        f"(exact duplicates removed: {resolved_duplicate_count}; "
        f"remaining: {len(unresolved_duplicates)})"
    )
    print(f"MISSING: {len(findings['missing_timestamps'])}")
    if findings["missing_timestamps"]:
        sample = findings["missing_timestamps"][:5]
        print(
            "MISSING SAMPLE: "
            + ", ".join(format_utc(timestamp) for timestamp in sample)
        )
    print(f"MISALIGNED: {len(findings['misaligned_timestamps'])}")
    print(f"INVALID OHLC: {len(findings['invalid_ohlc'])}")
    print(f"NON-FINITE VALUES: {len(findings['non_finite_values'])}")
    print(f"NON-POSITIVE PRICES: {len(findings['non_positive_prices'])}")
    print(f"NEGATIVE VOLUME: {len(findings['negative_volumes'])}")
    print(f"INCOMPLETE: {len(findings['incomplete_timestamps'])}")
    print(f"OUT OF BOUNDS: {len(findings['out_of_bounds_timestamps'])}")


def main():
    end_timestamp = latest_completed_boundary()
    candles = fetch_history(START_TIMESTAMP, end_timestamp)

    # Capture duplicates before removing exact repeated records.
    detected_duplicates = duplicate_timestamps(candles)
    candles = remove_exact_duplicates(candles)
    findings = validate_complete_dataset(
        candles,
        START_TIMESTAMP,
        end_timestamp,
    )

    print_audit(candles, findings, detected_duplicates)
    write_csv(
        candles,
        start_timestamp=START_TIMESTAMP,
        end_timestamp=end_timestamp,
    )


if __name__ == "__main__":
    main()
