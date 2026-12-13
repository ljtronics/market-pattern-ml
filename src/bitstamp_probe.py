import logging
import time
from datetime import datetime, timezone

import requests


# Bitstamp BTC/USD 4-hour configuration
BITSTAMP_URL = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
FOUR_HOURS_SECONDS = 14400

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def fetch_ohlc_data(start_timestamp, end_timestamp):
    """
    Fetch Bitstamp BTC/USD 4-hour OHLC data for a requested period.
    """

    params = {
        "step": FOUR_HOURS_SECONDS,
        "limit": 1000,
        "start": start_timestamp,
        "end": end_timestamp,
        "exclude_current_candle": "true",
    }

    response = requests.get(
        BITSTAMP_URL,
        params=params,
        timeout=30,
    )

    if not response.ok:
        print("HTTP STATUS:", response.status_code)
        print("RESPONSE BODY:", response.text)
        print("REQUEST URL:", response.url)
        response.raise_for_status()

    payload = response.json()

    data = payload.get("data", {}).get("ohlc", [])

    filtered_data = []

    for candle in data:
        timestamp = int(candle["timestamp"])

        if start_timestamp <= timestamp < end_timestamp:
            filtered_data.append(candle)

    return filtered_data


def validate_data(
    data,
    start_timestamp,
    end_timestamp,
    step=FOUR_HOURS_SECONDS,
):
    """
    Validate returned OHLC candles.

    Returns a dictionary containing all validation findings.
    """

    timestamps = []

    result = {
        "negative_volumes": [],
        "invalid_ohlc": [],
        "duplicate_timestamps": [],
        "missing_timestamps": [],
        "misaligned_timestamps": [],
        "out_of_bounds_timestamps": [],
    }

    for candle in data:
        timestamp = int(candle["timestamp"])

        open_price = float(candle["open"])
        high_price = float(candle["high"])
        low_price = float(candle["low"])
        close_price = float(candle["close"])
        volume = float(candle["volume"])

        timestamps.append(timestamp)

        # Negative volume
        if volume < 0:
            result["negative_volumes"].append(timestamp)
            logger.info(
                "Negative volume detected: %s",
                volume,
            )

        # OHLC relationships
        valid_ohlc = (
            high_price >= open_price
            and high_price >= close_price
            and low_price <= open_price
            and low_price <= close_price
            and high_price >= low_price
        )

        if not valid_ohlc:
            result["invalid_ohlc"].append(timestamp)
            logger.info(
                "Invalid OHLC relationship for candle: %s",
                candle,
            )

    # Duplicate timestamps
    seen = set()
    duplicates = set()

    for timestamp in timestamps:
        if timestamp in seen:
            duplicates.add(timestamp)
        seen.add(timestamp)

    result["duplicate_timestamps"] = sorted(duplicates)

    if duplicates:
        logger.info(
            "Duplicate timestamps detected: %s",
            sorted(duplicates),
        )

    # Timestamp alignment
    misaligned = [
        timestamp
        for timestamp in timestamps
        if timestamp % step != 0
    ]

    result["misaligned_timestamps"] = misaligned

    if misaligned:
        logger.info(
            "Misaligned timestamps detected: %s",
            misaligned,
        )

    # Requested-period validation
    out_of_bounds = [
        timestamp
        for timestamp in timestamps
        if timestamp < start_timestamp
        or timestamp >= end_timestamp
    ]

    result["out_of_bounds_timestamps"] = out_of_bounds

    if out_of_bounds:
        logger.info(
            "Timestamps out of requested period: %s",
            out_of_bounds,
        )

    # Missing candles
    expected_timestamps = list(
        range(
            start_timestamp,
            end_timestamp,
            step,
        )
    )

    timestamp_set = set(timestamps)

    missing = [
        timestamp
        for timestamp in expected_timestamps
        if timestamp not in timestamp_set
    ]

    result["missing_timestamps"] = missing

    if missing:
        logger.info(
            "Missing candles detected: %s",
            missing,
        )

    return result


def format_utc(timestamp):
    """
    Convert Unix timestamp to readable UTC.
    """

    return datetime.fromtimestamp(
        timestamp,
        tz=timezone.utc,
    ).strftime("%Y-%m-%d %H:%M:%S UTC")


def utc_timestamp(year, month, day):
    return int(
        datetime(
            year,
            month,
            day,
            tzinfo=timezone.utc,
        ).timestamp()
    )


def probe_period(year, month, day, days=7):
    start = utc_timestamp(year, month, day)
    end = start + (days * 86400)

    print()
    print("=" * 60)
    print(f"REQUESTED: {year:04d}-{month:02d}-{day:02d}")
    print(f"START: {format_utc(start)}")
    print(f"END:   {format_utc(end)}")

    try:
        data = fetch_ohlc_data(start, end)
    except Exception as exc:
        print(f"API ERROR: {exc}")
        return False

    print(f"CANDLES RETURNED: {len(data)}")

    if not data:
        print("REQUEST PERIOD MATCHED: NO")
        print("RESULT: NOT VERIFIED")
        return False

    timestamps = sorted(int(c["timestamp"]) for c in data)

    print(f"EARLIEST RETURNED: {format_utc(timestamps[0])}")
    print(f"LATEST RETURNED:   {format_utc(timestamps[-1])}")

    period_matched = all(
        start <= timestamp < end
        for timestamp in timestamps
    )

    print(
        "REQUEST PERIOD MATCHED:",
        "YES" if period_matched else "NO",
    )

    validation = validate_data(
        data,
        start,
        end,
    )

    print(
        f"MISALIGNED: {len(validation['misaligned_timestamps'])}"
    )
    print(
        f"MISSING: {len(validation['missing_timestamps'])}"
    )
    print(
        f"DUPLICATES: {len(validation['duplicate_timestamps'])}"
    )
    print(
        f"INVALID OHLC: {len(validation['invalid_ohlc'])}"
    )
    print(
        f"NEGATIVE VOLUME: {len(validation['negative_volumes'])}"
    )
    print(
        f"OUT OF BOUNDS: {len(validation['out_of_bounds_timestamps'])}"
    )

    verified = (
        period_matched
        and len(data) > 0
        and not validation["misaligned_timestamps"]
        and not validation["duplicate_timestamps"]
        and not validation["invalid_ohlc"]
        and not validation["negative_volumes"]
        and not validation["out_of_bounds_timestamps"]
    )

    print(
        "RESULT:",
        "VERIFIED" if verified else "NOT VERIFIED",
    )

    return verified


if __name__ == "__main__":
    periods = [
        (2011, 7, 1),
        (2011, 7, 15),
        (2011, 8, 1),
        (2011, 8, 15),
        (2011, 9, 1),
    ]

    for year, month, day in periods:
        probe_period(year, month, day)