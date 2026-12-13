from __future__ import annotations

import argparse
import csv
import hashlib
import io
import logging
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h.csv"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h_windows.csv"
)

FOUR_HOURS_SECONDS = 14400
DEFAULT_WINDOW_SIZE = 60
WINDOW_SIZE = DEFAULT_WINDOW_SIZE
STRIDE = 1
MANIFEST_SCHEMA_VERSION = "1"

CANONICAL_COLUMNS = [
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

IDENTITY = {
    "symbol": "BTCUSD",
    "base_asset": "BTC",
    "quote_asset": "USD",
    "market_type": "spot",
    "venue": "bitstamp",
    "provider": "bitstamp",
    "timeframe": "4h",
}

MANIFEST_COLUMNS = [
    "manifest_schema_version",
    "window_id",
    "source_dataset_path",
    "source_dataset_sha256",
    "symbol",
    "base_asset",
    "quote_asset",
    "market_type",
    "venue",
    "provider",
    "timeframe",
    "window_size",
    "stride",
    "source_start_row",
    "source_end_row_exclusive",
    "candle_count",
    "start_timestamp_open",
    "last_timestamp_open",
    "end_timestamp_close",
]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WindowGenerationError(ValueError):
    """Raised when the canonical input cannot safely produce a manifest."""


@dataclass(frozen=True)
class ParsedCandle:
    source_row: int
    timestamp_open: int
    timestamp_close: int
    invalid_reasons: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.invalid_reasons


@dataclass(frozen=True)
class GenerationSummary:
    windows_generated: int
    valid_runs_detected: int
    invalid_candles: int
    invalid_reasons: dict[str, int]
    source_dataset_sha256: str
    manifest_path: Path


def _validate_window_size(window_size: int) -> None:
    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size <= 0
    ):
        raise ValueError("window_size must be a positive integer")


def _parse_timestamp(value: str | None, field: str, source_row: int) -> int:
    if value is None:
        raise WindowGenerationError(
            f"Malformed {field} at source data row {source_row}: {value!r}"
        )
    try:
        return int(value)
    except ValueError as exc:
        raise WindowGenerationError(
            f"Malformed {field} at source data row {source_row}: {value!r}"
        ) from exc


def _utc_datetime(timestamp: int, source_row: int) -> str:
    try:
        return datetime.fromtimestamp(
            timestamp,
            tz=timezone.utc,
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError) as exc:
        raise WindowGenerationError(
            f"Out-of-range timestamp at source data row {source_row}: "
            f"{timestamp}"
        ) from exc


def _validate_candle(row: dict[str, str], source_row: int) -> ParsedCandle:
    timestamp_open = _parse_timestamp(
        row.get("timestamp_open"),
        "timestamp_open",
        source_row,
    )
    timestamp_close = _parse_timestamp(
        row.get("timestamp_close"),
        "timestamp_close",
        source_row,
    )

    invalid_reasons: list[str] = []
    if timestamp_open % FOUR_HOURS_SECONDS != 0:
        invalid_reasons.append("misaligned_timestamp")
    if timestamp_close != timestamp_open + FOUR_HOURS_SECONDS:
        invalid_reasons.append("invalid_timestamp_close")
    if row["datetime_utc"] != _utc_datetime(timestamp_open, source_row):
        invalid_reasons.append("invalid_datetime_utc")
    if row["is_complete"].strip().lower() != "true":
        invalid_reasons.append("incomplete_candle")

    try:
        open_price = Decimal(row["open"])
        high_price = Decimal(row["high"])
        low_price = Decimal(row["low"])
        close_price = Decimal(row["close"])
        volume = Decimal(row["volume_base"])
    except (InvalidOperation, TypeError, ValueError):
        invalid_reasons.append("invalid_numeric_value")
        return ParsedCandle(
            source_row,
            timestamp_open,
            timestamp_close,
            tuple(invalid_reasons),
        )

    values = (open_price, high_price, low_price, close_price, volume)
    if not all(value.is_finite() for value in values):
        invalid_reasons.append("non_finite_value")
    else:
        if any(
            price <= 0
            for price in (open_price, high_price, low_price, close_price)
        ):
            invalid_reasons.append("non_positive_price")
        if not (
            high_price >= open_price
            and high_price >= close_price
            and low_price <= open_price
            and low_price <= close_price
            and high_price >= low_price
        ):
            invalid_reasons.append("invalid_ohlc_relationship")
        if volume < 0:
            invalid_reasons.append("negative_volume")

    return ParsedCandle(
        source_row,
        timestamp_open,
        timestamp_close,
        tuple(invalid_reasons),
    )


def _read_candles(
    input_path: Path,
) -> tuple[list[ParsedCandle], str]:
    source_bytes = input_path.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    try:
        source_text = source_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise WindowGenerationError(
            f"Canonical input is not valid UTF-8: {input_path}"
        ) from exc

    try:
        reader = csv.DictReader(
            io.StringIO(source_text, newline=""),
            strict=True,
        )
        if reader.fieldnames != CANONICAL_COLUMNS:
            raise WindowGenerationError(
                "Canonical input columns or column order do not match "
                "the approved schema"
            )

        candles: list[ParsedCandle] = []
        previous_timestamp: int | None = None
        for source_row, row in enumerate(reader):
            if None in row or any(value is None for value in row.values()):
                raise WindowGenerationError(
                    f"Malformed CSV record at source data row {source_row}"
                )

            for field, expected in IDENTITY.items():
                if row[field] != expected:
                    raise WindowGenerationError(
                        f"Unexpected or mixed {field} at source data row "
                        f"{source_row}: {row[field]!r}"
                    )

            candle = _validate_candle(row, source_row)
            if previous_timestamp is not None:
                if candle.timestamp_open == previous_timestamp:
                    raise WindowGenerationError(
                        "Duplicate timestamp_open at source data row "
                        f"{source_row}: {candle.timestamp_open}"
                    )
                if candle.timestamp_open < previous_timestamp:
                    raise WindowGenerationError(
                        "Non-monotonic timestamp_open at source data row "
                        f"{source_row}: {candle.timestamp_open} follows "
                        f"{previous_timestamp}"
                    )
            previous_timestamp = candle.timestamp_open
            candles.append(candle)
    except csv.Error as exc:
        raise WindowGenerationError(
            f"Malformed canonical CSV: {input_path}"
        ) from exc

    return candles, source_sha256


def _valid_runs(
    candles: list[ParsedCandle],
) -> tuple[list[list[ParsedCandle]], Counter[str]]:
    runs: list[list[ParsedCandle]] = []
    current_run: list[ParsedCandle] = []
    invalid_reasons: Counter[str] = Counter()

    for candle in candles:
        if not candle.is_valid:
            invalid_reasons.update(candle.invalid_reasons)
            if current_run:
                runs.append(current_run)
                current_run = []
            continue

        if (
            current_run
            and candle.timestamp_open
            != current_run[-1].timestamp_open + FOUR_HOURS_SECONDS
        ):
            runs.append(current_run)
            current_run = []

        current_run.append(candle)

    if current_run:
        runs.append(current_run)

    return runs, invalid_reasons


def _source_relative_path(input_path: Path, project_root: Path) -> str:
    try:
        return input_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError as exc:
        raise WindowGenerationError(
            "Canonical input must be inside the project root so its "
            "manifest path is repository-relative"
        ) from exc


def _build_manifest_rows(
    runs: list[list[ParsedCandle]],
    source_path: str,
    source_sha256: str,
    window_size: int,
) -> list[dict[str, str | int]]:
    rows: list[dict[str, str | int]] = []

    for run in runs:
        for offset in range(max(0, len(run) - window_size + 1)):
            first = run[offset]
            last = run[offset + window_size - 1]
            row: dict[str, str | int] = {
                "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
                "window_id": (
                    f"{source_sha256}:4h:{window_size}:"
                    f"{first.timestamp_open}"
                ),
                "source_dataset_path": source_path,
                "source_dataset_sha256": source_sha256,
                **IDENTITY,
                "window_size": window_size,
                "stride": STRIDE,
                "source_start_row": first.source_row,
                "source_end_row_exclusive": first.source_row + window_size,
                "candle_count": window_size,
                "start_timestamp_open": first.timestamp_open,
                "last_timestamp_open": last.timestamp_open,
                "end_timestamp_close": last.timestamp_close,
            }
            rows.append(row)

    return rows


def _write_manifest_atomically(
    rows: list[dict[str, str | int]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as manifest_file:
            temporary_path = Path(manifest_file.name)
            writer = csv.DictWriter(
                manifest_file,
                fieldnames=MANIFEST_COLUMNS,
            )
            writer.writeheader()
            writer.writerows(rows)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())

        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def generate_manifest(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    window_size: int = DEFAULT_WINDOW_SIZE,
    project_root: Path = PROJECT_ROOT,
) -> GenerationSummary:
    """Generate an auditable manifest referencing valid canonical windows."""
    _validate_window_size(window_size)
    input_path = Path(input_path)
    output_path = Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise WindowGenerationError(
            "Manifest output must not overwrite the canonical input"
        )

    source_relative_path = _source_relative_path(input_path, project_root)
    candles, source_sha256 = _read_candles(input_path)
    runs, invalid_reasons = _valid_runs(candles)
    manifest_rows = _build_manifest_rows(
        runs,
        source_relative_path,
        source_sha256,
        window_size,
    )

    # Ensure the manifest checksum still identifies the source at publication.
    if hashlib.sha256(input_path.read_bytes()).hexdigest() != source_sha256:
        raise WindowGenerationError(
            "Canonical input changed during window generation"
        )

    _write_manifest_atomically(manifest_rows, output_path)
    invalid_candles = sum(not candle.is_valid for candle in candles)
    return GenerationSummary(
        windows_generated=len(manifest_rows),
        valid_runs_detected=len(runs),
        invalid_candles=invalid_candles,
        invalid_reasons=dict(sorted(invalid_reasons.items())),
        source_dataset_sha256=source_sha256,
        manifest_path=output_path,
    )


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "window size must be a positive integer"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "window size must be a positive integer"
        )
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a manifest of valid Bitstamp BTCUSD H4 windows."
    )
    parser.add_argument(
        "--window-size",
        type=_positive_integer,
        default=DEFAULT_WINDOW_SIZE,
        help=f"number of candles per window (default: {DEFAULT_WINDOW_SIZE})",
    )
    args = parser.parse_args(argv)

    try:
        summary = generate_manifest(window_size=args.window_size)
    except (OSError, WindowGenerationError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(f"CANONICAL INPUT: {INPUT_PATH}")
    print(f"SOURCE SHA256: {summary.source_dataset_sha256}")
    print(f"VALID CONTINUOUS RUNS: {summary.valid_runs_detected}")
    print(f"INVALID CANDLES: {summary.invalid_candles}")
    for reason, count in summary.invalid_reasons.items():
        logger.warning("%s: %s", reason, count)
    print(f"WINDOW SIZE: {args.window_size}")
    print(f"WINDOWS GENERATED: {summary.windows_generated}")
    print(f"MANIFEST: {summary.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
