from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from src.generate_bitstamp_windows import (
    CANONICAL_COLUMNS,
    DEFAULT_WINDOW_SIZE,
    FOUR_HOURS_SECONDS,
    MANIFEST_COLUMNS,
    PROJECT_ROOT,
)


CANONICAL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h.csv"
)
MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h_windows.csv"
)
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h_normalized_windows.jsonl"
)
REPRESENTATION_SCHEMA_VERSION = "1"
OHLC_FIELDS = ("open", "high", "low", "close")
NORMALIZED_FIELDS = tuple(f"normalized_{field}" for field in OHLC_FIELDS)


class NormalizationError(ValueError):
    """Raised when source windows cannot safely be normalized."""


@dataclass(frozen=True)
class NormalizationSummary:
    windows_processed: int
    candles_processed: int
    source_dataset_sha256: str
    output_path: Path


def normalize_window(
    candles: Sequence[Mapping[str, object]],
) -> list[dict[str, float]]:
    """Normalize one window's OHLC prices to its first candle close."""
    if not candles:
        raise ValueError("window must contain at least one candle")

    parsed: list[dict[str, Decimal]] = []
    for candle_index, candle in enumerate(candles):
        parsed_candle: dict[str, Decimal] = {}
        for field in OHLC_FIELDS:
            try:
                value = Decimal(str(candle[field]))
            except (KeyError, InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError(
                    f"invalid {field} value at candle {candle_index}"
                ) from exc
            if not value.is_finite() or value <= 0:
                raise ValueError(
                    f"{field} at candle {candle_index} must be finite "
                    "and greater than zero"
                )
            parsed_candle[field] = value
        if not (
            parsed_candle["high"] >= parsed_candle["open"]
            and parsed_candle["high"] >= parsed_candle["close"]
            and parsed_candle["low"] <= parsed_candle["open"]
            and parsed_candle["low"] <= parsed_candle["close"]
            and parsed_candle["high"] >= parsed_candle["low"]
        ):
            raise ValueError(
                f"invalid OHLC relationship at candle {candle_index}"
            )
        parsed.append(parsed_candle)

    reference_price = parsed[0]["close"]
    normalized: list[dict[str, float]] = []
    for candle_index, candle in enumerate(parsed):
        result: dict[str, float] = {}
        for field in OHLC_FIELDS:
            try:
                ratio = candle[field] / reference_price
                value = float(ratio)
            except (DecimalException, OverflowError) as exc:
                raise ValueError(
                    f"normalized {field} at candle {candle_index} "
                    "cannot be represented safely"
                ) from exc
            if not ratio.is_finite() or not math.isfinite(value):
                raise ValueError(
                    f"normalized {field} at candle {candle_index} "
                    "is not finite"
                )
            result[f"normalized_{field}"] = value
        normalized.append(result)
    return normalized


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path, expected_columns: list[str]) -> list[dict[str, str]]:
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as source_file:
            reader = csv.DictReader(source_file, strict=True)
            if reader.fieldnames != expected_columns:
                raise NormalizationError(
                    f"Unexpected columns or column order in {path}"
                )
            rows: list[dict[str, str]] = []
            for row_number, row in enumerate(reader):
                if None in row or any(value is None for value in row.values()):
                    raise NormalizationError(
                        f"Malformed CSV record {row_number} in {path}"
                    )
                rows.append(row)
            return rows
    except csv.Error as exc:
        raise NormalizationError(f"Malformed CSV file: {path}") from exc


def _manifest_integer(row: Mapping[str, str], field: str) -> int:
    try:
        return int(row[field])
    except (KeyError, ValueError) as exc:
        raise NormalizationError(
            f"Invalid {field} in manifest row"
        ) from exc


def _write_jsonl_atomically(
    records: Iterable[dict[str, object]],
    output_path: Path,
    validate_before_publish: Callable[[], None],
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
        ) as output_file:
            temporary_path = Path(output_file.name)
            for record in records:
                output_file.write(
                    json.dumps(
                        record,
                        ensure_ascii=True,
                        allow_nan=False,
                        separators=(",", ":"),
                    )
                )
                output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        validate_before_publish()
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def generate_normalized_windows(
    canonical_path: Path = CANONICAL_PATH,
    manifest_path: Path = MANIFEST_PATH,
    output_path: Path = OUTPUT_PATH,
    project_root: Path = PROJECT_ROOT,
) -> NormalizationSummary:
    """Write normalized OHLC for each manifest window as deterministic JSONL."""
    canonical_path = Path(canonical_path)
    manifest_path = Path(manifest_path)
    output_path = Path(output_path)
    resolved_output = output_path.resolve()
    if resolved_output in {
        canonical_path.resolve(),
        manifest_path.resolve(),
    }:
        raise NormalizationError(
            "Representation output must not overwrite an input file"
        )

    canonical_hash_before = _sha256(canonical_path)
    manifest_hash_before = _sha256(manifest_path)
    try:
        source_relative_path = canonical_path.resolve().relative_to(
            Path(project_root).resolve()
        ).as_posix()
    except ValueError as exc:
        raise NormalizationError(
            "Canonical input must be inside the project root"
        ) from exc
    canonical_rows = _read_csv(canonical_path, CANONICAL_COLUMNS)
    manifest_rows = _read_csv(manifest_path, MANIFEST_COLUMNS)
    if not manifest_rows:
        raise NormalizationError("Manifest contains no windows")

    expected_hash = manifest_rows[0]["source_dataset_sha256"]
    if canonical_hash_before != expected_hash:
        raise NormalizationError(
            "Canonical dataset checksum does not match the manifest"
        )

    seen_window_ids: set[str] = set()
    def normalized_records() -> Iterable[dict[str, object]]:
        for row_number, manifest_row in enumerate(manifest_rows):
            if (
                manifest_row["source_dataset_sha256"] != expected_hash
                or manifest_row["source_dataset_path"] != source_relative_path
            ):
                raise NormalizationError(
                    "Inconsistent source provenance in manifest row "
                    f"{row_number}"
                )

            start = _manifest_integer(manifest_row, "source_start_row")
            end = _manifest_integer(
                manifest_row,
                "source_end_row_exclusive",
            )
            window_size = _manifest_integer(manifest_row, "window_size")
            candle_count = _manifest_integer(manifest_row, "candle_count")
            window_id = manifest_row["window_id"]
            if window_id in seen_window_ids:
                raise NormalizationError(f"Duplicate window_id: {window_id}")
            seen_window_ids.add(window_id)

            if (
                window_size != DEFAULT_WINDOW_SIZE
                or candle_count != DEFAULT_WINDOW_SIZE
                or end - start != DEFAULT_WINDOW_SIZE
                or start < 0
                or end > len(canonical_rows)
            ):
                raise NormalizationError(
                    f"Invalid 60-candle source range in manifest row "
                    f"{row_number}"
                )

            source_window = canonical_rows[start:end]
            start_timestamp = int(source_window[0]["timestamp_open"])
            if (
                start_timestamp
                != _manifest_integer(manifest_row, "start_timestamp_open")
                or int(source_window[-1]["timestamp_open"])
                != _manifest_integer(manifest_row, "last_timestamp_open")
                or int(source_window[-1]["timestamp_close"])
                != _manifest_integer(manifest_row, "end_timestamp_close")
            ):
                raise NormalizationError(
                    f"Manifest timestamps do not match source rows at row "
                    f"{row_number}"
                )
            for previous, current in zip(source_window, source_window[1:]):
                if int(current["timestamp_open"]) != (
                    int(previous["timestamp_open"]) + FOUR_HOURS_SECONDS
                ):
                    raise NormalizationError(
                        f"Non-contiguous source window in manifest row "
                        f"{row_number}"
                    )

            expected_window_id = (
                f"{expected_hash}:4h:{DEFAULT_WINDOW_SIZE}:"
                f"{start_timestamp}"
            )
            if window_id != expected_window_id:
                raise NormalizationError(
                    f"Window ID does not match source rows in manifest row "
                    f"{row_number}"
                )

            yield {
                "representation_schema_version": REPRESENTATION_SCHEMA_VERSION,
                "window_id": window_id,
                "source_dataset_path": source_relative_path,
                "source_dataset_sha256": expected_hash,
                "source_start_row": start,
                "source_end_row_exclusive": end,
                "normalized_ohlc": [
                    [candle[field] for field in NORMALIZED_FIELDS]
                    for candle in normalize_window(source_window)
                ],
            }

    def validate_unchanged_inputs() -> None:
        if (
            _sha256(canonical_path) != canonical_hash_before
            or _sha256(manifest_path) != manifest_hash_before
        ):
            raise NormalizationError(
                "Canonical dataset or manifest changed during normalization"
            )

    _write_jsonl_atomically(
        normalized_records(),
        output_path,
        validate_unchanged_inputs,
    )
    return NormalizationSummary(
        windows_processed=len(seen_window_ids),
        candles_processed=len(seen_window_ids) * DEFAULT_WINDOW_SIZE,
        source_dataset_sha256=expected_hash,
        output_path=output_path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize OHLC for each manifest-referenced window."
    )
    parser.add_argument("--canonical", type=Path, default=CANONICAL_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)
    try:
        summary = generate_normalized_windows(
            args.canonical,
            args.manifest,
            args.output,
        )
    except (OSError, NormalizationError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(f"WINDOWS PROCESSED: {summary.windows_processed}")
    print(f"CANDLES PROCESSED: {summary.candles_processed}")
    print(f"SOURCE SHA256: {summary.source_dataset_sha256}")
    print(f"OUTPUT: {summary.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
