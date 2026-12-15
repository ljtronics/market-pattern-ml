from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any

from src.generate_bitstamp_windows import (
    DEFAULT_WINDOW_SIZE,
    OUTPUT_PATH as MANIFEST_PATH,
    PROJECT_ROOT,
)
from src.normalize_bitstamp_windows import (
    OUTPUT_PATH as NORMALIZED_DATASET_PATH,
)


N_CLUSTERS = 8
ASSIGNMENT_SEED = 42
DEFAULT_ASSIGNMENTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "kmeans_k8_stability"
    / "assignments_seed_42.csv"
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "cluster_characterization"
)
REPORT_FILENAME = "cluster_characterization.json"
_ASSIGNMENT_FIELDS = {
    "window_id",
    "cluster",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
}
_MANIFEST_FIELDS = {
    "window_id",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
    "start_timestamp_open",
}


@dataclass
class _ClusterMetrics:
    window_changes: list[float] = field(default_factory=list)
    intrawindow_ranges: list[float] = field(default_factory=list)
    mean_body_sizes: list[float] = field(default_factory=list)
    years: Counter[int] = field(default_factory=Counter)


class CharacterizationError(ValueError):
    """Raised when clustering or normalized-window inputs are inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number {value}")


def _read_csv(path: Path, required_fields: set[str]) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if (
                reader.fieldnames is None
                or not required_fields.issubset(reader.fieldnames)
            ):
                raise CharacterizationError(
                    f"CSV is missing required columns: {path}"
                )
            rows = []
            for row_number, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    raise CharacterizationError(
                        f"Malformed CSV record at row {row_number}: {path}"
                    )
                rows.append(row)
            return rows
    except csv.Error as exc:
        raise CharacterizationError(f"Malformed CSV file: {path}") from exc


def _read_assignments(path: Path) -> dict[str, dict[str, Any]]:
    assignments: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(_read_csv(path, _ASSIGNMENT_FIELDS), 2):
        window_id = row["window_id"]
        if not window_id or window_id in assignments:
            raise CharacterizationError(
                f"Missing or duplicate assigned window_id at row {row_number}"
            )
        try:
            cluster = int(row["cluster"])
            start = int(row["source_start_row"])
            end = int(row["source_end_row_exclusive"])
        except ValueError as exc:
            raise CharacterizationError(
                f"Invalid assignment values at row {row_number}"
            ) from exc
        if not 0 <= cluster < N_CLUSTERS:
            raise CharacterizationError(
                f"Invalid cluster label at assignment row {row_number}"
            )
        if start < 0 or end - start != DEFAULT_WINDOW_SIZE:
            raise CharacterizationError(
                f"Invalid source range at assignment row {row_number}"
            )
        assignments[window_id] = {
            "cluster": cluster,
            "source_dataset_path": row["source_dataset_path"],
            "source_dataset_sha256": row["source_dataset_sha256"],
            "source_start_row": start,
            "source_end_row_exclusive": end,
        }
    if not assignments:
        raise CharacterizationError("Assignment file contains no windows")
    return assignments


def _read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(_read_csv(path, _MANIFEST_FIELDS), 2):
        window_id = row["window_id"]
        if not window_id or window_id in manifest:
            raise CharacterizationError(
                f"Missing or duplicate manifest window_id at row {row_number}"
            )
        try:
            start = int(row["source_start_row"])
            end = int(row["source_end_row_exclusive"])
            timestamp = int(row["start_timestamp_open"])
        except ValueError as exc:
            raise CharacterizationError(
                f"Invalid manifest values at row {row_number}"
            ) from exc
        if start < 0 or end - start != DEFAULT_WINDOW_SIZE:
            raise CharacterizationError(
                f"Invalid manifest source range at row {row_number}"
            )
        manifest[window_id] = {
            "source_dataset_path": row["source_dataset_path"],
            "source_dataset_sha256": row["source_dataset_sha256"],
            "source_start_row": start,
            "source_end_row_exclusive": end,
            "start_timestamp_open": timestamp,
        }
    if not manifest:
        raise CharacterizationError("Manifest contains no windows")
    return manifest


def _window_metrics(values: Any, line_number: int) -> tuple[float, float, float]:
    if not isinstance(values, list) or len(values) != DEFAULT_WINDOW_SIZE:
        raise CharacterizationError(
            f"Normalized dataset line {line_number} must contain exactly "
            f"{DEFAULT_WINDOW_SIZE} candles"
        )

    candles: list[tuple[float, float, float, float]] = []
    for candle_index, candle in enumerate(values):
        if not isinstance(candle, list) or len(candle) != 4:
            raise CharacterizationError(
                f"Normalized dataset line {line_number}, candle "
                f"{candle_index} must contain four OHLC values"
            )
        parsed: list[float] = []
        for value in candle:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise CharacterizationError(
                    f"Normalized dataset line {line_number} contains a "
                    "non-numeric OHLC value"
                )
            try:
                number = float(value)
            except (OverflowError, ValueError) as exc:
                raise CharacterizationError(
                    f"Normalized dataset line {line_number} contains an "
                    "unrepresentable OHLC value"
                ) from exc
            if not math.isfinite(number) or number <= 0:
                raise CharacterizationError(
                    f"Normalized dataset line {line_number} contains an "
                    "invalid OHLC value"
                )
            parsed.append(number)
        open_price, high, low, close = parsed
        if high < max(open_price, close, low) or low > min(open_price, close):
            raise CharacterizationError(
                f"Invalid OHLC relationship on normalized dataset line "
                f"{line_number}, candle {candle_index}"
            )
        candles.append((open_price, high, low, close))

    first_open = candles[0][0]
    window_change = (candles[-1][3] / first_open) - 1
    intrawindow_range = (
        max(candle[1] for candle in candles)
        - min(candle[2] for candle in candles)
    ) / first_open
    mean_body_size = (
        mean(abs(candle[3] - candle[0]) for candle in candles) / first_open
    )
    if not all(
        math.isfinite(value)
        for value in (window_change, intrawindow_range, mean_body_size)
    ):
        raise CharacterizationError(
            f"Non-finite metric on normalized dataset line {line_number}"
        )
    return window_change * 100, intrawindow_range * 100, mean_body_size * 100


def _verify_provenance(
    window_id: str,
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    for field in (
        "source_dataset_path",
        "source_dataset_sha256",
        "source_start_row",
        "source_end_row_exclusive",
    ):
        value = actual.get(field)
        if field in {"source_start_row", "source_end_row_exclusive"}:
            if isinstance(value, bool) or not isinstance(value, int):
                raise CharacterizationError(
                    f"Invalid {field} for window_id {window_id}"
                )
        if value != expected[field]:
            raise CharacterizationError(
                f"{field} does not match across inputs for window_id "
                f"{window_id}"
            )


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(report, output_file, ensure_ascii=True, allow_nan=False)
            output_file.write("\n")
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def characterize_clusters(
    assignments_path: Path = DEFAULT_ASSIGNMENTS_PATH,
    dataset_path: Path = NORMALIZED_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> Path:
    """Describe accepted seed-42 clusters from normalized historical windows."""
    assignments_path = Path(assignments_path)
    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)

    input_hashes = {
        "assignments_sha256": _sha256(assignments_path),
        "normalized_dataset_sha256": _sha256(dataset_path),
        "manifest_sha256": _sha256(manifest_path),
    }
    assignments = _read_assignments(assignments_path)
    manifest = _read_manifest(manifest_path)
    if assignments.keys() != manifest.keys():
        raise CharacterizationError(
            "Assignments and manifest contain different window IDs"
        )
    for window_id, assignment in assignments.items():
        _verify_provenance(window_id, assignment, manifest[window_id])

    metrics = {cluster: _ClusterMetrics() for cluster in range(N_CLUSTERS)}
    seen: set[str] = set()
    try:
        with dataset_path.open(encoding="utf-8") as dataset_file:
            for line_number, line in enumerate(dataset_file, start=1):
                try:
                    record = json.loads(
                        line,
                        parse_constant=_reject_json_constant,
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    raise CharacterizationError(
                        f"Invalid JSON on normalized dataset line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise CharacterizationError(
                        f"Normalized dataset line {line_number} must be an object"
                    )
                window_id = record.get("window_id")
                if not isinstance(window_id, str) or window_id not in assignments:
                    raise CharacterizationError(
                        f"Unknown window_id on normalized dataset line "
                        f"{line_number}"
                    )
                if window_id in seen:
                    raise CharacterizationError(
                        f"Duplicate normalized window_id: {window_id}"
                    )
                seen.add(window_id)
                expected = assignments[window_id]
                _verify_provenance(window_id, record, expected)

                window_change, price_range, body_size = _window_metrics(
                    record.get("normalized_ohlc"),
                    line_number,
                )
                timestamp = manifest[window_id]["start_timestamp_open"]
                year = datetime.fromtimestamp(
                    timestamp,
                    tz=timezone.utc,
                ).year
                cluster_metrics = metrics[expected["cluster"]]
                cluster_metrics.window_changes.append(window_change)
                cluster_metrics.intrawindow_ranges.append(price_range)
                cluster_metrics.mean_body_sizes.append(body_size)
                cluster_metrics.years[year] += 1
    except UnicodeDecodeError as exc:
        raise CharacterizationError(
            f"Normalized dataset is not valid UTF-8: {dataset_path}"
        ) from exc
    if seen != assignments.keys():
        raise CharacterizationError(
            f"Normalized dataset is missing "
            f"{len(assignments.keys() - seen)} assigned window(s)"
        )
    if (
        _sha256(assignments_path) != input_hashes["assignments_sha256"]
        or _sha256(dataset_path) != input_hashes["normalized_dataset_sha256"]
        or _sha256(manifest_path) != input_hashes["manifest_sha256"]
    ):
        raise CharacterizationError("An input file changed during analysis")

    total_windows = len(assignments)
    cluster_reports = []
    for cluster in range(N_CLUSTERS):
        values = metrics[cluster]
        changes = values.window_changes
        ranges = values.intrawindow_ranges
        body_sizes = values.mean_body_sizes
        years = values.years
        if not changes:
            raise CharacterizationError(
                f"Accepted seed-{ASSIGNMENT_SEED} assignments contain no "
                f"windows for cluster {cluster}"
            )
        cluster_reports.append(
            {
                "cluster": cluster,
                "window_count": len(changes),
                "percent_of_total_windows": len(changes) / total_windows * 100,
                "mean_window_price_change_percent": mean(changes),
                "median_window_price_change_percent": median(changes),
                "mean_intrawindow_price_range_percent": mean(ranges),
                "mean_candle_body_size_percent": mean(body_sizes),
                "year_distribution": [
                    {
                        "year_utc": year,
                        "window_count": years[year],
                        "percent_of_cluster_windows": (
                            years[year] / len(changes) * 100
                        ),
                    }
                    for year in sorted(years)
                ],
            }
        )

    report = {
        "analysis": "historical_cluster_characterization",
        "assignment_seed": ASSIGNMENT_SEED,
        "windows_processed": total_windows,
        "input": {
            "assignments_path": assignments_path.resolve().as_posix(),
            "normalized_dataset_path": dataset_path.resolve().as_posix(),
            "manifest_path": manifest_path.resolve().as_posix(),
            **input_hashes,
        },
        "methods": {
            "assignments_reused": True,
            "model_retrained": False,
            "window_shape": [DEFAULT_WINDOW_SIZE, 4],
            "normalized_ohlc_field_order": ["open", "high", "low", "close"],
            "window_price_change": (
                "(last normalized close / first normalized open - 1) * 100"
            ),
            "intrawindow_price_range": (
                "(maximum normalized high - minimum normalized low) / "
                "first normalized open * 100"
            ),
            "mean_candle_body_size": (
                "mean(abs(normalized close - normalized open)) / "
                "first normalized open * 100"
            ),
            "year_assignment": (
                "UTC calendar year of each window's first candle open"
            ),
            "percentage_metrics_valid": True,
            "normalization_explanation": (
                "All OHLC values in a window share the same first-close "
                "divisor; ratios using first open cancel that divisor and "
                "are scale-independent."
            ),
            "future_returns_or_outcome_labels_used": False,
        },
        "clusters": cluster_reports,
    }
    report_path = output_directory / REPORT_FILENAME
    _write_report(report_path, report)
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Characterize accepted seed-42 K=8 clusters from historical "
            "normalized OHLC windows."
        )
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=DEFAULT_ASSIGNMENTS_PATH,
    )
    parser.add_argument("--dataset", type=Path, default=NORMALIZED_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        report_path = characterize_clusters(
            args.assignments,
            args.dataset,
            args.manifest,
            args.output_directory,
        )
    except (OSError, CharacterizationError, ValueError, OverflowError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(f"REPORT: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
