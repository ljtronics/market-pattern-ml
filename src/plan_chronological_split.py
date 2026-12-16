from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generate_bitstamp_windows import (
    DEFAULT_WINDOW_SIZE,
    INPUT_PATH as CANONICAL_DATASET_PATH,
    OUTPUT_PATH as MANIFEST_PATH,
    ParsedCandle,
    WindowGenerationError,
    _read_candles,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)
ASSIGNMENTS_FILENAME = "window_assignments.csv"
BOUNDARIES_FILENAME = "split_boundaries.json"
COUNTS_FILENAME = "assignment_counts.json"
REPORT_FILENAME = "report.md"
_MANIFEST_COLUMNS = {
    "window_id",
    "source_dataset_path",
    "source_dataset_sha256",
    "window_size",
    "candle_count",
    "source_start_row",
    "source_end_row_exclusive",
    "start_timestamp_open",
    "last_timestamp_open",
    "end_timestamp_close",
}
_ASSIGNMENT_COLUMNS = [
    "window_id",
    "partition",
    "source_start_row",
    "source_end_row_exclusive",
    "window_size",
    "source_dataset_path",
    "source_dataset_sha256",
]


class SplitPlanningError(ValueError):
    """Raised when chronological split inputs fail validation."""


@dataclass(frozen=True)
class ManifestWindow:
    window_id: str
    source_start_row: int
    source_end_row_exclusive: int
    source_dataset_path: str
    source_dataset_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_row_boundaries(row_count: int) -> tuple[int, int]:
    """Return floor(70%) and floor(85%) row cuts using integer arithmetic."""
    if (
        not isinstance(row_count, int)
        or isinstance(row_count, bool)
        or row_count < 0
    ):
        raise ValueError("row_count must be a non-negative integer")
    return row_count * 70 // 100, row_count * 85 // 100


def _utc_timestamp(timestamp: int) -> str:
    try:
        return datetime.fromtimestamp(
            timestamp,
            tz=timezone.utc,
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError) as exc:
        raise SplitPlanningError(
            f"Timestamp is outside the supported UTC range: {timestamp}"
        ) from exc


def _read_canonical(path: Path) -> tuple[list[ParsedCandle], str]:
    try:
        candles, source_sha256 = _read_candles(path)
    except (OSError, WindowGenerationError) as exc:
        raise SplitPlanningError(f"Cannot validate canonical dataset: {exc}") from exc
    for row_number, candle in enumerate(candles):
        if not candle.is_valid:
            raise SplitPlanningError(
                f"Invalid canonical candle at row {row_number}: "
                f"{', '.join(candle.invalid_reasons)}"
            )
    return candles, source_sha256


def _read_manifest(
    path: Path,
    canonical_path: Path,
    canonical_sha256: str,
    candles: list[ParsedCandle],
    project_root: Path,
) -> tuple[list[ManifestWindow], str]:
    manifest_sha256 = _sha256(path)
    try:
        canonical_relative_path = canonical_path.resolve().relative_to(
            project_root.resolve()
        ).as_posix()
    except ValueError as exc:
        raise SplitPlanningError(
            "Canonical dataset must be under the project root"
        ) from exc

    windows: list[ManifestWindow] = []
    seen: set[str] = set()
    source_path: str | None = None
    source_hash: str | None = None
    try:
        with path.open(newline="", encoding="utf-8-sig") as manifest_file:
            reader = csv.DictReader(manifest_file, strict=True)
            if (
                reader.fieldnames is None
                or not _MANIFEST_COLUMNS.issubset(reader.fieldnames)
            ):
                raise SplitPlanningError(
                    "Window manifest is missing required provenance columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                dataset_path = row.get("source_dataset_path")
                dataset_hash = row.get("source_dataset_sha256")
                if not window_id or not dataset_path or not dataset_hash:
                    raise SplitPlanningError(
                        f"Manifest row {row_number} has incomplete provenance"
                    )
                if window_id in seen:
                    raise SplitPlanningError(
                        f"Duplicate window_id in manifest row {row_number}"
                    )
                if source_path is None:
                    source_path, source_hash = dataset_path, dataset_hash
                if dataset_path != source_path or dataset_hash != source_hash:
                    raise SplitPlanningError(
                        f"Inconsistent source provenance in manifest row "
                        f"{row_number}"
                    )
                try:
                    start = int(row["source_start_row"])
                    end = int(row["source_end_row_exclusive"])
                    window_size = int(row["window_size"])
                    candle_count = int(row["candle_count"])
                    start_timestamp = int(row["start_timestamp_open"])
                    last_timestamp = int(row["last_timestamp_open"])
                    end_timestamp = int(row["end_timestamp_close"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise SplitPlanningError(
                        f"Invalid window provenance in manifest row {row_number}"
                    ) from exc

                if (
                    start < 0
                    or end > len(candles)
                    or end - start != DEFAULT_WINDOW_SIZE
                    or window_size != DEFAULT_WINDOW_SIZE
                    or candle_count != DEFAULT_WINDOW_SIZE
                    or start_timestamp != candles[start].timestamp_open
                    or last_timestamp != candles[end - 1].timestamp_open
                    or end_timestamp != candles[end - 1].timestamp_close
                ):
                    raise SplitPlanningError(
                        f"Invalid 60-candle source interval in manifest row "
                        f"{row_number}"
                    )
                seen.add(window_id)
                windows.append(
                    ManifestWindow(
                        window_id,
                        start,
                        end,
                        dataset_path,
                        dataset_hash,
                    )
                )
    except csv.Error as exc:
        raise SplitPlanningError(f"Malformed window manifest: {path}") from exc

    if source_path is not None:
        if source_path != canonical_relative_path:
            raise SplitPlanningError(
                "Manifest source path does not match the canonical dataset"
            )
        if source_hash != canonical_sha256:
            raise SplitPlanningError(
                "Manifest canonical checksum does not match the input dataset"
            )
    return windows, manifest_sha256


def _partition_for_window(
    start: int,
    end: int,
    boundaries: dict[str, tuple[int, int]],
) -> str:
    for partition, (partition_start, partition_end) in boundaries.items():
        if start >= partition_start and end <= partition_end:
            return partition
    return "BOUNDARY_CROSSING"


def _partition_metadata(
    candles: list[ParsedCandle],
    boundaries: dict[str, tuple[int, int]],
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for partition, (start, end) in boundaries.items():
        metadata[partition] = {
            "start_row": start,
            "end_row_exclusive": end,
            "start_timestamp_open": (
                _utc_timestamp(candles[start].timestamp_open)
                if start < end
                else None
            ),
            "end_timestamp_close_exclusive": (
                _utc_timestamp(candles[end - 1].timestamp_close)
                if start < end
                else None
            ),
        }
    return metadata


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            output_file.write(contents)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _build_report(
    metadata: dict[str, Any],
    counts: dict[str, Any],
) -> str:
    lines = [
        "# Chronological Split Plan",
        "",
        "This report records row-based split boundaries and whole-window "
        "assignments only. It does not fit models, assign cluster labels, or "
        "calculate outcomes.",
        "",
        f"- Canonical rows: {metadata['canonical_row_count']:,}",
        f"- Windows in manifest: {counts['total_windows']:,}",
        f"- Assigned windows: {counts['assigned_windows']:,}",
        f"- Boundary-crossing windows excluded: "
        f"{counts['boundary_crossing']:,}",
        "",
        "| Partition | Canonical row interval | UTC interval | Windows |",
        "|---|---:|---|---:|",
    ]
    for partition in ("TRAIN", "VALIDATION", "TEST"):
        boundary = metadata["partitions"][partition]
        start_time = boundary["start_timestamp_open"] or "empty"
        end_time = boundary["end_timestamp_close_exclusive"] or "empty"
        lines.append(
            f"| {partition} | [{boundary['start_row']}, "
            f"{boundary['end_row_exclusive']}) | "
            f"{start_time} to {end_time} | "
            f"{counts[partition.lower()]:,} |"
        )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Canonical dataset: `{metadata['provenance']['canonical_dataset_path']}`",
            f"- Canonical SHA-256: "
            f"`{metadata['provenance']['canonical_dataset_sha256']}`",
            f"- Window manifest: `{metadata['provenance']['manifest_path']}`",
            f"- Manifest SHA-256: "
            f"`{metadata['provenance']['manifest_sha256']}`",
            "",
            "All windows are represented exactly once in "
            "`window_assignments.csv`; crossing windows are marked "
            "`BOUNDARY_CROSSING` and excluded from the three partitions.",
            "",
        ]
    )
    return "\n".join(lines)


def plan_chronological_split(
    canonical_path: Path = CANONICAL_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Plan chronological partitions and assign existing manifest windows."""
    canonical_path = Path(canonical_path)
    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)
    project_root = Path(project_root)
    if output_directory.resolve() in {
        canonical_path.resolve(),
        manifest_path.resolve(),
    } or output_directory.resolve() in {
        canonical_path.resolve().parent,
        manifest_path.resolve().parent,
    }:
        raise SplitPlanningError(
            "Split outputs must use a separate directory from the inputs"
        )

    candles, canonical_sha256 = _read_canonical(canonical_path)
    windows, manifest_sha256 = _read_manifest(
        manifest_path,
        canonical_path,
        canonical_sha256,
        candles,
        project_root,
    )

    row_count = len(candles)
    train_end, validation_end = split_row_boundaries(row_count)
    boundaries = {
        "TRAIN": (0, train_end),
        "VALIDATION": (train_end, validation_end),
        "TEST": (validation_end, row_count),
    }
    assignments: list[dict[str, Any]] = []
    counts = {
        "TRAIN": 0,
        "VALIDATION": 0,
        "TEST": 0,
        "BOUNDARY_CROSSING": 0,
    }
    for window in windows:
        partition = _partition_for_window(
            window.source_start_row,
            window.source_end_row_exclusive,
            boundaries,
        )
        counts[partition] += 1
        assignments.append(
            {
                "window_id": window.window_id,
                "partition": partition,
                "source_start_row": window.source_start_row,
                "source_end_row_exclusive": window.source_end_row_exclusive,
                "window_size": DEFAULT_WINDOW_SIZE,
                "source_dataset_path": window.source_dataset_path,
                "source_dataset_sha256": window.source_dataset_sha256,
            }
        )

    count_report = {
        "total_windows": len(windows),
        "assigned_windows": sum(
            counts[partition] for partition in ("TRAIN", "VALIDATION", "TEST")
        ),
        "boundary_crossing": counts["BOUNDARY_CROSSING"],
        "train": counts["TRAIN"],
        "validation": counts["VALIDATION"],
        "test": counts["TEST"],
    }
    count_report["all_windows_accounted_for"] = (
        count_report["assigned_windows"] + count_report["boundary_crossing"]
        == count_report["total_windows"]
    )
    partitions = _partition_metadata(candles, boundaries)
    metadata: dict[str, Any] = {
        "split_planner": "chronological_window_split",
        "split_rule": {
            "train_end": "floor(70 * N / 100)",
            "validation_end": "floor(85 * N / 100)",
            "row_interval_convention": "half-open",
            "window_size": DEFAULT_WINDOW_SIZE,
            "assignment_rule": (
                "Assign only when the full half-open window row interval is "
                "contained in one partition."
            ),
        },
        "canonical_row_count": row_count,
        "partitions": partitions,
        "provenance": {
            "canonical_dataset_path": canonical_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "canonical_dataset_sha256": canonical_sha256,
            "manifest_path": manifest_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "manifest_sha256": manifest_sha256,
        },
        "counts": count_report,
    }

    if (
        _sha256(canonical_path) != canonical_sha256
        or _sha256(manifest_path) != manifest_sha256
    ):
        raise SplitPlanningError(
            "An input file changed while the split plan was being generated"
        )

    csv_output = io.StringIO(newline="")
    writer = csv.DictWriter(
        csv_output,
        fieldnames=_ASSIGNMENT_COLUMNS,
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(assignments)
    _atomic_write(
        output_directory / ASSIGNMENTS_FILENAME,
        csv_output.getvalue(),
    )
    _atomic_write(
        output_directory / BOUNDARIES_FILENAME,
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(
        output_directory / COUNTS_FILENAME,
        json.dumps(count_report, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(
        output_directory / REPORT_FILENAME,
        _build_report(metadata, count_report),
    )
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan whole-window chronological dataset partitions."
    )
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        result = plan_chronological_split(
            args.canonical,
            args.manifest,
            args.output_directory,
        )
    except (OSError, SplitPlanningError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(f"CANONICAL ROWS: {result['canonical_row_count']}")
    print(f"PARTITION COUNTS: {json.dumps(result['counts'], sort_keys=True)}")
    print(f"OUTPUT DIRECTORY: {args.output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
