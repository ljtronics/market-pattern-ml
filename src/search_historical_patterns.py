from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.generate_bitstamp_windows import (
    OUTPUT_PATH as MANIFEST_PATH,
)
from src.normalize_bitstamp_windows import (
    OUTPUT_PATH as NORMALIZED_DATASET_PATH,
)
from src.pattern_similarity import euclidean_distance


DEFAULT_TOP_N = 10
_REQUIRED_MANIFEST_COLUMNS = {
    "window_id",
    "source_start_row",
    "source_end_row_exclusive",
    "start_timestamp_open",
    "end_timestamp_close",
}


@dataclass(frozen=True)
class WindowMetadata:
    source_start_row: int
    source_end_row_exclusive: int
    start_timestamp_open: int
    end_timestamp_close: int


@dataclass(frozen=True)
class PatternMatch:
    rank: int
    window_id: str
    distance: float
    source_start_row: int
    source_end_row_exclusive: int
    start_timestamp_open: int
    end_timestamp_close: int


@dataclass(frozen=True)
class PatternSearchResult:
    matches: tuple[PatternMatch, ...]
    overlapping_candidates_excluded: int
    overlapping_matches_skipped: int = 0


def _read_manifest(path: Path) -> dict[str, WindowMetadata]:
    try:
        with path.open(newline="", encoding="utf-8") as manifest_file:
            reader = csv.DictReader(manifest_file, strict=True)
            if (
                reader.fieldnames is None
                or not _REQUIRED_MANIFEST_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ValueError("manifest is missing required columns")

            metadata: dict[str, WindowMetadata] = {}
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                if not window_id:
                    raise ValueError(
                        f"manifest row {row_number} has no window_id"
                    )
                if window_id in metadata:
                    raise ValueError(
                        f"duplicate window_id in manifest: {window_id}"
                    )
                try:
                    start = int(row["source_start_row"])
                    end = int(row["source_end_row_exclusive"])
                    start_timestamp = int(row["start_timestamp_open"])
                    end_timestamp = int(row["end_timestamp_close"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"invalid metadata in manifest row {row_number}"
                    ) from exc
                if start < 0 or end <= start:
                    raise ValueError(
                        f"invalid source-row range in manifest row {row_number}"
                    )
                metadata[window_id] = WindowMetadata(
                    source_start_row=start,
                    source_end_row_exclusive=end,
                    start_timestamp_open=start_timestamp,
                    end_timestamp_close=end_timestamp,
                )
            return metadata
    except csv.Error as exc:
        raise ValueError(f"malformed manifest: {path}") from exc


def _read_json_record(line: str, line_number: int) -> dict[str, Any]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in normalized dataset line {line_number}"
        ) from exc
    if not isinstance(record, dict):
        raise ValueError(
            f"normalized dataset line {line_number} must be a JSON object"
        )
    window_id = record.get("window_id")
    if not isinstance(window_id, str) or not window_id:
        raise ValueError(
            f"normalized dataset line {line_number} has an invalid window_id"
        )
    return record


def _validate_record_metadata(
    record: dict[str, Any],
    metadata: dict[str, WindowMetadata],
    line_number: int,
) -> WindowMetadata:
    window_id = record["window_id"]
    if window_id not in metadata:
        raise ValueError(
            f"window_id {window_id!r} on normalized dataset line "
            f"{line_number} is not in the manifest"
        )
    expected = metadata[window_id]
    try:
        start = record["source_start_row"]
        end = record["source_end_row_exclusive"]
    except KeyError as exc:
        raise ValueError(
            f"missing source-row bounds on normalized dataset line "
            f"{line_number}"
        ) from exc
    if (
        isinstance(start, bool)
        or not isinstance(start, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
        or start != expected.source_start_row
        or end != expected.source_end_row_exclusive
    ):
        raise ValueError(
            f"source-row bounds do not match the manifest on normalized "
            f"dataset line {line_number}"
        )
    return expected


def _find_query_window(
    dataset_path: Path,
    query_window_id: str,
    manifest_metadata: dict[str, WindowMetadata],
) -> list[list[float]]:
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            record = _read_json_record(line, line_number)
            if record["window_id"] != query_window_id:
                continue
            _validate_record_metadata(
                record,
                manifest_metadata,
                line_number,
            )
            query_window = record.get("normalized_ohlc")
            euclidean_distance(query_window, query_window)
            return query_window
    raise ValueError(f"unknown window_id: {query_window_id}")


def search_historical_patterns(
    query_window_id: str,
    dataset_path: Path = NORMALIZED_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
    top_n: int = DEFAULT_TOP_N,
    distinct_matches: bool = False,
) -> PatternSearchResult:
    """Find nearest historical windows, optionally requiring distinct ranges."""
    if not isinstance(query_window_id, str) or not query_window_id:
        raise ValueError("query_window_id must be a non-empty string")
    if (
        not isinstance(top_n, int)
        or isinstance(top_n, bool)
        or top_n < 0
    ):
        raise ValueError("top_n must be a non-negative integer")
    if not isinstance(distinct_matches, bool):
        raise ValueError("distinct_matches must be a boolean")

    dataset_path = Path(dataset_path)
    manifest_metadata = _read_manifest(Path(manifest_path))
    query_metadata = manifest_metadata.get(query_window_id)
    query_window = _find_query_window(
        dataset_path,
        query_window_id,
        manifest_metadata,
    )
    if query_metadata is None:
        raise ValueError(f"unknown window_id: {query_window_id}")

    ranked_candidates: list[tuple[str, float, WindowMetadata]] = []
    seen_window_ids: set[str] = set()
    overlapping_excluded = 0
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            record = _read_json_record(line, line_number)
            window_id = record["window_id"]
            if window_id in seen_window_ids:
                raise ValueError(
                    f"duplicate window_id in normalized dataset: {window_id}"
                )
            seen_window_ids.add(window_id)
            candidate_metadata = _validate_record_metadata(
                record,
                manifest_metadata,
                line_number,
            )
            distance = euclidean_distance(
                query_window,
                record.get("normalized_ohlc"),
            )
            if window_id == query_window_id:
                continue
            if (
                candidate_metadata.source_start_row
                < query_metadata.source_end_row_exclusive
                and query_metadata.source_start_row
                < candidate_metadata.source_end_row_exclusive
            ):
                overlapping_excluded += 1
                continue
            ranked_candidates.append(
                (window_id, distance, candidate_metadata)
            )

    missing_ids = manifest_metadata.keys() - seen_window_ids
    if missing_ids:
        raise ValueError(
            f"normalized dataset is missing {len(missing_ids)} manifest "
            "window(s)"
        )

    ranked_candidates.sort(key=lambda candidate: (candidate[1], candidate[0]))
    overlapping_matches_skipped = 0
    if distinct_matches:
        selected_candidates: list[tuple[str, float, WindowMetadata]] = []
        if top_n:
            for candidate in ranked_candidates:
                _, _, candidate_metadata = candidate
                if any(
                    candidate_metadata.source_start_row
                    < selected_metadata.source_end_row_exclusive
                    and selected_metadata.source_start_row
                    < candidate_metadata.source_end_row_exclusive
                    for _, _, selected_metadata in selected_candidates
                ):
                    overlapping_matches_skipped += 1
                    continue
                selected_candidates.append(candidate)
                if len(selected_candidates) == top_n:
                    break
    else:
        selected_candidates = ranked_candidates[:top_n]

    matches = tuple(
        PatternMatch(
            rank=rank,
            window_id=window_id,
            distance=distance,
            source_start_row=metadata.source_start_row,
            source_end_row_exclusive=metadata.source_end_row_exclusive,
            start_timestamp_open=metadata.start_timestamp_open,
            end_timestamp_close=metadata.end_timestamp_close,
        )
        for rank, (window_id, distance, metadata) in enumerate(
            selected_candidates, start=1
        )
    )
    return PatternSearchResult(
        matches=matches,
        overlapping_candidates_excluded=overlapping_excluded,
        overlapping_matches_skipped=overlapping_matches_skipped,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Search normalized historical windows by Euclidean distance."
    )
    parser.add_argument("window_id", help="query window_id")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument(
        "--distinct",
        action="store_true",
        help="exclude matches whose source-row ranges overlap earlier results",
    )
    parser.add_argument("--dataset", type=Path, default=NORMALIZED_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)
    try:
        result = search_historical_patterns(
            args.window_id,
            args.dataset,
            args.manifest,
            args.top_n,
            args.distinct,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    output = {
        "query_window_id": args.window_id,
        "overlapping_candidates_excluded": (
            result.overlapping_candidates_excluded
        ),
        "matches": [asdict(match) for match in result.matches],
    }
    if args.distinct:
        output["overlapping_matches_skipped"] = (
            result.overlapping_matches_skipped
        )
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
