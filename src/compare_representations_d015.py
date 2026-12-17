from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from src.autoencoder_model import Autoencoder
from src.generate_bitstamp_windows import PROJECT_ROOT


COHORT_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "comparison_d015"
DEFAULT_OUTPUT_DIRECTORY = COHORT_DIRECTORY / "task_4c_2"
NORMALIZED_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h_normalized_windows.jsonl"
)
LATENT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "autoencoder_16" / "latent_extraction"
)
CHECKPOINT_PATH = PROJECT_ROOT / "data" / "processed" / "autoencoder_16" / "best_checkpoint.pt"

EXPECTED_COUNTS = {"TRAIN": 22_006, "VALIDATION": 4_665}
FEATURE_WIDTHS = {"240D": 240, "16D": 16}
WINDOW_SIZE = 60
TEMPORAL_GAP_ROWS = 60
DISTANCE_SAMPLE_PER_QUERY = 128
TIMED_RUNS = 5
QUERY_LIMIT = 256
PROTOCOL = "D015"


class ComparisonError(ValueError):
    """Raised when accepted D015 comparison inputs fail validation."""


@dataclass(frozen=True)
class Cohort:
    ids: tuple[str, ...]
    partitions: tuple[str, ...]
    starts: np.ndarray
    ends: np.ndarray
    ids_by_partition: dict[str, tuple[str, ...]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_file(path: Path, description: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            value = json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"Cannot read {description}: {path}") from exc
    if not isinstance(value, dict):
        raise ComparisonError(f"{description} must be a JSON object")
    return value


def _csv_rows(path: Path, description: str) -> tuple[list[str], list[dict[str, str]]]:
    try:
        with path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None:
                raise ComparisonError(f"{description} has no header")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ComparisonError(f"{description} contains a malformed row")
            return reader.fieldnames, rows
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ComparisonError(f"Cannot read {description}: {path}") from exc


def validate_representation_ids(
    ids_240: Sequence[str],
    ids_16: Sequence[str],
    expected_ids: Sequence[str],
) -> None:
    if len(ids_240) != len(set(ids_240)) or len(ids_16) != len(set(ids_16)):
        raise ComparisonError("Duplicate window IDs in a representation")
    if tuple(ids_240) != tuple(ids_16):
        raise ComparisonError("240D and 16D ordered window IDs are misaligned")
    if tuple(ids_240) != tuple(expected_ids):
        raise ComparisonError("Representation IDs do not match the accepted cohort order")


def validate_accepted_queries(
    query_mapping: Mapping[str, Any],
    ids_by_partition: Mapping[str, Sequence[str]],
) -> dict[str, list[str]]:
    if set(query_mapping) != set(EXPECTED_COUNTS):
        raise ComparisonError("Accepted query IDs do not contain TRAIN and VALIDATION")
    queries: dict[str, list[str]] = {}
    for partition in ("TRAIN", "VALIDATION"):
        ids = query_mapping[partition]
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            raise ComparisonError(f"Invalid accepted {partition} query ID list")
        if ids != sorted(set(ids)) or len(ids) != min(QUERY_LIMIT, len(ids_by_partition[partition])):
            raise ComparisonError(f"Accepted {partition} query IDs are not unique, sorted, and capped")
        if not set(ids).issubset(ids_by_partition[partition]):
            raise ComparisonError(f"Accepted {partition} queries are outside the shared cohort")
        queries[partition] = ids.copy()
    return queries


def _load_cohort(directory: Path) -> tuple[Cohort, dict[str, list[str]]]:
    manifest_path = directory / "shared_cohort_manifest.csv"
    source_path = directory / "source_provenance.csv"
    manifest_fields, manifest_rows = _csv_rows(manifest_path, "accepted cohort manifest")
    required_fields = [
        "window_id",
        "partition",
        "canonical_start_row",
        "canonical_end_row_exclusive",
        "final_candle_utc_timestamp",
    ]
    if manifest_fields != required_fields:
        raise ComparisonError("Accepted cohort manifest has an unexpected schema")
    source_fields, source_rows = _csv_rows(source_path, "canonical source intervals")
    if source_fields != required_fields:
        raise ComparisonError("Canonical source intervals have an unexpected schema")
    if manifest_rows != source_rows:
        raise ComparisonError("Cohort manifest and canonical source intervals differ")

    seen: set[str] = set()
    ids_by_partition: dict[str, list[str]] = {"TRAIN": [], "VALIDATION": []}
    starts: list[int] = []
    ends: list[int] = []
    partitions: list[str] = []
    previous_partition = "TRAIN"
    last_start_by_partition: dict[str, int] = {}
    for row in manifest_rows:
        window_id = row["window_id"]
        partition = row["partition"]
        if not window_id or window_id in seen:
            raise ComparisonError(f"Missing or duplicate cohort window ID: {window_id!r}")
        if partition not in ids_by_partition:
            raise ComparisonError(f"Non-shared partition in cohort manifest: {partition}")
        if previous_partition == "VALIDATION" and partition == "TRAIN":
            raise ComparisonError("Cohort manifest does not preserve partition order")
        previous_partition = partition
        try:
            start = int(row["canonical_start_row"])
            end = int(row["canonical_end_row_exclusive"])
        except ValueError as exc:
            raise ComparisonError(f"Invalid source interval for {window_id}") from exc
        if start < 0 or end - start != WINDOW_SIZE:
            raise ComparisonError(f"Invalid 60-row source interval for {window_id}")
        if start < last_start_by_partition.get(partition, -1):
            raise ComparisonError(f"{partition} source intervals are not ordered")
        last_start_by_partition[partition] = start
        seen.add(window_id)
        ids_by_partition[partition].append(window_id)
        starts.append(start)
        ends.append(end)
        partitions.append(partition)

    for partition, expected in EXPECTED_COUNTS.items():
        if len(ids_by_partition[partition]) != expected:
            raise ComparisonError(
                f"{partition} cohort count is {len(ids_by_partition[partition])}; expected {expected}"
            )
    if len(manifest_rows) != sum(EXPECTED_COUNTS.values()):
        raise ComparisonError("Shared cohort total is not 26,671 windows")

    queries_document = _json_file(directory / "deterministic_query_ids.json", "accepted query IDs")
    if (
        queries_document.get("protocol") != PROTOCOL
        or queries_document.get("seed") != 42
        or queries_document.get("maximum_per_partition") != QUERY_LIMIT
    ):
        raise ComparisonError("Accepted deterministic query metadata is not D015 seed 42")
    query_mapping = queries_document.get("queries")
    if not isinstance(query_mapping, dict):
        raise ComparisonError("Accepted query IDs do not contain TRAIN and VALIDATION")
    queries = validate_accepted_queries(query_mapping, ids_by_partition)
    if queries_document.get("counts") != {
        partition: len(ids) for partition, ids in queries.items()
    }:
        raise ComparisonError("Accepted deterministic query counts do not match their IDs")

    counts = _json_file(directory / "partition_counts.json", "accepted partition counts")
    if counts != {
        "TRAIN": EXPECTED_COUNTS["TRAIN"],
        "VALIDATION": EXPECTED_COUNTS["VALIDATION"],
        "TOTAL": sum(EXPECTED_COUNTS.values()),
    }:
        raise ComparisonError("Accepted cohort partition counts do not match D015")

    return (
        Cohort(
            ids=tuple(row["window_id"] for row in manifest_rows),
            partitions=tuple(partitions),
            starts=np.asarray(starts, dtype=np.int64),
            ends=np.asarray(ends, dtype=np.int64),
            ids_by_partition={
                partition: tuple(ids) for partition, ids in ids_by_partition.items()
            },
        ),
        queries,
    )


def _decode_json_prefix(line: str) -> dict[str, Any]:
    decoder = json.JSONDecoder(parse_constant=_reject_json_constant)
    position = 0

    def skip_whitespace(index: int) -> int:
        while index < len(line) and line[index].isspace():
            index += 1
        return index

    position = skip_whitespace(position)
    if position >= len(line) or line[position] != "{":
        raise ComparisonError("Normalized JSONL row must be an object")
    position += 1
    metadata: dict[str, Any] = {}
    while True:
        position = skip_whitespace(position)
        if position < len(line) and line[position] == "}":
            break
        try:
            key, position = decoder.raw_decode(line, position)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ComparisonError("Invalid metadata in normalized JSONL row") from exc
        if not isinstance(key, str):
            raise ComparisonError("Normalized JSONL object keys must be strings")
        position = skip_whitespace(position)
        if position >= len(line) or line[position] != ":":
            raise ComparisonError("Malformed normalized JSONL object")
        position = skip_whitespace(position + 1)
        if key == "normalized_ohlc":
            return metadata
        try:
            value, position = decoder.raw_decode(line, position)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ComparisonError("Invalid metadata in normalized JSONL row") from exc
        metadata[key] = value
        position = skip_whitespace(position)
        if position >= len(line) or line[position] not in ",}":
            raise ComparisonError("Malformed normalized JSONL object")
        if line[position] == "}":
            break
        position += 1
    return metadata


def _reject_json_constant(value: str) -> None:
    raise ComparisonError(f"Normalized JSON contains non-finite value {value}")


def _read_normalized_features(
    path: Path,
    cohort: Cohort,
    maximum_selected_start: int | None = None,
) -> tuple[np.ndarray, str, int]:
    selected_index = {window_id: index for index, window_id in enumerate(cohort.ids)}
    matrices: list[np.ndarray] = []
    selected_digest = hashlib.sha256()
    selected_bytes = 0
    expected_index = 0
    canonical_source_hash: str | None = None
    try:
        with path.open("rb") as input_file:
            for line_number, raw_line in enumerate(input_file, start=1):
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ComparisonError(f"Invalid UTF-8 in normalized row {line_number}") from exc
                metadata = _decode_json_prefix(line)
                window_id = metadata.get("window_id")
                try:
                    source_start = int(metadata["source_start_row"])
                    source_end = int(metadata["source_end_row_exclusive"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ComparisonError(f"Invalid normalized source interval at row {line_number}") from exc
                if maximum_selected_start is not None and source_start > maximum_selected_start:
                    break
                if window_id not in selected_index:
                    continue
                index = selected_index[window_id]
                if index != expected_index:
                    raise ComparisonError("Normalized feature IDs are missing, duplicate, or misordered")
                if source_end - source_start != WINDOW_SIZE:
                    raise ComparisonError(f"Invalid normalized source interval for {window_id}")
                try:
                    record = json.loads(line, parse_constant=_reject_json_constant)
                except (json.JSONDecodeError, ComparisonError) as exc:
                    raise ComparisonError(f"Invalid normalized features for {window_id}") from exc
                if not isinstance(record, dict):
                    raise ComparisonError(f"Normalized record is not an object: {window_id}")
                if (
                    record.get("source_start_row") != source_start
                    or record.get("source_end_row_exclusive") != source_end
                    or source_start != int(cohort.starts[index])
                    or source_end != int(cohort.ends[index])
                ):
                    raise ComparisonError(f"Normalized source interval mismatch: {window_id}")
                source_hash = record.get("source_dataset_sha256")
                if not isinstance(source_hash, str) or not source_hash:
                    raise ComparisonError(f"Missing normalized source checksum: {window_id}")
                if canonical_source_hash is None:
                    canonical_source_hash = source_hash
                elif canonical_source_hash != source_hash:
                    raise ComparisonError("Normalized rows refer to different canonical sources")
                candles = record.get("normalized_ohlc")
                if not isinstance(candles, list) or len(candles) != WINDOW_SIZE:
                    raise ComparisonError(f"Invalid normalized window shape: {window_id}")
                try:
                    candle_matrix = np.asarray(candles, dtype=np.float64)
                except (TypeError, ValueError) as exc:
                    raise ComparisonError(f"Invalid normalized values: {window_id}") from exc
                if candle_matrix.shape != (WINDOW_SIZE, 4):
                    raise ComparisonError(f"Normalized OHLC shape is invalid: {window_id}")
                vector = candle_matrix.reshape(-1)
                if vector.shape != (FEATURE_WIDTHS["240D"],) or not np.isfinite(vector).all():
                    raise ComparisonError(f"240D normalized values are invalid: {window_id}")
                if abs(float(candles[0][3]) - 1.0) > 1e-12:
                    raise ComparisonError(f"Window is not first-close normalized: {window_id}")
                matrices.append(vector)
                selected_digest.update(raw_line)
                selected_bytes += len(raw_line)
                expected_index += 1
                if expected_index == len(cohort.ids):
                    break
    except OSError as exc:
        raise ComparisonError(f"Cannot read accepted normalized features: {path}") from exc
    if expected_index != len(cohort.ids):
        raise ComparisonError(
            f"Normalized feature rows contain {expected_index} of {len(cohort.ids)} shared IDs"
        )
    matrix = np.stack(matrices)
    if matrix.shape != (len(cohort.ids), FEATURE_WIDTHS["240D"]):
        raise ComparisonError("240D normalized matrix has an unexpected shape")
    return matrix, selected_digest.hexdigest(), selected_bytes


def _read_latents(
    path: Path,
    partition: str,
    expected_ids: Sequence[str],
) -> tuple[tuple[str, ...], np.ndarray]:
    fields, rows = _csv_rows(path, f"accepted {partition} 16D vectors")
    required_fields = ["window_id", "partition"] + [
        f"latent_{index:02d}" for index in range(FEATURE_WIDTHS["16D"])
    ]
    if fields != required_fields:
        raise ComparisonError(f"{partition} latent vectors have an unexpected schema")
    ids: list[str] = []
    values: list[list[float]] = []
    for row in rows:
        if row["partition"] != partition:
            raise ComparisonError(f"{partition} latent file includes another partition")
        ids.append(row["window_id"])
        try:
            values.append(
                [float(row[f"latent_{index:02d}"]) for index in range(FEATURE_WIDTHS["16D"])]
            )
        except (KeyError, ValueError) as exc:
            raise ComparisonError(f"Invalid {partition} latent values") from exc
    if len(ids) != len(set(ids)) or tuple(ids) != tuple(expected_ids):
        raise ComparisonError(f"{partition} latent IDs do not match the accepted ordered cohort")
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.shape != (len(expected_ids), FEATURE_WIDTHS["16D"]) or not np.isfinite(matrix).all():
        raise ComparisonError(f"{partition} 16D representation is invalid")
    return tuple(ids), matrix


def intervals_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def source_gap(start_a: int, end_a: int, start_b: int, end_b: int) -> int:
    if intervals_overlap(start_a, end_a, start_b, end_b):
        return 0
    if end_a <= start_b:
        return start_b - end_a
    return start_a - end_b


def eligible_candidate_indices(
    query_index: int,
    starts: np.ndarray,
    ends: np.ndarray,
    temporal_gap: int = 0,
) -> np.ndarray:
    query_start = int(starts[query_index])
    query_end = int(ends[query_index])
    overlaps = (starts < query_end) & (ends > query_start)
    eligible = ~overlaps
    eligible[query_index] = False
    if temporal_gap:
        gaps = np.where(
            ends <= query_start,
            query_start - ends,
            np.where(starts >= query_end, starts - query_end, 0),
        )
        eligible &= gaps >= temporal_gap
    return np.flatnonzero(eligible)


def greedy_top_k(
    candidate_ids: Sequence[str],
    distances: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    k: int = 10,
) -> tuple[list[str], list[float]]:
    if len(candidate_ids) != len(distances):
        raise ComparisonError("Candidate IDs and distances are not aligned")
    if k < 0:
        raise ComparisonError("Top-k count cannot be negative")
    if k == 0 or len(candidate_ids) == 0:
        return [], []

    ids_array = np.asarray(candidate_ids, dtype=str)
    examined_count = min(len(candidate_ids), max(k, 64))
    while True:
        if examined_count == len(candidate_ids):
            prefix = np.arange(len(candidate_ids))
        else:
            threshold = np.partition(distances, examined_count - 1)[examined_count - 1]
            prefix = np.flatnonzero(distances <= threshold)
        order = prefix[
            np.lexsort((ids_array[prefix], distances[prefix]))
        ]
        selected_ids: list[str] = []
        selected_distances: list[float] = []
        selected_intervals: list[tuple[int, int]] = []
        for position in order:
            index = int(position)
            start = int(starts[index])
            end = int(ends[index])
            if any(
                intervals_overlap(start, end, other_start, other_end)
                for other_start, other_end in selected_intervals
            ):
                continue
            selected_ids.append(candidate_ids[index])
            selected_distances.append(float(distances[index]))
            selected_intervals.append((start, end))
            if len(selected_ids) == k:
                return selected_ids, selected_distances
        if len(prefix) == len(candidate_ids):
            return selected_ids, selected_distances
        examined_count = min(len(candidate_ids), examined_count * 2)


def jaccard_overlap(left: Sequence[str], right: Sequence[str]) -> float | None:
    union = set(left) | set(right)
    if not union:
        return None
    return len(set(left) & set(right)) / len(union)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
        start = end
    return ranks


def spearman_rank_correlation(
    ids_a: Sequence[str],
    distances_a: np.ndarray,
    ids_b: Sequence[str],
    distances_b: np.ndarray,
) -> float | None:
    if tuple(ids_a) != tuple(ids_b):
        raise ComparisonError("Spearman ranking candidate universes are misaligned")
    if len(ids_a) != len(set(ids_a)):
        raise ComparisonError("Spearman ranking candidate universe has duplicate IDs")
    if len(distances_a) != len(ids_a) or len(distances_b) != len(ids_b):
        raise ComparisonError("Spearman distances do not cover the full candidate universe")
    if len(ids_a) < 2:
        return None
    ranks_a = _average_ranks(distances_a)
    ranks_b = _average_ranks(distances_b)
    centered_a = ranks_a - ranks_a.mean()
    centered_b = ranks_b - ranks_b.mean()
    denominator = math.sqrt(float(centered_a @ centered_a) * float(centered_b @ centered_b))
    if denominator == 0:
        return None
    return float((centered_a @ centered_b) / denominator)


def nearest_to_median_ratio(distances: np.ndarray) -> float | None:
    if len(distances) == 0:
        return None
    median = float(np.median(distances))
    if median == 0.0:
        return None
    return float(np.min(distances) / median)


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "minimum": None,
            "q25": None,
            "median": None,
            "mean": None,
            "q75": None,
            "maximum": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "mean": float(np.mean(array)),
        "q75": float(np.quantile(array, 0.75)),
        "maximum": float(np.max(array)),
    }


def _write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _distances(matrix: np.ndarray, query: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return np.linalg.norm(matrix[indices] - query, axis=1)


def _sample_positions(count: int) -> np.ndarray:
    sample_count = min(count, DISTANCE_SAMPLE_PER_QUERY)
    if sample_count == 0:
        return np.empty(0, dtype=np.int64)
    return np.linspace(0, count - 1, num=sample_count, dtype=np.int64)


def _load_accepted_encoder(checkpoint_path: Path) -> Autoencoder:
    import torch

    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise ComparisonError(f"Cannot safely load accepted encoder checkpoint: {checkpoint_path}") from exc
    if not isinstance(payload, dict) or set(payload) != {"state_dict", "metadata"}:
        raise ComparisonError("Accepted encoder checkpoint has an invalid shape")
    metadata = payload["metadata"]
    if not isinstance(metadata, dict) or metadata.get("best_epoch") != 23:
        raise ComparisonError("Encoder checkpoint is not the accepted D014 epoch-23 model")
    model = Autoencoder()
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ComparisonError("Accepted encoder checkpoint weights are invalid") from exc
    model.eval()
    return model


def _benchmark_encoder(model: Autoencoder, query_features: np.ndarray) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    batch = torch.as_tensor(query_features, dtype=torch.float32, device="cpu")
    timings: list[float] = []
    with torch.inference_mode(), threadpool_limits(limits=1):
        model.encode(batch)
        for _ in range(TIMED_RUNS):
            start = time.perf_counter()
            model.encode(batch)
            timings.append(time.perf_counter() - start)
    return {
        "operation": "Accepted frozen 240D-to-16D encoder inference",
        "query_count_per_run": int(len(query_features)),
        "warmup_runs": 1,
        "timed_runs": TIMED_RUNS,
        "timing_seconds": timings,
        "median_seconds": float(np.median(timings)),
        "median_milliseconds_per_query": float(np.median(timings) * 1000 / len(query_features)),
    }


def _benchmark_search(
    matrix: np.ndarray,
    cohort: Cohort,
    jobs: Sequence[tuple[str, str]],
    index_by_id: Mapping[str, int],
) -> tuple[list[float], int, dict[str, int]]:
    def run_once() -> tuple[int, dict[str, int]]:
        total_candidates = 0
        counts = {"minimum": math.inf, "maximum": 0, "total": 0}
        for _, query_id in jobs:
            query_index = index_by_id[query_id]
            candidates = eligible_candidate_indices(
                query_index, cohort.starts, cohort.ends
            )
            distances = _distances(matrix, matrix[query_index], candidates)
            greedy_top_k(
                [cohort.ids[int(index)] for index in candidates],
                distances,
                cohort.starts[candidates],
                cohort.ends[candidates],
            )
            candidate_count = len(candidates)
            total_candidates += candidate_count
            counts["minimum"] = min(counts["minimum"], candidate_count)
            counts["maximum"] = max(counts["maximum"], candidate_count)
            counts["total"] += candidate_count
        return total_candidates, counts

    run_once()
    timings: list[float] = []
    candidate_total = 0
    candidate_counts: dict[str, int] = {}
    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        candidate_total, candidate_counts = run_once()
        timings.append(time.perf_counter() - start)
    return timings, candidate_total, candidate_counts


def _rank_summary(values: Sequence[float | None]) -> dict[str, Any]:
    defined = [float(value) for value in values if value is not None]
    result = _summary(defined)
    result["undefined_count"] = len(values) - len(defined)
    return result


def run_d015_comparison(
    cohort_directory: Path = COHORT_DIRECTORY,
    normalized_path: Path = NORMALIZED_PATH,
    latent_directory: Path = LATENT_DIRECTORY,
    checkpoint_path: Path = CHECKPOINT_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    cohort_directory = Path(cohort_directory)
    normalized_path = Path(normalized_path)
    latent_directory = Path(latent_directory)
    checkpoint_path = Path(checkpoint_path)
    output_directory = Path(output_directory)

    cohort, queries = _load_cohort(cohort_directory)
    train_latents_path = latent_directory / "train_latent_vectors.csv"
    validation_latents_path = latent_directory / "validation_latent_vectors.csv"
    train_latent_ids, latent_train = _read_latents(
        train_latents_path, "TRAIN", cohort.ids_by_partition["TRAIN"]
    )
    validation_latent_ids, latent_validation = _read_latents(
        validation_latents_path, "VALIDATION", cohort.ids_by_partition["VALIDATION"]
    )
    latents_16 = np.concatenate((latent_train, latent_validation), axis=0)

    maximum_selected_start = int(np.max(cohort.starts))
    features_240, selected_feature_sha256, selected_feature_bytes = _read_normalized_features(
        normalized_path, cohort, maximum_selected_start
    )
    validate_representation_ids(
        cohort.ids,
        train_latent_ids + validation_latent_ids,
        cohort.ids,
    )
    if not np.isfinite(latents_16).all():
        raise ComparisonError("16D representation contains non-finite values")

    accepted_provenance = _json_file(cohort_directory / "provenance.json", "accepted cohort provenance")
    extraction_path = latent_directory / "extraction_metadata.json"
    extraction_metadata = _json_file(extraction_path, "accepted latent extraction metadata")
    artifact_hashes = {
        "cohort_manifest": _sha256(cohort_directory / "shared_cohort_manifest.csv"),
        "source_intervals": _sha256(cohort_directory / "source_provenance.csv"),
        "query_ids": _sha256(cohort_directory / "deterministic_query_ids.json"),
        "cohort_provenance": _sha256(cohort_directory / "provenance.json"),
        "partition_counts": _sha256(cohort_directory / "partition_counts.json"),
        "train_latents": _sha256(train_latents_path),
        "validation_latents": _sha256(validation_latents_path),
        "checkpoint": _sha256(checkpoint_path),
        "latent_extraction_metadata": _sha256(extraction_path),
    }
    accepted_artifacts = accepted_provenance.get("artifacts", {})
    if not isinstance(accepted_artifacts, dict):
        raise ComparisonError("Accepted cohort provenance has no artifact hashes")
    for key, expected_key in (
        ("d014_checkpoint", "checkpoint"),
        ("d014_train_latents", "train_latents"),
        ("d014_validation_latents", "validation_latents"),
    ):
        entry = accepted_artifacts.get(key)
        if not isinstance(entry, dict) or entry.get("sha256") != artifact_hashes[expected_key]:
            raise ComparisonError(f"Accepted artifact checksum mismatch: {key}")
    expected_latent_hashes = extraction_metadata.get("output_files")
    if not isinstance(expected_latent_hashes, dict) or (
        expected_latent_hashes.get("train_latent_vectors.csv") != artifact_hashes["train_latents"]
        or expected_latent_hashes.get("validation_latent_vectors.csv") != artifact_hashes["validation_latents"]
    ):
        raise ComparisonError("Accepted latent extraction checksums do not match")
    expected_checkpoint_hash = extraction_metadata.get("checkpoint_sha256")
    if expected_checkpoint_hash != artifact_hashes["checkpoint"]:
        raise ComparisonError("Accepted checkpoint checksum does not match latent provenance")

    index_by_id = {window_id: index for index, window_id in enumerate(cohort.ids)}
    jobs = [
        (partition, query_id)
        for partition in ("TRAIN", "VALIDATION")
        for query_id in queries[partition]
    ]
    if len(jobs) != QUERY_LIMIT * 2:
        raise ComparisonError("D015 comparison must use the accepted 512 query IDs")
    matrices = {"240D": features_240, "16D": latents_16}
    retrieval_rows: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    distance_query_rows: list[dict[str, Any]] = []
    distance_sample_rows: list[dict[str, Any]] = []
    jaccard_values: dict[str, list[float | None]] = {
        "standard": [],
        "temporal_gap_60": [],
    }
    rank_values: dict[str, list[float | None]] = {
        "standard": [],
        "temporal_gap_60": [],
    }
    ratio_values: dict[tuple[str, str], list[float]] = {}
    sample_values: dict[tuple[str, str], list[float]] = {}
    candidate_counts_by_mode: dict[str, list[int]] = {
        "standard": [],
        "temporal_gap_60": [],
    }
    result_by_query: dict[tuple[str, str, str], tuple[list[str], list[float]]] = {}

    for partition, query_id in jobs:
        query_index = index_by_id[query_id]
        query_distances: dict[str, dict[str, np.ndarray]] = {}
        query_candidates: dict[str, np.ndarray] = {}
        for mode, gap in (("standard", 0), ("temporal_gap_60", TEMPORAL_GAP_ROWS)):
            candidates = eligible_candidate_indices(
                query_index, cohort.starts, cohort.ends, temporal_gap=gap
            )
            query_candidates[mode] = candidates
            candidate_ids = [cohort.ids[int(index)] for index in candidates]
            candidate_counts_by_mode[mode].append(len(candidates))
            query_distances[mode] = {}
            for representation, matrix in matrices.items():
                distances = _distances(matrix, matrix[query_index], candidates)
                query_distances[mode][representation] = distances
                neighbor_ids, neighbor_distances = greedy_top_k(
                    candidate_ids,
                    distances,
                    cohort.starts[candidates],
                    cohort.ends[candidates],
                )
                result_by_query[(query_id, representation, mode)] = (
                    neighbor_ids,
                    neighbor_distances,
                )
                retrieval_rows.append(
                    {
                        "partition": partition,
                        "query_id": query_id,
                        "representation": representation,
                        "retrieval_mode": mode,
                        "eligible_candidate_count": len(candidates),
                        "neighbor_count": len(neighbor_ids),
                        "neighbor_ids": json.dumps(neighbor_ids, separators=(",", ":")),
                        "neighbor_distances": json.dumps(
                            neighbor_distances, separators=(",", ":"), allow_nan=False
                        ),
                    }
                )
                ratio = nearest_to_median_ratio(distances)
                ratio_values.setdefault((representation, mode), [])
                if ratio is not None:
                    ratio_values[(representation, mode)].append(ratio)
                distance_query_rows.append(
                    {
                        "partition": partition,
                        "query_id": query_id,
                        "representation": representation,
                        "retrieval_mode": mode,
                        "eligible_candidate_count": len(candidates),
                        "nearest_eligible_distance": (
                            float(np.min(distances)) if len(distances) else None
                        ),
                        "median_eligible_distance": (
                            float(np.median(distances)) if len(distances) else None
                        ),
                        "nearest_to_median_ratio": ratio,
                        "ratio_status": (
                            "no_eligible_candidates"
                            if len(distances) == 0
                            else "zero_median"
                            if float(np.median(distances)) == 0.0
                            else "defined"
                        ),
                    }
                )
                sample_indices = _sample_positions(len(candidates))
                sampled_ids = [candidate_ids[int(position)] for position in sample_indices]
                sampled_distances = distances[sample_indices]
                sample_values.setdefault((representation, mode), []).extend(
                    float(value) for value in sampled_distances
                )
                for candidate_id, distance in zip(sampled_ids, sampled_distances):
                    distance_sample_rows.append(
                        {
                            "partition": partition,
                            "query_id": query_id,
                            "representation": representation,
                            "retrieval_mode": mode,
                            "candidate_id": candidate_id,
                            "distance": float(distance),
                        }
                    )

        for mode in ("standard", "temporal_gap_60"):
            top_240 = result_by_query[(query_id, "240D", mode)][0]
            top_16 = result_by_query[(query_id, "16D", mode)][0]
            jaccard = jaccard_overlap(top_240, top_16)
            jaccard_values[mode].append(jaccard)
            candidates = query_candidates[mode]
            candidate_ids = [cohort.ids[int(index)] for index in candidates]
            rho = spearman_rank_correlation(
                candidate_ids,
                query_distances[mode]["240D"],
                candidate_ids,
                query_distances[mode]["16D"],
            )
            rank_values[mode].append(rho)
            agreement_rows.append(
                {
                    "partition": partition,
                    "query_id": query_id,
                    "retrieval_mode": mode,
                    "eligible_candidate_count": len(candidates),
                    "top10_jaccard": jaccard,
                    "exact_ordered_top10_agreement": top_240 == top_16,
                    "exact_unordered_top10_agreement": set(top_240) == set(top_16),
                    "spearman_full_candidate_pool": rho,
                    "ranking_status": (
                        "undefined_fewer_than_two_candidates"
                        if len(candidates) < 2
                        else "undefined_constant_ranks"
                        if rho is None
                        else "defined"
                    ),
                    "ranking_universe": "all common eligible candidates for this query",
                }
            )

        for representation in ("240D", "16D"):
            standard = result_by_query[(query_id, representation, "standard")][0]
            temporal = result_by_query[(query_id, representation, "temporal_gap_60")][0]
            sensitivity_rows.append(
                {
                    "partition": partition,
                    "query_id": query_id,
                    "representation": representation,
                    "standard_neighbor_ids": json.dumps(standard, separators=(",", ":")),
                    "temporal_gap_neighbor_ids": json.dumps(temporal, separators=(",", ":")),
                    "top10_jaccard_standard_vs_gap": jaccard_overlap(standard, temporal),
                    "changed_ordered_top10": standard != temporal,
                    "changed_neighbor_count": len(set(standard) ^ set(temporal)),
                    "candidates_removed_by_gap": (
                        len(query_candidates["standard"]) - len(query_candidates["temporal_gap_60"])
                    ),
                }
            )

    encoder = _load_accepted_encoder(checkpoint_path)
    query_features = np.stack(
        [features_240[index_by_id[query_id]] for _, query_id in jobs]
    )
    encoder_benchmark = _benchmark_encoder(encoder, query_features)
    search_benchmarks: dict[str, Any] = {}
    with threadpool_limits(limits=1):
        timed_threadpools = threadpool_info()
        for representation, matrix in matrices.items():
            timings, candidate_total, counts = _benchmark_search(
                matrix, cohort, jobs, index_by_id
            )
            search_benchmarks[representation] = {
                "query_count_per_run": len(jobs),
                "timed_runs": TIMED_RUNS,
                "warmup_runs": 1,
                "timing_seconds": timings,
                "median_seconds": float(np.median(timings)),
                "median_milliseconds_per_query": float(
                    np.median(timings) * 1000 / len(jobs)
                ),
                "distance_evaluations_per_run": candidate_total,
                "candidate_count_minimum": counts["minimum"],
                "candidate_count_mean": counts["total"] / len(jobs),
                "candidate_count_maximum": counts["maximum"],
            }

    output_directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_directory / "query_retrieval_results.csv",
        (
            "partition",
            "query_id",
            "representation",
            "retrieval_mode",
            "eligible_candidate_count",
            "neighbor_count",
            "neighbor_ids",
            "neighbor_distances",
        ),
        retrieval_rows,
    )
    _write_csv(
        output_directory / "query_agreement.csv",
        (
            "partition",
            "query_id",
            "retrieval_mode",
            "eligible_candidate_count",
            "top10_jaccard",
            "exact_ordered_top10_agreement",
            "exact_unordered_top10_agreement",
            "spearman_full_candidate_pool",
            "ranking_status",
            "ranking_universe",
        ),
        agreement_rows,
    )
    _write_csv(
        output_directory / "temporal_gap_sensitivity.csv",
        (
            "partition",
            "query_id",
            "representation",
            "standard_neighbor_ids",
            "temporal_gap_neighbor_ids",
            "top10_jaccard_standard_vs_gap",
            "changed_ordered_top10",
            "changed_neighbor_count",
            "candidates_removed_by_gap",
        ),
        sensitivity_rows,
    )
    _write_csv(
        output_directory / "query_distance_ratios.csv",
        (
            "partition",
            "query_id",
            "representation",
            "retrieval_mode",
            "eligible_candidate_count",
            "nearest_eligible_distance",
            "median_eligible_distance",
            "nearest_to_median_ratio",
            "ratio_status",
        ),
        distance_query_rows,
    )
    _write_csv(
        output_directory / "sampled_distance_distribution.csv",
        ("partition", "query_id", "representation", "retrieval_mode", "candidate_id", "distance"),
        distance_sample_rows,
    )

    jaccard_summary: dict[str, Any] = {}
    ranking_summary: dict[str, Any] = {}
    for mode in ("standard", "temporal_gap_60"):
        mode_rows = [row for row in agreement_rows if row["retrieval_mode"] == mode]
        defined_jaccards = [float(value) for value in jaccard_values[mode] if value is not None]
        jaccard_summary[mode] = {
            "per_query_distribution": _summary(defined_jaccards),
            "undefined_count": len(jaccard_values[mode]) - len(defined_jaccards),
            "exact_ordered_top10_agreement_count": sum(
                bool(row["exact_ordered_top10_agreement"]) for row in mode_rows
            ),
            "exact_unordered_top10_agreement_count": sum(
                bool(row["exact_unordered_top10_agreement"]) for row in mode_rows
            ),
            "query_count": len(mode_rows),
        }
        ranking_summary[mode] = {
            "spearman_distribution": _rank_summary(rank_values[mode]),
            "mean_spearman": (
                float(np.mean([value for value in rank_values[mode] if value is not None]))
                if any(value is not None for value in rank_values[mode])
                else None
            ),
            "undefined_count": sum(value is None for value in rank_values[mode]),
            "ranking_universe": "all common eligible candidates for each query",
            "ties": "average ranks, per D015",
            "missing_neighbour_handling": (
                "No top-10-only rank imputation; both full candidate rankings use the "
                "same eligible IDs. Queries with undefined rank correlation are reported null."
            ),
        }

    distance_summary: dict[str, Any] = {}
    for representation in ("240D", "16D"):
        distance_summary[representation] = {}
        for mode in ("standard", "temporal_gap_60"):
            distance_summary[representation][mode] = {
                "sampled_distance_distribution": _summary(
                    sample_values.get((representation, mode), [])
                ),
                "sampling": (
                    f"Up to {DISTANCE_SAMPLE_PER_QUERY} eligible candidates per query, "
                    "evenly spaced in canonical source order; identical candidate IDs "
                    "sampled in both representations."
                ),
                "nearest_to_median_ratio_per_query": _summary(
                    ratio_values.get((representation, mode), [])
                ),
                "ratio_undefined_count": QUERY_LIMIT * 2
                - len(ratio_values.get((representation, mode), [])),
            }

    sensitivity_summary: dict[str, Any] = {}
    for representation in ("240D", "16D"):
        rows = [row for row in sensitivity_rows if row["representation"] == representation]
        within_jaccards = [
            float(row["top10_jaccard_standard_vs_gap"])
            for row in rows
            if row["top10_jaccard_standard_vs_gap"] is not None
        ]
        sensitivity_summary[representation] = {
            "query_count": len(rows),
            "changed_ordered_top10_count": sum(bool(row["changed_ordered_top10"]) for row in rows),
            "standard_vs_gap_top10_jaccard": _summary(within_jaccards),
            "mean_candidates_removed_by_gap": float(
                np.mean([row["candidates_removed_by_gap"] for row in rows])
            ),
            "temporal_gap_source_rows": TEMPORAL_GAP_ROWS,
        }

    cpu_info = {
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "native_thread_limit": 1,
        "threadpools_at_default": threadpool_info(),
        "threadpools_during_search_timing": timed_threadpools,
    }
    logical_storage = {
        representation: {
            "feature_width": width,
            "float64_dense_bytes": int(len(cohort.ids) * width * np.dtype(np.float64).itemsize),
            "float32_dense_bytes": int(len(cohort.ids) * width * np.dtype(np.float32).itemsize),
        }
        for representation, width in FEATURE_WIDTHS.items()
    }
    logical_storage["artifact_bytes_for_shared_rows"] = {
        "240D_normalized_jsonl_selected_rows": selected_feature_bytes,
        "240D_selected_rows_sha256": selected_feature_sha256,
        "16D_train_latent_csv": train_latents_path.stat().st_size,
        "16D_validation_latent_csv": validation_latents_path.stat().st_size,
    }
    cost_summary = {
        "cpu_environment": cpu_info,
        "timing_method": (
            "time.perf_counter; one warm-up followed by five timed full-workload "
            "runs; report median; native CPU thread limit 1."
        ),
        "query_count": len(jobs),
        "candidate_count_by_mode": {
            mode: {
                "minimum": int(min(values)),
                "mean": float(np.mean(values)),
                "maximum": int(max(values)),
                "query_count": len(values),
            }
            for mode, values in candidate_counts_by_mode.items()
        },
        "encoder_inference": encoder_benchmark,
        "similarity_search": search_benchmarks,
        "stored_representation_size": logical_storage,
        "scope_note": (
            "Single local CPU benchmark; no universal speedup claim. Search timings "
            "cover standard source-disjoint retrieval only."
        ),
    }

    final_hashes = {
        "cohort_manifest": _sha256(cohort_directory / "shared_cohort_manifest.csv"),
        "source_intervals": _sha256(cohort_directory / "source_provenance.csv"),
        "query_ids": _sha256(cohort_directory / "deterministic_query_ids.json"),
        "cohort_provenance": _sha256(cohort_directory / "provenance.json"),
        "partition_counts": _sha256(cohort_directory / "partition_counts.json"),
        "train_latents": _sha256(train_latents_path),
        "validation_latents": _sha256(validation_latents_path),
        "checkpoint": _sha256(checkpoint_path),
        "latent_extraction_metadata": _sha256(extraction_path),
    }
    if artifact_hashes != final_hashes:
        raise ComparisonError("An accepted cohort, latent, or checkpoint input changed during comparison")
    features_after, selected_hash_after, selected_bytes_after = _read_normalized_features(
        normalized_path, cohort, maximum_selected_start
    )
    if (
        selected_hash_after != selected_feature_sha256
        or selected_bytes_after != selected_feature_bytes
        or not np.array_equal(features_after, features_240)
    ):
        raise ComparisonError("Accepted normalized shared-cohort features changed during comparison")

    provenance = {
        "protocol": PROTOCOL,
        "task": "Phase 1 Week 4C Task 2 - similarity comparison only",
        "cohort_counts": {**EXPECTED_COUNTS, "TOTAL": len(cohort.ids)},
        "query_counts": {key: len(value) for key, value in queries.items()},
        "query_ids_reused_from": "comparison_d015/deterministic_query_ids.json",
        "candidate_pool": "All 26,671 accepted TRAIN and VALIDATION windows",
        "candidate_pool_verification": {
            "manifest_and_source_intervals_identical": True,
            "unique_ordered_ids": len(set(cohort.ids)) == len(cohort.ids),
            "representation_ids_exactly_aligned": True,
            "test_window_features_loaded": 0,
            "test_outcomes_loaded": 0,
        },
        "ranking_contract": ranking_summary["standard"]["ranking_universe"],
        "inputs_sha256": artifact_hashes,
        "normalized_shared_rows_sha256": selected_feature_sha256,
        "normalized_shared_rows_bytes": selected_feature_bytes,
        "upstream_normalized_dataset_sha256_recorded": accepted_artifacts.get(
            "normalized_dataset", {}
        ).get("sha256"),
        "outputs": [
            "query_retrieval_results.csv",
            "query_agreement.csv",
            "temporal_gap_sensitivity.csv",
            "query_distance_ratios.csv",
            "sampled_distance_distribution.csv",
            "jaccard_summaries.json",
            "ranking_agreement.json",
            "distance_summaries.json",
            "computational_cost.json",
            "provenance.json",
            "report.md",
        ],
        "models_modified_or_retrained": False,
        "test_features_or_outcomes_accessed": False,
    }

    for name, value in (
        ("jaccard_summaries.json", jaccard_summary),
        ("ranking_agreement.json", ranking_summary),
        ("distance_summaries.json", distance_summary),
        ("computational_cost.json", cost_summary),
        ("provenance.json", provenance),
    ):
        (output_directory / name).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    report_lines = [
        "# D015 Similarity Comparison - Task 4C-2",
        "",
        "## Protocol and cohort",
        "",
        "- TRAIN: 22,006; VALIDATION: 4,665; shared candidate pool: 26,671.",
        "- Reused the accepted D015 seed-42 query IDs: 256 per partition (512 total).",
        "- The same shared IDs, query IDs, candidate filters, and retrieval rules were used in both spaces.",
        "- No TEST features or outcomes were loaded. No model was trained or modified.",
        "",
        "## Retrieval agreement",
        "",
        f"- Standard top-10 Jaccard: mean {jaccard_summary['standard']['per_query_distribution']['mean']:.6f}; median {jaccard_summary['standard']['per_query_distribution']['median']:.6f}.",
        f"- Standard exact ordered top-10 agreements: {jaccard_summary['standard']['exact_ordered_top10_agreement_count']} / {jaccard_summary['standard']['query_count']}.",
        f"- Standard full-candidate Spearman: mean {ranking_summary['standard']['mean_spearman']:.6f}.",
        f"- Temporal-gap top-10 Jaccard: mean {jaccard_summary['temporal_gap_60']['per_query_distribution']['mean']:.6f}; median {jaccard_summary['temporal_gap_60']['per_query_distribution']['median']:.6f}.",
        "",
        "D015 ranking agreement uses the full common eligible candidate pool for each query, with average ranks for tied distances. No ranks are imputed for neighbours absent from a top-10 list.",
        "",
        "## Temporal-gap sensitivity",
        "",
    ]
    for representation, summary in sensitivity_summary.items():
        report_lines.append(
            f"- {representation}: {summary['changed_ordered_top10_count']} / {summary['query_count']} ordered top-10 lists changed; standard-versus-gap top-10 Jaccard mean {summary['standard_vs_gap_top10_jaccard']['mean']:.6f}; mean candidates excluded {summary['mean_candidates_removed_by_gap']:.2f}."
        )
    report_lines.extend(
        [
            "",
            "## Distance distributions",
            "",
            "Distances are summarized separately per representation and are not compared as raw magnitudes across dimensions. Distribution summaries use the saved deterministic candidate sample; per-query nearest-to-median ratios use all eligible candidates.",
            "",
        ]
    )
    for representation, modes in distance_summary.items():
        for mode, summary in modes.items():
            distribution = summary["sampled_distance_distribution"]
            ratios = summary["nearest_to_median_ratio_per_query"]
            report_lines.append(
                f"- {representation} / {mode}: sampled n={distribution['count']}, min={distribution['minimum']:.6f}, median={distribution['median']:.6f}, mean={distribution['mean']:.6f}, max={distribution['maximum']:.6f}; nearest/median ratio median={ratios['median']:.6f}."
            )
    report_lines.extend(
        [
            "",
            "## Computational cost",
            "",
            f"- Encoder inference: median {encoder_benchmark['median_seconds']:.6f}s for {len(jobs)} query windows.",
        ]
    )
    for representation, summary in search_benchmarks.items():
        report_lines.append(
            f"- {representation} standard search: median {summary['median_seconds']:.6f}s for {len(jobs)} queries and {summary['distance_evaluations_per_run']} eligible distance evaluations."
        )
    report_lines.extend(
        [
            "- Timings use one warm-up and five timed runs on this local CPU with one native thread; they are not universal speedup claims.",
            f"- Dense float64 storage: 240D {logical_storage['240D']['float64_dense_bytes']} bytes; 16D {logical_storage['16D']['float64_dense_bytes']} bytes. Artifact byte counts are separately listed in `computational_cost.json`.",
            "",
            "## Limitations",
            "",
            "- Retrieval agreement measures concordance only; there are no relevance labels to determine which representation retrieves better.",
            "- Distance distributions are based on up to 128 evenly spaced source-ordered eligible candidates per query; all eligible candidates are used for top-10 retrieval, ranking, and nearest-to-median ratios.",
            "- The encoder benchmark is the accepted frozen encoder inference on the 512 query inputs; it excludes loading the checkpoint and all I/O.",
            "- Search timings cover standard source-disjoint retrieval, not the temporal-gap sensitivity pass.",
        ]
    )
    (output_directory / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "output_directory": str(output_directory),
        "query_count": len(jobs),
        "candidate_pool_count": len(cohort.ids),
        "mean_standard_jaccard": jaccard_summary["standard"]["per_query_distribution"]["mean"],
        "mean_standard_spearman": ranking_summary["standard"]["mean_spearman"],
        "test_features_loaded": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare accepted D015 240D and 16D similarity retrieval."
    )
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args(argv)
    result = run_d015_comparison(output_directory=args.output_directory)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
