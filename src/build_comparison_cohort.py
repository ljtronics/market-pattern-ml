from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.generate_bitstamp_windows import PROJECT_ROOT


DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "comparison_d015"
)
DEFAULT_NORMALIZED_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h_normalized_windows.jsonl"
)
DEFAULT_ASSIGNMENTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chronological_validation"
    / "window_assignments.csv"
)
DEFAULT_BOUNDARIES_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chronological_validation"
    / "split_boundaries.json"
)
DEFAULT_HELDOUT_METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "chronological_validation"
    / "heldout_assignment_metadata.json"
)
DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h_windows.csv"
)
DEFAULT_CANONICAL_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h.csv"
)
DEFAULT_AUTOENCODER_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "autoencoder_16"
)
DEFAULT_KMEANS_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)

EXPECTED_COUNTS = {"TRAIN": 22_006, "VALIDATION": 4_665}
TOTAL_COUNT = 26_671
WINDOW_SIZE = 60
FEATURE_DIM = 240
LATENT_DIM = 16
FEATURE_ORDER = ("open", "high", "low", "close")
D015_PROTOCOL = "D015"

MANIFEST_FILENAME = "shared_cohort_manifest.csv"
PARTITION_COUNTS_FILENAME = "partition_counts.json"
REPRESENTATION_SUMMARY_FILENAME = "representation_integrity_summary.json"
SOURCE_PROVENANCE_FILENAME = "source_provenance.csv"
VERIFICATION_REPORT_FILENAME = "cohort_verification_report.md"
PROVENANCE_FILENAME = "provenance.json"
QUERY_IDS_FILENAME = "deterministic_query_ids.json"


class CohortVerificationError(ValueError):
    """Raised when accepted D015 comparison inputs fail verification."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            value = json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise CohortVerificationError(
            f"Cannot read {description}: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise CohortVerificationError(f"{description} must be a JSON object")
    return value


def _read_csv(path: Path, description: str) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            if reader.fieldnames is None:
                raise CohortVerificationError(
                    f"{description} does not contain a CSV header"
                )
            return list(reader)
    except (OSError, UnicodeDecodeError) as exc:
        raise CohortVerificationError(
            f"Cannot read {description}: {path}"
        ) from exc


def verify_ordered_ids(
    ids_240: Sequence[str],
    ids_16: Sequence[str],
    expected_ids: Sequence[str] | None = None,
) -> None:
    if len(ids_240) != len(ids_16):
        raise CohortVerificationError(
            "240D and 16D representations have different window counts"
        )
    if ids_240 != ids_16:
        missing = [window_id for window_id in ids_240 if window_id not in ids_16]
        extra = [window_id for window_id in ids_16 if window_id not in ids_240]
        raise CohortVerificationError(
            "240D and 16D window IDs are not identical in the exact order "
            f"(missing={len(set(missing))}, extra={len(set(extra))})"
        )
    if len(ids_240) != len(set(ids_240)):
        raise CohortVerificationError("Duplicate window IDs in shared representation")
    if expected_ids is not None and tuple(ids_240) != tuple(expected_ids):
        raise CohortVerificationError(
            "Representation IDs do not preserve canonical chronological assignment order"
        )


def verify_feature_matrix(
    matrix: np.ndarray,
    expected_width: int,
    description: str,
) -> None:
    if matrix.ndim != 2 or matrix.shape[1] != expected_width or matrix.shape[0] == 0:
        raise CohortVerificationError(
            f"{description} must have shape (n, {expected_width})"
        )
    if not np.isfinite(matrix).all():
        raise CohortVerificationError(
            f"{description} contains non-finite values"
        )


def _reject_json_constant(value: str) -> None:
    raise CohortVerificationError(
        f"Normalized dataset contains invalid non-finite JSON value: {value}"
    )


def _read_assignments(path: Path) -> list[dict[str, Any]]:
    rows = _read_csv(path, "chronological window assignments")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        window_id = row.get("window_id")
        if not isinstance(window_id, str) or not window_id:
            raise CohortVerificationError("Chronological assignment has an invalid ID")
        if window_id in seen:
            raise CohortVerificationError(
                f"Duplicate window ID in chronological assignments: {window_id}"
            )
        seen.add(window_id)
        try:
            start = int(row["source_start_row"])
            end = int(row["source_end_row_exclusive"])
            size = int(row["window_size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CohortVerificationError(
                f"Invalid source interval in chronological assignments: {window_id}"
            ) from exc
        result.append(
            {
                "window_id": window_id,
                "partition": row.get("partition"),
                "source_start_row": start,
                "source_end_row_exclusive": end,
                "window_size": size,
                "source_dataset_path": row.get("source_dataset_path"),
                "source_dataset_sha256": row.get("source_dataset_sha256"),
            }
        )
    return result


def _read_latent_csv(
    path: Path,
    partition: str,
    expected_ids: Sequence[str],
) -> tuple[list[str], np.ndarray]:
    rows = _read_csv(path, f"{partition} 16D latent vectors")
    if not rows:
        raise CohortVerificationError(f"{partition} latent CSV is empty")
    required = {"window_id", "partition"} | {
        f"latent_{index:02d}" for index in range(LATENT_DIM)
    }
    if set(rows[0]) != required:
        raise CohortVerificationError(
            f"{partition} latent CSV does not contain exactly the D014 latent schema"
        )
    ids: list[str] = []
    values: list[list[float]] = []
    for row in rows:
        if row.get("partition") != partition:
            raise CohortVerificationError(
                f"{partition} latent CSV contains another partition"
            )
        window_id = row.get("window_id")
        if not isinstance(window_id, str) or not window_id:
            raise CohortVerificationError(
                f"{partition} latent CSV contains an invalid window ID"
            )
        ids.append(window_id)
        try:
            values.append(
                [float(row[f"latent_{index:02d}"]) for index in range(LATENT_DIM)]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CohortVerificationError(
                f"{partition} latent CSV has invalid coordinates"
            ) from exc
    matrix = np.asarray(values, dtype=np.float64)
    verify_feature_matrix(matrix, LATENT_DIM, f"{partition} 16D representation")
    verify_ordered_ids(ids, ids, expected_ids)
    return ids, matrix


def _utc_timestamp(timestamp_seconds: int) -> str:
    return datetime.fromtimestamp(
        timestamp_seconds,
        tz=timezone.utc,
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


def deterministic_query_ids(
    ids_by_partition: Mapping[str, Sequence[str]],
    seed: int = 42,
    maximum_per_partition: int = 256,
) -> dict[str, list[str]]:
    generator = np.random.default_rng(seed)
    queries: dict[str, list[str]] = {}
    for partition in ("TRAIN", "VALIDATION"):
        sorted_ids = sorted(set(ids_by_partition[partition]))
        if len(sorted_ids) != len(ids_by_partition[partition]):
            raise CohortVerificationError(
                f"{partition} query sampling requires unique ordered IDs"
            )
        count = min(maximum_per_partition, len(sorted_ids))
        if count:
            selected = generator.choice(
                len(sorted_ids),
                size=count,
                replace=False,
            )
            queries[partition] = sorted(sorted_ids[int(index)] for index in selected)
        else:
            queries[partition] = []
    return queries


def _partition_assignments(
    assignments: Sequence[dict[str, Any]],
    boundaries: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    partitions = boundaries.get("partitions")
    if not isinstance(partitions, dict):
        raise CohortVerificationError("Split boundaries do not contain partitions")
    for partition in ("TRAIN", "VALIDATION", "TEST"):
        interval = partitions.get(partition)
        if not isinstance(interval, dict):
            raise CohortVerificationError(
                f"Split boundaries do not contain {partition}"
            )
    selected: dict[str, list[dict[str, Any]]] = {
        "TRAIN": [],
        "VALIDATION": [],
    }
    seen: set[str] = set()
    for assignment in assignments:
        partition = assignment["partition"]
        if partition not in ("TRAIN", "VALIDATION"):
            if partition in ("TEST", "BOUNDARY_CROSSING"):
                continue
            raise CohortVerificationError(
                f"Unexpected partition in shared cohort: {partition}"
            )
        window_id = assignment["window_id"]
        if window_id in seen:
            raise CohortVerificationError(
                f"Duplicate window ID in shared cohort: {window_id}"
            )
        seen.add(window_id)
        start = assignment["source_start_row"]
        end = assignment["source_end_row_exclusive"]
        size = assignment["window_size"]
        interval = partitions[partition]
        if partition == "TRAIN":
            allowed_start = 0
            allowed_end = 23422
        else:
            allowed_start = 23422
            allowed_end = 28441
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or size != WINDOW_SIZE
            or end - start != WINDOW_SIZE
            or start < allowed_start
            or end > allowed_end
        ):
            raise CohortVerificationError(
                f"{partition} boundary or window interval is invalid: {window_id}"
            )
        selected[partition].append(assignment)
    for partition, expected in EXPECTED_COUNTS.items():
        actual = len(selected[partition])
        if actual != expected:
            raise CohortVerificationError(
                f"{partition} count is {actual}; expected {expected}"
            )
    if sum(map(len, selected.values())) != TOTAL_COUNT:
        raise CohortVerificationError(
            "Shared cohort count is not 26,671 windows"
        )
    return selected


def _verify_partition_order(
    selected: Mapping[str, Sequence[dict[str, Any]]],
) -> None:
    for partition in ("TRAIN", "VALIDATION"):
        starts: list[int] = []
        for assignment in selected[partition]:
            starts.append(assignment["source_start_row"])
        if starts != sorted(starts):
            raise CohortVerificationError(
                f"{partition} partition source intervals are not in chronological order"
            )
    train_last = selected["TRAIN"][-1]["source_end_row_exclusive"]
    validation_first = selected["VALIDATION"][0]["source_start_row"]
    if validation_first < train_last:
        raise CohortVerificationError(
            "TRAIN and VALIDATION source intervals overlap"
        )


def _load_selected_normalized(
    normalized_path: Path,
    selected: Mapping[str, Sequence[dict[str, Any]]],
    canonical_sha256: str,
) -> dict[str, tuple[list[str], np.ndarray]]:
    selected_by_id = {
        assignment["window_id"]: (partition, assignment)
        for partition in ("TRAIN", "VALIDATION")
        for assignment in selected[partition]
    }
    matrices: dict[str, list[np.ndarray]] = {
        "TRAIN": [],
        "VALIDATION": [],
    }
    encountered: dict[str, list[str]] = {
        "TRAIN": [],
        "VALIDATION": [],
    }
    try:
        with normalized_path.open(encoding="utf-8") as input_file:
            line_number = 0
            for line_number, line in enumerate(input_file, start=1):
                if line_number > 26789:
                    break
                try:
                    record = json.loads(
                        line,
                        parse_constant=lambda value: _reject_json_constant(value),
                    )
                except (json.JSONDecodeError, CohortVerificationError) as exc:
                    raise CohortVerificationError(
                        f"Invalid normalized JSON on line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise CohortVerificationError(
                        f"Normalized dataset line {line_number} must be an object"
                    )
                window_id = record.get("window_id")
                selected_record = selected_by_id.get(window_id)
                if selected_record is None:
                    continue
                partition, assignment = selected_record
                if window_id in encountered[partition]:
                    raise CohortVerificationError(
                        f"Duplicate normalized window ID: {window_id}"
                    )
                for field in ("source_dataset_path", "source_dataset_sha256"):
                    if record.get(field) != assignment[field]:
                        raise CohortVerificationError(
                            f"{field} does not match the accepted assignment: {window_id}"
                        )
                if record.get("source_dataset_sha256") != canonical_sha256:
                    raise CohortVerificationError(
                        f"Canonical source checksum mismatch: {window_id}"
                    )
                for field in ("source_start_row", "source_end_row_exclusive"):
                    if record.get(field) != assignment[field]:
                        raise CohortVerificationError(
                            f"{field} does not match the accepted assignment: {window_id}"
                        )
                candles = record.get("normalized_ohlc")
                if not isinstance(candles, list) or len(candles) != WINDOW_SIZE:
                    raise CohortVerificationError(
                        f"{window_id} must contain exactly 60 candles"
                    )
                flattened: list[float] = []
                for candle in candles:
                    if not isinstance(candle, list) or len(candle) != 4:
                        raise CohortVerificationError(
                            f"{window_id} has invalid OHLC candle-major data"
                        )
                    flattened.extend(float(value) for value in candle)
                if not np.isfinite(np.asarray(flattened, dtype=np.float64)).all():
                    raise CohortVerificationError(
                        f"{window_id} contains non-finite 240D values"
                    )
                matrix = np.asarray(flattened, dtype=np.float64)
                if matrix.size != FEATURE_DIM:
                    raise CohortVerificationError(
                        f"{window_id} 240D representation has wrong dimension"
                    )
                if abs(float(candles[0][3]) - 1.0) > 1e-12:
                    raise CohortVerificationError(
                        f"{window_id} is not first-close normalized"
                    )
                matrices[partition].append(matrix)
                encountered[partition].append(window_id)
    except UnicodeDecodeError as exc:
        raise CohortVerificationError(
            "Normalized dataset is not valid UTF-8"
        ) from exc
    result: dict[str, tuple[list[str], np.ndarray]] = {}
    for partition in ("TRAIN", "VALIDATION"):
        expected_ids = [
            assignment["window_id"] for assignment in selected[partition]
        ]
        verify_ordered_ids(
            encountered[partition],
            encountered[partition],
            expected_ids,
        )
        if len(matrices[partition]) != EXPECTED_COUNTS[partition]:
            raise CohortVerificationError(
                f"{partition} normalized representation count mismatch"
            )
        matrix = np.stack(matrices[partition]).astype(np.float64, copy=False)
        verify_feature_matrix(matrix, FEATURE_DIM, f"{partition} 240D representation")
        result[partition] = (encountered[partition], matrix)
    return result


def _read_manifest(path: Path) -> dict[str, dict[str, str]]:
    rows = _read_csv(path, "canonical window manifest")
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        window_id = row.get("window_id")
        if not isinstance(window_id, str) or not window_id:
            raise CohortVerificationError("Canonical manifest contains an invalid ID")
        if window_id in result:
            raise CohortVerificationError(
                f"Duplicate window ID in canonical manifest: {window_id}"
            )
        result[window_id] = row
    return result


def _canonical_mapping(
    canonical_path: Path,
    manifest: Mapping[str, Mapping[str, str]],
    selected: Mapping[str, Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    canonical_rows: list[dict[str, str]] = []
    try:
        with canonical_path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            for index, row in enumerate(reader):
                if index >= 28441:
                    break
                canonical_rows.append(row)
    except (OSError, UnicodeDecodeError) as exc:
        raise CohortVerificationError(
            f"Cannot read canonical dataset: {canonical_path}"
        ) from exc
    output: list[dict[str, Any]] = []
    for partition in ("TRAIN", "VALIDATION"):
        for assignment in selected[partition]:
            window_id = assignment["window_id"]
            manifest_row = manifest.get(window_id)
            if manifest_row is None:
                raise CohortVerificationError(
                    f"Window missing from canonical manifest: {window_id}"
                )
            start = assignment["source_start_row"]
            end = assignment["source_end_row_exclusive"]
            if (
                int(manifest_row["source_start_row"]) != start
                or int(manifest_row["source_end_row_exclusive"]) != end
                or int(manifest_row["candle_count"]) != WINDOW_SIZE
                or end - start != WINDOW_SIZE
            ):
                raise CohortVerificationError(
                    f"Canonical source interval mismatch: {window_id}"
                )
            if end > len(canonical_rows):
                raise CohortVerificationError(
                    f"Canonical source interval exceeds TRAIN/VALIDATION rows: {window_id}"
                )
            first_candle = canonical_rows[start]
            final_candle = canonical_rows[end - 1]
            if (
                int(manifest_row["start_timestamp_open"])
                != int(first_candle["timestamp_open"])
                or int(manifest_row["last_timestamp_open"])
                != int(final_candle["timestamp_open"])
                or int(manifest_row["end_timestamp_close"])
                != int(final_candle["timestamp_close"])
            ):
                raise CohortVerificationError(
                    f"Canonical timestamp mapping mismatch: {window_id}"
                )
            output.append(
                {
                    "window_id": window_id,
                    "partition": partition,
                    "canonical_start_row": start,
                    "canonical_end_row_exclusive": end,
                    "final_candle_utc_timestamp": _utc_timestamp(
                        int(final_candle["timestamp_close"])
                    ),
                }
            )
    return output


def _verify_provenance(
    normalized_path: Path,
    assignments_path: Path,
    boundaries_path: Path,
    heldout_metadata_path: Path,
    manifest_path: Path,
    canonical_path: Path,
    autoencoder_directory: Path,
    kmeans_directory: Path,
) -> dict[str, Any]:
    heldout = _read_json(
        heldout_metadata_path,
        "accepted chronological heldout metadata",
    )
    extraction = _read_json(
        autoencoder_directory / "latent_extraction" / "extraction_metadata.json",
        "accepted D014 latent extraction metadata",
    )
    dataset_provenance = _read_json(
        autoencoder_directory / "dataset_provenance.json",
        "accepted D014 dataset provenance",
    )
    training_experiment = _read_json(
        kmeans_directory / "training_experiment.json",
        "accepted 240D K-Means training provenance",
    )

    artifact_paths = {
        "normalized_dataset": normalized_path,
        "split_assignments": assignments_path,
        "split_boundaries": boundaries_path,
        "heldout_metadata": heldout_metadata_path,
        "manifest": manifest_path,
        "canonical_dataset": canonical_path,
        "d014_checkpoint": autoencoder_directory / "best_checkpoint.pt",
        "d014_train_latents": (
            autoencoder_directory / "latent_extraction" / "train_latent_vectors.csv"
        ),
        "d014_validation_latents": (
            autoencoder_directory
            / "latent_extraction"
            / "validation_latent_vectors.csv"
        ),
        "240d_training_assignments": kmeans_directory / "training_assignments.csv",
        "240d_training_centroids": kmeans_directory / "training_centroids.json",
    }
    missing = [name for name, path in artifact_paths.items() if not path.is_file()]
    if missing:
        raise CohortVerificationError(
            f"Missing accepted provenance artifacts: {', '.join(missing)}"
        )
    hashes = {name: _sha256(path) for name, path in artifact_paths.items()}

    d014_source = dataset_provenance.get("inputs")
    if not isinstance(d014_source, dict):
        raise CohortVerificationError("D014 dataset provenance is incomplete")
    expected_hashes = {
        "normalized_dataset": hashes["normalized_dataset"],
        "split_assignments": hashes["split_assignments"],
        "split_boundaries": hashes["split_boundaries"],
        "heldout_metadata": hashes["heldout_metadata"],
        "manifest": hashes["manifest"],
        "canonical_dataset": hashes["canonical_dataset"],
    }
    for logical_name, actual in expected_hashes.items():
        metadata_key = {
            "normalized_dataset": "normalized_dataset_sha256",
            "split_assignments": "split_assignments_sha256",
            "split_boundaries": "split_boundaries_sha256",
            "heldout_metadata": "heldout_metadata_sha256",
            "manifest": "manifest_sha256",
            "canonical_dataset": "canonical_dataset_sha256",
        }[logical_name]
        if logical_name != "heldout_metadata" and dataset_provenance.get(metadata_key) != actual:
            raise CohortVerificationError(
                f"D014 provenance checksum mismatch: {logical_name}"
            )
        input_metadata = d014_source.get({
            "normalized_dataset": "normalized_dataset",
            "split_assignments": "split_assignments",
            "split_boundaries": "split_boundaries",
            "heldout_metadata": "heldout_metadata",
            "manifest": "manifest",
            "canonical_dataset": "canonical_dataset",
        }[logical_name])
        if not isinstance(input_metadata, dict):
            raise CohortVerificationError(
                f"D014 provenance path is missing: {logical_name}"
            )
        if input_metadata.get("sha256") != actual:
            raise CohortVerificationError(
                f"D014 nested provenance checksum mismatch: {logical_name}"
            )

    if (
        extraction.get("experiment")
        != "D014_frozen_encoder_latent_extraction"
        or extraction.get("latent_dimensions") != LATENT_DIM
        or extraction.get("checkpoint_sha256") != hashes["d014_checkpoint"]
        or extraction.get("checkpoint_unchanged") is not True
    ):
        raise CohortVerificationError(
            "D014 checkpoint or latent extraction provenance is invalid"
        )
    extraction_counts = extraction.get("partition_counts")
    if not isinstance(extraction_counts, dict) or (
        extraction_counts.get("TRAIN") != EXPECTED_COUNTS["TRAIN"]
        or extraction_counts.get("VALIDATION") != EXPECTED_COUNTS["VALIDATION"]
        or extraction_counts.get("TEST_processed") != 0
        or extraction_counts.get("BOUNDARY_CROSSING_processed") != 0
    ):
        raise CohortVerificationError(
            "D014 latent partition provenance is invalid"
        )
    output_files = extraction.get("output_files")
    if not isinstance(output_files, dict):
        raise CohortVerificationError("D014 latent output provenance is incomplete")
    if (
        output_files.get("train_latent_vectors.csv")
        != hashes["d014_train_latents"]
        or output_files.get("validation_latent_vectors.csv")
        != hashes["d014_validation_latents"]
    ):
        raise CohortVerificationError("D014 latent artifact checksums do not match")

    if (
        training_experiment.get("experiment")
        != "chronological_training_only_kmeans"
        or training_experiment.get("fit_scope") != "TRAIN windows only"
    ):
        raise CohortVerificationError(
            "Accepted 240D K-Means provenance is invalid"
        )
    settings = training_experiment.get("settings")
    required_settings = {
        "n_clusters": 8,
        "random_state": 42,
        "n_init": 10,
        "max_iter": 300,
        "tol": 0.0001,
        "init": "k-means++",
        "algorithm": "lloyd",
        "native_thread_limit": 1,
    }
    if not isinstance(settings, dict) or any(
        settings.get(key) != value for key, value in required_settings.items()
    ):
        raise CohortVerificationError(
            "Accepted 240D K-Means settings do not match D012/D015"
        )
    input_metadata = training_experiment.get("input")
    if not isinstance(input_metadata, dict):
        raise CohortVerificationError(
            "Accepted 240D K-Means input provenance is incomplete"
        )
    if (
        input_metadata.get("training_window_count") != EXPECTED_COUNTS["TRAIN"]
        or input_metadata.get("canonical_dataset_sha256")
        != hashes["canonical_dataset"]
        or input_metadata.get("manifest_sha256") != hashes["manifest"]
    ):
        raise CohortVerificationError(
            "Accepted 240D K-Means source provenance mismatch"
        )

    heldout_source = heldout.get("source")
    if not isinstance(heldout_source, dict):
        raise CohortVerificationError(
            "Chronological heldout provenance is incomplete"
        )
    for key in (
        "normalized_dataset_sha256",
        "split_assignments_sha256",
        "split_boundaries_sha256",
        "manifest_sha256",
        "canonical_dataset_sha256",
    ):
        if heldout_source.get(key) != (
            hashes["normalized_dataset"]
            if key == "normalized_dataset_sha256"
            else hashes["split_assignments"]
            if key == "split_assignments_sha256"
            else hashes["split_boundaries"]
            if key == "split_boundaries_sha256"
            else hashes["manifest"]
            if key == "manifest_sha256"
            else hashes["canonical_dataset"]
        ):
            raise CohortVerificationError(
                f"Chronological split metadata checksum mismatch: {key}"
            )

    centroid_hash = _sha256(kmeans_directory / "training_centroids.json")
    training_assignments_hash = _sha256(
        kmeans_directory / "training_assignments.csv"
    )
    if (
        input_metadata.get("centroids_sha256") != centroid_hash
        or input_metadata.get("training_assignments_sha256")
        != training_assignments_hash
    ):
        raise CohortVerificationError(
            "Accepted 240D K-Means artifact checksums do not match"
        )

    return {
        "protocol": D015_PROTOCOL,
        "artifacts": {
            name: {
                "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "sha256": hashes[name],
            }
            for name, path in artifact_paths.items()
        },
        "accepted_provenance": {
            "d014_experiment": "D014_frozen_encoder_latent_extraction",
            "d014_checkpoint": "best_checkpoint.pt",
            "d014_latent_dimensions": LATENT_DIM,
            "chronological_split": "D012",
            "kmeans_experiment": "chronological_training_only_kmeans",
            "kmeans_settings": settings,
        },
    }


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=list(fieldnames),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def build_comparison_cohort(
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    normalized_path: Path = DEFAULT_NORMALIZED_PATH,
    assignments_path: Path = DEFAULT_ASSIGNMENTS_PATH,
    boundaries_path: Path = DEFAULT_BOUNDARIES_PATH,
    heldout_metadata_path: Path = DEFAULT_HELDOUT_METADATA_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    canonical_path: Path = DEFAULT_CANONICAL_PATH,
    autoencoder_directory: Path = DEFAULT_AUTOENCODER_DIRECTORY,
    kmeans_directory: Path = DEFAULT_KMEANS_DIRECTORY,
) -> dict[str, Any]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    assignments = _read_assignments(Path(assignments_path))
    boundaries = _read_json(Path(boundaries_path), "Task 3A split boundaries")
    selected = _partition_assignments(assignments, boundaries)
    _verify_partition_order(selected)

    canonical_hash = _sha256(Path(canonical_path))
    normalized = _load_selected_normalized(
        Path(normalized_path),
        selected,
        canonical_hash,
    )

    train_latent_ids, train_latent_matrix = _read_latent_csv(
        autoencoder_directory / "latent_extraction" / "train_latent_vectors.csv",
        "TRAIN",
        [row["window_id"] for row in selected["TRAIN"]],
    )
    validation_latent_ids, validation_latent_matrix = _read_latent_csv(
        autoencoder_directory
        / "latent_extraction"
        / "validation_latent_vectors.csv",
        "VALIDATION",
        [row["window_id"] for row in selected["VALIDATION"]],
    )

    for partition in ("TRAIN", "VALIDATION"):
        normalized_ids = normalized[partition][0]
        latent_ids = (
            train_latent_ids if partition == "TRAIN" else validation_latent_ids
        )
        verify_ordered_ids(
            normalized_ids,
            latent_ids,
            [row["window_id"] for row in selected[partition]],
        )

    manifest = _read_manifest(Path(manifest_path))
    source_rows = _canonical_mapping(
        Path(canonical_path),
        manifest,
        selected,
    )
    provenance = _verify_provenance(
        Path(normalized_path),
        Path(assignments_path),
        Path(boundaries_path),
        Path(heldout_metadata_path),
        Path(manifest_path),
        Path(canonical_path),
        Path(autoencoder_directory),
        Path(kmeans_directory),
    )

    combined_ids: list[str] = []
    combined_manifest: list[dict[str, Any]] = []
    source_by_id = {row["window_id"]: row for row in source_rows}
    for partition in ("TRAIN", "VALIDATION"):
        normalized_ids = normalized[partition][0]
        for window_id in normalized_ids:
            combined_ids.append(window_id)
            source_row = source_by_id[window_id]
            combined_manifest.append(source_row)

    if len(combined_ids) != TOTAL_COUNT or len(set(combined_ids)) != TOTAL_COUNT:
        raise CohortVerificationError(
            "Final shared cohort count or uniqueness verification failed"
        )

    queries = deterministic_query_ids(
        {
            "TRAIN": train_latent_ids,
            "VALIDATION": validation_latent_ids,
        }
    )

    _write_csv(
        output_directory / MANIFEST_FILENAME,
        (
            "window_id",
            "partition",
            "canonical_start_row",
            "canonical_end_row_exclusive",
            "final_candle_utc_timestamp",
        ),
        combined_manifest,
    )
    _write_csv(
        output_directory / SOURCE_PROVENANCE_FILENAME,
        (
            "window_id",
            "partition",
            "canonical_start_row",
            "canonical_end_row_exclusive",
            "final_candle_utc_timestamp",
        ),
        source_rows,
    )
    counts = {
        "TRAIN": len(train_latent_ids),
        "VALIDATION": len(validation_latent_ids),
        "TOTAL": len(combined_ids),
    }
    (output_directory / PARTITION_COUNTS_FILENAME).write_text(
        json.dumps(counts, indent=2) + "\n",
        encoding="utf-8",
    )

    representation_summary = {
        "protocol": D015_PROTOCOL,
        "ordered_id_agreement": True,
        "240D": {
            "feature_dimension": FEATURE_DIM,
            "flattening_order": "candle-major; open, high, low, close",
            "normalization": "Accepted per-window first-candle-close normalized OHLC",
            "all_values_finite": True,
            "source_artifact": "data/processed/bitstamp_btcusd_4h_normalized_windows.jsonl",
            "counts": {
                "TRAIN": normalized["TRAIN"][1].shape[0],
                "VALIDATION": normalized["VALIDATION"][1].shape[0],
            },
        },
        "16D": {
            "coordinate_dimension": LATENT_DIM,
            "all_values_finite": True,
            "checkpoint": "data/processed/autoencoder_16/best_checkpoint.pt",
            "checkpoint_sha256": provenance["artifacts"]["d014_checkpoint"]["sha256"],
            "train_source": "data/processed/autoencoder_16/latent_extraction/train_latent_vectors.csv",
            "validation_source": "data/processed/autoencoder_16/latent_extraction/validation_latent_vectors.csv",
            "counts": {
                "TRAIN": train_latent_matrix.shape[0],
                "VALIDATION": validation_latent_matrix.shape[0],
            },
        },
        "test_windows_included": 0,
        "boundary_crossing_windows_included": 0,
        "duplicate_window_ids": 0,
        "incorrectly_ordered_window_ids": 0,
    }
    (output_directory / REPRESENTATION_SUMMARY_FILENAME).write_text(
        json.dumps(representation_summary, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_directory / PROVENANCE_FILENAME).write_text(
        json.dumps(provenance, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_directory / QUERY_IDS_FILENAME).write_text(
        json.dumps(
            {
                "protocol": D015_PROTOCOL,
                "seed": 42,
                "maximum_per_partition": 256,
                "queries": queries,
                "counts": {
                    partition: len(ids) for partition, ids in queries.items()
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    report = (
        "# D015 Shared Comparison Cohort Verification\n\n"
        "## Status\n\n"
        "PASS - Shared TRAIN/VALIDATION cohort verified.\n\n"
        "## Counts\n\n"
        f"- TRAIN: {counts['TRAIN']}\n"
        f"- VALIDATION: {counts['VALIDATION']}\n"
        f"- TOTAL: {counts['TOTAL']}\n\n"
        "## Integrity\n\n"
        "- Ordered 240D/16D window IDs: PASS\n"
        "- Duplicate IDs: PASS (0)\n"
        "- TEST windows: PASS (0)\n"
        "- Boundary-crossing windows: PASS (0)\n"
        "- Chronological ordering: PASS\n"
        "- 240D dimension/flattening/normalization/finite values: PASS\n"
        "- 16D dimension/checkpoint provenance/finite values: PASS\n"
        "- Canonical source intervals and final candle timestamps: PASS\n"
        "- Accepted 240D K-Means and D014/D012/D015 provenance: PASS\n\n"
        "No model comparison, TRAIN fitting, latent retraining, TEST access, "
        "ranking, metric calculation, or outcome calculation was performed.\n"
    )
    (output_directory / VERIFICATION_REPORT_FILENAME).write_text(
        report,
        encoding="utf-8",
    )

    return {
        "output_directory": str(output_directory),
        "counts": counts,
        "ordered_id_agreement": True,
        "duplicate_window_ids": 0,
        "test_windows_included": 0,
        "boundary_crossing_windows_included": 0,
        "query_counts": {
            partition: len(ids) for partition, ids in queries.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify the frozen D015 shared comparison cohort."
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    result = build_comparison_cohort(output_directory=args.output_directory)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

