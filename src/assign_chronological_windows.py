from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.cluster_normalized_windows import _atomic_write, _finite_window
from src.fit_chronological_kmeans import (
    ChronologicalClusteringError,
    _read_split_assignments,
    _read_split_boundaries,
)
from src.generate_bitstamp_windows import (
    DEFAULT_WINDOW_SIZE,
    OUTPUT_PATH as CANONICAL_MANIFEST_PATH,
    PROJECT_ROOT,
)
from src.normalize_bitstamp_windows import OUTPUT_PATH as NORMALIZED_DATASET_PATH
from src.plan_chronological_split import (
    ASSIGNMENTS_FILENAME as SPLIT_ASSIGNMENTS_FILENAME,
    BOUNDARIES_FILENAME as SPLIT_BOUNDARIES_FILENAME,
)


DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)
DEFAULT_SPLIT_ASSIGNMENTS_PATH = (
    DEFAULT_OUTPUT_DIRECTORY / SPLIT_ASSIGNMENTS_FILENAME
)
DEFAULT_SPLIT_BOUNDARIES_PATH = (
    DEFAULT_OUTPUT_DIRECTORY / SPLIT_BOUNDARIES_FILENAME
)
TRAINING_CENTROIDS_FILENAME = "training_centroids.json"
TRAINING_EXPERIMENT_FILENAME = "training_experiment.json"
VALIDATION_ASSIGNMENTS_FILENAME = "validation_assignments.csv"
TEST_ASSIGNMENTS_FILENAME = "test_assignments.csv"
VALIDATION_COUNTS_FILENAME = "validation_cluster_counts.json"
TEST_COUNTS_FILENAME = "test_cluster_counts.json"
ASSIGNMENT_METADATA_FILENAME = "heldout_assignment_metadata.json"
ASSIGNMENT_REPORT_FILENAME = "heldout_assignment_report.md"

_ASSIGNMENT_COLUMNS = [
    "window_id",
    "partition",
    "cluster",
    "nearest_distance",
    "source_start_row",
    "source_end_row_exclusive",
    "source_dataset_path",
    "source_dataset_sha256",
]
_MANIFEST_COLUMNS = {
    "window_id",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
    "window_size",
}


class HeldoutAssignmentError(ValueError):
    """Raised when frozen-centroid held-out assignment inputs fail validation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number {value}")


def euclidean_distances(
    features: np.ndarray,
    centroids: np.ndarray,
) -> np.ndarray:
    """Calculate Euclidean distances from each feature row to every centroid."""
    if features.ndim != 2 or centroids.ndim != 2:
        raise HeldoutAssignmentError("Features and centroids must be matrices")
    if features.shape[1] != centroids.shape[1]:
        raise HeldoutAssignmentError(
            "Feature and centroid dimensions do not match"
        )
    if features.shape[0] == 0:
        return np.asarray([], dtype=np.float64).reshape(0, centroids.shape[0])
    if not np.isfinite(features).all() or not np.isfinite(centroids).all():
        raise HeldoutAssignmentError("Features or centroids are non-finite")
    differences = features[:, np.newaxis, :] - centroids[np.newaxis, :, :]
    distances = np.sqrt(np.sum(differences * differences, axis=2))
    if not np.isfinite(distances).all():
        raise HeldoutAssignmentError("Euclidean distances are non-finite")
    return distances


def nearest_centroid(
    features: np.ndarray,
    centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nearest cluster IDs and distances; ties use lowest cluster ID."""
    distances = euclidean_distances(features, centroids)
    if distances.shape[0] == 0:
        raise HeldoutAssignmentError("Partition contains no feature windows")
    labels = np.argmin(distances, axis=1).astype(np.int64)
    nearest_distances = distances[np.arange(distances.shape[0]), labels]
    return labels, nearest_distances


def _read_centroids(
    centroids_path: Path,
    experiment_path: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    centroids_hash = _sha256(centroids_path)
    try:
        payload = json.loads(
            centroids_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
        experiment = json.loads(
            experiment_path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HeldoutAssignmentError(
            "Cannot read Task 3B centroid or experiment provenance"
        ) from exc

    if (
        not isinstance(payload, dict)
        or payload.get("shape") != [8, 240]
        or payload.get("feature_order") != ["open", "high", "low", "close"]
        or payload.get("flattening_order")
        != "candle-major; each candle is open, high, low, close"
        or not isinstance(payload.get("centroids"), list)
        or len(payload["centroids"]) != 8
    ):
        raise HeldoutAssignmentError(
            "Task 3B centroid payload has an invalid shape or feature order"
        )
    if (
        not isinstance(experiment, dict)
        or experiment.get("experiment")
        != "chronological_training_only_kmeans"
        or experiment.get("fit_scope") != "TRAIN windows only"
    ):
        raise HeldoutAssignmentError(
            "Task 3B experiment metadata is not a training-only fit"
        )

    try:
        recorded_centroid_hash = experiment["input"]["centroids_sha256"]
        centroid_shape = experiment["centroid_shape"]
        settings = experiment["settings"]
    except (KeyError, TypeError) as exc:
        raise HeldoutAssignmentError(
            "Task 3B experiment lacks centroid provenance"
        ) from exc
    if (
        recorded_centroid_hash != centroids_hash
        or centroid_shape != [8, 240]
        or settings.get("n_clusters") != 8
    ):
        raise HeldoutAssignmentError(
            "Task 3B centroid checksum or shape does not match its experiment"
        )

    matrix: list[list[float]] = []
    for cluster, item in enumerate(payload["centroids"]):
        if not isinstance(item, dict) or item.get("cluster") != cluster:
            raise HeldoutAssignmentError(
                "Task 3B centroid cluster IDs must be ordered 0 through 7"
            )
        coordinates = item.get("coordinates")
        if not isinstance(coordinates, list) or len(coordinates) != 240:
            raise HeldoutAssignmentError(
                "Each Task 3B centroid must contain exactly 240 coordinates"
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(float(value))
            for value in coordinates
        ):
            raise HeldoutAssignmentError(
                "Task 3B centroid contains a non-finite coordinate"
            )
        matrix.append([float(value) for value in coordinates])
    return np.asarray(matrix, dtype=np.float64), experiment


def _read_manifest(
    manifest_path: Path,
    split_metadata: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    provenance = split_metadata["provenance"]
    if _sha256(manifest_path) != provenance["manifest_sha256"]:
        raise HeldoutAssignmentError(
            "Canonical window manifest checksum does not match Task 3A"
        )
    manifest: dict[str, dict[str, Any]] = {}
    try:
        with manifest_path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None or not _MANIFEST_COLUMNS.issubset(
                reader.fieldnames
            ):
                raise HeldoutAssignmentError(
                    "Canonical window manifest is missing required provenance"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                if not window_id:
                    raise HeldoutAssignmentError(
                        f"Manifest row {row_number} has no window_id"
                    )
                if window_id in manifest:
                    raise HeldoutAssignmentError(
                        f"Duplicate window_id in manifest: {window_id}"
                    )
                try:
                    start = int(row["source_start_row"])
                    end = int(row["source_end_row_exclusive"])
                    window_size = int(row["window_size"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise HeldoutAssignmentError(
                        f"Invalid manifest source range at row {row_number}"
                    ) from exc
                if (
                    start < 0
                    or end - start != DEFAULT_WINDOW_SIZE
                    or window_size != DEFAULT_WINDOW_SIZE
                ):
                    raise HeldoutAssignmentError(
                        f"Invalid 60-candle manifest row {row_number}"
                    )
                manifest[window_id] = {
                    "source_dataset_path": row["source_dataset_path"],
                    "source_dataset_sha256": row["source_dataset_sha256"],
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                }
    except csv.Error as exc:
        raise HeldoutAssignmentError(
            f"Malformed canonical window manifest: {manifest_path}"
        ) from exc
    return manifest


def _load_partition(
    normalized_dataset_path: Path,
    split_assignments: dict[str, dict[str, Any]],
    manifest: dict[str, dict[str, Any]],
    partition: str,
    split_metadata: dict[str, Any],
) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    selected_ids = {
        window_id
        for window_id, assignment in split_assignments.items()
        if assignment["partition"] == partition
    }
    if not selected_ids:
        raise HeldoutAssignmentError(
            f"Task 3A has no {partition} windows"
        )

    canonical_provenance = split_metadata["provenance"]
    ids: list[str] = []
    matrix: list[list[float]] = []
    provenance: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        with normalized_dataset_path.open(
            encoding="utf-8",
        ) as normalized_file:
            for line_number, line in enumerate(normalized_file, start=1):
                try:
                    record = json.loads(
                        line,
                        parse_constant=_reject_json_constant,
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    raise HeldoutAssignmentError(
                        f"Invalid normalized JSON on line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise HeldoutAssignmentError(
                        f"Normalized dataset line {line_number} must be an object"
                    )
                window_id = record.get("window_id")
                if not isinstance(window_id, str) or not window_id:
                    raise HeldoutAssignmentError(
                        f"Normalized dataset line {line_number} has an invalid window_id"
                    )
                if window_id in seen:
                    raise HeldoutAssignmentError(
                        f"Duplicate normalized window_id: {window_id}"
                    )
                assignment = split_assignments.get(window_id)
                if assignment is None:
                    raise HeldoutAssignmentError(
                        f"Unknown normalized window_id: {window_id}"
                    )
                for field in (
                    "source_dataset_path",
                    "source_dataset_sha256",
                    "source_start_row",
                    "source_end_row_exclusive",
                ):
                    if record.get(field) != assignment[field]:
                        raise HeldoutAssignmentError(
                            f"{field} does not match split assignment for "
                            f"{window_id}"
                        )
                manifest_record = manifest.get(window_id)
                if manifest_record is None:
                    raise HeldoutAssignmentError(
                        f"Normalized window {window_id} is missing from the manifest"
                    )
                for field, value in manifest_record.items():
                    if record.get(field) != value:
                        raise HeldoutAssignmentError(
                            f"{field} does not match manifest for {window_id}"
                        )
                if assignment["source_dataset_sha256"] != canonical_provenance[
                    "canonical_dataset_sha256"
                ]:
                    raise HeldoutAssignmentError(
                        f"Canonical provenance mismatch for {window_id}"
                    )
                seen.add(window_id)
                if window_id in selected_ids:
                    ids.append(window_id)
                    matrix.append(_finite_window(record, line_number))
                    provenance.append(assignment)
    except UnicodeDecodeError as exc:
        raise HeldoutAssignmentError(
            f"Normalized dataset is not valid UTF-8: {normalized_dataset_path}"
        ) from exc

    missing = selected_ids - set(ids)
    if missing:
        raise HeldoutAssignmentError(
            f"{partition} partition is missing {len(missing)} normalized window(s)"
        )
    if set(ids) != selected_ids:
        raise HeldoutAssignmentError(
            f"{partition} feature windows do not exactly match split assignments"
        )
    feature_matrix = np.asarray(matrix, dtype=np.float64)
    expected_shape = (len(selected_ids), DEFAULT_WINDOW_SIZE * 4)
    if feature_matrix.shape != expected_shape:
        raise HeldoutAssignmentError(
            f"Expected {partition} feature shape {expected_shape}"
        )
    if not np.isfinite(feature_matrix).all():
        raise HeldoutAssignmentError(
            f"{partition} feature matrix contains non-finite values"
        )
    return ids, feature_matrix, provenance


def _assignment_csv(
    partition: str,
    ids: list[str],
    labels: np.ndarray,
    distances: np.ndarray,
    provenance: list[dict[str, Any]],
) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=_ASSIGNMENT_COLUMNS,
        lineterminator="\n",
    )
    writer.writeheader()
    for window_id, label, distance, source in zip(
        ids,
        labels,
        distances,
        provenance,
    ):
        writer.writerow(
            {
                "window_id": window_id,
                "partition": partition,
                "cluster": int(label),
                "nearest_distance": repr(float(distance)),
                "source_start_row": source["source_start_row"],
                "source_end_row_exclusive": source["source_end_row_exclusive"],
                "source_dataset_path": source["source_dataset_path"],
                "source_dataset_sha256": source["source_dataset_sha256"],
            }
        )
    return output.getvalue()


def _counts_payload(
    partition: str,
    ids: list[str],
    labels: np.ndarray,
) -> dict[str, Any]:
    sizes = Counter(int(label) for label in labels)
    counts = {
        cluster: sizes.get(cluster, 0)
        for cluster in range(8)
    }
    if len(ids) != sum(counts.values()):
        raise HeldoutAssignmentError(
            f"{partition} cluster counts do not sum to the assignment count"
        )
    return {
        "partition": partition,
        "window_count": len(ids),
        "cluster_counts": [
            {"cluster": cluster, "window_count": counts[cluster]}
            for cluster in range(8)
        ],
    }


def _build_report(
    metadata: dict[str, Any],
    validation_counts: dict[str, Any],
    test_counts: dict[str, Any],
) -> str:
    lines = [
        "# Chronological Frozen-Centroid Held-Out Assignment",
        "",
        "VALIDATION and TEST windows are assigned to the frozen Task 3B ",
        "training-only centroids. No centroids are fitted or updated.",
        "",
        f"- Validation windows: {validation_counts['window_count']:,}",
        f"- Test windows: {test_counts['window_count']:,}",
        "",
        "## Assignment method",
        "",
        "- Metric: Euclidean distance",
        "- Centroids: frozen Task 3B training-only centroids",
        "- Tie-breaking: lowest cluster ID",
        "- Future outcomes: not calculated",
        "",
        "## Cluster membership",
        "",
        "| Cluster | Validation | Test |",
        "|---:|---:|---:|",
    ]
    validation_by_cluster = {
        item["cluster"]: item["window_count"]
        for item in validation_counts["cluster_counts"]
    }
    test_by_cluster = {
        item["cluster"]: item["window_count"]
        for item in test_counts["cluster_counts"]
    }
    for cluster in range(8):
        lines.append(
            f"| {cluster} | {validation_by_cluster[cluster]:,} | "
            f"{test_by_cluster[cluster]:,} |"
        )
    lines.extend(
        [
            "",
            "## Provenance",
            "",
            f"- Task 3B centroids SHA-256: "
            f"`{metadata['source']['centroids_sha256']}`",
            f"- Task 3B experiment SHA-256: "
            f"`{metadata['source']['training_experiment_sha256']}`",
            f"- Normalized windows SHA-256: "
            f"`{metadata['source']['normalized_dataset_sha256']}`",
            f"- Split assignments SHA-256: "
            f"`{metadata['source']['split_assignments_sha256']}`",
            f"- Split boundaries SHA-256: "
            f"`{metadata['source']['split_boundaries_sha256']}`",
            f"- Canonical manifest SHA-256: "
            f"`{metadata['source']['manifest_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def assign_heldout_windows(
    normalized_dataset_path: Path = NORMALIZED_DATASET_PATH,
    split_assignments_path: Path = DEFAULT_SPLIT_ASSIGNMENTS_PATH,
    split_boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    training_centroids_path: Path = (
        DEFAULT_OUTPUT_DIRECTORY / TRAINING_CENTROIDS_FILENAME
    ),
    training_experiment_path: Path = (
        DEFAULT_OUTPUT_DIRECTORY / TRAINING_EXPERIMENT_FILENAME
    ),
    manifest_path: Path = CANONICAL_MANIFEST_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Assign VALIDATION and TEST windows to frozen Task 3B centroids."""
    normalized_dataset_path = Path(normalized_dataset_path)
    split_assignments_path = Path(split_assignments_path)
    split_boundaries_path = Path(split_boundaries_path)
    training_centroids_path = Path(training_centroids_path)
    training_experiment_path = Path(training_experiment_path)
    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)
    project_root = Path(project_root)

    hashes_before = {
        "normalized_dataset_sha256": _sha256(normalized_dataset_path),
        "split_assignments_sha256": _sha256(split_assignments_path),
        "split_boundaries_sha256": _sha256(split_boundaries_path),
        "centroids_sha256": _sha256(training_centroids_path),
        "training_experiment_sha256": _sha256(training_experiment_path),
        "manifest_sha256": _sha256(manifest_path),
    }
    split_metadata = _read_split_boundaries(split_boundaries_path)
    split_assignments = _read_split_assignments(
        split_assignments_path,
        split_metadata,
    )
    if split_metadata["provenance"]["manifest_sha256"] != hashes_before[
        "manifest_sha256"
    ]:
        raise HeldoutAssignmentError(
            "Manifest checksum does not match Task 3A provenance"
        )
    centroids, training_experiment = _read_centroids(
        training_centroids_path,
        training_experiment_path,
    )
    manifest = _read_manifest(manifest_path, split_metadata)

    heldout_results: dict[str, dict[str, Any]] = {}
    payloads: dict[str, str] = {}
    for partition, filename in (
        ("VALIDATION", VALIDATION_ASSIGNMENTS_FILENAME),
        ("TEST", TEST_ASSIGNMENTS_FILENAME),
    ):
        ids, matrix, provenance = _load_partition(
            normalized_dataset_path,
            split_assignments,
            manifest,
            partition,
            split_metadata,
        )
        labels, distances = nearest_centroid(matrix, centroids)
        if len(ids) != split_metadata["counts"][partition.lower()]:
            raise HeldoutAssignmentError(
                f"{partition} assignment count does not match Task 3A"
            )
        payloads[filename] = _assignment_csv(
            partition,
            ids,
            labels,
            distances,
            provenance,
        )
        counts_payload = _counts_payload(partition, ids, labels)
        heldout_results[partition] = {
            "ids": ids,
            "labels": labels,
            "distances": distances,
            "counts": counts_payload,
        }

    validation = heldout_results["VALIDATION"]
    test = heldout_results["TEST"]
    metadata = {
        "experiment": "chronological_frozen_centroid_assignment",
        "source": {
            **hashes_before,
            "normalized_dataset_path": normalized_dataset_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "split_assignments_path": split_assignments_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "split_boundaries_path": split_boundaries_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "training_centroids_path": training_centroids_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "training_experiment_path": training_experiment_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "manifest_path": manifest_path.resolve().relative_to(
                project_root.resolve()
            ).as_posix(),
            "canonical_dataset_sha256": split_metadata["provenance"][
                "canonical_dataset_sha256"
            ],
        },
        "assignment": {
            "method": "Euclidean nearest-centroid",
            "distance_metric": "Euclidean",
            "tie_breaking": "lowest cluster ID",
            "centroids_modified": False,
            "kmeans_fit_called": False,
            "future_returns_calculated": False,
        },
        "features": {
            "window_shape": [DEFAULT_WINDOW_SIZE, 4],
            "flattened_features": 240,
            "field_order": ["open", "high", "low", "close"],
            "flattening_order": "candle-major; each candle is open, high, low, close",
            "normalization": "Reuse accepted per-window first-candle-close normalized values",
            "volume_included": False,
        },
        "partition_counts": {
            "validation": len(validation["ids"]),
            "test": len(test["ids"]),
        },
        "cluster_counts": {
            "validation": validation["counts"]["cluster_counts"],
            "test": test["counts"]["cluster_counts"],
        },
    }

    if {
        "normalized_dataset_sha256": _sha256(normalized_dataset_path),
        "split_assignments_sha256": _sha256(split_assignments_path),
        "split_boundaries_sha256": _sha256(split_boundaries_path),
        "centroids_sha256": _sha256(training_centroids_path),
        "training_experiment_sha256": _sha256(training_experiment_path),
        "manifest_sha256": _sha256(manifest_path),
    } != hashes_before:
        raise HeldoutAssignmentError(
            "An assignment input changed while held-out assignment was running"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        output_directory / VALIDATION_ASSIGNMENTS_FILENAME,
        payloads[VALIDATION_ASSIGNMENTS_FILENAME],
    )
    _atomic_write(
        output_directory / TEST_ASSIGNMENTS_FILENAME,
        payloads[TEST_ASSIGNMENTS_FILENAME],
    )
    validation_counts_text = json.dumps(
        validation["counts"],
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
    ) + "\n"
    test_counts_text = json.dumps(
        test["counts"],
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
    ) + "\n"
    _atomic_write(
        output_directory / VALIDATION_COUNTS_FILENAME,
        validation_counts_text,
    )
    _atomic_write(
        output_directory / TEST_COUNTS_FILENAME,
        test_counts_text,
    )
    _atomic_write(
        output_directory / ASSIGNMENT_METADATA_FILENAME,
        json.dumps(
            metadata,
            ensure_ascii=True,
            allow_nan=False,
            indent=2,
        ) + "\n",
    )
    _atomic_write(
        output_directory / ASSIGNMENT_REPORT_FILENAME,
        _build_report(
            metadata,
            validation["counts"],
            test["counts"],
        ),
    )
    return metadata


# Compatibility aliases for callers that use a more explicit function name.
assign_chronological_windows = assign_heldout_windows
assign_validation_test_windows = assign_heldout_windows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Assign chronological held-out windows to frozen Task 3B centroids."
    )
    parser.add_argument(
        "--normalized-dataset",
        type=Path,
        default=NORMALIZED_DATASET_PATH,
    )
    parser.add_argument(
        "--split-assignments",
        type=Path,
        default=DEFAULT_SPLIT_ASSIGNMENTS_PATH,
    )
    parser.add_argument(
        "--split-boundaries",
        type=Path,
        default=DEFAULT_SPLIT_BOUNDARIES_PATH,
    )
    parser.add_argument(
        "--training-centroids",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY / TRAINING_CENTROIDS_FILENAME,
    )
    parser.add_argument(
        "--training-experiment",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY / TRAINING_EXPERIMENT_FILENAME,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=CANONICAL_MANIFEST_PATH,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        result = assign_heldout_windows(
            args.normalized_dataset,
            args.split_assignments,
            args.split_boundaries,
            args.training_centroids,
            args.training_experiment,
            args.manifest,
            args.output_directory,
        )
    except (
        OSError,
        ChronologicalClusteringError,
        HeldoutAssignmentError,
        ValueError,
    ) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(
        "VALIDATION/TEST ASSIGNMENTS: "
        f"{result['partition_counts']['validation']}/"
        f"{result['partition_counts']['test']}"
    )
    print(f"OUTPUT DIRECTORY: {args.output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
