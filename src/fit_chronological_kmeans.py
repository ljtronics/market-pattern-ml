from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.cluster_normalized_windows import (
    KMEANS_SETTINGS,
    ClusteringError,
    _atomic_write,
    _finite_window,
)
from src.generate_bitstamp_windows import DEFAULT_WINDOW_SIZE, PROJECT_ROOT
from src.normalize_bitstamp_windows import OUTPUT_PATH as NORMALIZED_DATASET_PATH
from src.plan_chronological_split import (
    ASSIGNMENTS_FILENAME as SPLIT_ASSIGNMENTS_FILENAME,
    BOUNDARIES_FILENAME as SPLIT_BOUNDARIES_FILENAME,
    _partition_for_window,
    split_row_boundaries,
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
TRAINING_ASSIGNMENTS_FILENAME = "training_assignments.csv"
TRAINING_CENTROIDS_FILENAME = "training_centroids.json"
TRAINING_COUNTS_FILENAME = "training_cluster_counts.json"
TRAINING_EXPERIMENT_FILENAME = "training_experiment.json"
TRAINING_REPORT_FILENAME = "training_report.md"
_SPLIT_ASSIGNMENT_COLUMNS = {
    "window_id",
    "partition",
    "source_start_row",
    "source_end_row_exclusive",
    "window_size",
    "source_dataset_path",
    "source_dataset_sha256",
}
_TRAINING_ASSIGNMENT_COLUMNS = [
    "window_id",
    "partition",
    "cluster",
    "source_start_row",
    "source_end_row_exclusive",
    "source_dataset_path",
    "source_dataset_sha256",
]
_PARTITIONS = ("TRAIN", "VALIDATION", "TEST")
_ALL_PARTITIONS = (*_PARTITIONS, "BOUNDARY_CROSSING")
_FEATURE_ORDER = ["open", "high", "low", "close"]


class ChronologicalClusteringError(ValueError):
    """Raised when chronological training inputs fail validation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number {value}")


def _read_split_boundaries(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            metadata = json.load(input_file, parse_constant=_reject_json_constant)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ChronologicalClusteringError(
            f"Cannot read Task 3A split metadata: {path}"
        ) from exc
    if not isinstance(metadata, dict) or metadata.get(
        "split_planner"
    ) != "chronological_window_split":
        raise ChronologicalClusteringError(
            "Split metadata does not describe the Task 3A chronological plan"
        )

    try:
        row_count = metadata["canonical_row_count"]
        partition_metadata = metadata["partitions"]
        counts = metadata["counts"]
        provenance = metadata["provenance"]
        if (
            isinstance(row_count, bool)
            or not isinstance(row_count, int)
            or row_count < 0
            or not isinstance(partition_metadata, dict)
            or not isinstance(counts, dict)
            or not isinstance(provenance, dict)
        ):
            raise TypeError
        expected_train_end, expected_validation_end = split_row_boundaries(
            row_count
        )
        expected_ranges = {
            "TRAIN": (0, expected_train_end),
            "VALIDATION": (expected_train_end, expected_validation_end),
            "TEST": (expected_validation_end, row_count),
        }
        partition_ranges: dict[str, tuple[int, int]] = {}
        for partition, expected_range in expected_ranges.items():
            item = partition_metadata[partition]
            start = item["start_row"]
            end = item["end_row_exclusive"]
            if (
                isinstance(start, bool)
                or not isinstance(start, int)
                or isinstance(end, bool)
                or not isinstance(end, int)
                or (start, end) != expected_range
            ):
                raise TypeError
            partition_ranges[partition] = (start, end)
        for field in (
            "canonical_dataset_path",
            "canonical_dataset_sha256",
            "manifest_path",
            "manifest_sha256",
        ):
            if not isinstance(provenance.get(field), str) or not provenance[field]:
                raise TypeError
        if not isinstance(counts.get("total_windows"), int):
            raise TypeError
        if counts.get("all_windows_accounted_for") is not True:
            raise TypeError
    except (KeyError, TypeError, ValueError) as exc:
        raise ChronologicalClusteringError(
            "Task 3A split metadata has invalid boundaries, counts, or provenance"
        ) from exc

    metadata["_partition_ranges"] = partition_ranges
    return metadata


def _read_split_assignments(
    path: Path,
    metadata: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    assignments: dict[str, dict[str, Any]] = {}
    counts = Counter()
    provenance = metadata["provenance"]
    partition_ranges = metadata["_partition_ranges"]
    try:
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if (
                reader.fieldnames is None
                or not _SPLIT_ASSIGNMENT_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ChronologicalClusteringError(
                    "Task 3A assignments are missing required columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                partition = row.get("partition")
                source_path = row.get("source_dataset_path")
                source_hash = row.get("source_dataset_sha256")
                if (
                    not window_id
                    or partition not in _ALL_PARTITIONS
                    or not source_path
                    or source_path != provenance["canonical_dataset_path"]
                    or source_hash != provenance["canonical_dataset_sha256"]
                ):
                    raise ChronologicalClusteringError(
                        f"Invalid split assignment provenance at row {row_number}"
                    )
                if window_id in assignments:
                    raise ChronologicalClusteringError(
                        f"Duplicate split assignment for {window_id}"
                    )
                try:
                    start = int(row["source_start_row"])
                    end = int(row["source_end_row_exclusive"])
                    window_size = int(row["window_size"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ChronologicalClusteringError(
                        f"Invalid source range in split assignment row {row_number}"
                    ) from exc
                expected_partition = _partition_for_window(
                    start,
                    end,
                    partition_ranges,
                )
                if (
                    start < 0
                    or end > metadata["canonical_row_count"]
                    or end - start != DEFAULT_WINDOW_SIZE
                    or window_size != DEFAULT_WINDOW_SIZE
                    or partition != expected_partition
                ):
                    raise ChronologicalClusteringError(
                        f"Invalid 60-candle partition assignment at row {row_number}"
                    )
                assignments[window_id] = {
                    "partition": partition,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "source_dataset_path": source_path,
                    "source_dataset_sha256": source_hash,
                }
                counts[partition] += 1
    except csv.Error as exc:
        raise ChronologicalClusteringError(
            f"Malformed Task 3A assignments: {path}"
        ) from exc

    expected_counts = metadata["counts"]
    if (
        len(assignments) != expected_counts["total_windows"]
        or sum(counts[partition] for partition in _PARTITIONS)
        != expected_counts.get("assigned_windows")
        or any(
            counts[partition] != expected_counts.get(partition.lower())
            for partition in _PARTITIONS
        )
        or counts["BOUNDARY_CROSSING"]
        != expected_counts.get("boundary_crossing")
        or counts["TRAIN"] < KMEANS_SETTINGS["n_clusters"]
    ):
        raise ChronologicalClusteringError(
            "Task 3A assignment rows do not match split metadata counts"
        )
    return assignments


def _load_training_windows(
    dataset_path: Path,
    assignments: dict[str, dict[str, Any]],
) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    training_ids = {
        window_id
        for window_id, assignment in assignments.items()
        if assignment["partition"] == "TRAIN"
    }
    selected_ids: list[str] = []
    matrix: list[list[float]] = []
    provenance: list[dict[str, Any]] = []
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
                    raise ChronologicalClusteringError(
                        f"Invalid normalized JSON on line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise ChronologicalClusteringError(
                        f"Normalized dataset line {line_number} must be an object"
                    )
                window_id = record.get("window_id")
                if not isinstance(window_id, str) or not window_id:
                    raise ChronologicalClusteringError(
                        f"Normalized dataset line {line_number} has an invalid window_id"
                    )
                if window_id in seen:
                    raise ChronologicalClusteringError(
                        f"Duplicate normalized window_id: {window_id}"
                    )
                assignment = assignments.get(window_id)
                if assignment is None:
                    raise ChronologicalClusteringError(
                        f"Unknown normalized window_id: {window_id}"
                    )
                for field in (
                    "source_dataset_path",
                    "source_dataset_sha256",
                ):
                    if record.get(field) != assignment[field]:
                        raise ChronologicalClusteringError(
                            f"{field} does not match split assignment for "
                            f"{window_id}"
                        )
                for field in (
                    "source_start_row",
                    "source_end_row_exclusive",
                ):
                    value = record.get(field)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value != assignment[field]
                    ):
                        raise ChronologicalClusteringError(
                            f"{field} does not match split assignment for "
                            f"{window_id}"
                        )
                seen.add(window_id)

                if window_id in training_ids:
                    selected_ids.append(window_id)
                    matrix.append(_finite_window(record, line_number))
                    provenance.append(assignment)
    except UnicodeDecodeError as exc:
        raise ChronologicalClusteringError(
            f"Normalized dataset is not valid UTF-8: {dataset_path}"
        ) from exc

    missing = assignments.keys() - seen
    if missing:
        raise ChronologicalClusteringError(
            f"Normalized dataset is missing {len(missing)} split window(s)"
        )
    if set(selected_ids) != training_ids:
        raise ChronologicalClusteringError(
            "Training feature rows do not exactly match TRAIN assignments"
        )

    training_matrix = np.asarray(matrix, dtype=np.float64)
    expected_shape = (
        len(training_ids),
        DEFAULT_WINDOW_SIZE * len(_FEATURE_ORDER),
    )
    if training_matrix.shape != expected_shape:
        raise ChronologicalClusteringError(
            f"Expected a training matrix with shape {expected_shape}"
        )
    if not np.isfinite(training_matrix).all():
        raise ChronologicalClusteringError(
            "Training matrix contains non-finite values"
        )
    return selected_ids, training_matrix, provenance


def _build_report(
    metadata: dict[str, Any],
    input_provenance: dict[str, Any],
    cluster_counts: dict[int, int],
) -> str:
    settings = metadata["settings"]
    lines = [
        "# Chronological Training-Only K-Means",
        "",
        "This experiment fits a new K-Means model using TRAIN windows only. "
        "It does not assign validation/test labels or calculate future "
        "outcomes.",
        "",
        f"- Training windows: {metadata['training_window_count']:,}",
        f"- Features per window: {DEFAULT_WINDOW_SIZE * len(_FEATURE_ORDER)}",
        f"- Centroids: {metadata['centroid_shape'][0]} x "
        f"{metadata['centroid_shape'][1]}",
        f"- Inertia: {metadata['inertia']:.12g}",
        "",
        "## Configuration",
        "",
        f"- K: {settings['n_clusters']}",
        f"- random_state: {settings['random_state']}",
        f"- n_init: {settings['n_init']}",
        f"- max_iter: {settings['max_iter']}",
        f"- tol: {settings['tol']}",
        f"- init: `{settings['init']}`",
        f"- algorithm: `{settings['algorithm']}`",
        f"- Native thread limit: {settings['native_thread_limit']}",
        "",
        "## Training cluster membership",
        "",
        "| Cluster | Training windows |",
        "|---:|---:|",
    ]
    for cluster, count in cluster_counts.items():
        lines.append(f"| {cluster} | {count:,} |")
    lines.extend(
        [
            "",
            "## Leakage safeguards",
            "",
            "- Validation windows used for fitting: 0",
            "- Test windows used for fitting: 0",
            "- Boundary-crossing windows used for fitting: 0",
            "- Future outcome returns used: no",
            "- Global dataset normalization statistics used: no",
            "- Global-model centroids or labels reused: no",
            "- Input features are the existing per-window normalized OHLC "
            "values; normalization was not recalculated.",
            "",
            "Cluster IDs belong to this training-only fit and are not assumed "
            "to match IDs from the global K=8 experiment.",
            "",
            "## Input provenance",
            "",
            f"- Normalized dataset SHA-256: "
            f"`{input_provenance['normalized_dataset_sha256']}`",
            f"- Split assignments SHA-256: "
            f"`{input_provenance['split_assignments_sha256']}`",
            f"- Split boundaries SHA-256: "
            f"`{input_provenance['split_boundaries_sha256']}`",
            "",
        ]
    )
    return "\n".join(lines)


def fit_chronological_kmeans(
    normalized_dataset_path: Path = NORMALIZED_DATASET_PATH,
    split_assignments_path: Path = DEFAULT_SPLIT_ASSIGNMENTS_PATH,
    split_boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Fit the accepted K-Means configuration on TRAIN windows only."""
    normalized_dataset_path = Path(normalized_dataset_path)
    split_assignments_path = Path(split_assignments_path)
    split_boundaries_path = Path(split_boundaries_path)
    output_directory = Path(output_directory)
    project_root = Path(project_root)
    target_paths = {
        (output_directory / TRAINING_ASSIGNMENTS_FILENAME).resolve(),
        (output_directory / TRAINING_CENTROIDS_FILENAME).resolve(),
        (output_directory / TRAINING_COUNTS_FILENAME).resolve(),
        (output_directory / TRAINING_EXPERIMENT_FILENAME).resolve(),
        (output_directory / TRAINING_REPORT_FILENAME).resolve(),
    }
    input_paths = {
        normalized_dataset_path.resolve(),
        split_assignments_path.resolve(),
        split_boundaries_path.resolve(),
    }
    if target_paths & input_paths:
        raise ChronologicalClusteringError(
            "Training outputs must not overwrite any input file"
        )

    hashes_before = {
        "normalized_dataset_sha256": _sha256(normalized_dataset_path),
        "split_assignments_sha256": _sha256(split_assignments_path),
        "split_boundaries_sha256": _sha256(split_boundaries_path),
    }
    split_metadata = _read_split_boundaries(split_boundaries_path)
    assignments = _read_split_assignments(
        split_assignments_path,
        split_metadata,
    )
    window_ids, training_matrix, training_provenance = _load_training_windows(
        normalized_dataset_path,
        assignments,
    )
    training_count = len(window_ids)
    if training_count != split_metadata["counts"]["train"]:
        raise ChronologicalClusteringError(
            "Training feature count does not match Task 3A TRAIN count"
        )

    settings = KMEANS_SETTINGS.copy()
    model = KMeans(**settings)
    with threadpool_limits(limits=1):
        model.fit(training_matrix)
    labels = model.labels_
    centroids = model.cluster_centers_
    if labels.shape != (training_count,):
        raise ChronologicalClusteringError(
            "K-Means did not assign every training window exactly once"
        )
    expected_centroid_shape = (
        settings["n_clusters"],
        DEFAULT_WINDOW_SIZE * len(_FEATURE_ORDER),
    )
    if centroids.shape != expected_centroid_shape:
        raise ChronologicalClusteringError(
            f"K-Means produced centroids with unexpected shape: "
            f"{centroids.shape}"
        )
    if (
        not np.isfinite(centroids).all()
        or not math.isfinite(float(model.inertia_))
        or np.any(labels < 0)
        or np.any(labels >= settings["n_clusters"])
    ):
        raise ChronologicalClusteringError(
            "K-Means produced non-finite or invalid model results"
        )

    sizes = Counter(int(label) for label in labels)
    cluster_counts = {
        cluster: sizes.get(cluster, 0)
        for cluster in range(settings["n_clusters"])
    }
    if sum(cluster_counts.values()) != training_count:
        raise ChronologicalClusteringError(
            "Cluster membership counts do not sum to the training count"
        )

    assignment_output = io.StringIO(newline="")
    assignment_writer = csv.DictWriter(
        assignment_output,
        fieldnames=_TRAINING_ASSIGNMENT_COLUMNS,
        lineterminator="\n",
    )
    assignment_writer.writeheader()
    assignment_rows = []
    for window_id, label, provenance in zip(
        window_ids,
        labels,
        training_provenance,
    ):
        row = {
            "window_id": window_id,
            "partition": "TRAIN",
            "cluster": int(label),
            "source_start_row": provenance["source_start_row"],
            "source_end_row_exclusive": provenance["source_end_row_exclusive"],
            "source_dataset_path": provenance["source_dataset_path"],
            "source_dataset_sha256": provenance["source_dataset_sha256"],
        }
        assignment_rows.append(row)
        assignment_writer.writerow(row)
    assignment_contents = assignment_output.getvalue()

    centroids_payload = {
        "shape": list(expected_centroid_shape),
        "feature_order": _FEATURE_ORDER,
        "flattening_order": "candle-major; each candle is open, high, low, close",
        "centroids": [
            {
                "cluster": cluster,
                "coordinates": [float(value) for value in centroids[cluster]],
            }
            for cluster in range(settings["n_clusters"])
        ],
    }
    centroids_contents = json.dumps(
        centroids_payload,
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
    ) + "\n"
    counts_payload = {
        "training_window_count": training_count,
        "cluster_counts": [
            {"cluster": cluster, "window_count": count}
            for cluster, count in cluster_counts.items()
        ],
    }
    counts_contents = json.dumps(
        counts_payload,
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
    ) + "\n"

    source_provenance = split_metadata["provenance"]
    try:
        normalized_relative_path = normalized_dataset_path.resolve().relative_to(
            project_root.resolve()
        ).as_posix()
        assignments_relative_path = split_assignments_path.resolve().relative_to(
            project_root.resolve()
        ).as_posix()
        boundaries_relative_path = split_boundaries_path.resolve().relative_to(
            project_root.resolve()
        ).as_posix()
    except ValueError as exc:
        raise ChronologicalClusteringError(
            "Training inputs must be under the project root"
        ) from exc
    input_provenance = {
        "normalized_dataset_path": normalized_relative_path,
        **hashes_before,
        "split_assignments_path": assignments_relative_path,
        "split_boundaries_path": boundaries_relative_path,
        "canonical_dataset_path": source_provenance[
            "canonical_dataset_path"
        ],
        "canonical_dataset_sha256": source_provenance[
            "canonical_dataset_sha256"
        ],
        "manifest_path": source_provenance["manifest_path"],
        "manifest_sha256": source_provenance["manifest_sha256"],
        "training_window_count": training_count,
        "partition_window_counts": {
            partition.lower(): split_metadata["counts"][partition.lower()]
            for partition in _PARTITIONS
        },
        "boundary_crossing_window_count": split_metadata["counts"][
            "boundary_crossing"
        ],
        "training_assignments_sha256": hashlib.sha256(
            assignment_contents.encode("utf-8")
        ).hexdigest(),
        "centroids_sha256": hashlib.sha256(
            centroids_contents.encode("utf-8")
        ).hexdigest(),
        "cluster_counts_sha256": hashlib.sha256(
            counts_contents.encode("utf-8")
        ).hexdigest(),
    }
    experiment: dict[str, Any] = {
        "experiment": "chronological_training_only_kmeans",
        "fit_scope": "TRAIN windows only",
        "input": input_provenance,
        "features": {
            "window_shape": [DEFAULT_WINDOW_SIZE, len(_FEATURE_ORDER)],
            "flattened_features": DEFAULT_WINDOW_SIZE * len(_FEATURE_ORDER),
            "field_order": _FEATURE_ORDER,
            "flattening_order": (
                "candle-major; each candle is open, high, low, close"
            ),
            "volume_included": False,
            "normalization": (
                "Reuse accepted per-window first-candle-close normalized "
                "values; no normalization recalculated."
            ),
            "additional_scaling_or_weighting": False,
        },
        "settings": {
            **settings,
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "native_thread_limit": 1,
        },
        "training_window_count": training_count,
        "centroid_shape": list(expected_centroid_shape),
        "inertia": float(model.inertia_),
        "cluster_counts": counts_payload["cluster_counts"],
        "outputs": {
            "assignments": TRAINING_ASSIGNMENTS_FILENAME,
            "centroids": TRAINING_CENTROIDS_FILENAME,
            "cluster_counts": TRAINING_COUNTS_FILENAME,
        },
        "leakage_safeguards": {
            "validation_windows_used_for_fit": 0,
            "test_windows_used_for_fit": 0,
            "boundary_crossing_windows_used_for_fit": 0,
            "future_outcome_returns_used": False,
            "global_dataset_normalization_statistics_used": False,
            "global_model_centroids_or_labels_reused": False,
            "validation_test_labels_produced": False,
        },
    }
    report_contents = _build_report(
        experiment,
        input_provenance,
        cluster_counts,
    )
    if {
        "normalized_dataset_sha256": _sha256(normalized_dataset_path),
        "split_assignments_sha256": _sha256(split_assignments_path),
        "split_boundaries_sha256": _sha256(split_boundaries_path),
    } != hashes_before:
        raise ChronologicalClusteringError(
            "An input file changed while the chronological model was being fitted"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        output_directory / TRAINING_ASSIGNMENTS_FILENAME,
        assignment_contents,
    )
    _atomic_write(
        output_directory / TRAINING_CENTROIDS_FILENAME,
        centroids_contents,
    )
    _atomic_write(
        output_directory / TRAINING_COUNTS_FILENAME,
        counts_contents,
    )
    _atomic_write(
        output_directory / TRAINING_EXPERIMENT_FILENAME,
        json.dumps(
            experiment,
            ensure_ascii=True,
            allow_nan=False,
            indent=2,
        )
        + "\n",
    )
    _atomic_write(
        output_directory / TRAINING_REPORT_FILENAME,
        report_contents,
    )
    return experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit K-Means using chronological TRAIN windows only."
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
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        result = fit_chronological_kmeans(
            args.normalized_dataset,
            args.split_assignments,
            args.split_boundaries,
            args.output_directory,
        )
    except (OSError, ClusteringError, ChronologicalClusteringError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(f"TRAINING WINDOWS: {result['training_window_count']}")
    print(f"CENTROID SHAPE: {result['centroid_shape']}")
    print(f"CLUSTER COUNTS: {json.dumps(result['cluster_counts'], separators=(',', ':'))}")
    print(f"OUTPUT DIRECTORY: {args.output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
