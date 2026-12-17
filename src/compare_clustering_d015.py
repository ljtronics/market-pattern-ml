from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.cluster_normalized_windows import KMEANS_SETTINGS
from src.compare_representations_d015 import (
    ComparisonError,
    _load_cohort,
    _read_latents,
    _read_normalized_features,
    validate_representation_ids,
)
from src.generate_bitstamp_windows import PROJECT_ROOT


COHORT_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "comparison_d015"
DEFAULT_OUTPUT_DIRECTORY = COHORT_DIRECTORY / "task_4c_3"
LATENT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "autoencoder_16" / "latent_extraction"
)
CHECKPOINT_PATH = PROJECT_ROOT / "data" / "processed" / "autoencoder_16" / "best_checkpoint.pt"
CHRONOLOGICAL_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)
NORMALIZED_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h_normalized_windows.jsonl"
)
EXPECTED_COUNTS = {"TRAIN": 22_006, "VALIDATION": 4_665}
K_CLUSTERS = 8
FEATURE_WIDTHS = {"240D": 240, "16D": 16}
RANDOM_SEEDS = (42, 43, 44, 45, 46)
SMALL_CLUSTER_SHARE = 0.01
PROTOCOL = "D015"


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
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None:
                raise ComparisonError(f"{description} has no header")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ComparisonError(f"{description} contains a malformed row")
            return reader.fieldnames, rows
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ComparisonError(f"Cannot read {description}: {path}") from exc


def _write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "minimum": None,
            "q25": None,
            "median": None,
            "q75": None,
            "q90": None,
            "q95": None,
            "q99": None,
            "mean": None,
            "maximum": None,
        }
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "minimum": float(np.min(array)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "q75": float(np.quantile(array, 0.75)),
        "q90": float(np.quantile(array, 0.90)),
        "q95": float(np.quantile(array, 0.95)),
        "q99": float(np.quantile(array, 0.99)),
        "mean": float(np.mean(array)),
        "maximum": float(np.max(array)),
    }


def assign_nearest_centroids(
    matrix: np.ndarray,
    centroids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if matrix.ndim != 2 or centroids.ndim != 2:
        raise ComparisonError("Nearest-centroid inputs must be matrices")
    if matrix.shape[1] != centroids.shape[1] or centroids.shape[0] != K_CLUSTERS:
        raise ComparisonError("Nearest-centroid dimensions are invalid")
    if not np.isfinite(matrix).all() or not np.isfinite(centroids).all():
        raise ComparisonError("Nearest-centroid inputs contain non-finite values")
    distances = np.linalg.norm(matrix[:, None, :] - centroids[None, :, :], axis=2)
    labels = np.argmin(distances, axis=1).astype(np.int64)
    nearest = distances[np.arange(len(matrix)), labels]
    return labels, nearest


def fit_kmeans(matrix: np.ndarray, seed: int) -> tuple[KMeans, np.ndarray]:
    if matrix.ndim != 2 or matrix.shape[0] < K_CLUSTERS or matrix.shape[1] == 0:
        raise ComparisonError("K-Means input matrix is invalid")
    if not np.isfinite(matrix).all():
        raise ComparisonError("K-Means input contains non-finite values")
    settings = KMEANS_SETTINGS.copy()
    settings["random_state"] = seed
    with threadpool_limits(limits=1):
        model = KMeans(**settings)
        model.fit(matrix)
    labels = np.asarray(model.labels_, dtype=np.int64)
    if labels.shape != (len(matrix),):
        raise ComparisonError("K-Means did not assign every TRAIN window")
    return model, labels


def _read_centroids(path: Path, width: int) -> np.ndarray:
    payload = _json_file(path, "accepted 240D centroids")
    if payload.get("shape") != [K_CLUSTERS, width]:
        raise ComparisonError("Accepted 240D centroid shape is invalid")
    centroids = payload.get("centroids")
    if not isinstance(centroids, list) or len(centroids) != K_CLUSTERS:
        raise ComparisonError("Accepted 240D centroid list is invalid")
    matrix: list[list[float]] = []
    for cluster in range(K_CLUSTERS):
        item = centroids[cluster]
        if not isinstance(item, dict) or item.get("cluster") != cluster:
            raise ComparisonError("Accepted 240D centroid IDs are not 0-7")
        coordinates = item.get("coordinates")
        if not isinstance(coordinates, list) or len(coordinates) != width:
            raise ComparisonError("Accepted 240D centroid dimensions are invalid")
        try:
            matrix.append([float(value) for value in coordinates])
        except (TypeError, ValueError) as exc:
            raise ComparisonError("Accepted 240D centroid values are invalid") from exc
    result = np.asarray(matrix, dtype=np.float64)
    if result.shape != (K_CLUSTERS, width) or not np.isfinite(result).all():
        raise ComparisonError("Accepted 240D centroid matrix is invalid")
    return result


def _read_240d_assignments(
    path: Path,
    partition: str,
    expected_ids: Sequence[str],
    cohort_starts: np.ndarray,
    cohort_ends: np.ndarray,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    fields, rows = _csv_rows(path, f"accepted 240D {partition} assignments")
    required = {
        "window_id",
        "partition",
        "cluster",
        "source_start_row",
        "source_end_row_exclusive",
        "source_dataset_sha256",
    }
    if not required.issubset(fields):
        raise ComparisonError(f"Accepted 240D {partition} assignments have missing columns")
    selected: list[tuple[str, int, int, int, str]] = []
    expected_set = set(expected_ids)
    for row in rows:
        window_id = row["window_id"]
        row_partition = row["partition"]
        if partition == "VALIDATION" and row_partition == "TEST":
            continue
        if row_partition != partition or window_id not in expected_set:
            if partition == "VALIDATION" and row_partition == "VALIDATION":
                raise ComparisonError("240D validation assignment contains an unexpected ID")
            if partition == "TRAIN":
                raise ComparisonError("240D training assignment contains an unexpected row")
            continue
        try:
            cluster = int(row["cluster"])
            start = int(row["source_start_row"])
            end = int(row["source_end_row_exclusive"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ComparisonError(f"Invalid 240D {partition} assignment row") from exc
        if cluster < 0 or cluster >= K_CLUSTERS:
            raise ComparisonError(f"Invalid 240D {partition} cluster ID")
        selected.append((window_id, cluster, start, end, row["source_dataset_sha256"]))

    ids = [item[0] for item in selected]
    if len(ids) != len(set(ids)) or tuple(ids) != tuple(expected_ids):
        raise ComparisonError(f"240D {partition} assignment IDs do not match the cohort")
    expected_index = {window_id: index for index, window_id in enumerate(expected_ids)}
    distances = np.full(len(ids), np.nan, dtype=np.float64)
    for window_id, _, start, end, source_hash in selected:
        index = expected_index[window_id]
        if start != int(cohort_starts[index]) or end != int(cohort_ends[index]):
            raise ComparisonError(f"240D {partition} source interval mismatch: {window_id}")
        if source_hash != "caf5b3ca9992255a1961b76cb85565bfab09e408acb5c9326b9c6a05c8515c4c":
            raise ComparisonError(f"240D {partition} source hash mismatch: {window_id}")
    labels = np.asarray([item[1] for item in selected], dtype=np.int64)
    if partition == "VALIDATION":
        for row in rows:
            if row["partition"] == "VALIDATION" and row["window_id"] in expected_set:
                try:
                    distances[ids.index(row["window_id"])] = float(row["nearest_distance"])
                except (KeyError, ValueError) as exc:
                    raise ComparisonError("240D validation nearest distance is invalid") from exc
    return ids, labels, distances


def _verify_accepted_240d(
    train_ids: Sequence[str],
    train_labels: np.ndarray,
    validation_ids: Sequence[str],
    validation_labels: np.ndarray,
    validation_distances: np.ndarray,
    features: np.ndarray,
    centroids: np.ndarray,
) -> None:
    train_reassigned, train_nearest = assign_nearest_centroids(
        features[: len(train_ids)], centroids
    )
    if not np.array_equal(train_reassigned, train_labels):
        raise ComparisonError("Accepted 240D TRAIN assignments disagree with frozen centroids")
    validation_reassigned, validation_nearest = assign_nearest_centroids(
        features[len(train_ids) :], centroids
    )
    if not np.array_equal(validation_reassigned, validation_labels):
        raise ComparisonError("Accepted 240D VALIDATION assignments disagree with frozen centroids")
    if not np.allclose(validation_distances, validation_nearest, rtol=1e-10, atol=1e-12):
        raise ComparisonError("Accepted 240D VALIDATION distances disagree with frozen centroids")
    if len(train_ids) + len(validation_ids) != len(features):
        raise ComparisonError("240D accepted assignment partition lengths are invalid")


def contingency_table(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
) -> np.ndarray:
    if labels_a.shape != labels_b.shape or labels_a.ndim != 1:
        raise ComparisonError("ARI labels are not aligned")
    if len(labels_a) == 0:
        raise ComparisonError("ARI labels cannot be empty")
    table = np.zeros((K_CLUSTERS, K_CLUSTERS), dtype=np.int64)
    for first, second in zip(labels_a, labels_b):
        table[int(first), int(second)] += 1
    return table


def adjusted_rand_index(table: np.ndarray) -> float:
    if table.shape != (K_CLUSTERS, K_CLUSTERS):
        raise ComparisonError("ARI contingency table has an unexpected shape")
    n = int(table.sum())
    if n < 2:
        return 1.0
    index = sum(
        value * (value - 1) // 2
        for value in table.reshape(-1)
    )
    rows = table.sum(axis=1)
    columns = table.sum(axis=0)
    row_pairs = sum(int(value) * (int(value) - 1) // 2 for value in rows)
    column_pairs = sum(int(value) * (int(value) - 1) // 2 for value in columns)
    total_pairs = n * (n - 1) // 2
    expected = row_pairs * column_pairs / total_pairs
    maximum = (row_pairs + column_pairs) / 2.0
    denominator = maximum - expected
    if denominator == 0.0:
        return 1.0
    return float((index - expected) / denominator)


def _verify_ari(labels_a: np.ndarray, labels_b: np.ndarray) -> dict[str, Any]:
    table = contingency_table(labels_a, labels_b)
    independent = adjusted_rand_index(table)
    sklearn_value = float(adjusted_rand_score(labels_a, labels_b))
    if not math.isclose(independent, sklearn_value, rel_tol=1e-12, abs_tol=1e-12):
        raise ComparisonError("Independent ARI verification failed")
    return {
        "ari": sklearn_value,
        "independent_ari": independent,
        "difference": abs(sklearn_value - independent),
        "verified": True,
    }


def maximum_overlap_mapping(table: np.ndarray) -> dict[str, Any]:
    if table.shape != (K_CLUSTERS, K_CLUSTERS):
        raise ComparisonError("Mapping contingency table has an unexpected shape")
    row_indices, column_indices = linear_sum_assignment(-table)
    mapping = {
        str(int(row)): int(column)
        for row, column in zip(row_indices, column_indices)
    }
    return {
        "240d_to_16d": mapping,
        "overlap_count": int(sum(table[row, column] for row, column in zip(row_indices, column_indices))),
        "presentation_only": True,
    }


def membership_summary(
    labels: np.ndarray,
    partition: str,
) -> dict[str, Any]:
    counts = Counter(int(label) for label in labels)
    rows: list[dict[str, Any]] = []
    for cluster in range(K_CLUSTERS):
        count = counts.get(cluster, 0)
        share = count / len(labels)
        rows.append(
            {
                "cluster": cluster,
                "count": count,
                "share": share,
                "percentage": share * 100.0,
                "is_empty": count == 0,
                "is_small": share < SMALL_CLUSTER_SHARE,
            }
        )
    return {
        "partition": partition,
        "window_count": len(labels),
        "clusters": rows,
        "empty_clusters": [row["cluster"] for row in rows if row["is_empty"]],
        "small_clusters": [row["cluster"] for row in rows if row["is_small"]],
        "small_cluster_definition": "share < 1%",
    }


def _cluster_membership_rows(
    representations: Mapping[str, Mapping[str, np.ndarray]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for representation in ("240D", "16D"):
        for partition in ("TRAIN", "VALIDATION"):
            summary = membership_summary(representations[representation][partition], partition)
            for cluster in summary["clusters"]:
                rows.append(
                    {
                        "representation": representation,
                        "partition": partition,
                        "cluster": cluster["cluster"],
                        "count": cluster["count"],
                        "share": cluster["share"],
                        "percentage": cluster["percentage"],
                        "is_empty": cluster["is_empty"],
                        "is_small": cluster["is_small"],
                    }
                )
    return rows


def compactness_summary(
    matrix: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
) -> dict[str, Any]:
    if matrix.shape[0] != len(labels) or centroids.shape != (K_CLUSTERS, matrix.shape[1]):
        raise ComparisonError("Compactness inputs are misaligned")
    distances = np.linalg.norm(matrix - centroids[labels], axis=1)
    squared = distances * distances
    inertia = float(np.sum(squared))
    global_mean = matrix.mean(axis=0)
    total_ss = float(np.sum((matrix - global_mean) ** 2))
    cluster_rows: list[dict[str, Any]] = []
    for cluster in range(K_CLUSTERS):
        values = squared[labels == cluster]
        cluster_rows.append(
            {
                "cluster": cluster,
                "count": int(len(values)),
                "within_cluster_squared_distance_sum": float(np.sum(values)),
                "cluster_mean_squared_distance": (
                    float(np.mean(values)) if len(values) else None
                ),
                "cluster_mean_squared_distance_per_feature": (
                    float(np.mean(values) / matrix.shape[1]) if len(values) else None
                ),
            }
        )
    return {
        "window_count": len(matrix),
        "feature_width": int(matrix.shape[1]),
        "overall_inertia": inertia,
        "total_sum_of_squares": total_ss,
        "within_ss_fraction_of_total_ss": inertia / total_ss if total_ss else None,
        "mean_squared_distance_per_feature": inertia / (len(matrix) * matrix.shape[1]),
        "clusters": cluster_rows,
        "raw_inertia_comparison_note": (
            "Raw inertia is not directly comparable across 240D and 16D spaces."
        ),
    }


def validation_distance_summary(
    labels: np.ndarray,
    distances: np.ndarray,
) -> dict[str, Any]:
    if labels.shape != distances.shape or labels.ndim != 1:
        raise ComparisonError("Validation distance inputs are misaligned")
    overall = _summary([float(value) for value in distances])
    cluster_rows: list[dict[str, Any]] = []
    for cluster in range(K_CLUSTERS):
        values = distances[labels == cluster]
        cluster_rows.append(
            {
                "cluster": cluster,
                "count": int(len(values)),
                "distance_distribution": _summary([float(value) for value in values]),
            }
        )
    return {
        "window_count": len(distances),
        "overall": overall,
        "clusters": cluster_rows,
        "raw_magnitude_comparison_note": (
            "Raw nearest-centroid distances are not directly comparable across dimensions."
        ),
    }


def evaluate_seed_stability(
    train_matrix: np.ndarray,
    validation_matrix: np.ndarray,
) -> dict[str, Any]:
    fits: dict[int, tuple[KMeans, np.ndarray, np.ndarray]] = {}
    for seed in RANDOM_SEEDS:
        model, train_labels = fit_kmeans(train_matrix, seed)
        validation_labels, _ = assign_nearest_centroids(
            validation_matrix, model.cluster_centers_
        )
        fits[seed] = (model, train_labels, validation_labels)

    pairwise: list[dict[str, Any]] = []
    train_scores: list[float] = []
    validation_scores: list[float] = []
    for first, second in combinations(RANDOM_SEEDS, 2):
        train_ari = float(
            adjusted_rand_score(fits[first][1], fits[second][1])
        )
        validation_ari = float(
            adjusted_rand_score(fits[first][2], fits[second][2])
        )
        pairwise.append(
            {
                "seed_a": first,
                "seed_b": second,
                "train_ari": train_ari,
                "validation_ari": validation_ari,
            }
        )
        train_scores.append(train_ari)
        validation_scores.append(validation_ari)

    def summarize(scores: Sequence[float]) -> dict[str, float]:
        return {
            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
            "minimum": float(np.min(scores)),
            "maximum": float(np.max(scores)),
        }

    return {
        "seeds": list(RANDOM_SEEDS),
        "settings": {
            **{key: value for key, value in KMEANS_SETTINGS.items() if key != "random_state"},
            "random_state": "seed from seeds",
            "native_thread_limit": 1,
            "scikit_learn_version": sklearn.__version__,
        },
        "pairwise": pairwise,
        "train_summary": summarize(train_scores),
        "validation_summary": summarize(validation_scores),
    }


def _input_hashes(
    cohort_directory: Path,
    latent_directory: Path,
    checkpoint_path: Path,
    chronological_directory: Path,
) -> dict[str, str]:
    return {
        "cohort_manifest": _sha256(cohort_directory / "shared_cohort_manifest.csv"),
        "source_intervals": _sha256(cohort_directory / "source_provenance.csv"),
        "query_ids": _sha256(cohort_directory / "deterministic_query_ids.json"),
        "cohort_provenance": _sha256(cohort_directory / "provenance.json"),
        "partition_counts": _sha256(cohort_directory / "partition_counts.json"),
        "train_latents": _sha256(latent_directory / "train_latent_vectors.csv"),
        "validation_latents": _sha256(latent_directory / "validation_latent_vectors.csv"),
        "latent_extraction_metadata": _sha256(
            latent_directory / "extraction_metadata.json"
        ),
        "checkpoint": _sha256(checkpoint_path),
        "240d_training_assignments": _sha256(
            chronological_directory / "training_assignments.csv"
        ),
        "240d_validation_assignments": _sha256(
            chronological_directory / "validation_assignments.csv"
        ),
        "240d_training_centroids": _sha256(
            chronological_directory / "training_centroids.json"
        ),
        "240d_training_experiment": _sha256(
            chronological_directory / "training_experiment.json"
        ),
        "240d_heldout_metadata": _sha256(
            chronological_directory / "heldout_assignment_metadata.json"
        ),
    }


def run_d015_clustering_comparison(
    cohort_directory: Path = COHORT_DIRECTORY,
    latent_directory: Path = LATENT_DIRECTORY,
    checkpoint_path: Path = CHECKPOINT_PATH,
    chronological_directory: Path = CHRONOLOGICAL_DIRECTORY,
    normalized_path: Path = NORMALIZED_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    cohort_directory = Path(cohort_directory)
    latent_directory = Path(latent_directory)
    checkpoint_path = Path(checkpoint_path)
    chronological_directory = Path(chronological_directory)
    normalized_path = Path(normalized_path)
    output_directory = Path(output_directory)

    cohort, _ = _load_cohort(cohort_directory)
    train_latent_ids, latent_train = _read_latents(
        latent_directory / "train_latent_vectors.csv",
        "TRAIN",
        cohort.ids_by_partition["TRAIN"],
    )
    validation_latent_ids, latent_validation = _read_latents(
        latent_directory / "validation_latent_vectors.csv",
        "VALIDATION",
        cohort.ids_by_partition["VALIDATION"],
    )
    validate_representation_ids(
        cohort.ids,
        train_latent_ids + validation_latent_ids,
        cohort.ids,
    )

    maximum_selected_start = int(np.max(cohort.starts))
    features_240, feature_digest, feature_bytes = _read_normalized_features(
        normalized_path, cohort, maximum_selected_start
    )
    train_features = features_240[: EXPECTED_COUNTS["TRAIN"]]
    validation_features = features_240[EXPECTED_COUNTS["TRAIN"] :]

    centroids_240 = _read_centroids(
        chronological_directory / "training_centroids.json",
        FEATURE_WIDTHS["240D"],
    )
    train_240_ids, train_240_labels, _ = _read_240d_assignments(
        chronological_directory / "training_assignments.csv",
        "TRAIN",
        cohort.ids_by_partition["TRAIN"],
        cohort.starts[: EXPECTED_COUNTS["TRAIN"]],
        cohort.ends[: EXPECTED_COUNTS["TRAIN"]],
    )
    validation_240_ids, validation_240_labels, validation_240_distances = (
        _read_240d_assignments(
            chronological_directory / "validation_assignments.csv",
            "VALIDATION",
            cohort.ids_by_partition["VALIDATION"],
            cohort.starts[EXPECTED_COUNTS["TRAIN"] :],
            cohort.ends[EXPECTED_COUNTS["TRAIN"] :],
        )
    )
    _verify_accepted_240d(
        train_240_ids,
        train_240_labels,
        validation_240_ids,
        validation_240_labels,
        validation_240_distances,
        features_240,
        centroids_240,
    )

    accepted_provenance = _json_file(
        cohort_directory / "provenance.json", "accepted cohort provenance"
    )
    accepted_artifacts = accepted_provenance.get("artifacts")
    if not isinstance(accepted_artifacts, dict):
        raise ComparisonError("Accepted cohort provenance is incomplete")
    input_hashes = _input_hashes(
        cohort_directory,
        latent_directory,
        checkpoint_path,
        chronological_directory,
    )
    for key, expected_key in (
        ("d014_checkpoint", "checkpoint"),
        ("d014_train_latents", "train_latents"),
        ("d014_validation_latents", "validation_latents"),
        ("240d_training_assignments", "240d_training_assignments"),
        ("240d_training_centroids", "240d_training_centroids"),
    ):
        entry = accepted_artifacts.get(key)
        if not isinstance(entry, dict) or entry.get("sha256") != input_hashes[expected_key]:
            raise ComparisonError(f"Accepted artifact checksum mismatch: {key}")
    extraction_metadata = _json_file(
        latent_directory / "extraction_metadata.json",
        "accepted latent extraction metadata",
    )
    expected_latent_hashes = extraction_metadata.get("output_files")
    if not isinstance(expected_latent_hashes, dict) or (
        expected_latent_hashes.get("train_latent_vectors.csv")
        != input_hashes["train_latents"]
        or expected_latent_hashes.get("validation_latent_vectors.csv")
        != input_hashes["validation_latents"]
    ):
        raise ComparisonError("Accepted latent extraction checksums do not match")
    if extraction_metadata.get("checkpoint_sha256") != input_hashes["checkpoint"]:
        raise ComparisonError("Accepted checkpoint checksum does not match latent provenance")

    training_experiment = _json_file(
        chronological_directory / "training_experiment.json",
        "accepted 240D training experiment",
    )
    settings = training_experiment.get("settings")
    if not isinstance(settings, dict) or any(
        settings.get(key) != value
        for key, value in KMEANS_SETTINGS.items()
    ):
        raise ComparisonError("Accepted 240D K-Means settings do not match D015")
    heldout_metadata = _json_file(
        chronological_directory / "heldout_assignment_metadata.json",
        "accepted 240D heldout metadata",
    )
    heldout_source = heldout_metadata.get("source")
    if not isinstance(heldout_source, dict) or (
        heldout_source.get("centroids_sha256") != input_hashes["240d_training_centroids"]
        or heldout_source.get("training_experiment_sha256")
        != input_hashes["240d_training_experiment"]
    ):
        raise ComparisonError("Accepted 240D heldout provenance does not match")

    primary_model, train_16_labels = fit_kmeans(latent_train, 42)
    validation_16_labels, validation_16_distances = assign_nearest_centroids(
        latent_validation, primary_model.cluster_centers_
    )
    centroids_16 = np.asarray(primary_model.cluster_centers_, dtype=np.float64)
    if centroids_16.shape != (K_CLUSTERS, FEATURE_WIDTHS["16D"]):
        raise ComparisonError("New 16D centroid dimensions are invalid")

    labels_by_representation = {
        "240D": {
            "TRAIN": train_240_labels,
            "VALIDATION": validation_240_labels,
        },
        "16D": {
            "TRAIN": train_16_labels,
            "VALIDATION": validation_16_labels,
        },
    }
    membership = {
        representation: {
            partition: membership_summary(labels, partition)
            for partition, labels in partitions.items()
        }
        for representation, partitions in labels_by_representation.items()
    }
    membership_rows = _cluster_membership_rows(labels_by_representation)

    contingency: dict[str, Any] = {}
    ari: dict[str, Any] = {}
    mappings: dict[str, Any] = {}
    for partition in ("TRAIN", "VALIDATION"):
        table = contingency_table(
            labels_by_representation["240D"][partition],
            labels_by_representation["16D"][partition],
        )
        contingency[partition] = {
            "row_representation": "240D",
            "column_representation": "16D",
            "row_labels": list(range(K_CLUSTERS)),
            "column_labels": list(range(K_CLUSTERS)),
            "table": table.tolist(),
            "row_totals": table.sum(axis=1).tolist(),
            "column_totals": table.sum(axis=0).tolist(),
            "total": int(table.sum()),
        }
        ari[partition] = _verify_ari(
            labels_by_representation["240D"][partition],
            labels_by_representation["16D"][partition],
        )
        mappings[partition] = maximum_overlap_mapping(table)

    compactness = {
        "240D": compactness_summary(
            train_features, train_240_labels, centroids_240
        ),
        "16D": compactness_summary(
            latent_train, train_16_labels, centroids_16
        ),
    }
    validation_distances = {
        "240D": validation_distance_summary(
            validation_240_labels, validation_240_distances
        ),
        "16D": validation_distance_summary(
            validation_16_labels, validation_16_distances
        ),
    }

    stability_240 = evaluate_seed_stability(train_features, validation_features)
    stability_16 = evaluate_seed_stability(latent_train, latent_validation)
    stability = {"240D": stability_240, "16D": stability_16}

    repeated_model, repeated_labels = fit_kmeans(latent_train, 42)
    repeated_validation_labels, _ = assign_nearest_centroids(
        latent_validation, repeated_model.cluster_centers_
    )
    if (
        not np.array_equal(repeated_labels, train_16_labels)
        or not np.array_equal(repeated_validation_labels, validation_16_labels)
        or not np.array_equal(repeated_model.cluster_centers_, centroids_16)
    ):
        raise ComparisonError("Seed-42 16D fit is not deterministic")

    final_hashes = _input_hashes(
        cohort_directory,
        latent_directory,
        checkpoint_path,
        chronological_directory,
    )
    if input_hashes != final_hashes:
        raise ComparisonError("An accepted clustering input changed during comparison")
    feature_after, feature_digest_after, feature_bytes_after = _read_normalized_features(
        normalized_path, cohort, maximum_selected_start
    )
    if (
        feature_digest_after != feature_digest
        or feature_bytes_after != feature_bytes
        or not np.array_equal(feature_after, features_240)
    ):
        raise ComparisonError("Accepted normalized shared-cohort features changed during comparison")

    output_directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_directory / "16d_train_assignments.csv",
        ("window_id", "partition", "cluster"),
        (
            {
                "window_id": window_id,
                "partition": "TRAIN",
                "cluster": int(cluster),
            }
            for window_id, cluster in zip(cohort.ids_by_partition["TRAIN"], train_16_labels)
        ),
    )
    _write_csv(
        output_directory / "16d_validation_assignments.csv",
        ("window_id", "partition", "cluster", "nearest_distance"),
        (
            {
                "window_id": window_id,
                "partition": "VALIDATION",
                "cluster": int(cluster),
                "nearest_distance": float(distance),
            }
            for window_id, cluster, distance in zip(
                cohort.ids_by_partition["VALIDATION"],
                validation_16_labels,
                validation_16_distances,
            )
        ),
    )
    _write_json(
        output_directory / "16d_train_centroids.json",
        {
            "shape": [K_CLUSTERS, FEATURE_WIDTHS["16D"]],
            "centroids": [
                {"cluster": cluster, "coordinates": centroids_16[cluster].tolist()}
                for cluster in range(K_CLUSTERS)
            ],
            "fit_scope": "TRAIN only",
            "settings": {
                **KMEANS_SETTINGS,
                "native_thread_limit": 1,
                "scikit_learn_version": sklearn.__version__,
            },
        },
    )
    _write_csv(
        output_directory / "cluster_membership_summary.csv",
        (
            "representation",
            "partition",
            "cluster",
            "count",
            "share",
            "percentage",
            "is_empty",
            "is_small",
        ),
        membership_rows,
    )
    _write_json(output_directory / "cluster_membership_summary.json", membership)
    _write_json(output_directory / "contingency_tables.json", contingency)
    _write_json(output_directory / "ari_comparison.json", ari)
    _write_json(output_directory / "maximum_overlap_mappings.json", mappings)
    _write_json(output_directory / "compactness_summary.json", compactness)
    _write_json(
        output_directory / "validation_distance_summary.json",
        validation_distances,
    )
    _write_json(output_directory / "seed_stability.json", stability)

    share_shifts: dict[str, Any] = {}
    for representation in ("240D", "16D"):
        shift_rows = []
        for cluster in range(K_CLUSTERS):
            train_share = membership[representation]["TRAIN"]["clusters"][cluster]["share"]
            validation_share = membership[representation]["VALIDATION"]["clusters"][cluster]["share"]
            shift_rows.append(
                {
                    "cluster": cluster,
                    "train_share": train_share,
                    "validation_share": validation_share,
                    "share_shift_percentage_points": (
                        validation_share - train_share
                    ) * 100.0,
                }
            )
        share_shifts[representation] = shift_rows
    _write_json(output_directory / "train_validation_share_shifts.json", share_shifts)

    provenance = {
        "protocol": PROTOCOL,
        "task": "Phase 1 Week 4C Task 3 - clustering comparison only",
        "cohort_counts": {**EXPECTED_COUNTS, "TOTAL": len(cohort.ids)},
        "input_sha256": input_hashes,
        "normalized_shared_rows_sha256": feature_digest,
        "normalized_shared_rows_bytes": feature_bytes,
        "test_features_loaded": 0,
        "test_outcomes_loaded": 0,
        "test_assignments_used": 0,
        "models_modified_or_retrained": False,
        "accepted_240d_model_reused": True,
        "new_16d_model_fit_scope": "TRAIN only",
        "new_16d_validation_fit_called": False,
        "deterministic_tie_breaking": "lowest centroid ID via np.argmin",
        "outputs": [
            "16d_train_centroids.json",
            "16d_train_assignments.csv",
            "16d_validation_assignments.csv",
            "cluster_membership_summary.csv",
            "cluster_membership_summary.json",
            "contingency_tables.json",
            "ari_comparison.json",
            "maximum_overlap_mappings.json",
            "compactness_summary.json",
            "validation_distance_summary.json",
            "seed_stability.json",
            "train_validation_share_shifts.json",
            "provenance.json",
            "report.md",
        ],
    }
    _write_json(output_directory / "provenance.json", provenance)

    report_lines = [
        "# D015 Clustering Comparison - Task 4C-3",
        "",
        "## Cohort and model scope",
        "",
        "- TRAIN: 22,006; VALIDATION: 4,665.",
        "- Reused accepted training-only 240D assignments and frozen centroids.",
        "- Fit a new 16D K=8 model on TRAIN only, then assigned VALIDATION using frozen centroids.",
        "- No TEST features/outcomes or TEST assignments were used.",
        "",
        "## Cluster membership",
        "",
    ]
    for representation in ("240D", "16D"):
        for partition in ("TRAIN", "VALIDATION"):
            summary = membership[representation][partition]
            counts = [cluster["count"] for cluster in summary["clusters"]]
            report_lines.append(
                f"- {representation} / {partition}: counts {counts}; empty {summary['empty_clusters']}; small (<1%) {summary['small_clusters']}."
            )
    report_lines.extend(["", "## Label-invariant comparison", ""])
    for partition in ("TRAIN", "VALIDATION"):
        report_lines.append(
            f"- {partition}: ARI {ari[partition]['ari']:.6f}; independent verification {ari[partition]['verified']}."
        )
        table = contingency[partition]["table"]
        report_lines.append(
            f"- {partition} contingency table: 240D rows x 16D columns, "
            f"{table}."
        )
    report_lines.extend(["", "## TRAIN-to-VALIDATION share shifts", ""])
    for representation in ("240D", "16D"):
        shifts = share_shifts[representation]
        ordered = sorted(
            shifts,
            key=lambda row: abs(row["share_shift_percentage_points"]),
            reverse=True,
        )
        report_lines.append(
            f"- {representation}: largest absolute shifts (percentage points) "
            f"{[(row['cluster'], round(row['share_shift_percentage_points'], 3)) for row in ordered[:3]]}."
        )
    report_lines.extend(["", "## Compactness", ""])
    for representation in ("240D", "16D"):
        summary = compactness[representation]
        report_lines.append(
            f"- {representation}: inertia {summary['overall_inertia']:.12g}; mean squared distance per feature {summary['mean_squared_distance_per_feature']:.12g}; within/total SS {summary['within_ss_fraction_of_total_ss']:.6f}."
        )
    report_lines.extend(
        [
            "",
            "Raw inertia and raw distances are not directly comparable across 240D and 16D spaces.",
            "",
            "## Validation distances",
            "",
        ]
    )
    for representation in ("240D", "16D"):
        overall = validation_distances[representation]["overall"]
        report_lines.append(
            f"- {representation}: median {overall['median']:.6f}; q25 {overall['q25']:.6f}; q75 {overall['q75']:.6f}; q95 {overall['q95']:.6f}."
        )
    report_lines.extend(["", "## Seed stability", ""])
    for representation in ("240D", "16D"):
        summary = stability[representation]
        report_lines.append(
            f"- {representation}: TRAIN ARI mean {summary['train_summary']['mean']:.6f}, median {summary['train_summary']['median']:.6f}, min {summary['train_summary']['minimum']:.6f}, max {summary['train_summary']['maximum']:.6f}; VALIDATION mean {summary['validation_summary']['mean']:.6f}."
        )
    report_lines.extend(
        [
            "",
            "## Determinism and limitations",
            "",
            "- Repeated seed-42 16D fit produced identical TRAIN labels, VALIDATION labels, and centroids.",
            "- Cluster IDs are model-local; contingency tables and maximum-overlap mappings are presentation only.",
            "- Small clusters are defined as <1% of the partition.",
            "- The accepted 240D model was not retrained or modified.",
        ]
    )
    (output_directory / "report.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    return {
        "output_directory": str(output_directory),
        "train_count": len(train_16_labels),
        "validation_count": len(validation_16_labels),
        "train_ari": ari["TRAIN"]["ari"],
        "validation_ari": ari["VALIDATION"]["ari"],
        "test_features_loaded": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare accepted D015 240D and new 16D clustering."
    )
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args(argv)
    result = run_d015_clustering_comparison(output_directory=args.output_directory)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
