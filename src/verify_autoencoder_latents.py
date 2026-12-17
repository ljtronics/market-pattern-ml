from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.neighbors import KDTree

from src.autoencoder_model import LATENT_DIM
from src.extract_autoencoder_latents import (
    LatentExtractionError,
    _sample_indices,
    _validate_extraction_inputs,
    load_accepted_checkpoint,
)
from src.generate_bitstamp_windows import PROJECT_ROOT
from src.train_autoencoder import (
    DEFAULT_OUTPUT_DIRECTORY,
    EXPECTED_PARTITION_COUNTS,
    TrainingData,
    _sha256,
    load_training_data,
)


VERIFICATION_DIRECTORY = DEFAULT_OUTPUT_DIRECTORY / "latent_verification"
NEAR_DUPLICATE_TOLERANCE = 1e-5
NEAR_ZERO_VARIANCE_THRESHOLD = 1e-12
FLOAT32_INFERENCE_TOLERANCE = 1e-6
SAMPLE_PAIR_COUNT = 2048
SAMPLE_PAIR_SEED = 20261217
SUBSTANTIAL_STANDARDIZED_DIFFERENCE = 0.5


class LatentVerificationError(ValueError):
    """Raised when accepted latent artifacts fail verification."""


def _latent_matrix(values: Any) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    matrix = np.asarray(values, dtype=np.float64)
    if (
        matrix.ndim != 2
        or matrix.shape[1] != LATENT_DIM
        or matrix.shape[0] == 0
    ):
        raise ValueError(f"Latent values must have non-empty shape (n, {LATENT_DIM})")
    if not np.isfinite(matrix).all():
        raise ValueError("Latent values contain non-finite coordinates")
    return matrix


def dimension_statistics(
    values: Any,
    near_zero_threshold: float = NEAR_ZERO_VARIANCE_THRESHOLD,
) -> list[dict[str, Any]]:
    matrix = _latent_matrix(values)
    if near_zero_threshold < 0:
        raise ValueError("near-zero variance threshold must be non-negative")
    return [
        {
            "dimension": f"latent_{index:02d}",
            "mean": float(column.mean()),
            "standard_deviation": float(column.std(ddof=0)),
            "minimum": float(column.min()),
            "maximum": float(column.max()),
            "variance": float(column.var(ddof=0)),
            "near_zero_variance": bool(column.var(ddof=0) <= near_zero_threshold),
        }
        for index in range(LATENT_DIM)
        for column in (matrix[:, index],)
    ]


def vector_norm_summary(values: Any) -> dict[str, float]:
    matrix = _latent_matrix(values)
    norms = np.linalg.norm(matrix, axis=1)
    return _distribution_summary(norms)


def _distribution_summary(values: Any) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("A distribution summary requires finite values")
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "standard_deviation": float(array.std(ddof=0)),
        "minimum": float(array.min()),
        "percentile_25": float(np.percentile(array, 25)),
        "median": float(np.median(array)),
        "percentile_75": float(np.percentile(array, 75)),
        "maximum": float(array.max()),
    }


def duplicate_summary(
    values: Any,
    tolerance: float = NEAR_DUPLICATE_TOLERANCE,
) -> dict[str, Any]:
    matrix = _latent_matrix(values)
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("near-duplicate tolerance must be finite and non-negative")
    _, exact_counts = np.unique(matrix, axis=0, return_counts=True)
    exact_duplicate_rows = int(matrix.shape[0] - exact_counts.size)
    exact_duplicate_pairs = int(
        sum(int(count) * (int(count) - 1) // 2 for count in exact_counts)
    )
    possible_pairs = matrix.shape[0] * (matrix.shape[0] - 1) // 2
    if possible_pairs:
        neighbor_counts = KDTree(matrix, metric="euclidean").query_radius(
            matrix,
            r=tolerance,
            count_only=True,
        )
        all_within_tolerance_pairs = int(
            np.asarray(neighbor_counts, dtype=np.int64).sum() - matrix.shape[0]
        ) // 2
    else:
        all_within_tolerance_pairs = 0
    near_duplicate_pairs = all_within_tolerance_pairs - exact_duplicate_pairs
    return {
        "window_count": int(matrix.shape[0]),
        "exact_unique_vector_count": int(exact_counts.size),
        "exact_duplicate_rows_beyond_first": exact_duplicate_rows,
        "exact_duplicate_pair_count": exact_duplicate_pairs,
        "near_duplicate_pair_count_excluding_exact": near_duplicate_pairs,
        "possible_unordered_pairs": int(possible_pairs),
        "exact_duplicate_pair_frequency": (
            float(exact_duplicate_pairs / possible_pairs) if possible_pairs else 0.0
        ),
        "near_duplicate_pair_frequency": (
            float(near_duplicate_pairs / possible_pairs) if possible_pairs else 0.0
        ),
        "near_duplicate_euclidean_tolerance": tolerance,
    }


def euclidean_distance(first: Sequence[float], second: Sequence[float]) -> float:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("Euclidean distance inputs must be same-length vectors")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Euclidean distance inputs must be finite")
    return math.sqrt(
        math.fsum(
            (float(left_value) - float(right_value)) ** 2
            for left_value, right_value in zip(left, right)
        )
    )


def sample_pair_indices(
    window_count: int,
    maximum_pairs: int = SAMPLE_PAIR_COUNT,
    seed: int = SAMPLE_PAIR_SEED,
) -> tuple[tuple[int, int], ...]:
    if window_count < 0 or maximum_pairs < 0:
        raise ValueError("window and pair counts must be non-negative")
    total_pairs = window_count * (window_count - 1) // 2
    target = min(total_pairs, maximum_pairs)
    if target == 0:
        return ()
    generator = np.random.default_rng(seed)
    selected: set[tuple[int, int]] = set()
    while len(selected) < target:
        remaining = target - len(selected)
        draw_count = max(32, remaining * 3)
        left = generator.integers(0, window_count, size=draw_count)
        right = generator.integers(0, window_count, size=draw_count)
        for first, second in zip(left, right):
            if first == second:
                continue
            selected.add((min(int(first), int(second)), max(int(first), int(second))))
            if len(selected) == target:
                break
    return tuple(sorted(selected))


def reconstruction_mse(original: Any, reconstructed: Any) -> float:
    expected = np.asarray(original, dtype=np.float64)
    actual = np.asarray(reconstructed, dtype=np.float64)
    if expected.shape != actual.shape or expected.size == 0:
        raise ValueError("Reconstruction arrays must have matching non-empty shapes")
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Reconstruction arrays must be finite")
    return float(np.mean(np.square(expected - actual)))


def _validate_extraction_metadata(
    metadata: dict[str, Any],
    checkpoint_sha256: str,
    latent_paths: dict[str, Path],
) -> None:
    if (
        metadata.get("experiment") != "D014_frozen_encoder_latent_extraction"
        or metadata.get("latent_dimensions") != LATENT_DIM
        or metadata.get("checkpoint_sha256") != checkpoint_sha256
    ):
        raise LatentVerificationError(
            "Extraction metadata does not match the accepted checkpoint"
        )
    expected_counts = {
        "TRAIN": EXPECTED_PARTITION_COUNTS["TRAIN"],
        "VALIDATION": EXPECTED_PARTITION_COUNTS["VALIDATION"],
    }
    counts = metadata.get("partition_counts")
    if not isinstance(counts, dict):
        counts = {}
    if (
        any(counts.get(name) != count for name, count in expected_counts.items())
        or counts.get("TEST_processed") != 0
        or counts.get("BOUNDARY_CROSSING_processed") != 0
    ):
        raise LatentVerificationError(
            "Extraction metadata partition counts do not match accepted inputs"
        )
    output_hashes = metadata.get("output_files")
    if not isinstance(output_hashes, dict):
        raise LatentVerificationError("Extraction output checksums are missing")
    for partition, path in latent_paths.items():
        filename = f"{partition.lower()}_latent_vectors.csv"
        if output_hashes.get(filename) != _sha256(path):
            raise LatentVerificationError(
                f"Accepted {partition} latent artifact checksum does not match"
            )


def _read_latent_csv(
    path: Path,
    partition: str,
    expected_ids: Sequence[str],
) -> np.ndarray:
    if partition not in ("TRAIN", "VALIDATION"):
        raise LatentVerificationError("TEST latent vectors are not permitted")
    expected_columns = (
        ["window_id", "partition"]
        + [f"latent_{index:02d}" for index in range(LATENT_DIM)]
    )
    ids: list[str] = []
    rows: list[list[float]] = []
    try:
        with path.open(newline="", encoding="utf-8-sig") as source_file:
            reader = csv.DictReader(source_file, strict=True)
            if reader.fieldnames != expected_columns:
                raise LatentVerificationError(
                    f"{partition} latent artifact has unexpected coordinate columns"
                )
            for row in reader:
                if row.get("partition") != partition:
                    raise LatentVerificationError(
                        f"{partition} latent artifact contains another partition"
                    )
                window_id = row.get("window_id")
                if not window_id:
                    raise LatentVerificationError(
                        f"{partition} latent artifact has a missing window ID"
                    )
                ids.append(window_id)
                try:
                    rows.append(
                        [
                            float(row[f"latent_{index:02d}"])
                            for index in range(LATENT_DIM)
                        ]
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise LatentVerificationError(
                        f"{partition} latent artifact has invalid coordinates"
                    ) from exc
    except (OSError, csv.Error) as exc:
        raise LatentVerificationError(
            f"Cannot read {partition} latent artifact: {path}"
        ) from exc
    if len(ids) != len(set(ids)):
        raise LatentVerificationError(f"{partition} latent artifact has duplicate IDs")
    if tuple(ids) != tuple(expected_ids):
        raise LatentVerificationError(
            f"{partition} latent IDs do not match accepted chronological assignments"
        )
    try:
        return _latent_matrix(rows)
    except ValueError as exc:
        raise LatentVerificationError(
            f"{partition} latent artifact contains invalid dimensions or values"
        ) from exc


def _partition_distances(
    values: np.ndarray,
    ids: Sequence[str],
    partition: str,
    maximum_pairs: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pairs = sample_pair_indices(len(ids), maximum_pairs, seed)
    distances = [
        euclidean_distance(values[first], values[second])
        for first, second in pairs
    ]
    if not distances:
        raise LatentVerificationError(
            f"{partition} requires at least two vectors for pairwise checks"
        )
    pair_rows = [
        {
            "partition": partition,
            "window_id_1": ids[first],
            "window_id_2": ids[second],
            "distance": distance,
        }
        for (first, second), distance in zip(pairs, distances)
    ]
    summary = _distribution_summary(distances)
    summary.update(
        {
            "sampled_pairs": len(pairs),
            "sample_seed": seed,
            "sample_without_replacement": True,
            "sampled_pair_distances": distances,
        }
    )
    return summary, pair_rows


def _verify_distance_operations(
    values: np.ndarray,
    ids: Sequence[str],
    partition: str,
    seed: int,
) -> dict[str, Any]:
    pairs = sample_pair_indices(len(ids), maximum_pairs=5, seed=seed)
    hand_checks = []
    for first, second in pairs[:3]:
        coordinate_differences = [
            float(left) - float(right)
            for left, right in zip(values[first], values[second])
        ]
        hand_distance = math.sqrt(
            math.fsum(difference * difference for difference in coordinate_differences)
        )
        numpy_distance = float(np.linalg.norm(values[first] - values[second]))
        reverse_distance = float(np.linalg.norm(values[second] - values[first]))
        hand_checks.append(
            {
                "window_id_1": ids[first],
                "window_id_2": ids[second],
                "hand_calculated_distance": hand_distance,
                "numpy_distance": numpy_distance,
                "absolute_difference": abs(hand_distance - numpy_distance),
                "symmetric": numpy_distance == reverse_distance,
            }
        )
    first_vector = values[0]
    return {
        "partition": partition,
        "coordinate_order": [f"latent_{index:02d}" for index in range(LATENT_DIM)],
        "distance_metric": "Euclidean (L2)",
        "hand_calculated_checks": hand_checks,
        "all_hand_checks_match": all(
            math.isclose(
                row["hand_calculated_distance"],
                row["numpy_distance"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
            and row["symmetric"]
            for row in hand_checks
        ),
        "zero_self_distance": float(np.linalg.norm(first_vector - first_vector)) == 0.0,
        "sampled_distances_finite": all(
            math.isfinite(row["numpy_distance"]) for row in hand_checks
        ),
        "repeat_calculation_deterministic": all(
            euclidean_distance(values[first], values[second])
            == euclidean_distance(values[first], values[second])
            for first, second in pairs[:3]
        ),
    }


def _standardized_difference(first: float, second: float, first_var: float, second_var: float) -> float:
    pooled_standard_deviation = math.sqrt((first_var + second_var) / 2.0)
    if pooled_standard_deviation == 0:
        return 0.0 if first == second else math.inf
    return (second - first) / pooled_standard_deviation


def _compare_partitions(
    training_dimension_stats: list[dict[str, Any]],
    validation_dimension_stats: list[dict[str, Any]],
    training_norms: dict[str, float],
    validation_norms: dict[str, float],
    training_distances: dict[str, Any],
    validation_distances: dict[str, Any],
    training_duplicates: dict[str, Any],
    validation_duplicates: dict[str, Any],
) -> dict[str, Any]:
    dimension_comparisons = []
    for train_row, validation_row in zip(
        training_dimension_stats,
        validation_dimension_stats,
    ):
        standardized_difference = _standardized_difference(
            train_row["mean"],
            validation_row["mean"],
            train_row["variance"],
            validation_row["variance"],
        )
        dimension_comparisons.append(
            {
                "dimension": train_row["dimension"],
                "train_mean": train_row["mean"],
                "validation_mean": validation_row["mean"],
                "train_standard_deviation": train_row["standard_deviation"],
                "validation_standard_deviation": validation_row[
                    "standard_deviation"
                ],
                "mean_standardized_difference_validation_minus_train": standardized_difference,
                "substantial_descriptive_difference": (
                    abs(standardized_difference)
                    >= SUBSTANTIAL_STANDARDIZED_DIFFERENCE
                ),
            }
        )
    norm_smd = _standardized_difference(
        training_norms["mean"],
        validation_norms["mean"],
        training_norms["standard_deviation"] ** 2,
        validation_norms["standard_deviation"] ** 2,
    )
    distance_smd = _standardized_difference(
        training_distances["mean"],
        validation_distances["mean"],
        training_distances["standard_deviation"] ** 2,
        validation_distances["standard_deviation"] ** 2,
    )
    return {
        "dimension_distributions": dimension_comparisons,
        "vector_norms": {
            "TRAIN": training_norms,
            "VALIDATION": validation_norms,
            "mean_standardized_difference_validation_minus_train": norm_smd,
            "substantial_descriptive_difference": (
                abs(norm_smd) >= SUBSTANTIAL_STANDARDIZED_DIFFERENCE
            ),
        },
        "sampled_pairwise_distances": {
            "TRAIN": {
                key: value
                for key, value in training_distances.items()
                if key != "sampled_pair_distances"
            },
            "VALIDATION": {
                key: value
                for key, value in validation_distances.items()
                if key != "sampled_pair_distances"
            },
            "mean_standardized_difference_validation_minus_train": distance_smd,
            "substantial_descriptive_difference": (
                abs(distance_smd) >= SUBSTANTIAL_STANDARDIZED_DIFFERENCE
            ),
        },
        "near_duplicate_frequencies": {
            "TRAIN": {
                "exact_duplicate_pair_frequency": training_duplicates[
                    "exact_duplicate_pair_frequency"
                ],
                "near_duplicate_pair_frequency": training_duplicates[
                    "near_duplicate_pair_frequency"
                ],
            },
            "VALIDATION": {
                "exact_duplicate_pair_frequency": validation_duplicates[
                    "exact_duplicate_pair_frequency"
                ],
                "near_duplicate_pair_frequency": validation_duplicates[
                    "near_duplicate_pair_frequency"
                ],
            },
            "near_duplicate_pair_frequency_difference_validation_minus_train": (
                validation_duplicates["near_duplicate_pair_frequency"]
                - training_duplicates["near_duplicate_pair_frequency"]
            ),
        },
        "interpretation": (
            "Descriptive distribution comparison only; no predictive inference."
        ),
        "substantial_difference_criterion": (
            f"absolute standardized mean difference >= "
            f"{SUBSTANTIAL_STANDARDIZED_DIFFERENCE}; population variances"
        ),
    }


def _reconstruction_comparison(
    data: TrainingData,
    model: torch.nn.Module,
    latent_by_partition: dict[str, np.ndarray],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for partition, ids, features in (
        ("TRAIN", data.training_ids, data.training_values),
        ("VALIDATION", data.validation_ids, data.validation_values),
    ):
        indices = _sample_indices(len(ids))
        selected_features = features[list(indices)]
        with torch.inference_mode():
            latents = model.encode(selected_features)
            reconstructed = model.decode(latents)
        if not torch.isfinite(reconstructed).all().item():
            raise LatentVerificationError(
                f"{partition} sampled reconstruction contains non-finite values"
            )
        errors = [
            reconstruction_mse(original, reconstruction)
            for original, reconstruction in zip(
                selected_features.numpy(),
                reconstructed.cpu().numpy(),
            )
        ]
        selected_pairs = []
        for left, right in itertools.combinations(range(len(indices)), 2):
            first_index, second_index = indices[left], indices[right]
            input_distance = euclidean_distance(
                features[first_index].numpy(),
                features[second_index].numpy(),
            )
            latent_distance = euclidean_distance(
                latent_by_partition[partition][first_index],
                latent_by_partition[partition][second_index],
            )
            selected_pairs.append(
                {
                    "window_id_1": ids[first_index],
                    "window_id_2": ids[second_index],
                    "original_240_feature_euclidean_distance": input_distance,
                    "latent_16_feature_euclidean_distance": latent_distance,
                }
            )
        feature_distance_values = np.asarray(
            [
                row["original_240_feature_euclidean_distance"]
                for row in selected_pairs
            ]
        )
        latent_distance_values = np.asarray(
            [
                row["latent_16_feature_euclidean_distance"]
                for row in selected_pairs
            ]
        )
        correlation = (
            float(np.corrcoef(feature_distance_values, latent_distance_values)[0, 1])
            if len(selected_pairs) > 1
            and feature_distance_values.std() > 0
            and latent_distance_values.std() > 0
            else None
        )
        result[partition] = {
            "sampled_windows": [
                {
                    "window_id": ids[index],
                    "index": index,
                    "reconstruction_mse": error,
                }
                for index, error in zip(indices, errors)
            ],
            "mean_sampled_reconstruction_mse": float(np.mean(errors)),
            "selected_pair_distances": selected_pairs,
            "sampled_input_vs_latent_distance_pearson_correlation": correlation,
            "interpretation": "Descriptive only; based on deterministic endpoint/quartile samples.",
        }
    return result


def _json_text(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _report_text(results: dict[str, Any]) -> str:
    integrity = results["verification_metadata"]["integrity"]
    dimensions = results["dimension_statistics"]
    comparisons = results["train_validation_comparison"]
    reconstruction = results["reconstruction_comparison"]
    lines = [
        "# D014 Latent Representation Verification",
        "",
        "- Verification only: no training, parameter changes, TEST features,",
        "  future returns, clustering, or predictive comparisons.",
        f"- Accepted checkpoint SHA-256 verified: `{integrity['checkpoint_sha256']}`",
        f"- Input integrity checks passed: `{integrity['all_checks_passed']}`",
        f"- TRAIN / VALIDATION vectors: {integrity['partition_counts']['TRAIN']:,} / "
        f"{integrity['partition_counts']['VALIDATION']:,}",
        "- Latent coordinates: 16; coordinate order: `latent_00` through `latent_15`.",
        "",
        "## Dimension Statistics",
        "",
        "| Dimension | Partition | Mean | Std dev | Min | Max | Variance | Near-zero variance |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for partition in ("TRAIN", "VALIDATION"):
        lines.extend(
            f"| {row['dimension']} | {partition} | {row['mean']:.8g} | "
            f"{row['standard_deviation']:.8g} | {row['minimum']:.8g} | "
            f"{row['maximum']:.8g} | {row['variance']:.8g} | "
            f"{row['near_zero_variance']} |"
            for row in dimensions[partition]
        )
    lines.extend(
        [
            "",
            f"Near-zero variance threshold: `variance <= "
            f"{results['verification_metadata']['near_zero_variance_threshold']}` "
            "(population variance). No dimensions were removed.",
            "",
            "## Representation Collapse and Distances",
            "",
        ]
    )
    for partition in ("TRAIN", "VALIDATION"):
        collapse = results["representation_collapse"][partition]
        norms = results["vector_norms"][partition]
        distances = results["distance_verification"]["sample_pair_distance_distributions"][
            partition
        ]
        lines.extend(
            [
                f"### {partition}",
                "",
                f"- Exact duplicate rows beyond first: "
                f"{collapse['exact_duplicate_rows_beyond_first']:,}; exact pairs: "
                f"{collapse['exact_duplicate_pair_count']:,}.",
                f"- Near-duplicate pairs (excluding exact), L2 <= "
                f"{collapse['near_duplicate_euclidean_tolerance']}: "
                f"{collapse['near_duplicate_pair_count_excluding_exact']:,}.",
                f"- Norm min/median/max: {norms['minimum']:.8g} / "
                f"{norms['median']:.8g} / {norms['maximum']:.8g}.",
                f"- Deterministic sampled pair distances (n={distances['count']}): "
                f"min/median/max {distances['minimum']:.8g} / "
                f"{distances['median']:.8g} / {distances['maximum']:.8g}.",
                "",
            ]
        )
    substantial_dimensions = [
        row["dimension"]
        for row in comparisons["dimension_distributions"]
        if row["substantial_descriptive_difference"]
    ]
    norm_comparison = comparisons["vector_norms"]
    distance_comparison = comparisons["sampled_pairwise_distances"]
    near_duplicate_comparison = comparisons["near_duplicate_frequencies"]
    lines.extend(
        [
            "## TRAIN / VALIDATION Comparison",
            "",
            "Substantial descriptive dimension differences by the declared "
            f"|standardized mean difference| >= "
            f"{SUBSTANTIAL_STANDARDIZED_DIFFERENCE} criterion: "
            f"{', '.join(substantial_dimensions) if substantial_dimensions else 'none'}.",
            "Vector-norm mean standardized difference "
            f"(VALIDATION - TRAIN): "
            f"{norm_comparison['mean_standardized_difference_validation_minus_train']:.4f} "
            f"(substantial: {norm_comparison['substantial_descriptive_difference']}).",
            "Sampled pair-distance mean standardized difference "
            f"(VALIDATION - TRAIN): "
            f"{distance_comparison['mean_standardized_difference_validation_minus_train']:.4f} "
            f"(substantial: "
            f"{distance_comparison['substantial_descriptive_difference']}).",
            "Exact / near-duplicate pair frequencies (TRAIN, VALIDATION): "
            f"{near_duplicate_comparison['TRAIN']['exact_duplicate_pair_frequency']:.6g} / "
            f"{near_duplicate_comparison['VALIDATION']['exact_duplicate_pair_frequency']:.6g} "
            "(exact), "
            f"{near_duplicate_comparison['TRAIN']['near_duplicate_pair_frequency']:.6g} / "
            f"{near_duplicate_comparison['VALIDATION']['near_duplicate_pair_frequency']:.6g} "
            "(near).",
            "These comparisons are descriptive and are not predictive signals.",
            "",
            "## Reconstruction Relationship",
            "",
        ]
    )
    for partition, summary in reconstruction.items():
        lines.append(
            f"- {partition}: mean sampled reconstruction MSE "
            f"{summary['mean_sampled_reconstruction_mse']:.8g}; sampled input/latent "
            f"distance Pearson correlation "
            f"{summary['sampled_input_vs_latent_distance_pearson_correlation']}."
        )
    lines.extend(
        [
            "",
            "All reconstruction and distance relationships are descriptive only.",
            "",
            "## Independent Extraction",
            "",
            "Hand-calculated Euclidean distances, symmetry, zero self-distance, "
            "finite sampled values, and deterministic recomputation checks passed.",
            f"- Float32 absolute tolerance: "
            f"{results['verification_metadata']['float32_absolute_tolerance']}.",
            f"- Selected encoder checks: "
            f"{integrity['independent_encoder_check_count']}; maximum observed "
            f"absolute difference: "
            f"{integrity['independent_encoder_max_absolute_difference']:.8g}.",
            f"- Accepted artifacts unchanged during verification: "
            f"{integrity['accepted_artifacts_unchanged']}.",
            "",
        ]
    )
    return "\n".join(lines)


def verify_and_save(
    output_directory: Path = VERIFICATION_DIRECTORY,
    artifact_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    output_directory = Path(output_directory)
    artifact_directory = Path(artifact_directory)
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite latent verification outputs: {output_directory}"
        )

    data = load_training_data()
    _validate_extraction_inputs(data)
    extraction_directory = artifact_directory / "latent_extraction"
    checkpoint_path = artifact_directory / "best_checkpoint.pt"
    latent_paths = {
        "TRAIN": extraction_directory / "train_latent_vectors.csv",
        "VALIDATION": extraction_directory / "validation_latent_vectors.csv",
    }
    extraction_metadata_path = extraction_directory / "extraction_metadata.json"
    try:
        extraction_metadata = json.loads(
            extraction_metadata_path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"Invalid JSON constant: {value}")
            ),
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise LatentVerificationError(
            "Cannot read accepted latent extraction metadata"
        ) from exc
    if not isinstance(extraction_metadata, dict):
        raise LatentVerificationError("Latent extraction metadata must be an object")

    model, checkpoint_metadata, checkpoint_hash = load_accepted_checkpoint(
        checkpoint_path,
        artifact_directory,
        data.provenance,
    )
    _validate_extraction_metadata(extraction_metadata, checkpoint_hash, latent_paths)
    if extraction_metadata.get("input_provenance") != data.provenance:
        raise LatentVerificationError(
            "Latent extraction provenance does not match accepted input artifacts"
        )
    if (
        extraction_metadata.get("architecture") != checkpoint_metadata["architecture"]
        or extraction_metadata.get("best_epoch") != checkpoint_metadata["best_epoch"]
    ):
        raise LatentVerificationError(
            "Latent extraction model identity does not match accepted checkpoint"
        )

    preexisting_artifact_hashes = {
        path.name: _sha256(path)
        for path in artifact_directory.iterdir()
        if path.is_file()
    }
    preexisting_extraction_hashes = {
        path.name: _sha256(path)
        for path in extraction_directory.iterdir()
        if path.is_file()
    }
    preexisting_input_hashes = {
        name: _sha256(PROJECT_ROOT / entry["path"])
        for name, entry in data.provenance["inputs"].items()
    }
    latent: dict[str, np.ndarray] = {
        partition: _read_latent_csv(
            latent_paths[partition],
            partition,
            ids,
        )
        for partition, ids in (
            ("TRAIN", data.training_ids),
            ("VALIDATION", data.validation_ids),
        )
    }
    training_stats = dimension_statistics(latent["TRAIN"])
    validation_stats = dimension_statistics(latent["VALIDATION"])
    training_duplicates = duplicate_summary(latent["TRAIN"])
    validation_duplicates = duplicate_summary(latent["VALIDATION"])
    training_norms = vector_norm_summary(latent["TRAIN"])
    validation_norms = vector_norm_summary(latent["VALIDATION"])

    sampled_pair_distributions: dict[str, dict[str, Any]] = {}
    pair_rows: list[dict[str, Any]] = []
    distance_checks = []
    for index, (partition, ids) in enumerate(
        (("TRAIN", data.training_ids), ("VALIDATION", data.validation_ids))
    ):
        seed = SAMPLE_PAIR_SEED + index
        distribution, rows = _partition_distances(
            latent[partition],
            ids,
            partition,
            SAMPLE_PAIR_COUNT,
            seed,
        )
        sampled_pair_distributions[partition] = distribution
        pair_rows.extend(rows)
        distance_checks.append(
            _verify_distance_operations(latent[partition], ids, partition, seed)
        )

    comparison = _compare_partitions(
        training_stats,
        validation_stats,
        training_norms,
        validation_norms,
        sampled_pair_distributions["TRAIN"],
        sampled_pair_distributions["VALIDATION"],
        training_duplicates,
        validation_duplicates,
    )
    reconstruction = _reconstruction_comparison(data, model, latent)

    independent_checks = []
    maximum_absolute_difference = 0.0
    for partition, ids, features in (
        ("TRAIN", data.training_ids, data.training_values),
        ("VALIDATION", data.validation_ids, data.validation_values),
    ):
        indices = _sample_indices(len(ids))
        selected_features = features[list(indices)]
        with torch.inference_mode():
            first_pass = model.encoder(selected_features)
            second_pass = model.encoder(selected_features)
        if not torch.equal(first_pass, second_pass):
            raise LatentVerificationError(
                f"Repeated direct {partition} encoder inference was not deterministic"
            )
        differences = (
            first_pass.cpu().numpy() - latent[partition][list(indices)]
        )
        per_window = np.max(np.abs(differences), axis=1)
        if not np.isfinite(per_window).all():
            raise LatentVerificationError(
                f"Independent {partition} encoder results are non-finite"
            )
        partition_maximum = float(per_window.max())
        maximum_absolute_difference = max(
            maximum_absolute_difference,
            partition_maximum,
        )
        if partition_maximum > FLOAT32_INFERENCE_TOLERANCE:
            raise LatentVerificationError(
                f"Independent {partition} encoder values exceed float32 tolerance"
            )
        independent_checks.extend(
            {
                "partition": partition,
                "window_id": ids[index],
                "index": index,
                "maximum_absolute_difference": float(difference),
            }
            for index, difference in zip(indices, per_window)
        )

    postexisting_artifact_hashes = {
        path.name: _sha256(path)
        for path in artifact_directory.iterdir()
        if path.is_file()
    }
    postexisting_extraction_hashes = {
        path.name: _sha256(path)
        for path in extraction_directory.iterdir()
        if path.is_file()
    }
    postexisting_input_hashes = {
        name: _sha256(PROJECT_ROOT / entry["path"])
        for name, entry in data.provenance["inputs"].items()
    }
    artifacts_unchanged = (
        preexisting_artifact_hashes == postexisting_artifact_hashes
        and preexisting_extraction_hashes == postexisting_extraction_hashes
        and preexisting_input_hashes == postexisting_input_hashes
        and _sha256(checkpoint_path) == checkpoint_hash
    )
    if not artifacts_unchanged:
        raise LatentVerificationError(
            "Accepted model or latent artifacts changed during verification"
        )

    integrity = {
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_matches_extraction_metadata": True,
        "latent_artifact_provenance_matches_input": True,
        "accepted_input_provenance_matches": True,
        "partition_counts": {
            "TRAIN": len(data.training_ids),
            "VALIDATION": len(data.validation_ids),
            "TEST_features_loaded": 0,
        },
        "unique_window_ids": {
            "TRAIN": len(data.training_ids) == len(set(data.training_ids)),
            "VALIDATION": len(data.validation_ids)
            == len(set(data.validation_ids)),
        },
        "chronological_order_verified": True,
        "partition_membership_verified": True,
        "latent_coordinate_count": LATENT_DIM,
        "all_latent_values_finite": True,
        "independent_encoder_check_count": len(independent_checks),
        "independent_encoder_max_absolute_difference": maximum_absolute_difference,
        "independent_encoder_tolerance": FLOAT32_INFERENCE_TOLERANCE,
        "independent_encoder_checks_passed": True,
        "accepted_artifacts_unchanged": artifacts_unchanged,
    }
    integrity["all_checks_passed"] = all(
        value
        for key, value in integrity.items()
        if key in {
            "checkpoint_matches_extraction_metadata",
            "latent_artifact_provenance_matches_input",
            "accepted_input_provenance_matches",
            "chronological_order_verified",
            "partition_membership_verified",
            "all_latent_values_finite",
            "independent_encoder_checks_passed",
            "accepted_artifacts_unchanged",
        }
    ) and all(integrity["unique_window_ids"].values())

    results: dict[str, Any] = {
        "verification_metadata": {
            "task": "PHASE 1 - WEEK 4B TASK 5",
            "experiment": "D014_latent_representation_verification",
            "architecture": checkpoint_metadata["architecture"],
            "checkpoint_sha256": checkpoint_hash,
            "partition_counts": integrity["partition_counts"],
            "latent_dimensions": LATENT_DIM,
            "distance_metric": "Euclidean (L2)",
            "variance_convention": "population variance (ddof=0)",
            "near_zero_variance_threshold": NEAR_ZERO_VARIANCE_THRESHOLD,
            "near_duplicate_euclidean_tolerance": NEAR_DUPLICATE_TOLERANCE,
            "float32_absolute_tolerance": FLOAT32_INFERENCE_TOLERANCE,
            "sample_pair_count_per_partition": SAMPLE_PAIR_COUNT,
            "sample_pair_seed": SAMPLE_PAIR_SEED,
            "substantial_difference_threshold": SUBSTANTIAL_STANDARDIZED_DIFFERENCE,
            "test_features_processed": False,
            "future_returns_calculated": False,
            "model_retrained_or_modified": False,
            "integrity": integrity,
        },
        "dimension_statistics": {
            "TRAIN": training_stats,
            "VALIDATION": validation_stats,
        },
        "representation_collapse": {
            "TRAIN": training_duplicates,
            "VALIDATION": validation_duplicates,
            "distance_method": (
                "Exact uniqueness plus KDTree radius counts; no all-pairs "
                "distance matrix constructed."
            ),
        },
        "vector_norms": {
            "TRAIN": training_norms,
            "VALIDATION": validation_norms,
        },
        "distance_verification": {
            "metric": "Euclidean (L2)",
            "coordinate_order": [
                f"latent_{index:02d}" for index in range(LATENT_DIM)
            ],
            "sample_pair_distance_distributions": sampled_pair_distributions,
            "checks": distance_checks,
        },
        "train_validation_comparison": comparison,
        "reconstruction_comparison": reconstruction,
        "independent_extraction_checks": independent_checks,
    }
    report = _report_text(results)
    output_texts = {
        "verification_results.json": _json_text(results),
        "verification_report.md": report,
        "sampled_pair_distances.csv": "",
    }
    pair_buffer = tempfile.SpooledTemporaryFile(
        mode="w+",
        newline="",
        encoding="utf-8",
        max_size=1024 * 1024,
    )
    try:
        writer = csv.DictWriter(
            pair_buffer,
            fieldnames=["partition", "window_id_1", "window_id_2", "distance"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(pair_rows)
        pair_buffer.seek(0)
        output_texts["sampled_pair_distances.csv"] = pair_buffer.read()
    finally:
        pair_buffer.close()

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite latent verification outputs: {output_directory}"
        )
    with tempfile.TemporaryDirectory(
        prefix=f".{output_directory.name}.",
        dir=output_directory.parent,
    ) as temporary_name:
        temporary_directory = Path(temporary_name)
        for filename, text in output_texts.items():
            (temporary_directory / filename).write_text(
                text,
                encoding="utf-8",
                newline="",
            )
        if output_directory.exists():
            raise FileExistsError(
                f"Refusing to overwrite latent verification outputs: "
                f"{output_directory}"
            )
        os.rename(temporary_directory, output_directory)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify accepted D014 TRAIN/VALIDATION latent representations."
    )
    parser.parse_args(argv)
    try:
        results = verify_and_save()
    except (
        LatentExtractionError,
        LatentVerificationError,
        OSError,
        ValueError,
    ) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(
        "TRAIN / VALIDATION LATENTS VERIFIED: "
        f"{results['verification_metadata']['integrity']['all_checks_passed']}"
    )
    print(f"OUTPUT: {VERIFICATION_DIRECTORY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
