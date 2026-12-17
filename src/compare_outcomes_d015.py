from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.compare_clustering_d015 import _read_240d_assignments
from src.compare_representations_d015 import _load_cohort
from src.evaluate_frozen_protocol import (
    HORIZONS,
    N_CLUSTERS,
    _assignments,
    _load_manifest,
    _outcomes,
    _read_csv,
    _read_json,
    _stats_fields,
    _write_csv,
)
from src.evaluate_frozen_protocol import _evaluate as evaluate_d013
from src.generate_bitstamp_windows import PROJECT_ROOT
from src.train_autoencoder import load_best_checkpoint


COHORT_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "comparison_d015"
DEFAULT_OUTPUT_DIRECTORY = COHORT_DIRECTORY / "task_4c_4"
D013_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)
D013_OUTCOME_DIRECTORY = D013_DIRECTORY / "task_3d_a"
D013_EVALUATION_DIRECTORY = D013_DIRECTORY / "task_3e_a"
D014_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "autoencoder_16"
TASK_4C_2_DIRECTORY = COHORT_DIRECTORY / "task_4c_2"
TASK_4C_3_DIRECTORY = COHORT_DIRECTORY / "task_4c_3"
EXPECTED_COUNTS = {"TRAIN": 22_006, "VALIDATION": 4_665}
CANONICAL_SOURCE_PATH = "data/processed/bitstamp_btcusd_4h.csv"
CANONICAL_SOURCE_HASH = (
    "caf5b3ca9992255a1961b76cb85565bfab09e408acb5c9326b9c6a05c8515c4c"
)
PROTOCOL = "D015"


class OutcomeComparisonError(ValueError):
    """Raised when accepted D015 outcome comparison inputs fail validation."""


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
        raise OutcomeComparisonError(
            f"Cannot read {description}: {path}"
        ) from exc
    if not isinstance(value, dict):
        raise OutcomeComparisonError(f"{description} must be a JSON object")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def validate_exact_ids(
    actual: Sequence[str],
    expected: Sequence[str],
    description: str,
) -> None:
    if len(actual) != len(set(actual)):
        raise OutcomeComparisonError(f"Duplicate IDs in {description}")
    if tuple(actual) != tuple(expected):
        raise OutcomeComparisonError(
            f"{description} IDs do not match the accepted cohort order"
        )


def load_16d_assignments(
    path: Path,
    partition: str,
    expected_ids: Sequence[str],
) -> tuple[list[str], np.ndarray]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None:
                raise OutcomeComparisonError(
                    f"Accepted 16D {partition} assignments have no header"
                )
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise OutcomeComparisonError(
            f"Cannot read accepted 16D {partition} assignments: {path}"
        ) from exc
    ids: list[str] = []
    labels: list[int] = []
    for row in rows:
        if row.get("partition") != partition:
            raise OutcomeComparisonError(
                f"16D {partition} assignment contains a different partition"
            )
        window_id = row.get("window_id")
        try:
            cluster = int(row["cluster"])
        except (KeyError, TypeError, ValueError) as exc:
            raise OutcomeComparisonError(
                f"Invalid 16D {partition} assignment row"
            ) from exc
        if not window_id or not 0 <= cluster < N_CLUSTERS:
            raise OutcomeComparisonError(
                f"Invalid 16D {partition} assignment ID or cluster"
            )
        ids.append(window_id)
        labels.append(cluster)
    validate_exact_ids(ids, expected_ids, f"16D {partition} assignments")
    return ids, np.asarray(labels, dtype=np.int64)


def load_model_assignments(
    cohort: Any,
) -> dict[str, dict[str, tuple[list[str], np.ndarray]]]:
    train_240_ids, train_240_labels, _ = _read_240d_assignments(
        D013_DIRECTORY / "training_assignments.csv",
        "TRAIN",
        cohort.ids_by_partition["TRAIN"],
        cohort.starts[: EXPECTED_COUNTS["TRAIN"]],
        cohort.ends[: EXPECTED_COUNTS["TRAIN"]],
    )
    validation_240_ids, validation_240_labels, _ = _read_240d_assignments(
        D013_DIRECTORY / "validation_assignments.csv",
        "VALIDATION",
        cohort.ids_by_partition["VALIDATION"],
        cohort.starts[EXPECTED_COUNTS["TRAIN"] :],
        cohort.ends[EXPECTED_COUNTS["TRAIN"] :],
    )
    train_16_ids, train_16_labels = load_16d_assignments(
        TASK_4C_3_DIRECTORY / "16d_train_assignments.csv",
        "TRAIN",
        cohort.ids_by_partition["TRAIN"],
    )
    validation_16_ids, validation_16_labels = load_16d_assignments(
        TASK_4C_3_DIRECTORY / "16d_validation_assignments.csv",
        "VALIDATION",
        cohort.ids_by_partition["VALIDATION"],
    )
    return {
        "240D": {
            "TRAIN": (train_240_ids, train_240_labels),
            "VALIDATION": (validation_240_ids, validation_240_labels),
        },
        "16D": {
            "TRAIN": (train_16_ids, train_16_labels),
            "VALIDATION": (validation_16_ids, validation_16_labels),
        },
    }


def load_accepted_d013_outcomes(
    cohort: Any,
) -> dict[str, list[dict[str, Any]]]:
    metadata = _read_json(
        D013_OUTCOME_DIRECTORY / "analysis_metadata.json",
        "accepted D013 outcome metadata",
    )
    if metadata.get("analysis") != (
        "chronological_training_validation_post_window_outcomes"
    ):
        raise OutcomeComparisonError("Accepted D013 outcome analysis is invalid")
    if metadata.get("partition_window_counts") != EXPECTED_COUNTS:
        raise OutcomeComparisonError("Accepted D013 partition counts are invalid")
    provenance = metadata.get("provenance")
    if not isinstance(provenance, dict):
        raise OutcomeComparisonError("Accepted D013 provenance is invalid")
    if provenance.get("canonical_dataset_sha256") != CANONICAL_SOURCE_HASH:
        raise OutcomeComparisonError("Accepted D013 canonical source hash is invalid")
    manifest = _load_manifest(
        PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h_windows.csv"
    )
    outcomes: dict[str, list[dict[str, Any]]] = {}
    for partition, assignment_name, outcome_name in (
        ("TRAIN", "training_assignments.csv", "training_window_outcomes.csv"),
        (
            "VALIDATION",
            "validation_assignments.csv",
            "validation_window_outcomes.csv",
        ),
    ):
        assignment_path = D013_DIRECTORY / assignment_name
        assignments = _assignments(
            _read_csv(assignment_path, f"{partition} assignments"),
            partition,
            CANONICAL_SOURCE_PATH,
            CANONICAL_SOURCE_HASH,
        )
        partition_outcomes = _outcomes(
            _read_csv(
                D013_OUTCOME_DIRECTORY / outcome_name,
                f"accepted {partition} outcomes",
            ),
            partition,
            assignments,
            manifest,
            CANONICAL_SOURCE_PATH,
            CANONICAL_SOURCE_HASH,
        )
        validate_exact_ids(
            [row["window_id"] for row in partition_outcomes],
            cohort.ids_by_partition[partition],
            f"accepted D013 {partition} outcomes",
        )
        outcomes[partition] = partition_outcomes
    return outcomes


def apply_model_assignments(
    outcomes: Mapping[str, Sequence[dict[str, Any]]],
    assignments: Mapping[str, tuple[Sequence[str], np.ndarray]],
) -> dict[str, list[dict[str, Any]]]:
    mapped: dict[str, list[dict[str, Any]]] = {}
    for partition in ("TRAIN", "VALIDATION"):
        ids, labels = assignments[partition]
        outcome_ids = [row["window_id"] for row in outcomes[partition]]
        validate_exact_ids(
            ids,
            outcome_ids,
            f"{partition} model assignment",
        )
        if labels.shape != (len(outcome_ids),):
            raise OutcomeComparisonError(
                f"{partition} model label shape is invalid"
            )
        mapped[partition] = [
            {**row, "cluster": int(labels[index])}
            for index, row in enumerate(outcomes[partition])
        ]
    return mapped


def validate_240d_outcome_mapping(
    outcomes: Mapping[str, Sequence[dict[str, Any]]],
    assignments: Mapping[str, tuple[Sequence[str], np.ndarray]],
) -> None:
    for partition in ("TRAIN", "VALIDATION"):
        ids, labels = assignments[partition]
        if tuple(ids) != tuple(row["window_id"] for row in outcomes[partition]):
            raise OutcomeComparisonError(
                f"240D {partition} assignment/outcome IDs are misaligned"
            )
        if any(
            int(labels[index]) != row["cluster"]
            for index, row in enumerate(outcomes[partition])
        ):
            raise OutcomeComparisonError(
                f"240D {partition} assignment/outcome clusters disagree"
            )


def add_model_field(
    rows: Sequence[dict[str, Any]],
    model: str,
) -> list[dict[str, Any]]:
    return [{"model": model, **row} for row in rows]


def evaluate_models(
    outcomes: Mapping[str, Sequence[dict[str, Any]]],
    assignments: Mapping[str, Mapping[str, tuple[Sequence[str], np.ndarray]]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for model in ("240D", "16D"):
        mapped = apply_model_assignments(outcomes, assignments[model])
        evaluated = evaluate_d013(mapped)
        results[model] = {
            key: add_model_field(rows, model)
            for key, rows in evaluated.items()
        }
    return results


def _csv_scalar(value: str | None) -> float | int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _values_match(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    if isinstance(left, int) and isinstance(right, int):
        return left == right
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)


def verify_benchmark_equality(
    results: Mapping[str, Mapping[str, Sequence[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    accepted_rows = _read_csv(
        D013_EVALUATION_DIRECTORY / "partition_benchmarks.csv",
        "accepted D013 partition benchmarks",
    )
    accepted: dict[tuple[str, int], dict[str, str]] = {}
    for row in accepted_rows:
        if row["benchmark_type"] != "partition_overall":
            continue
        key = (row["partition"], int(row["horizon_candles"]))
        accepted[key] = row
    verification: list[dict[str, Any]] = []
    for model in ("240D", "16D"):
        computed_rows = [
            row
            for row in results[model]["benchmarks"]
            if row["benchmark_type"] == "partition_overall"
        ]
        for row in computed_rows:
            key = (row["partition"], int(row["horizon_candles"]))
            accepted_row = accepted.get(key)
            if accepted_row is None:
                raise OutcomeComparisonError(
                    f"Accepted D013 benchmark missing for {key}"
                )
            fields = ("membership_count", *_stats_fields())
            compared = 0
            all_equal = True
            for field in fields:
                left = _csv_scalar(accepted_row.get(field))
                right = row.get(field)
                compared += 1
                all_equal = all_equal and _values_match(left, right)
            if not all_equal:
                raise OutcomeComparisonError(
                    f"Partition benchmark mismatch for {model} {key}"
                )
            verification.append(
                {
                    "model": model,
                    "partition": row["partition"],
                    "horizon_candles": row["horizon_candles"],
                    "accepted_membership_count": _csv_scalar(
                        accepted_row["membership_count"]
                    ),
                    "computed_membership_count": row["membership_count"],
                    "accepted_valid_observations": _csv_scalar(
                        accepted_row["valid_observations"]
                    ),
                    "computed_valid_observations": row["valid_observations"],
                    "accepted_mean_return": _csv_scalar(
                        accepted_row["mean_return"]
                    ),
                    "computed_mean_return": row["mean_return"],
                    "accepted_positive_return_percentage": _csv_scalar(
                        accepted_row["positive_return_percentage"]
                    ),
                    "computed_positive_return_percentage": row[
                        "positive_return_percentage"
                    ],
                    "compared_fields": compared,
                    "verified": all_equal,
                }
            )
    if len(verification) != 12:
        raise OutcomeComparisonError(
            "Partition benchmark verification did not cover both models "
            "and both partitions at H1/H3/H6"
        )
    return verification


def historical_regime_summaries(
    results: Mapping[str, Mapping[str, Sequence[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in ("240D", "16D"):
        annual = results[model]["annual"]
        for partition in ("TRAIN", "VALIDATION"):
            years = sorted(
                {
                    row["year"]
                    for row in annual
                    if row["partition"] == partition
                    and row["horizon_candles"] == 6
                }
            )
            for year in years:
                candidates = [
                    row
                    for row in annual
                    if row["partition"] == partition
                    and row["horizon_candles"] == 6
                    and row["year"] == year
                ]
                dominant = max(
                    candidates,
                    key=lambda row: (
                        row["cluster_year_share_percentage"],
                        -row["cluster"],
                    ),
                )
                rows.append(
                    {
                        "model": model,
                        "partition": partition,
                        "year": year,
                        "horizon_candles": 6,
                        "dominant_cluster": dominant["cluster"],
                        "dominant_cluster_year_share_percentage": dominant[
                            "cluster_year_share_percentage"
                        ],
                        "dominant_membership_count": dominant[
                            "membership_count"
                        ],
                        "dominant_valid_observations": dominant[
                            "valid_observations"
                        ],
                        "dominant_mean_return": dominant["mean_return"],
                        "nonempty_cluster_count": sum(
                            row["membership_count"] > 0 for row in candidates
                        ),
                    }
                )
    return rows


def effective_rank(matrix: np.ndarray) -> tuple[float, float]:
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] == 0:
        raise OutcomeComparisonError("Effective-rank input matrix is invalid")
    if not np.isfinite(matrix).all():
        raise OutcomeComparisonError("Effective-rank input contains non-finite values")
    covariance = np.cov(matrix, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    tolerance = 1e-12 * max(1.0, float(np.max(np.abs(eigenvalues))))
    if np.any(eigenvalues < -tolerance):
        raise OutcomeComparisonError("Covariance eigenvalues contain a negative value")
    eigenvalues = np.maximum(eigenvalues, 0.0)
    total = float(np.sum(eigenvalues))
    if total <= 0.0:
        raise OutcomeComparisonError("Covariance eigenvalues have zero sum")
    probabilities = eigenvalues / total
    positive = probabilities[probabilities > 0.0]
    rank = float(np.exp(-np.sum(positive * np.log(positive))))
    return rank, rank / matrix.shape[1]


def latent_dimension_summary(
    matrix: np.ndarray,
) -> dict[str, Any]:
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise OutcomeComparisonError("Latent matrix is invalid")
    if not np.isfinite(matrix).all():
        raise OutcomeComparisonError("Latent matrix contains non-finite values")
    variances = np.var(matrix, axis=0, ddof=0)
    rank, normalized_rank = effective_rank(matrix)
    return {
        "window_count": int(matrix.shape[0]),
        "latent_dimension": int(matrix.shape[1]),
        "coordinate_variances": [float(value) for value in variances],
        "coordinate_variance_minimum": float(np.min(variances)),
        "coordinate_variance_maximum": float(np.max(variances)),
        "effective_rank": rank,
        "effective_rank_normalized": normalized_rank,
    }


def load_latent_vectors(
    path: Path,
    partition: str,
    expected_ids: Sequence[str],
) -> np.ndarray:
    try:
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None:
                raise OutcomeComparisonError(
                    f"Accepted {partition} latent vectors have no header"
                )
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise OutcomeComparisonError(
            f"Cannot read accepted {partition} latent vectors: {path}"
        ) from exc
    ids = [row.get("window_id", "") for row in rows]
    validate_exact_ids(ids, expected_ids, f"{partition} latent vectors")
    latent_fields = [f"latent_{index:02d}" for index in range(16)]
    if not all(field in (reader.fieldnames or []) for field in latent_fields):
        raise OutcomeComparisonError(
            f"Accepted {partition} latent vectors lack 16 coordinates"
        )
    matrix: list[list[float]] = []
    for row in rows:
        if row.get("partition") != partition:
            raise OutcomeComparisonError(
                f"Accepted {partition} latent vectors contain another partition"
            )
        try:
            matrix.append([float(row[field]) for field in latent_fields])
        except (KeyError, TypeError, ValueError) as exc:
            raise OutcomeComparisonError(
                f"Invalid accepted {partition} latent value"
            ) from exc
    result = np.asarray(matrix, dtype=np.float64)
    if result.shape != (len(expected_ids), 16) or not np.isfinite(result).all():
        raise OutcomeComparisonError(
            f"Accepted {partition} latent matrix is invalid"
        )
    return result


def load_reconstruction_mse() -> dict[str, Any]:
    metadata = _json_file(
        D014_DIRECTORY / "latent_extraction" / "extraction_metadata.json",
        "accepted D014 extraction metadata",
    )
    if metadata.get("experiment") != "D014_frozen_encoder_latent_extraction":
        raise OutcomeComparisonError("Accepted D014 experiment is invalid")
    best_epoch = metadata.get("best_epoch")
    checkpoint_hash = metadata.get("checkpoint_sha256")
    if not isinstance(best_epoch, int) or not isinstance(checkpoint_hash, str):
        raise OutcomeComparisonError("Accepted D014 checkpoint metadata is invalid")
    if checkpoint_hash != _sha256(D014_DIRECTORY / "best_checkpoint.pt"):
        raise OutcomeComparisonError("Accepted D014 checkpoint hash mismatch")
    _, checkpoint_metadata = load_best_checkpoint(
        D014_DIRECTORY / "best_checkpoint.pt"
    )
    if checkpoint_metadata.get("best_epoch") != best_epoch:
        raise OutcomeComparisonError("Accepted D014 checkpoint epoch mismatch")
    mse_values = {}
    for partition, key in (
        ("TRAIN", "final_training_mse"),
        ("VALIDATION", "final_validation_mse"),
    ):
        value = checkpoint_metadata.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise OutcomeComparisonError(
                f"Accepted D014 {partition} checkpoint MSE is invalid"
            )
        mse_values[partition] = float(value)
    return {
        "selected_epoch": best_epoch,
        "TRAIN": {"reconstruction_mse": mse_values["TRAIN"]},
        "VALIDATION": {"reconstruction_mse": mse_values["VALIDATION"]},
        "identity_240D_baseline": {
            "reconstruction_mse": 0.0,
            "description": "Lossless identity reconstruction",
        },
    }


def build_representation_quality(
    cohort: Any,
) -> dict[str, Any]:
    latent = {
        partition: load_latent_vectors(
            D014_DIRECTORY
            / "latent_extraction"
            / f"{partition.lower()}_latent_vectors.csv",
            partition,
            cohort.ids_by_partition[partition],
        )
        for partition in ("TRAIN", "VALIDATION")
    }
    quality: dict[str, Any] = {
        "protocol": PROTOCOL,
        "reconstruction": load_reconstruction_mse(),
        "latent_dimension_variation": {
            partition: latent_dimension_summary(latent[partition])
            for partition in ("TRAIN", "VALIDATION")
        },
        "accepted_clustering": {
            "compactness": _json_file(
                TASK_4C_3_DIRECTORY / "compactness_summary.json",
                "accepted 4C-3 compactness",
            ),
            "seed_stability": _json_file(
                TASK_4C_3_DIRECTORY / "seed_stability.json",
                "accepted 4C-3 seed stability",
            ),
            "ari_comparison": _json_file(
                TASK_4C_3_DIRECTORY / "ari_comparison.json",
                "accepted 4C-3 ARI",
            ),
        },
        "accepted_similarity": {
            "computational_cost": _json_file(
                TASK_4C_2_DIRECTORY / "computational_cost.json",
                "accepted 4C-2 computational cost",
            ),
            "jaccard": _json_file(
                TASK_4C_2_DIRECTORY / "jaccard_summaries.json",
                "accepted 4C-2 Jaccard",
            ),
            "ranking": _json_file(
                TASK_4C_2_DIRECTORY / "ranking_agreement.json",
                "accepted 4C-2 ranking",
            ),
            "distance": _json_file(
                TASK_4C_2_DIRECTORY / "distance_summaries.json",
                "accepted 4C-2 distance",
            ),
        },
    }
    return quality


def input_hashes() -> dict[str, str]:
    paths = {
        "cohort_manifest": COHORT_DIRECTORY / "shared_cohort_manifest.csv",
        "source_intervals": COHORT_DIRECTORY / "source_provenance.csv",
        "cohort_provenance": COHORT_DIRECTORY / "provenance.json",
        "partition_counts": COHORT_DIRECTORY / "partition_counts.json",
        "240d_training_assignments": D013_DIRECTORY / "training_assignments.csv",
        "240d_validation_assignments": D013_DIRECTORY / "validation_assignments.csv",
        "16d_training_assignments": TASK_4C_3_DIRECTORY
        / "16d_train_assignments.csv",
        "16d_validation_assignments": TASK_4C_3_DIRECTORY
        / "16d_validation_assignments.csv",
        "training_outcomes": D013_OUTCOME_DIRECTORY
        / "training_window_outcomes.csv",
        "validation_outcomes": D013_OUTCOME_DIRECTORY
        / "validation_window_outcomes.csv",
        "accepted_outcome_metadata": D013_OUTCOME_DIRECTORY
        / "analysis_metadata.json",
        "accepted_d013_benchmarks": D013_EVALUATION_DIRECTORY
        / "partition_benchmarks.csv",
        "canonical_manifest": PROJECT_ROOT
        / "data"
        / "processed"
        / "bitstamp_btcusd_4h_windows.csv",
        "d014_checkpoint": D014_DIRECTORY / "best_checkpoint.pt",
        "d014_extraction_metadata": D014_DIRECTORY
        / "latent_extraction"
        / "extraction_metadata.json",
        "d014_train_latents": D014_DIRECTORY
        / "latent_extraction"
        / "train_latent_vectors.csv",
        "d014_validation_latents": D014_DIRECTORY
        / "latent_extraction"
        / "validation_latent_vectors.csv",
        "task_4c_2_computational_cost": TASK_4C_2_DIRECTORY
        / "computational_cost.json",
        "task_4c_2_jaccard": TASK_4C_2_DIRECTORY / "jaccard_summaries.json",
        "task_4c_2_ranking": TASK_4C_2_DIRECTORY / "ranking_agreement.json",
        "task_4c_2_distance": TASK_4C_2_DIRECTORY / "distance_summaries.json",
        "task_4c_3_compactness": TASK_4C_3_DIRECTORY
        / "compactness_summary.json",
        "task_4c_3_seed_stability": TASK_4C_3_DIRECTORY / "seed_stability.json",
        "task_4c_3_ari": TASK_4C_3_DIRECTORY / "ari_comparison.json",
    }
    return {name: _sha256(path) for name, path in paths.items()}


def _report(
    results: Mapping[str, Mapping[str, Sequence[dict[str, Any]]]],
    benchmark_verification: Sequence[dict[str, Any]],
    regime_rows: Sequence[dict[str, Any]],
    quality: Mapping[str, Any],
) -> str:
    lines = [
        "# D015 Representation and Outcome Comparison - Task 4C-4",
        "",
        "Descriptive comparison of accepted 240D and 16D representations on "
        "the exact shared TRAIN/VALIDATION cohort only.",
        "",
        "- TRAIN: 22,006 windows; VALIDATION: 4,665 windows.",
        "- TEST features and outcomes were not accessed.",
        "- Accepted per-window outcomes were reused; future returns were not "
        "recalculated.",
        "- Model-specific cluster IDs were preserved; no cross-model label "
        "remapping was performed.",
        "",
        "## H6 cluster outcome comparison",
        "",
        "| Model | Cluster | Train valid | Validation valid | Train mean | "
        "Validation mean | Mean difference | Historical classification |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    comparison_by_key = {
        (row["model"], row["cluster"]): row
        for row in results["240D"]["comparisons"]
        + results["16D"]["comparisons"]
        if row["horizon_candles"] == 6
    }
    for model in ("240D", "16D"):
        for cluster in range(N_CLUSTERS):
            row = comparison_by_key[(model, cluster)]
            lines.append(
                f"| {model} | {cluster} | "
                f"{row['training_valid_count']} | "
                f"{row['validation_valid_count']} | "
                f"{row['training_mean_return']!r} | "
                f"{row['validation_mean_return']!r} | "
                f"{row['mean_return_difference_validation_minus_training']!r} | "
                f"{row['historical_classification']} |"
            )
    lines.extend(
        [
            "",
            "## TRAIN/VALIDATION consistency",
            "",
            "D013 H6 classifications are reported independently for each model.",
            "",
        ]
    )
    for model in ("240D", "16D"):
        classifications = [
            row["historical_classification"]
            for row in results[model]["comparisons"]
            if row["horizon_candles"] == 6
        ]
        lines.append(
            f"- {model}: "
            + ", ".join(
                f"{label}={classifications.count(label)}"
                for label in (
                    "stable historical behaviour",
                    "unstable historical behaviour",
                    "insufficient observations",
                )
            )
            + "."
        )
    lines.extend(
        [
            "",
            "## Benchmark-relative findings",
            "",
            "Each cluster is compared with the unclustered benchmark from the "
            "same partition. The 240D and 16D partition benchmarks were "
            "verified against accepted D013 outputs.",
            "",
        ]
    )
    for model in ("240D", "16D"):
        large = [
            row["cluster"]
            for row in results[model]["comparisons"]
            if row["horizon_candles"] == 6
            and row["large_partition_benchmark_difference"]
        ]
        lines.append(f"- {model} H6 large benchmark differences: {large}.")
    lines.extend(
        [
            "",
            "## Small-cluster findings",
            "",
        ]
    )
    for model in ("240D", "16D"):
        for partition in ("TRAIN", "VALIDATION"):
            counts = {
                category: sum(
                    row["partition"] == partition
                    and row["horizon_candles"] == 6
                    and row["sample_category"] == category
                    for row in results[model]["summaries"]
                )
                for category in ("EMPTY", "VERY SMALL", "SMALL", "STANDARD")
            }
            lines.append(
                f"- {model} {partition} H6: "
                + ", ".join(f"{key}={value}" for key, value in counts.items())
                + "."
            )
    lines.extend(
        [
            "",
            "## Overlap sensitivity",
            "",
            "The D013 greedy source-window-disjoint selection is applied "
            "within each partition and model-specific cluster. It does not "
            "make forward outcome intervals disjoint and does not create "
            "independent samples.",
            "",
            "| Model | Partition | Cluster | Original valid | Selected valid | "
            "Selected mean | Selected median | Selected positive % |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for model in ("240D", "16D"):
        for partition in ("TRAIN", "VALIDATION"):
            for cluster in range(N_CLUSTERS):
                row = next(
                    row
                    for row in results[model]["overlap"]
                    if row["partition"] == partition
                    and row["cluster"] == cluster
                    and row["horizon_candles"] == 6
                )
                lines.append(
                    f"| {model} | {partition} | {cluster} | "
                    f"{row['original_valid_count']} | "
                    f"{row['selected_valid_observations']} | "
                    f"{row['selected_mean_return']!r} | "
                    f"{row['selected_median_return']!r} | "
                    f"{row['selected_positive_return_percentage']!r} |"
                )
    lines.extend(
        [
            "",
            "## Historical regime concentration",
            "",
            "For each model, partition, and UTC year, the dominant H6 cluster "
            "is the cluster with the largest calendar-year membership share.",
            "",
            "| Model | Partition | Year | Dominant cluster | Share % | "
            "Nonempty clusters |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in regime_rows:
        lines.append(
            f"| {row['model']} | {row['partition']} | {row['year']} | "
            f"{row['dominant_cluster']} | "
            f"{row['dominant_cluster_year_share_percentage']!r} | "
            f"{row['nonempty_cluster_count']} |"
        )
    lines.extend(
        [
            "",
            "## Representation quality",
            "",
            "The 240D identity-reconstruction baseline has zero MSE by "
            "definition. The 16D MSE is the final evaluation of the restored "
            "D014 checkpoint at the accepted best epoch, from checkpoint metadata.",
            "",
        ]
    )
    reconstruction = quality["reconstruction"]
    lines.append(
        f"- 240D identity baseline MSE: "
        f"{reconstruction['identity_240D_baseline']['reconstruction_mse']!r}."
    )
    lines.append(
        f"- 16D epoch {reconstruction['selected_epoch']} TRAIN MSE: "
        f"{reconstruction['TRAIN']['reconstruction_mse']!r}; "
        "VALIDATION MSE: "
        f"{reconstruction['VALIDATION']['reconstruction_mse']!r}."
    )
    for partition in ("TRAIN", "VALIDATION"):
        latent = quality["latent_dimension_variation"][partition]
        lines.append(
            f"- 16D {partition} effective rank: "
            f"{latent['effective_rank']!r} "
            f"(normalized {latent['effective_rank_normalized']!r}); "
            f"coordinate variance range "
            f"{latent['coordinate_variance_minimum']!r}-"
            f"{latent['coordinate_variance_maximum']!r}."
        )
    compactness = quality["accepted_clustering"]["compactness"]
    lines.append(
        "- Accepted clustering compactness: "
        f"240D within-SS fraction "
        f"{compactness['240D']['within_ss_fraction_of_total_ss']!r}; "
        f"16D within-SS fraction "
        f"{compactness['16D']['within_ss_fraction_of_total_ss']!r}."
    )
    seed = quality["accepted_clustering"]["seed_stability"]
    lines.append(
        "- Accepted seed stability mean ARI: "
        f"240D TRAIN {seed['240D']['train_summary']['mean']!r}, "
        f"VALIDATION {seed['240D']['validation_summary']['mean']!r}; "
        f"16D TRAIN {seed['16D']['train_summary']['mean']!r}, "
        f"VALIDATION {seed['16D']['validation_summary']['mean']!r}."
    )
    lines.extend(
        [
            "",
            "## Fair comparison",
            "",
            "### A. Compression and storage",
            "",
            "The 16D representation uses 16 coordinates versus 240 for the "
            "identity representation. Reconstruction MSE and stored sizes are "
            "reported separately; no combined compression score is created.",
            "",
            "### B. Similarity retrieval behaviour",
            "",
            "Accepted 4C-2 Jaccard and full-candidate Spearman summaries are "
            "reported in the representation quality JSON. They describe "
            "concordance, not which representation retrieves better.",
            "",
            "### C. Clustering stability",
            "",
            "Accepted seed stability, ARI, and compactness summaries are "
            "reported independently. Raw inertia and distances are not "
            "compared across dimensions.",
            "",
            "### D. Historical outcome consistency",
            "",
            "D013 TRAIN-versus-VALIDATION consistency is reported for each "
            "model's own assignments only. No winner is declared.",
            "",
            "## Limitations",
            "",
            "- The 4C-3 small-cluster flag (partition share < 1%) is a "
            "descriptive reporting convention only. It does not affect cluster "
            "assignments, D013 classifications, model comparisons, or evaluation "
            "conclusions; D013 small-sample labels are separate.",
            "- Stride-one feature windows overlap heavily.",
            "- Source-disjoint selection does not make forward outcome intervals "
            "disjoint.",
            "- The accepted checkpoint was selected using VALIDATION.",
            "- No statistical significance or predictive usefulness is claimed.",
            "- The comparison is descriptive and has no untouched holdout.",
            "",
        ]
    )
    if not all(row["verified"] for row in benchmark_verification):
        raise OutcomeComparisonError("Benchmark verification was not complete")
    return "\n".join(lines)


def compare_outcomes(
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    output_directory = Path(output_directory)
    cohort, _ = _load_cohort(COHORT_DIRECTORY)
    hashes_before = input_hashes()
    accepted_outcomes = load_accepted_d013_outcomes(cohort)
    assignments = load_model_assignments(cohort)
    validate_240d_outcome_mapping(accepted_outcomes, assignments["240D"])
    results = evaluate_models(accepted_outcomes, assignments)
    benchmark_verification = verify_benchmark_equality(results)
    regime_rows = historical_regime_summaries(results)
    quality = build_representation_quality(cohort)

    output_directory.mkdir(parents=True, exist_ok=True)
    summary_fields = [
        "model",
        "partition",
        "cluster",
        "horizon_candles",
        "membership_count",
        "cluster_share_percentage",
        *_stats_fields(),
        "sample_category",
        "extreme_return_sensitivity",
    ]
    comparison_fields = [
        "model",
        *[
            key
            for key in results["240D"]["comparisons"][0]
            if key != "model"
        ],
    ]
    overlap_fields = [
        "model",
        "partition",
        "cluster",
        "horizon_candles",
        "original_valid_count",
        "selected_count",
        *(f"selected_{field}" for field in _stats_fields()),
    ]
    small_fields = [
        "model",
        "partition",
        "cluster",
        "horizon_candles",
        "valid_observations",
        "sample_category",
        "d013_sample_label",
    ]
    annual_fields = [
        "model",
        "year",
        "partition",
        "cluster",
        "horizon_candles",
        "membership_count",
        "cluster_year_share_percentage",
        *_stats_fields(),
        "sample_category",
    ]
    _write_csv(
        output_directory / "cluster_outcome_summaries.csv",
        summary_fields,
        results["240D"]["summaries"] + results["16D"]["summaries"],
    )
    _write_csv(
        output_directory / "training_validation_comparisons.csv",
        comparison_fields,
        results["240D"]["comparisons"] + results["16D"]["comparisons"],
    )
    _write_csv(
        output_directory / "partition_benchmark_verification.csv",
        [
            "model",
            "partition",
            "horizon_candles",
            "accepted_membership_count",
            "computed_membership_count",
            "accepted_valid_observations",
            "computed_valid_observations",
            "accepted_mean_return",
            "computed_mean_return",
            "accepted_positive_return_percentage",
            "computed_positive_return_percentage",
            "compared_fields",
            "verified",
        ],
        benchmark_verification,
    )
    _write_csv(
        output_directory / "small_cluster_classifications.csv",
        small_fields,
        results["240D"]["small_clusters"] + results["16D"]["small_clusters"],
    )
    _write_csv(
        output_directory / "overlap_sensitivity.csv",
        overlap_fields,
        results["240D"]["overlap"] + results["16D"]["overlap"],
    )
    _write_csv(
        output_directory / "historical_regime_summaries.csv",
        [
            "model",
            "partition",
            "year",
            "horizon_candles",
            "dominant_cluster",
            "dominant_cluster_year_share_percentage",
            "dominant_membership_count",
            "dominant_valid_observations",
            "dominant_mean_return",
            "nonempty_cluster_count",
        ],
        regime_rows,
    )
    _write_csv(
        output_directory / "calendar_year_summaries.csv",
        annual_fields,
        results["240D"]["annual"] + results["16D"]["annual"],
    )
    _write_json(
        output_directory / "representation_quality_summary.json",
        quality,
    )
    report = _report(
        results,
        benchmark_verification,
        regime_rows,
        quality,
    )
    (output_directory / "report.md").write_text(report, encoding="utf-8")
    hashes_after = input_hashes()
    if hashes_after != hashes_before:
        raise OutcomeComparisonError(
            "An accepted input changed while the comparison was running"
        )
    provenance = {
        "protocol": PROTOCOL,
        "task": "Phase 1 Week 4C Task 4 - representation and outcomes",
        "cohort_counts": EXPECTED_COUNTS,
        "input_sha256_before": hashes_before,
        "input_sha256_after": hashes_after,
        "accepted_inputs_unchanged": hashes_before == hashes_after,
        "test_isolation": {
            "test_features_loaded": 0,
            "test_outcomes_loaded": 0,
            "test_assignments_used": 0,
            "test_candles_read": 0,
            "test_statistics_calculated": 0,
        },
        "models_modified_or_retrained": False,
        "cluster_labels_remapped": False,
        "future_returns_recalculated": False,
        "accepted_outcomes_reused": True,
    }
    _write_json(output_directory / "provenance.json", provenance)
    return {
        "results": results,
        "benchmark_verification": benchmark_verification,
        "regime_rows": regime_rows,
        "quality": quality,
        "provenance": provenance,
        "report": report,
        "output_directory": output_directory,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare accepted D015 240D and 16D outcomes."
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    result = compare_outcomes(args.output_directory)
    print(
        json.dumps(
            {
                "output_directory": result["output_directory"].as_posix(),
                "benchmark_verifications": len(
                    result["benchmark_verification"]
                ),
                "accepted_inputs_unchanged": result["provenance"][
                    "accepted_inputs_unchanged"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
