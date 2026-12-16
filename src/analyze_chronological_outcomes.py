from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

from src.analyze_cluster_robustness import (
    _percentile_type_7,
    _trimmed_mean,
)
from src.analyze_temporal_robustness import N_CLUSTERS, RANDOM_SEED
from src.cluster_normalized_windows import _atomic_write
from src.generate_bitstamp_windows import (
    FOUR_HOURS_SECONDS,
    INPUT_PATH as CANONICAL_DATASET_PATH,
    PROJECT_ROOT,
)


DEFAULT_INPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)
DEFAULT_OUTPUT_DIRECTORY = DEFAULT_INPUT_DIRECTORY / "task_3d_a"
DEFAULT_SPLIT_BOUNDARIES_PATH = DEFAULT_INPUT_DIRECTORY / "split_boundaries.json"
DEFAULT_TRAINING_ASSIGNMENTS_PATH = (
    DEFAULT_INPUT_DIRECTORY / "training_assignments.csv"
)
DEFAULT_VALIDATION_ASSIGNMENTS_PATH = (
    DEFAULT_INPUT_DIRECTORY / "validation_assignments.csv"
)
DEFAULT_TRAINING_EXPERIMENT_PATH = (
    DEFAULT_INPUT_DIRECTORY / "training_experiment.json"
)
DEFAULT_TRAINING_CENTROIDS_PATH = (
    DEFAULT_INPUT_DIRECTORY / "training_centroids.json"
)
DEFAULT_VALIDATION_CLUSTER_COUNTS_PATH = (
    DEFAULT_INPUT_DIRECTORY / "validation_cluster_counts.json"
)
TRAINING_OUTCOMES_FILENAME = "training_window_outcomes.csv"
VALIDATION_OUTCOMES_FILENAME = "validation_window_outcomes.csv"
SUMMARY_FILENAME = "cluster_horizon_summary.csv"
COMPARISON_FILENAME = "training_validation_comparison.csv"
EXCLUSIONS_FILENAME = "exclusion_counts.json"
METADATA_FILENAME = "analysis_metadata.json"
REPORT_FILENAME = "report.md"
HORIZONS = (1, 3, 6)
WINDOW_SIZE = 60
SMALL_VALIDATION_SAMPLE_THRESHOLD = 50
LARGE_MEAN_DIFFERENCE_THRESHOLD = 0.01
LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD = 10.0
OUTLIER_SENSITIVITY_THRESHOLD = 0.01
_EXCLUSION_REASONS = (
    "partition_boundary",
    "missing_h4_interval",
    "invalid_or_unavailable_source_data",
)
_ASSIGNMENT_COLUMNS = {
    "window_id",
    "cluster",
    "source_start_row",
    "source_end_row_exclusive",
    "source_dataset_path",
    "source_dataset_sha256",
}


class ChronologicalOutcomeError(ValueError):
    """Raised when accepted chronological outcome inputs fail validation."""


@dataclass(frozen=True)
class Assignment:
    partition: str
    window_id: str
    cluster: int
    source_start_row: int
    source_end_row_exclusive: int


@dataclass(frozen=True)
class Candle:
    timestamp_open: int | None
    close: float | None
    valid: bool


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            value = json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ChronologicalOutcomeError(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise ChronologicalOutcomeError(f"{label} must contain a JSON object")
    return value


def _read_split_boundaries(path: Path) -> dict[str, Any]:
    metadata = _load_json(path, "Task 3A split boundaries")
    try:
        row_count = metadata["canonical_row_count"]
        partitions = metadata["partitions"]
        counts = metadata["counts"]
        provenance = metadata["provenance"]
        train_start = partitions["TRAIN"]["start_row"]
        train_end = partitions["TRAIN"]["end_row_exclusive"]
        validation_start = partitions["VALIDATION"]["start_row"]
        validation_end = partitions["VALIDATION"]["end_row_exclusive"]
        train_count = counts["train"]
        validation_count = counts["validation"]
        if (
            metadata.get("split_planner") != "chronological_window_split"
            or any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (
                    row_count,
                    train_start,
                    train_end,
                    validation_start,
                    validation_end,
                    train_count,
                    validation_count,
                )
            )
            or train_start != 0
            or validation_start != train_end
            or not train_end < validation_end <= row_count
            or train_count < 0
            or validation_count < 0
            or not isinstance(provenance, dict)
        ):
            raise TypeError
        canonical_path = provenance["canonical_dataset_path"]
        canonical_hash = provenance["canonical_dataset_sha256"]

        if not all(
            isinstance(value, str) and value
            for value in (
                canonical_path,
                canonical_hash,
            )
        ):
            raise TypeError
    except (KeyError, TypeError, ValueError) as exc:
        raise ChronologicalOutcomeError(
            "Task 3A split metadata has invalid TRAIN/VALIDATION boundaries "
            "or provenance"
        ) from exc
    return {
        "row_count": row_count,
        "ranges": {
            "TRAIN": (train_start, train_end),
            "VALIDATION": (validation_start, validation_end),
        },
        "counts": {"TRAIN": train_count, "VALIDATION": validation_count},
        "canonical_dataset_path": canonical_path,
        "canonical_dataset_sha256": canonical_hash,
        "manifest_sha256": provenance.get("manifest_sha256"),
    }


def _verify_upstream_metadata(
    training_experiment_path: Path,
    training_centroids_path: Path,
    validation_cluster_counts_path: Path,
    training_assignments_path: Path,
    hashes: dict[str, str],
    boundaries: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    training = _load_json(training_experiment_path, "Task 3B training experiment")
    validation_counts = _load_json(
        validation_cluster_counts_path,
        "Task 3C VALIDATION cluster counts",
    )
    try:
        training_input = training["input"]
        training_settings = training["settings"]
        cluster_counts = validation_counts["cluster_counts"]
        if (
            training.get("experiment") != "chronological_training_only_kmeans"
            or training.get("fit_scope") != "TRAIN windows only"
            or training_settings.get("n_clusters") != N_CLUSTERS
            or training_settings.get("random_state") != RANDOM_SEED
            or training_input["canonical_dataset_sha256"]
            != hashes["canonical_dataset"]
            or training_input["split_boundaries_sha256"]
            != hashes["split_boundaries"]
            or training_input["training_assignments_sha256"]
            != hashes["training_assignments"]
            or training_input["centroids_sha256"]
            != hashes["training_centroids"]
            or training_input["manifest_sha256"]
            != boundaries["manifest_sha256"]
            or validation_counts.get("partition") != "VALIDATION"
            or validation_counts.get("window_count")
            != boundaries["counts"]["VALIDATION"]
            or training_input["canonical_dataset_path"]
            != boundaries["canonical_dataset_path"]
            or training_input["split_assignments_path"]
            != "data/processed/chronological_validation/window_assignments.csv"
            or training.get("outputs", {}).get("centroids")
            != training_centroids_path.name
            or training_centroids_path.resolve().parent
            != training_experiment_path.resolve().parent
            or not isinstance(cluster_counts, list)
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ChronologicalOutcomeError(
            "Task 3B/VALIDATION metadata does not match the accepted "
            "chronological inputs"
        ) from exc
    if training_assignments_path.name != training.get("outputs", {}).get(
        "assignments"
    ):
        raise ChronologicalOutcomeError(
            "Task 3B metadata does not identify the supplied training assignments"
        )
    if training_assignments_path.resolve().parent != training_experiment_path.resolve().parent:
        raise ChronologicalOutcomeError(
            "Task 3B assignments and experiment must be in the same directory"
        )
    return training, cluster_counts


def _read_assignments(
    path: Path,
    partition: str,
    source_path: str,
    source_hash: str,
    partition_bounds: tuple[int, int],
) -> list[Assignment]:
    assignments: list[Assignment] = []
    seen: set[str] = set()
    start_bound, end_bound = partition_bounds
    try:
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if (
                reader.fieldnames is None
                or not _ASSIGNMENT_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ChronologicalOutcomeError(
                    f"{partition} assignments are missing required columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                if (
                    not window_id
                    or window_id in seen
                    or row.get("source_dataset_path") != source_path
                    or row.get("source_dataset_sha256") != source_hash
                    or (
                        "partition" in row
                        and row.get("partition") != partition
                    )
                ):
                    raise ChronologicalOutcomeError(
                        f"Invalid {partition} assignment provenance at row "
                        f"{row_number}"
                    )
                try:
                    cluster = int(row["cluster"])
                    start = int(row["source_start_row"])
                    end = int(row["source_end_row_exclusive"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ChronologicalOutcomeError(
                        f"Invalid {partition} assignment at row {row_number}"
                    ) from exc
                if (
                    not 0 <= cluster < N_CLUSTERS
                    or start < start_bound
                    or end > end_bound
                    or end - start != WINDOW_SIZE
                ):
                    raise ChronologicalOutcomeError(
                        f"Invalid {partition} window range or cluster at row "
                        f"{row_number}"
                    )
                seen.add(window_id)
                assignments.append(
                    Assignment(partition, window_id, cluster, start, end)
                )
    except csv.Error as exc:
        raise ChronologicalOutcomeError(
            f"Malformed {partition} assignments: {path}"
        ) from exc
    return assignments


def _read_candles(path: Path, row_limit: int) -> list[Candle]:
    candles: list[Candle] = []
    try:
        with path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None or not {
                "timestamp_open",
                "timestamp_close",
                "close",
            }.issubset(reader.fieldnames):
                raise ChronologicalOutcomeError(
                    "Canonical dataset is missing required candle columns"
                )
            for row_number, row in enumerate(islice(reader, row_limit), start=1):
                try:
                    timestamp_open = int(row["timestamp_open"])
                    timestamp_close = int(row["timestamp_close"])
                    close = float(row["close"])
                except (KeyError, TypeError, ValueError):
                    candles.append(Candle(None, None, False))
                    continue
                valid = (
                    timestamp_close == timestamp_open + FOUR_HOURS_SECONDS
                    and math.isfinite(close)
                    and close > 0
                )
                candles.append(
                    Candle(
                        timestamp_open,
                        close if math.isfinite(close) and close > 0 else None,
                        valid,
                    )
                )
    except csv.Error as exc:
        raise ChronologicalOutcomeError(
            f"Malformed canonical dataset: {path}"
        ) from exc
    if len(candles) != row_limit:
        raise ChronologicalOutcomeError(
            "Canonical dataset ended before the VALIDATION partition boundary"
        )
    return candles


def _measure_outcome(
    candles: list[Candle],
    assignment: Assignment,
    horizon: int,
    partition_end: int,
) -> tuple[float | None, str | None]:
    final_row = assignment.source_end_row_exclusive - 1
    target_row = final_row + horizon
    if target_row >= partition_end:
        return None, "partition_boundary"
    if target_row >= len(candles):
        return None, "invalid_or_unavailable_source_data"
    relevant = candles[final_row : target_row + 1]
    if any(not candle.valid or candle.timestamp_open is None for candle in relevant):
        return None, "invalid_or_unavailable_source_data"
    if any(
        relevant[index + 1].timestamp_open
        != relevant[index].timestamp_open + FOUR_HOURS_SECONDS
        for index in range(len(relevant) - 1)
    ):
        return None, "missing_h4_interval"
    final_close = relevant[0].close
    future_close = relevant[-1].close
    if final_close is None or future_close is None:
        return None, "invalid_or_unavailable_source_data"
    return (future_close / final_close) - 1, None


def _outcome_rows(
    assignments: list[Assignment],
    candles: list[Candle],
    partition_end: int,
) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []
    for assignment in assignments:
        final_row = assignment.source_end_row_exclusive - 1
        final_candle = candles[final_row]
        outcome: dict[str, Any] = {
            "partition": assignment.partition,
            "window_id": assignment.window_id,
            "cluster": assignment.cluster,
            "source_start_row": assignment.source_start_row,
            "source_end_row_exclusive": assignment.source_end_row_exclusive,
            "final_timestamp_open": final_candle.timestamp_open,
            "final_close": final_candle.close,
        }
        for horizon in HORIZONS:
            value, reason = _measure_outcome(
                candles,
                assignment,
                horizon,
                partition_end,
            )
            outcome[f"return_{horizon}_candle"] = value
            outcome[f"exclusion_reason_{horizon}_candle"] = reason
        outcomes.append(outcome)
    return outcomes


def _describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "valid_observations": 0,
            "mean_return": None,
            "median_return": None,
            "positive_return_percentage": None,
            "population_standard_deviation": None,
            "trimmed_mean_5pct_return": None,
            "percentile_5_return": None,
            "percentile_95_return": None,
        }
    return {
        "valid_observations": len(values),
        "mean_return": math.fsum(values) / len(values),
        "median_return": statistics.median(values),
        "positive_return_percentage": (
            sum(value > 0 for value in values) / len(values) * 100
        ),
        "population_standard_deviation": statistics.pstdev(values),
        "trimmed_mean_5pct_return": _trimmed_mean(values),
        "percentile_5_return": _percentile_type_7(values, 0.05),
        "percentile_95_return": _percentile_type_7(values, 0.95),
    }


def _summaries(
    training: list[dict[str, Any]],
    validation: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    exclusions: dict[str, Any] = {}
    summary_by_partition: dict[tuple[str, int, int], dict[str, Any]] = {}
    for partition, rows in (("TRAIN", training), ("VALIDATION", validation)):
        exclusions[partition] = {}
        for horizon in HORIZONS:
            reason_key = f"exclusion_reason_{horizon}_candle"
            label = f"{horizon}_candle"
            counts = {
                reason: sum(row[reason_key] == reason for row in rows)
                for reason in _EXCLUSION_REASONS
            }
            exclusions[partition][label] = {
                "total_windows": len(rows),
                "valid": sum(row[reason_key] is None for row in rows),
                "excluded": sum(row[reason_key] is not None for row in rows),
                "excluded_by_reason": counts,
                "excluded_by_cluster": {
                    str(cluster): {
                        reason: sum(
                            row["cluster"] == cluster
                            and row[reason_key] == reason
                            for row in rows
                        )
                        for reason in _EXCLUSION_REASONS
                    }
                    for cluster in range(N_CLUSTERS)
                },
            }
            for cluster in range(N_CLUSTERS):
                cluster_rows = [
                    row for row in rows if row["cluster"] == cluster
                ]
                values = [
                    row[f"return_{horizon}_candle"]
                    for row in cluster_rows
                    if row[f"return_{horizon}_candle"] is not None
                ]
                stats = _describe(values)
                summary_row = {
                    "partition": partition,
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    **stats,
                    **{
                        f"excluded_{reason}": sum(
                            row[reason_key] == reason for row in cluster_rows
                        )
                        for reason in _EXCLUSION_REASONS
                    },
                }
                summary.append(summary_row)
                summary_by_partition[(partition, cluster, horizon)] = stats

    for cluster in range(N_CLUSTERS):
        for horizon in HORIZONS:
            train = summary_by_partition[("TRAIN", cluster, horizon)]
            valid = summary_by_partition[("VALIDATION", cluster, horizon)]
            mean_difference = _difference(
                valid["mean_return"],
                train["mean_return"],
            )
            median_difference = _difference(
                valid["median_return"],
                train["median_return"],
            )
            positive_difference = _difference(
                valid["positive_return_percentage"],
                train["positive_return_percentage"],
            )
            sensitivity = max(
                _absolute_difference(
                    train["mean_return"],
                    train["trimmed_mean_5pct_return"],
                ),
                _absolute_difference(
                    valid["mean_return"],
                    valid["trimmed_mean_5pct_return"],
                ),
            )
            comparisons.append(
                {
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    "training_count": train["valid_observations"],
                    "validation_count": valid["valid_observations"],
                    "training_mean_return": train["mean_return"],
                    "validation_mean_return": valid["mean_return"],
                    "mean_return_difference_validation_minus_training": (
                        mean_difference
                    ),
                    "training_median_return": train["median_return"],
                    "validation_median_return": valid["median_return"],
                    "median_return_difference_validation_minus_training": (
                        median_difference
                    ),
                    "training_positive_return_percentage": (
                        train["positive_return_percentage"]
                    ),
                    "validation_positive_return_percentage": (
                        valid["positive_return_percentage"]
                    ),
                    "positive_return_percentage_point_difference": (
                        positive_difference
                    ),
                    "empty_validation_cluster": valid["valid_observations"] == 0,
                    "small_validation_sample": (
                        0 < valid["valid_observations"]
                        < SMALL_VALIDATION_SAMPLE_THRESHOLD
                    ),
                    "large_descriptive_difference": (
                        (
                            mean_difference is not None
                            and abs(mean_difference)
                            >= LARGE_MEAN_DIFFERENCE_THRESHOLD
                        )
                        or (
                            positive_difference is not None
                            and abs(positive_difference)
                            >= LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD
                        )
                    ),
                    "max_mean_vs_trimmed_mean_difference": sensitivity,
                    "potential_outlier_sensitivity": (
                        sensitivity is not None
                        and sensitivity >= OUTLIER_SENSITIVITY_THRESHOLD
                    ),
                }
            )
    return summary, comparisons, exclusions


def _difference(left: float | None, right: float | None) -> float | None:
    return None if left is None or right is None else left - right


def _absolute_difference(left: float | None, right: float | None) -> float:
    return 0.0 if left is None or right is None else abs(left - right)


def _write_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write(path, output.getvalue())


def _format_percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def _format_return(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.2f}%"


def _build_report(
    metadata: dict[str, Any],
    summaries: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    exclusions: dict[str, Any],
) -> str:
    counts = metadata["partition_window_counts"]
    lines = [
        "# Week 4 Task 3D-A: Training and Validation Outcome Analysis",
        "",
        "Descriptive post-window close-to-close outcomes using the existing "
        "training-only K=8 cluster IDs and frozen validation assignments. "
        "No clustering was fitted or updated.",
        "",
        f"- TRAIN windows: {counts['TRAIN']:,}",
        f"- VALIDATION windows: {counts['VALIDATION']:,}",
        "- TEST assignments and outcomes were not loaded or analyzed.",
        "",
        "## Outcome availability and exclusions",
        "",
        "| Partition | Horizon | Valid | Excluded | Partition boundary | "
        "Missing H4 | Invalid/unavailable source |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for partition in ("TRAIN", "VALIDATION"):
        for horizon in HORIZONS:
            item = exclusions[partition][f"{horizon}_candle"]
            reasons = item["excluded_by_reason"]
            lines.append(
                f"| {partition} | {horizon} candle(s) | {item['valid']:,} | "
                f"{item['excluded']:,} | "
                f"{reasons['partition_boundary']:,} | "
                f"{reasons['missing_h4_interval']:,} | "
                f"{reasons['invalid_or_unavailable_source_data']:,} |"
            )
    lines.extend(
        [
            "",
            "Each window/horizon has at most one exclusion reason. Partition "
            "boundary takes precedence; otherwise invalid source rows take "
            "precedence over timestamp discontinuities.",
            "",
            "## Training versus validation by cluster and horizon",
            "",
            "| Cluster | Horizon | Train n | Valid n | Train mean | Valid mean | "
            "Mean delta (pp) | Train median | Valid median | Train positive | "
            "Valid positive | Positive-rate difference (pp) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    summary_map = {
        (row["partition"], row["cluster"], row["horizon_candles"]): row
        for row in summaries
    }
    for comparison in comparisons:
        cluster = comparison["cluster"]
        horizon = comparison["horizon_candles"]
        train = summary_map[("TRAIN", cluster, horizon)]
        valid = summary_map[("VALIDATION", cluster, horizon)]
        lines.append(
            f"| {cluster} | {horizon} | {comparison['training_count']} | "
            f"{comparison['validation_count']} | "
            f"{_format_return(train['mean_return'])} | "
            f"{_format_return(valid['mean_return'])} | "
            f"{_format_return(comparison['mean_return_difference_validation_minus_training'])} | "
            f"{_format_return(train['median_return'])} | "
            f"{_format_return(valid['median_return'])} | "
            f"{_format_percent(train['positive_return_percentage'])} | "
            f"{_format_percent(valid['positive_return_percentage'])} | "
            f"{comparison['positive_return_percentage_point_difference']!r} |"
        )
    lines.extend(["", "## Interpretation flags", ""])
    empty = [
        row for row in comparisons if row["empty_validation_cluster"]
    ]
    small = [row for row in comparisons if row["small_validation_sample"]]
    large = [
        row for row in comparisons if row["large_descriptive_difference"]
    ]
    sensitive = [
        row for row in comparisons if row["potential_outlier_sensitivity"]
    ]
    lines.append(
        "- Empty validation samples: "
        + (
            ", ".join(
                f"cluster {row['cluster']} / {row['horizon_candles']} candle(s)"
                for row in empty
            )
            if empty
            else "none"
        )
    )
    lines.append(
        f"- Small validation samples (<{SMALL_VALIDATION_SAMPLE_THRESHOLD} "
        "valid outcomes): "
        + (
            ", ".join(
                f"cluster {row['cluster']} / {row['horizon_candles']} candle(s) "
                f"(n={row['validation_count']})"
                for row in small
            )
            if small
            else "none"
        )
    )
    lines.append(
        "- Large descriptive differences (absolute mean delta >= 1 percentage "
        "point or positive-rate delta >= 10 pp): "
        + (
            ", ".join(
                f"cluster {row['cluster']} / {row['horizon_candles']} candle(s)"
                for row in large
            )
            if large
            else "none"
        )
    )
    lines.append(
        "- Potential outlier sensitivity (absolute mean vs 5% trimmed-mean "
        "difference >= 1 percentage point): "
        + (
            ", ".join(
                f"cluster {row['cluster']} / {row['horizon_candles']} candle(s)"
                for row in sensitive
            )
            if sensitive
            else "none"
        )
    )
    lines.extend(
        [
            "",
            "## Method and limitations",
            "",
            "- Horizons are 1, 3, and 6 subsequent H4 candles. Returns use "
            "`(future_close / window_final_close) - 1`.",
            "- The 5% trimmed mean removes `floor(n * 0.05)` values from each "
            "sorted tail; percentiles use linear interpolation (Type 7). "
            "Standard deviation is population standard deviation.",
            "- Windows overlap heavily; observations are not independent. "
            "No statistical significance is calculated.",
            "- These are descriptive historical outcomes, not predictive "
            "performance, and do not define a trading strategy. Market regimes "
            "may differ; small clusters limit interpretation.",
            "- TRAIN and VALIDATION outcomes are constrained to their own "
            "partition. No TEST assignments were loaded and no TEST outcomes "
            "were calculated.",
            "",
            "## Provenance",
            "",
        ]
    )
    for key, value in metadata["provenance"].items():
        lines.append(f"- {key}: `{value}`")
    return "\n".join(lines) + "\n"


def analyze_chronological_outcomes(
    canonical_dataset_path: Path = CANONICAL_DATASET_PATH,
    split_boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    training_assignments_path: Path = DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    validation_assignments_path: Path = DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
    training_experiment_path: Path = DEFAULT_TRAINING_EXPERIMENT_PATH,
    training_centroids_path: Path = DEFAULT_TRAINING_CENTROIDS_PATH,
    validation_cluster_counts_path: Path = DEFAULT_VALIDATION_CLUSTER_COUNTS_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    """Calculate post-window outcomes for TRAIN and VALIDATION only."""
    paths = {
        "canonical_dataset": Path(canonical_dataset_path),
        "split_boundaries": Path(split_boundaries_path),
        "training_assignments": Path(training_assignments_path),
        "validation_assignments": Path(validation_assignments_path),
        "training_experiment": Path(training_experiment_path),
        "training_centroids": Path(training_centroids_path),
        "validation_cluster_counts": Path(validation_cluster_counts_path),
    }
    output_directory = Path(output_directory)
    resolved_output = output_directory.resolve()
    if any(
        resolved_output == path.resolve()
        or resolved_output in path.resolve().parents
        or path.resolve() in resolved_output.parents
        for path in paths.values()
    ):
        raise ChronologicalOutcomeError(
            "Outcome outputs must be separate from all input files and directories"
        )

    hashes_before = {key: _sha256(path) for key, path in paths.items()}
    boundaries = _read_split_boundaries(paths["split_boundaries"])
    if (
        boundaries["canonical_dataset_sha256"]
        != hashes_before["canonical_dataset"]
        or boundaries["canonical_dataset_path"]
        != "data/processed/bitstamp_btcusd_4h.csv"
    ):
        raise ChronologicalOutcomeError(
            "Canonical dataset or split-boundary provenance does not match Task 3A"
        )
    training_experiment, validation_count_metadata = _verify_upstream_metadata(
        paths["training_experiment"],
        paths["training_centroids"],
        paths["validation_cluster_counts"],
        paths["training_assignments"],
        hashes_before,
        boundaries,
    )
    source_hash = hashes_before["canonical_dataset"]
    training_assignments = _read_assignments(
        paths["training_assignments"],
        "TRAIN",
        boundaries["canonical_dataset_path"],
        source_hash,
        boundaries["ranges"]["TRAIN"],
    )
    validation_assignments = _read_assignments(
        paths["validation_assignments"],
        "VALIDATION",
        boundaries["canonical_dataset_path"],
        source_hash,
        boundaries["ranges"]["VALIDATION"],
    )
    if (
        len(training_assignments) != boundaries["counts"]["TRAIN"]
        or len(validation_assignments) != boundaries["counts"]["VALIDATION"]
        or set(item.window_id for item in training_assignments)
        & set(item.window_id for item in validation_assignments)
    ):
        raise ChronologicalOutcomeError(
            "TRAIN/VALIDATION assignment counts or window IDs do not match "
            "Task 3A boundaries"
        )
    train_cluster_counts = [
        {
            "cluster": cluster,
            "window_count": sum(
                item.cluster == cluster for item in training_assignments
            ),
        }
        for cluster in range(N_CLUSTERS)
    ]
    validation_cluster_counts = [
        {
            "cluster": cluster,
            "window_count": sum(
                item.cluster == cluster for item in validation_assignments
            ),
        }
        for cluster in range(N_CLUSTERS)
    ]
    if (
        train_cluster_counts != training_experiment.get("cluster_counts")
        or validation_cluster_counts != validation_count_metadata
    ):
        raise ChronologicalOutcomeError(
            "Assignment cluster counts do not match accepted Task 3B/VALIDATION "
            "metadata"
        )

    validation_end = boundaries["ranges"]["VALIDATION"][1]
    candles = _read_candles(paths["canonical_dataset"], validation_end)
    training_outcomes = _outcome_rows(
        training_assignments,
        candles,
        boundaries["ranges"]["TRAIN"][1],
    )
    validation_outcomes = _outcome_rows(
        validation_assignments,
        candles,
        validation_end,
    )
    summaries, comparisons, exclusions = _summaries(
        training_outcomes,
        validation_outcomes,
    )
    hashes_after = {key: _sha256(path) for key, path in paths.items()}
    if hashes_after != hashes_before:
        raise ChronologicalOutcomeError(
            "An accepted input file changed during outcome analysis"
        )

    metadata = {
        "analysis": "chronological_training_validation_post_window_outcomes",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "partition_window_counts": {
            "TRAIN": len(training_outcomes),
            "VALIDATION": len(validation_outcomes),
        },
        "method": {
            "horizons_candles": list(HORIZONS),
            "horizon_interval": "4 hours per candle",
            "return_formula": "(future_close / window_final_close) - 1",
            "population_standard_deviation": True,
            "positive_return_definition": "return > 0",
            "trimmed_mean": (
                "Sort returns and remove floor(n * 0.05) observations "
                "from each tail"
            ),
            "percentile_method": "linear interpolation, Type 7",
            "partition_boundary_exclusion_precedence": True,
            "missing_interval_policy": (
                "Require every adjacent timestamp from the final window candle "
                "through the target to differ by exactly 14400 seconds"
            ),
            "exclusion_reason_precedence": [
                "partition_boundary",
                "invalid_or_unavailable_source_data",
                "missing_h4_interval",
            ],
        },
        "comparison_flag_thresholds": {
            "small_validation_sample_valid_observations_below": (
                SMALL_VALIDATION_SAMPLE_THRESHOLD
            ),
            "large_mean_difference_absolute_return": (
                LARGE_MEAN_DIFFERENCE_THRESHOLD
            ),
            "large_positive_rate_difference_percentage_points": (
                LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD
            ),
            "potential_outlier_sensitivity_mean_vs_trimmed_mean": (
                OUTLIER_SENSITIVITY_THRESHOLD
            ),
        },
        "isolation": {
            "test_assignments_loaded": False,
            "test_candles_parsed": False,
            "test_outcomes_calculated": False,
            "kmeans_retrained": False,
            "centroids_modified": False,
            "cluster_assignments_modified": False,
            "chronological_splits_modified": False,
            "statistical_significance_calculated": False,
            "predictive_performance_claimed": False,
        },
        "provenance": {
            "canonical_dataset_path": paths["canonical_dataset"]
            .resolve()
            .as_posix(),
            "canonical_dataset_sha256": hashes_before["canonical_dataset"],
            "split_boundaries_path": paths["split_boundaries"]
            .resolve()
            .as_posix(),
            "split_boundaries_sha256": hashes_before["split_boundaries"],
            "task_3a_split_assignments_sha256_recorded": training_experiment[
                "input"
            ]["split_assignments_sha256"],
            "task_3a_split_assignments_file_opened": False,
            "training_assignments_path": paths["training_assignments"]
            .resolve()
            .as_posix(),
            "training_assignments_sha256": hashes_before[
                "training_assignments"
            ],
            "validation_assignments_path": paths["validation_assignments"]
            .resolve()
            .as_posix(),
            "validation_assignments_sha256": hashes_before[
                "validation_assignments"
            ],
            "training_experiment_path": paths["training_experiment"]
            .resolve()
            .as_posix(),
            "training_experiment_sha256": hashes_before[
                "training_experiment"
            ],
            "training_centroids_path": paths["training_centroids"]
            .resolve()
            .as_posix(),
            "training_centroids_sha256": hashes_before[
                "training_centroids"
            ],
            "validation_cluster_counts_path": paths[
                "validation_cluster_counts"
            ]
            .resolve()
            .as_posix(),
            "validation_cluster_counts_sha256": hashes_before[
                "validation_cluster_counts"
            ],
            "manifest_sha256_recorded_by_task_3a": boundaries["manifest_sha256"],
            "training_fit_scope": training_experiment["fit_scope"],
            "cluster_count": N_CLUSTERS,
            "cluster_ids": list(range(N_CLUSTERS)),
            "canonical_rows_parsed_through_exclusive": validation_end,
        },
        "limitations": [
            "Stride-one windows overlap heavily and observations are not independent.",
            "No statistical significance is calculated.",
            "Outcomes are descriptive and do not establish predictive performance.",
            "Market regimes may differ between training and validation periods.",
            "Small validation clusters limit interpretation.",
        ],
    }
    exclusion_report = {
        "exclusion_reasons": list(_EXCLUSION_REASONS),
        "counts": exclusions,
    }
    report_text = _build_report(
        metadata,
        summaries,
        comparisons,
        exclusions,
    )
    outcome_fields = [
        "partition",
        "window_id",
        "cluster",
        "source_start_row",
        "source_end_row_exclusive",
        "final_timestamp_open",
        "final_close",
        *[
            field
            for horizon in HORIZONS
            for field in (
                f"return_{horizon}_candle",
                f"exclusion_reason_{horizon}_candle",
            )
        ],
    ]
    summary_fields = [
        "partition",
        "cluster",
        "horizon_candles",
        "valid_observations",
        "mean_return",
        "median_return",
        "positive_return_percentage",
        "population_standard_deviation",
        "trimmed_mean_5pct_return",
        "percentile_5_return",
        "percentile_95_return",
        *[f"excluded_{reason}" for reason in _EXCLUSION_REASONS],
    ]
    comparison_fields = list(comparisons[0])

    output_directory.mkdir(parents=True, exist_ok=True)
    _write_csv(
        output_directory / TRAINING_OUTCOMES_FILENAME,
        outcome_fields,
        training_outcomes,
    )
    _write_csv(
        output_directory / VALIDATION_OUTCOMES_FILENAME,
        outcome_fields,
        validation_outcomes,
    )
    _write_csv(output_directory / SUMMARY_FILENAME, summary_fields, summaries)
    _write_csv(
        output_directory / COMPARISON_FILENAME,
        comparison_fields,
        comparisons,
    )
    _atomic_write(
        output_directory / EXCLUSIONS_FILENAME,
        json.dumps(exclusion_report, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(
        output_directory / METADATA_FILENAME,
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(output_directory / REPORT_FILENAME, report_text)
    return {
        "metadata": metadata,
        "summaries": summaries,
        "comparisons": comparisons,
        "exclusions": exclusion_report,
        "output_directory": output_directory,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Describe post-window returns for chronological TRAIN and "
            "VALIDATION windows only; no TEST outcomes are accessed."
        )
    )
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument(
        "--split-boundaries",
        type=Path,
        default=DEFAULT_SPLIT_BOUNDARIES_PATH,
    )
    parser.add_argument(
        "--training-assignments",
        type=Path,
        default=DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    )
    parser.add_argument(
        "--validation-assignments",
        type=Path,
        default=DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
    )
    parser.add_argument(
        "--training-experiment",
        type=Path,
        default=DEFAULT_TRAINING_EXPERIMENT_PATH,
    )
    parser.add_argument(
        "--training-centroids",
        type=Path,
        default=DEFAULT_TRAINING_CENTROIDS_PATH,
    )
    parser.add_argument(
        "--validation-cluster-counts",
        type=Path,
        default=DEFAULT_VALIDATION_CLUSTER_COUNTS_PATH,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        result = analyze_chronological_outcomes(
            args.canonical,
            args.split_boundaries,
            args.training_assignments,
            args.validation_assignments,
            args.training_experiment,
            args.training_centroids,
            args.validation_cluster_counts,
            args.output_directory,
        )
    except (OSError, ChronologicalOutcomeError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    for partition, horizons in result["exclusions"]["counts"].items():
        for horizon, counts in horizons.items():
            print(
                f"{partition} {horizon}: valid={counts['valid']} "
                f"excluded={counts['excluded']} "
                f"reasons={json.dumps(counts['excluded_by_reason'], separators=(',', ':'))}"
            )
    print(f"OUTPUT DIRECTORY: {args.output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
