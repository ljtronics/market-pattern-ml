from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.analyze_chronological_outcomes import HORIZONS, WINDOW_SIZE
from src.analyze_cluster_robustness import _percentile_type_7, _trimmed_mean
from src.analyze_temporal_robustness import N_CLUSTERS
from src.cluster_normalized_windows import _atomic_write
from src.generate_bitstamp_windows import PROJECT_ROOT


INPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)
OUTCOME_DIRECTORY = INPUT_DIRECTORY / "task_3d_a"
DEFAULT_OUTPUT_DIRECTORY = INPUT_DIRECTORY / "task_3e_a"
DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h_windows.csv"
)
PROTOCOL_VERSION = "D013"
PRIMARY_HORIZON = 6
SAMPLE_SMALL_THRESHOLD = 30
SAMPLE_STANDARD_THRESHOLD = 100
LARGE_MEAN_DIFFERENCE_THRESHOLD = 0.01
LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD = 10.0
EXTREME_RETURN_SENSITIVITY_THRESHOLD = 0.01

INPUT_PATHS = {
    "training_assignments": INPUT_DIRECTORY / "training_assignments.csv",
    "validation_assignments": INPUT_DIRECTORY / "validation_assignments.csv",
    "training_outcomes": OUTCOME_DIRECTORY / "training_window_outcomes.csv",
    "validation_outcomes": OUTCOME_DIRECTORY / "validation_window_outcomes.csv",
    "accepted_outcome_metadata": OUTCOME_DIRECTORY / "analysis_metadata.json",
    "canonical_window_manifest": DEFAULT_MANIFEST_PATH,
    "decisions": PROJECT_ROOT / "DECISIONS.md",
    "architecture": PROJECT_ROOT / "ARCHITECTURE.md",
}

STAT_FIELDS = (
    "mean_return",
    "median_return",
    "trimmed_mean_5pct_return",
    "positive_return_percentage",
    "population_standard_deviation",
    "p05_return",
    "p25_return",
    "p50_return",
    "p75_return",
    "p95_return",
)
REASON_FIELDS = (
    "partition_boundary",
    "missing_h4_interval",
    "invalid_or_unavailable_source_data",
)


class FrozenEvaluationError(ValueError):
    """Raised when frozen TRAIN/VALIDATION evaluation inputs are invalid."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path, label: str) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None:
                raise FrozenEvaluationError(f"{label} is missing a header")
            return list(reader)
    except (OSError, csv.Error) as exc:
        raise FrozenEvaluationError(f"Cannot read {label}: {path}") from exc


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            value = json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise FrozenEvaluationError(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise FrozenEvaluationError(f"{label} must contain a JSON object")
    return value


def _number(value: str | None, label: str) -> float | None:
    if value in (None, ""):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise FrozenEvaluationError(f"Invalid {label}: {value!r}") from exc
    if not math.isfinite(result):
        raise FrozenEvaluationError(f"Invalid non-finite {label}: {value!r}")
    return result


def _int(value: str | None, label: str) -> int:
    if value is None:
        raise FrozenEvaluationError(f"Invalid {label}: {value!r}")
    try:
        return int(value)
    except ValueError as exc:
        raise FrozenEvaluationError(f"Invalid {label}: {value!r}") from exc


def _load_manifest(path: Path) -> dict[str, dict[str, str]]:
    required = {
        "window_id",
        "source_dataset_path",
        "source_dataset_sha256",
        "source_start_row",
        "source_end_row_exclusive",
        "last_timestamp_open",
    }
    rows = _read_csv(path, "canonical window manifest")
    if not rows or not required.issubset(rows[0]):
        raise FrozenEvaluationError(
            "Canonical window manifest is missing required columns or rows"
        )
    manifest: dict[str, dict[str, str]] = {}
    for row in rows:
        window_id = row["window_id"]
        if not window_id or window_id in manifest:
            raise FrozenEvaluationError(
                "Canonical window manifest contains an empty or duplicate ID"
            )
        manifest[window_id] = row
    return manifest


def _assignments(
    rows: Sequence[dict[str, str]],
    partition: str,
    canonical_path: str,
    canonical_hash: str,
) -> dict[str, dict[str, Any]]:
    assignments: dict[str, dict[str, Any]] = {}
    for row in rows:
        window_id = row.get("window_id")
        if (
            not window_id
            or window_id in assignments
            or row.get("source_dataset_path") != canonical_path
            or row.get("source_dataset_sha256") != canonical_hash
            or row.get("partition", partition) != partition
        ):
            raise FrozenEvaluationError(
                f"Invalid {partition} assignment provenance or window ID"
            )
        cluster = _int(row.get("cluster"), f"{partition} cluster")
        start = _int(row.get("source_start_row"), f"{partition} source start")
        end = _int(
            row.get("source_end_row_exclusive"),
            f"{partition} source end",
        )
        if not 0 <= cluster < N_CLUSTERS or start < 0 or end - start != WINDOW_SIZE:
            raise FrozenEvaluationError(
                f"Invalid {partition} cluster or source range for {window_id}"
            )
        assignments[window_id] = {
            "partition": partition,
            "window_id": window_id,
            "cluster": cluster,
            "source_start_row": start,
            "source_end_row_exclusive": end,
        }
    return assignments


def _outcomes(
    rows: Sequence[dict[str, str]],
    partition: str,
    assignments: dict[str, dict[str, Any]],
    manifest: dict[str, dict[str, str]],
    canonical_path: str,
    canonical_hash: str,
) -> list[dict[str, Any]]:
    seen: set[str] = set()
    outcomes = []
    required = {
        "partition",
        "window_id",
        "cluster",
        "source_start_row",
        "source_end_row_exclusive",
        "final_timestamp_open",
    }
    for horizon in HORIZONS:
        required.update(
            {
                f"return_{horizon}_candle",
                f"exclusion_reason_{horizon}_candle",
            }
        )
    if rows and not required.issubset(rows[0]):
        raise FrozenEvaluationError(
            f"Accepted {partition} outcomes are missing required columns"
        )
    for row in rows:
        window_id = row.get("window_id", "")
        assignment = assignments.get(window_id)
        manifest_row = manifest.get(window_id)
        if (
            not window_id
            or window_id in seen
            or assignment is None
            or manifest_row is None
            or row.get("partition") != partition
        ):
            raise FrozenEvaluationError(
                f"Invalid or unmatched {partition} outcome window {window_id!r}"
            )
        start = _int(row.get("source_start_row"), "outcome source start")
        end = _int(
            row.get("source_end_row_exclusive"),
            "outcome source end",
        )
        cluster = _int(row.get("cluster"), "outcome cluster")
        timestamp = _int(
            row.get("final_timestamp_open"),
            "outcome final timestamp",
        )
        if (
            (start, end, cluster)
            != (
                assignment["source_start_row"],
                assignment["source_end_row_exclusive"],
                assignment["cluster"],
            )
            or (start, end)
            != (
                _int(manifest_row["source_start_row"], "manifest source start"),
                _int(
                    manifest_row["source_end_row_exclusive"],
                    "manifest source end",
                ),
            )
            or manifest_row["source_dataset_path"] != canonical_path
            or manifest_row["source_dataset_sha256"] != canonical_hash
            or timestamp != _int(
                manifest_row["last_timestamp_open"],
                "manifest final timestamp",
            )
        ):
            raise FrozenEvaluationError(
                f"{partition} outcome disagrees with frozen assignment or "
                f"manifest for {window_id}"
            )
        outcome = {
            **assignment,
            "final_timestamp_open": timestamp,
        }
        for horizon in HORIZONS:
            return_key = f"return_{horizon}_candle"
            reason_key = f"exclusion_reason_{horizon}_candle"
            reason = row.get(reason_key) or None
            value = _number(row.get(return_key), return_key)
            if reason not in (None, *REASON_FIELDS):
                raise FrozenEvaluationError(
                    f"Unknown {partition} exclusion reason {reason!r}"
                )
            if (reason is None) != (value is not None):
                raise FrozenEvaluationError(
                    f"Inconsistent return and exclusion for {window_id}, "
                    f"horizon {horizon}"
                )
            outcome[return_key] = value
            outcome[reason_key] = reason
        seen.add(window_id)
        outcomes.append(outcome)
    if seen != set(assignments):
        raise FrozenEvaluationError(
            f"Accepted {partition} outcomes do not cover all assignments"
        )
    return outcomes


def _utc_timestamp(timestamp: int | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )


def _describe(
    rows: Sequence[dict[str, Any]],
    horizon: int,
) -> dict[str, Any]:
    return_key = f"return_{horizon}_candle"
    reason_key = f"exclusion_reason_{horizon}_candle"
    valid_rows = [row for row in rows if row[return_key] is not None]
    values = [row[return_key] for row in valid_rows]
    valid_timestamps = [
        row["final_timestamp_open"] for row in valid_rows
    ]
    excluded_by_reason = {
        reason: sum(row[reason_key] == reason for row in rows)
        for reason in REASON_FIELDS
    }
    if values:
        stats = {
            "mean_return": math.fsum(values) / len(values),
            "median_return": statistics.median(values),
            "trimmed_mean_5pct_return": _trimmed_mean(values),
            "positive_return_percentage": (
                sum(value > 0 for value in values) / len(values) * 100
            ),
            "population_standard_deviation": statistics.pstdev(values),
            "p05_return": _percentile_type_7(values, 0.05),
            "p25_return": _percentile_type_7(values, 0.25),
            "p50_return": _percentile_type_7(values, 0.50),
            "p75_return": _percentile_type_7(values, 0.75),
            "p95_return": _percentile_type_7(values, 0.95),
        }
    else:
        stats = dict.fromkeys(STAT_FIELDS)
    return {
        "valid_observations": len(valid_rows),
        "excluded_observations": len(rows) - len(valid_rows),
        **stats,
        "first_timestamp_utc": _utc_timestamp(min(valid_timestamps))
        if valid_timestamps
        else None,
        "final_timestamp_utc": _utc_timestamp(max(valid_timestamps))
        if valid_timestamps
        else None,
        **{
            f"excluded_{reason}": count
            for reason, count in excluded_by_reason.items()
        },
    }


def _sample_category(valid_count: int) -> str:
    if valid_count == 0:
        return "EMPTY"
    if valid_count < SAMPLE_SMALL_THRESHOLD:
        return "VERY SMALL"
    if valid_count < SAMPLE_STANDARD_THRESHOLD:
        return "SMALL"
    return "STANDARD"


def _select_disjoint(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    previous_end = -1
    for row in sorted(
        rows,
        key=lambda item: (
            item["source_start_row"],
            item["window_id"],
        ),
    ):
        if row["source_start_row"] >= previous_end:
            selected.append(row)
            previous_end = row["source_end_row_exclusive"]
    return selected


def _sign(value: float | None) -> int | None:
    if value is None:
        return None
    return (value > 0) - (value < 0)


def _large_difference(left: float | None, right: float | None) -> bool:
    return left is not None and right is not None and abs(left - right) >= (
        LARGE_MEAN_DIFFERENCE_THRESHOLD
    )


def _large_rate_difference(left: float | None, right: float | None) -> bool:
    return (
        left is not None
        and right is not None
        and abs(left - right) >= LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD
    )


def _sensitive(stats: dict[str, Any]) -> bool:
    mean = stats["mean_return"]
    trimmed = stats["trimmed_mean_5pct_return"]
    median = stats["median_return"]
    return (
        (mean is not None and trimmed is not None and abs(mean - trimmed) >=
         EXTREME_RETURN_SENSITIVITY_THRESHOLD)
        or (
            mean is not None
            and median is not None
            and _sign(mean) != _sign(median)
        )
    )


def _write_csv(
    path: Path,
    fields: Sequence[str],
    rows: Sequence[dict[str, Any]],
) -> None:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(
        output,
        fieldnames=list(fields),
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write(path, output.getvalue())


def _stats_fields() -> list[str]:
    return [
        "valid_observations",
        "excluded_observations",
        *STAT_FIELDS,
        "first_timestamp_utc",
        "final_timestamp_utc",
        *(f"excluded_{reason}" for reason in REASON_FIELDS),
    ]


def _evaluate(
    outcomes_by_partition: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    summaries: list[dict[str, Any]] = []
    benchmarks: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    small_clusters: list[dict[str, Any]] = []
    overlap: list[dict[str, Any]] = []
    annual: list[dict[str, Any]] = []
    stats_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    overlap_by_key: dict[tuple[str, int], dict[int, dict[str, Any]]] = {}

    for partition in ("TRAIN", "VALIDATION"):
        partition_rows = outcomes_by_partition[partition]
        partition_size = len(partition_rows)
        years: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in partition_rows:
            year = datetime.fromtimestamp(
                row["final_timestamp_open"],
                timezone.utc,
            ).year
            years[year].append(row)

        for horizon in HORIZONS:
            overall_stats = _describe(partition_rows, horizon)
            benchmarks.append(
                {
                    "partition": partition,
                    "benchmark_type": "partition_overall",
                    "cluster": None,
                    "horizon_candles": horizon,
                    "membership_count": partition_size,
                    **overall_stats,
                }
            )
            for cluster in range(N_CLUSTERS):
                cluster_rows = [
                    row for row in partition_rows if row["cluster"] == cluster
                ]
                stats = _describe(cluster_rows, horizon)
                stats_by_key[(partition, cluster, horizon)] = stats
                summary = {
                    "partition": partition,
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    "membership_count": len(cluster_rows),
                    "cluster_share_percentage": (
                        len(cluster_rows) / partition_size * 100
                        if partition_size
                        else None
                    ),
                    **stats,
                    "sample_category": _sample_category(
                        stats["valid_observations"]
                    ),
                    "extreme_return_sensitivity": _sensitive(stats),
                }
                summaries.append(summary)
                small_clusters.append(
                    {
                        "partition": partition,
                        "cluster": cluster,
                        "horizon_candles": horizon,
                        "valid_observations": stats["valid_observations"],
                        "sample_category": summary["sample_category"],
                        "d013_sample_label": (
                            "insufficient observations"
                            if stats["valid_observations"] < 30
                            else "limited sample (30-99)"
                            if stats["valid_observations"] < 100
                            else "standard"
                        ),
                    }
                )
                benchmarks.append(
                    {
                        "partition": partition,
                        "benchmark_type": "cluster_conditioned",
                        "cluster": cluster,
                        "horizon_candles": horizon,
                        "membership_count": len(cluster_rows),
                        **stats,
                    }
                )
                source_start_selected = _select_disjoint(cluster_rows)
                selected_stats = _describe(source_start_selected, horizon)
                overlap.append(
                    {
                        "partition": partition,
                        "cluster": cluster,
                        "horizon_candles": horizon,
                        "original_valid_count": stats["valid_observations"],
                        "selected_count": len(source_start_selected),
                        **{
                            f"selected_{field}": selected_stats[field]
                            for field in _stats_fields()
                        },
                    }
                )
                overlap_by_key.setdefault((partition, horizon), {})[
                    cluster
                ] = selected_stats

        for year in sorted(years):
            year_rows = years[year]
            for cluster in range(N_CLUSTERS):
                cluster_year_rows = [
                    row for row in year_rows if row["cluster"] == cluster
                ]
                for horizon in HORIZONS:
                    stats = _describe(cluster_year_rows, horizon)
                    annual.append(
                        {
                            "year": year,
                            "partition": partition,
                            "cluster": cluster,
                            "horizon_candles": horizon,
                            "membership_count": len(cluster_year_rows),
                            "cluster_year_share_percentage": (
                                len(cluster_year_rows) / len(year_rows) * 100
                                if year_rows
                                else None
                            ),
                            **stats,
                            "sample_category": _sample_category(
                                stats["valid_observations"]
                            ),
                        }
                    )

    for cluster in range(N_CLUSTERS):
        for horizon in HORIZONS:
            train = stats_by_key[("TRAIN", cluster, horizon)]
            validation = stats_by_key[("VALIDATION", cluster, horizon)]
            train_overall = next(
                row
                for row in benchmarks
                if row["partition"] == "TRAIN"
                and row["benchmark_type"] == "partition_overall"
                and row["horizon_candles"] == horizon
            )
            validation_overall = next(
                row
                for row in benchmarks
                if row["partition"] == "VALIDATION"
                and row["benchmark_type"] == "partition_overall"
                and row["horizon_candles"] == horizon
            )
            mean_delta = (
                validation["mean_return"] - train["mean_return"]
                if train["mean_return"] is not None
                and validation["mean_return"] is not None
                else None
            )
            positive_delta = (
                validation["positive_return_percentage"]
                - train["positive_return_percentage"]
                if train["positive_return_percentage"] is not None
                and validation["positive_return_percentage"] is not None
                else None
            )
            train_mean_benchmark_delta = (
                train["mean_return"] - train_overall["mean_return"]
                if train["mean_return"] is not None
                and train_overall["mean_return"] is not None
                else None
            )
            validation_mean_benchmark_delta = (
                validation["mean_return"] - validation_overall["mean_return"]
                if validation["mean_return"] is not None
                and validation_overall["mean_return"] is not None
                else None
            )
            train_rate_benchmark_delta = (
                train["positive_return_percentage"]
                - train_overall["positive_return_percentage"]
                if train["positive_return_percentage"] is not None
                and train_overall["positive_return_percentage"] is not None
                else None
            )
            validation_rate_benchmark_delta = (
                validation["positive_return_percentage"]
                - validation_overall["positive_return_percentage"]
                if validation["positive_return_percentage"] is not None
                and validation_overall["positive_return_percentage"] is not None
                else None
            )
            benchmark_large = any(
                _large_difference(cluster_mean, overall_mean)
                or _large_rate_difference(cluster_rate, overall_rate)
                for cluster_mean, overall_mean, cluster_rate, overall_rate in (
                    (
                        train["mean_return"],
                        train_overall["mean_return"],
                        train["positive_return_percentage"],
                        train_overall["positive_return_percentage"],
                    ),
                    (
                        validation["mean_return"],
                        validation_overall["mean_return"],
                        validation["positive_return_percentage"],
                        validation_overall["positive_return_percentage"],
                    ),
                )
            )
            sign_values = [
                _sign(train[field])
                for field in (
                    "mean_return",
                    "median_return",
                    "trimmed_mean_5pct_return",
                )
            ] + [
                _sign(validation[field])
                for field in (
                    "mean_return",
                    "median_return",
                    "trimmed_mean_5pct_return",
                )
            ]
            train_overlap = overlap_by_key[("TRAIN", horizon)][cluster]
            validation_overlap = overlap_by_key[("VALIDATION", horizon)][cluster]
            no_overlap = (
                train_overlap["valid_observations"] == 0
                or validation_overlap["valid_observations"] == 0
            )
            insufficient = (
                train["valid_observations"] < 30
                or validation["valid_observations"] < 30
                or no_overlap
            )
            if insufficient:
                historical_classification = "insufficient observations"
            elif any(sign is None for sign in sign_values):
                historical_classification = None
            elif len(set(sign_values)) != 1 or benchmark_large:
                historical_classification = "unstable historical behaviour"
            else:
                historical_classification = "stable historical behaviour"
            comparisons.append(
                {
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    "training_valid_count": train["valid_observations"],
                    "validation_valid_count": validation["valid_observations"],
                    "training_mean_return": train["mean_return"],
                    "validation_mean_return": validation["mean_return"],
                    "mean_return_difference_validation_minus_training": (
                        mean_delta
                    ),
                    "training_median_return": train["median_return"],
                    "validation_median_return": validation["median_return"],
                    "training_trimmed_mean_5pct_return": train[
                        "trimmed_mean_5pct_return"
                    ],
                    "validation_trimmed_mean_5pct_return": validation[
                        "trimmed_mean_5pct_return"
                    ],
                    "training_positive_return_percentage": train[
                        "positive_return_percentage"
                    ],
                    "validation_positive_return_percentage": validation[
                        "positive_return_percentage"
                    ],
                    "positive_return_percentage_point_difference": (
                        positive_delta
                    ),
                    "training_mean_minus_partition_benchmark": (
                        train_mean_benchmark_delta
                    ),
                    "validation_mean_minus_partition_benchmark": (
                        validation_mean_benchmark_delta
                    ),
                    "training_positive_rate_minus_partition_benchmark_pp": (
                        train_rate_benchmark_delta
                    ),
                    "validation_positive_rate_minus_partition_benchmark_pp": (
                        validation_rate_benchmark_delta
                    ),
                    "large_partition_benchmark_difference": benchmark_large,
                    "training_extreme_return_sensitivity": _sensitive(train),
                    "validation_extreme_return_sensitivity": _sensitive(
                        validation
                    ),
                    "historical_classification": (
                        historical_classification
                        if horizon == PRIMARY_HORIZON
                        else None
                    ),
                    "extreme_return_sensitivity": (
                        _sensitive(train) or _sensitive(validation)
                        if horizon == PRIMARY_HORIZON
                        else None
                    ),
                }
            )
    return {
        "summaries": summaries,
        "benchmarks": benchmarks,
        "comparisons": comparisons,
        "small_clusters": small_clusters,
        "overlap": overlap,
        "annual": annual,
    }


def _report(results: dict[str, list[dict[str, Any]]]) -> str:
    primary_comparisons = [
        row
        for row in results["comparisons"]
        if row["horizon_candles"] == PRIMARY_HORIZON
    ]
    lines = [
        "# Week 4 Task 3E-A: Frozen D013 Evaluation",
        "",
        "TRAIN and VALIDATION descriptive evaluation using accepted Task 3D-A "
        "outcomes and frozen cluster assignments only.",
        "",
        "- Protocol version: D013.",
        "- Primary horizon: H6 (6 H4 candles / 24 hours); H1 and H3 are "
        "secondary descriptive horizons.",
        "- No TEST assignments, outcomes, or candles were accessed. No model "
        "or centroids were fitted or changed.",
        "- No statistical significance or predictive usefulness is claimed.",
        "",
        "## Partition outcome coverage",
        "",
        "| Partition | Horizon | Membership | Valid | Excluded | Mean | Median | "
        "Trimmed mean | Positive | First UTC | Final UTC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for partition in ("TRAIN", "VALIDATION"):
        for horizon in HORIZONS:
            overall = next(
                row
                for row in results["benchmarks"]
                if row["partition"] == partition
                and row["benchmark_type"] == "partition_overall"
                and row["horizon_candles"] == horizon
            )
            lines.append(
                f"| {partition} | H{horizon} | {overall['membership_count']} | "
                f"{overall['valid_observations']} | "
                f"{overall['excluded_observations']} | "
                f"{overall['mean_return']!r} | {overall['median_return']!r} | "
                f"{overall['trimmed_mean_5pct_return']!r} | "
                f"{overall['positive_return_percentage']!r} | "
                f"{overall['first_timestamp_utc']} | "
                f"{overall['final_timestamp_utc']} |"
            )
    lines.extend(
        [
            "",
            "## Historical comparisons and partition benchmarks",
            "",
            "Cluster-conditioned outcomes are compared with the overall "
            "benchmark from the same partition. TRAIN and VALIDATION are "
            "compared by cluster and horizon; partition observations are never "
            "pooled. A large benchmark difference is descriptive only and "
            "means an absolute mean difference >= 0.01 return units and/or "
            "an absolute positive-rate difference >= 10 percentage points.",
            "",
            "## Small samples and classifications",
            "",
            "Sample categories are descriptive: EMPTY (0), VERY SMALL (1-29), "
            "SMALL (30-99), STANDARD (100+). D013 uses the labels "
            "`insufficient observations` (<30) and `limited sample (30-99)`.",
            "Stable/unstable historical behaviour is assigned only for H6. "
            "Insufficient observations applies when either partition has "
            "fewer than 30 valid observations or either partition has no "
            "valid source-disjoint episode. Extreme-return sensitivity uses "
            "D013's 0.01 mean/trimmed-mean difference or mean/median sign "
            "disagreement rule.",
        ]
    )
    lines.extend(
        [
            "",
            "| Cluster | Historical classification | Large benchmark difference | "
            "Extreme-return sensitivity |",
            "|---:|---|---|---|",
        ]
    )
    for row in primary_comparisons:
        lines.append(
            f"| {row['cluster']} | {row['historical_classification']} | "
            f"{row['large_partition_benchmark_difference']} | "
            f"{row['extreme_return_sensitivity']} |"
        )
    for partition in ("TRAIN", "VALIDATION"):
        counts = {
            category: sum(
                row["partition"] == partition
                and row["horizon_candles"] == PRIMARY_HORIZON
                and row["sample_category"] == category
                for row in results["summaries"]
            )
            for category in ("EMPTY", "VERY SMALL", "SMALL", "STANDARD")
        }
        lines.append(
            f"- H6 {partition} cluster categories: "
            + ", ".join(f"{key}={value}" for key, value in counts.items())
            + "."
        )
    lines.extend(
        [
            "",
            "## Overlap sensitivity",
            "",
            "The deterministic greedy selection sorts by source start row, "
            "then window ID, and retains pairwise disjoint half-open 60-candle "
            "feature source ranges within each partition and cluster. It does "
            "not require forward outcome intervals to be disjoint. Future "
            "outcome intervals may overlap; selected observations are not "
            "necessarily independent; no global non-overlap across clusters "
            "is claimed.",
            "",
            "| Partition | Original valid H6 | Selected windows | Selected valid H6 | "
            "Selected excluded H6 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for partition in ("TRAIN", "VALIDATION"):
        rows = [
            row
            for row in results["overlap"]
            if row["partition"] == partition
            and row["horizon_candles"] == PRIMARY_HORIZON
        ]
        lines.append(
            f"| {partition} | "
            f"{sum(row['original_valid_count'] for row in rows)} | "
            f"{sum(row['selected_count'] for row in rows)} | "
            f"{sum(row['selected_valid_observations'] for row in rows)} | "
            f"{sum(row['selected_excluded_observations'] for row in rows)} |"
        )
    years = {
        partition: sorted(
            {
                row["year"]
                for row in results["annual"]
                if row["partition"] == partition
            }
        )
        for partition in ("TRAIN", "VALIDATION")
    }
    lines.extend(
        [
            "",
            "## Calendar-year regime summaries",
            "",
            "Calendar years use each window's final candle UTC timestamp. "
            "Annual rows include membership and valid/excluded outcome counts; "
            "small or empty groups retain unavailable statistics. "
            f"TRAIN years: {years['TRAIN'][0] if years['TRAIN'] else 'none'}-"
            f"{years['TRAIN'][-1] if years['TRAIN'] else 'none'}; "
            f"VALIDATION years: "
            f"{years['VALIDATION'][0] if years['VALIDATION'] else 'none'}-"
            f"{years['VALIDATION'][-1] if years['VALIDATION'] else 'none'}.",
            "",
            "## Method and isolation",
            "",
            "Returns are the accepted Task 3D-A close-to-close values. "
            "Population standard deviation, 5% trimmed mean (floor(n*0.05) "
            "from each sorted tail), Type 7 percentiles, and positive "
            "percentage for returns strictly greater than zero follow the "
            "accepted statistical definitions.",
            "Outputs are descriptive historical summaries, not trading "
            "strategies, significance results, or claims of predictive "
            "usefulness.",
            "",
        ]
    )
    return "\n".join(lines)


def evaluate_frozen_protocol(
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    input_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Evaluate accepted TRAIN/VALIDATION outcomes under frozen D013."""
    paths = {
        name: Path(path)
        for name, path in (input_paths or INPUT_PATHS).items()
    }
    if set(paths) != set(INPUT_PATHS):
        raise FrozenEvaluationError("All fixed TRAIN/VALIDATION inputs are required")
    output_directory = Path(output_directory)
    resolved_output = output_directory.resolve()
    if any(
        resolved_output == path.resolve()
        or resolved_output in path.resolve().parents
        or path.resolve() in resolved_output.parents
        for path in paths.values()
    ):
        raise FrozenEvaluationError(
            "Evaluation outputs must be separate from all inputs"
        )
    hashes_before = {name: _sha256(path) for name, path in paths.items()}
    accepted_metadata = _read_json(
        paths["accepted_outcome_metadata"],
        "accepted Task 3D-A metadata",
    )
    if accepted_metadata.get("analysis") != (
        "chronological_training_validation_post_window_outcomes"
    ):
        raise FrozenEvaluationError("Task 3D-A metadata is not the accepted analysis")
    upstream = accepted_metadata.get("provenance", {})
    canonical_path = upstream.get("canonical_dataset_path")
    canonical_hash = upstream.get("canonical_dataset_sha256")
    expected_hashes = {
        "training_assignments": upstream.get("training_assignments_sha256"),
        "validation_assignments": upstream.get("validation_assignments_sha256"),
        "canonical_window_manifest": upstream.get(
            "manifest_sha256_recorded_by_task_3a"
        ),
    }
    if any(
        not isinstance(value, str) or hashes_before[name] != value
        for name, value in expected_hashes.items()
    ):
        raise FrozenEvaluationError(
            "TRAIN/VALIDATION assignments or manifest do not match "
            "accepted Task 3D-A provenance"
        )
    if not isinstance(canonical_path, str) or not isinstance(canonical_hash, str):
        raise FrozenEvaluationError("Accepted canonical dataset provenance is invalid")

    manifest = _load_manifest(paths["canonical_window_manifest"])
    outcomes_by_partition: dict[str, list[dict[str, Any]]] = {}
    for partition, assignment_key, outcome_key in (
        ("TRAIN", "training_assignments", "training_outcomes"),
        ("VALIDATION", "validation_assignments", "validation_outcomes"),
    ):
        assignments = _assignments(
            _read_csv(paths[assignment_key], f"{partition} assignments"),
            partition,
            "data/processed/bitstamp_btcusd_4h.csv",
            canonical_hash,
        )
        outcomes_by_partition[partition] = _outcomes(
            _read_csv(paths[outcome_key], f"accepted {partition} outcomes"),
            partition,
            assignments,
            manifest,
            "data/processed/bitstamp_btcusd_4h.csv",
            canonical_hash,
        )

    results = _evaluate(outcomes_by_partition)
    provenance = {
        name: {
            "path": path.resolve().as_posix(),
            "sha256": hashes_before[name],
        }
        for name, path in paths.items()
    }
    provenance["chronological_split_boundaries"] = {
        "path": upstream.get("split_boundaries_path"),
        "sha256": upstream.get("split_boundaries_sha256"),
        "source": "accepted Task 3D-A metadata; split metadata was not opened",
    }
    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "analysis": "frozen_train_validation_outcome_evaluation",
        "horizons_candles": list(HORIZONS),
        "primary_horizon_candles": PRIMARY_HORIZON,
        "partition_window_counts": {
            partition: len(rows)
            for partition, rows in outcomes_by_partition.items()
        },
        "method": {
            "outcomes_source": "accepted Task 3D-A TRAIN/VALIDATION outcomes",
            "return_formula": "(future_close / window_final_close) - 1",
            "trimmed_mean": (
                "Sort returns and remove floor(n * 0.05) observations "
                "from each tail"
            ),
            "percentile_method": "linear interpolation, Type 7",
            "standard_deviation": "population",
            "positive_return_definition": "return > 0",
            "timestamp_coverage": (
                "minimum and maximum final-candle UTC timestamp among valid "
                "outcomes"
            ),
            "overlap_selection": (
                "Within each partition and cluster, sort all assigned windows "
                "by source_start_row then window_id; greedily retain disjoint "
                "half-open source ranges of 60 candles. Selection is "
                "independent of horizon and outcome validity."
            ),
            "small_cluster_categories": {
                "0": "EMPTY",
                "1-29": "VERY SMALL",
                "30-99": "SMALL",
                "100+": "STANDARD",
            },
            "classification_thresholds": {
                "minimum_valid_observations_per_partition": 30,
                "extreme_return_mean_trimmed_difference": (
                    EXTREME_RETURN_SENSITIVITY_THRESHOLD
                ),
                "large_benchmark_mean_difference": (
                    LARGE_MEAN_DIFFERENCE_THRESHOLD
                ),
                "large_benchmark_positive_rate_difference_percentage_points": (
                    LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD
                ),
            },
        },
        "isolation": {
            "test_assignments_opened": False,
            "test_specific_metadata_opened": False,
            "test_outcomes_opened": False,
            "test_candles_read": False,
            "test_returns_or_statistics_calculated": False,
            "model_retrained_or_tuned": False,
            "centroids_modified": False,
            "cluster_assignments_modified": False,
            "statistical_significance_calculated": False,
            "predictive_usefulness_claimed": False,
        },
        "limitations": [
            "Future outcome intervals may overlap.",
            "Selected observations are not necessarily independent.",
            "No global non-overlap across clusters is claimed.",
            "No statistical significance or predictive usefulness is claimed.",
        ],
        "provenance": provenance,
    }
    report = _report(results)

    summary_fields = [
        "partition",
        "cluster",
        "horizon_candles",
        "membership_count",
        "cluster_share_percentage",
        *_stats_fields(),
        "sample_category",
        "extreme_return_sensitivity",
    ]
    benchmark_fields = [
        "partition",
        "benchmark_type",
        "cluster",
        "horizon_candles",
        "membership_count",
        *_stats_fields(),
    ]
    overlap_fields = [
        "partition",
        "cluster",
        "horizon_candles",
        "original_valid_count",
        "selected_count",
        *(f"selected_{field}" for field in _stats_fields()),
    ]
    annual_fields = [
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
        output_directory / "partition_benchmarks.csv",
        benchmark_fields,
        results["benchmarks"],
    )
    _write_csv(
        output_directory / "cluster_evaluation_summaries.csv",
        summary_fields,
        results["summaries"],
    )
    _write_csv(
        output_directory / "training_validation_comparisons.csv",
        list(results["comparisons"][0]),
        results["comparisons"],
    )
    _write_csv(
        output_directory / "small_cluster_classifications.csv",
        [
            "partition",
            "cluster",
            "horizon_candles",
            "valid_observations",
            "sample_category",
            "d013_sample_label",
        ],
        results["small_clusters"],
    )
    _write_csv(
        output_directory / "overlap_sensitivity.csv",
        overlap_fields,
        results["overlap"],
    )
    _write_csv(
        output_directory / "calendar_year_summaries.csv",
        annual_fields,
        results["annual"],
    )
    _atomic_write(
        output_directory / "protocol_metadata.json",
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(output_directory / "evaluation_report.md", report)
    hashes_after = {name: _sha256(path) for name, path in paths.items()}
    if hashes_after != hashes_before:
        raise FrozenEvaluationError(
            "A frozen input changed while evaluation was running"
        )
    return {
        **results,
        "metadata": metadata,
        "report": report,
        "output_directory": output_directory,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate accepted TRAIN and VALIDATION outcomes using frozen D013; "
            "no TEST data is accessed."
        )
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    result = evaluate_frozen_protocol(args.output_directory)
    print(
        json.dumps(
            {
                "protocol_version": PROTOCOL_VERSION,
                "output_directory": result["output_directory"].as_posix(),
                "partition_window_counts": result["metadata"][
                    "partition_window_counts"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
