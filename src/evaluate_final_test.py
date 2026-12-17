from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.analyze_chronological_outcomes import (
    Assignment,
    Candle,
    HORIZONS,
    WINDOW_SIZE,
    _measure_outcome,
    _read_candles,
)
from src.analyze_temporal_robustness import N_CLUSTERS
from src.cluster_normalized_windows import _atomic_write
from src.evaluate_frozen_protocol import (
    LARGE_MEAN_DIFFERENCE_THRESHOLD,
    LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD,
    PRIMARY_HORIZON,
    REASON_FIELDS,
    STAT_FIELDS,
    _describe,
    _sample_category,
    _select_disjoint,
    _sensitive,
    _write_csv,
)
from src.generate_bitstamp_windows import PROJECT_ROOT


INPUT_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "chronological_validation"
ACCEPTED_DIRECTORY = INPUT_DIRECTORY / "task_3e_a"
DEFAULT_OUTPUT_DIRECTORY = INPUT_DIRECTORY / "task_3e_b"
PROTOCOL_VERSION = "D013"
FROZEN_PROTOCOL_COMMIT = "43170e7a5e7105cd44d9cb4f7c7a07985b552eeb"
PRE_EVALUATION_WORKTREE_CLEAN = True
CANONICAL_RELATIVE_PATH = "data/processed/bitstamp_btcusd_4h.csv"

INPUT_PATHS = {
    "canonical_dataset": PROJECT_ROOT / CANONICAL_RELATIVE_PATH,
    "split_boundaries": INPUT_DIRECTORY / "split_boundaries.json",
    "split_assignments": INPUT_DIRECTORY / "window_assignments.csv",
    "training_assignments": INPUT_DIRECTORY / "training_assignments.csv",
    "validation_assignments": INPUT_DIRECTORY / "validation_assignments.csv",
    "test_assignments": INPUT_DIRECTORY / "test_assignments.csv",
    "test_cluster_counts": INPUT_DIRECTORY / "test_cluster_counts.json",
    "training_centroids": INPUT_DIRECTORY / "training_centroids.json",
    "training_experiment": INPUT_DIRECTORY / "training_experiment.json",
    "heldout_assignment_metadata": INPUT_DIRECTORY
    / "heldout_assignment_metadata.json",
    "canonical_window_manifest": PROJECT_ROOT
    / "data"
    / "processed"
    / "bitstamp_btcusd_4h_windows.csv",
    "accepted_outcome_metadata": INPUT_DIRECTORY
    / "task_3d_a"
    / "analysis_metadata.json",
    "training_outcomes": INPUT_DIRECTORY
    / "task_3d_a"
    / "training_window_outcomes.csv",
    "validation_outcomes": INPUT_DIRECTORY
    / "task_3d_a"
    / "validation_window_outcomes.csv",
    "decisions": PROJECT_ROOT / "DECISIONS.md",
    "architecture": PROJECT_ROOT / "ARCHITECTURE.md",
    "protocol_metadata": ACCEPTED_DIRECTORY / "protocol_metadata.json",
    "accepted_cluster_summaries": ACCEPTED_DIRECTORY
    / "cluster_evaluation_summaries.csv",
    "accepted_partition_benchmarks": ACCEPTED_DIRECTORY
    / "partition_benchmarks.csv",
    "accepted_comparisons": ACCEPTED_DIRECTORY / "training_validation_comparisons.csv",
    "accepted_small_clusters": ACCEPTED_DIRECTORY
    / "small_cluster_classifications.csv",
    "accepted_overlap_sensitivity": ACCEPTED_DIRECTORY / "overlap_sensitivity.csv",
    "accepted_calendar_year_summaries": ACCEPTED_DIRECTORY
    / "calendar_year_summaries.csv",
}


class FinalTestEvaluationError(ValueError):
    """Raised when frozen TEST evaluation inputs fail integrity checks."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FinalTestEvaluationError(f"Cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise FinalTestEvaluationError(f"{label} must contain a JSON object")
    return value


def _read_csv(path: Path, label: str) -> list[dict[str, str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None:
                raise FinalTestEvaluationError(f"{label} is missing a header")
            return list(reader)
    except (OSError, csv.Error) as exc:
        raise FinalTestEvaluationError(f"Cannot read {label}: {path}") from exc


def _git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise FinalTestEvaluationError("Cannot determine current Git commit") from exc
    return completed.stdout.strip()


def _verify_test_assignments(
    test_rows: Sequence[dict[str, str]],
    split_rows: Sequence[dict[str, str]],
    manifest_rows: dict[str, dict[str, str]],
    canonical_hash: str,
    split_metadata: dict[str, Any],
    cluster_count_metadata: dict[str, Any],
) -> list[Assignment]:
    test_interval = split_metadata["partitions"]["TEST"]
    start_bound = test_interval["start_row"]
    end_bound = test_interval["end_row_exclusive"]
    expected = {
        row["window_id"]: row
        for row in split_rows
        if row.get("partition") == "TEST"
    }
    recorded_counts = cluster_count_metadata.get("cluster_counts")
    if (
        cluster_count_metadata.get("partition") != "TEST"
        or cluster_count_metadata.get("window_count") != len(expected)
        or not isinstance(recorded_counts, list)
    ):
        raise FinalTestEvaluationError("TEST assignment count metadata is invalid")
    counts = {
        int(item["cluster"]): int(item["window_count"])
        for item in recorded_counts
    }
    if set(counts) != set(range(N_CLUSTERS)):
        raise FinalTestEvaluationError("TEST cluster count metadata is incomplete")

    seen: set[str] = set()
    actual_counts: Counter[int] = Counter()
    assignments: list[Assignment] = []
    for row in test_rows:
        window_id = row.get("window_id", "")
        source = expected.get(window_id)
        manifest = manifest_rows.get(window_id)
        if (
            not window_id
            or window_id in seen
            or source is None
            or manifest is None
            or row.get("partition") != "TEST"
        ):
            raise FinalTestEvaluationError(
                f"Unexpected or duplicate TEST assignment {window_id!r}"
            )
        try:
            cluster = int(row["cluster"])
            source_start = int(row["source_start_row"])
            source_end = int(row["source_end_row_exclusive"])
            manifest_start = int(manifest["source_start_row"])
            manifest_end = int(manifest["source_end_row_exclusive"])
            first_timestamp = int(manifest["start_timestamp_open"])
            source_timestamp = int(window_id.rsplit(":", 1)[1])
        except (KeyError, ValueError) as exc:
            raise FinalTestEvaluationError(
                f"Invalid TEST assignment or manifest data for {window_id}"
            ) from exc
        if (
            not 0 <= cluster < N_CLUSTERS
            or source_start != int(source["source_start_row"])
            or source_end != int(source["source_end_row_exclusive"])
            or row.get("source_dataset_path") != CANONICAL_RELATIVE_PATH
            or row.get("source_dataset_sha256") != canonical_hash
            or manifest_start != source_start
            or manifest_end != source_end
            or manifest.get("source_dataset_path") != CANONICAL_RELATIVE_PATH
            or manifest.get("source_dataset_sha256") != canonical_hash
            or source_timestamp != first_timestamp
            or source_start < start_bound
            or source_end > end_bound
            or source_end - source_start != WINDOW_SIZE
        ):
            raise FinalTestEvaluationError(
                f"TEST assignment disagrees with frozen split or manifest for {window_id}"
            )
        assignments.append(
            Assignment("TEST", window_id, cluster, source_start, source_end)
        )
        actual_counts[cluster] += 1
        seen.add(window_id)
    if seen != set(expected) or len(assignments) != split_metadata["counts"]["test"]:
        raise FinalTestEvaluationError(
            "TEST assignments do not exactly cover the accepted TEST split"
        )
    if counts != {cluster: actual_counts[cluster] for cluster in range(N_CLUSTERS)}:
        raise FinalTestEvaluationError(
            "TEST assignment labels disagree with accepted cluster counts"
        )
    return assignments


def _verify_inputs(
    paths: dict[str, Path],
) -> tuple[dict[str, Any], list[Assignment], dict[str, str]]:
    if set(paths) != set(INPUT_PATHS):
        raise FinalTestEvaluationError("All frozen evaluation inputs are required")
    hashes = {name: _sha256(path) for name, path in paths.items()}
    if _git_commit() != FROZEN_PROTOCOL_COMMIT:
        raise FinalTestEvaluationError(
            "Current Git commit differs from the frozen D013 protocol commit"
        )

    split = _read_json(paths["split_boundaries"], "Task 3A split boundaries")
    outcome_metadata = _read_json(
        paths["accepted_outcome_metadata"], "accepted Task 3D-A metadata"
    )
    training = _read_json(paths["training_experiment"], "Task 3B metadata")
    heldout = _read_json(
        paths["heldout_assignment_metadata"], "Task 3C assignment metadata"
    )
    test_counts = _read_json(paths["test_cluster_counts"], "Task 3C TEST counts")
    protocol = _read_json(paths["protocol_metadata"], "accepted D013 metadata")
    if (
        protocol.get("protocol_version") != PROTOCOL_VERSION
        or protocol.get("primary_horizon_candles") != PRIMARY_HORIZON
        or protocol.get("isolation", {}).get("test_outcomes_opened") is not False
        or protocol.get("isolation", {}).get("model_retrained_or_tuned") is not False
        or protocol.get("isolation", {}).get("centroids_modified") is not False
    ):
        raise FinalTestEvaluationError("Accepted protocol metadata is not frozen D013")
    if (
        protocol["provenance"]["decisions"]["sha256"] != hashes["decisions"]
        or protocol["provenance"]["architecture"]["sha256"]
        != hashes["architecture"]
        or protocol["provenance"]["canonical_window_manifest"]["sha256"]
        != hashes["canonical_window_manifest"]
        or protocol["provenance"]["chronological_split_boundaries"]["sha256"]
        != hashes["split_boundaries"]
    ):
        raise FinalTestEvaluationError("D013 protocol provenance checksum mismatch")

    canonical_hash = hashes["canonical_dataset"]
    if (
        split["provenance"]["canonical_dataset_sha256"] != canonical_hash
        or split["provenance"]["manifest_sha256"]
        != hashes["canonical_window_manifest"]
        or outcome_metadata.get("analysis")
        != "chronological_training_validation_post_window_outcomes"
        or outcome_metadata["provenance"]["canonical_dataset_sha256"]
        != canonical_hash
        or outcome_metadata["provenance"]["split_boundaries_sha256"]
        != hashes["split_boundaries"]
        or outcome_metadata["provenance"]["training_assignments_sha256"]
        != hashes["training_assignments"]
        or outcome_metadata["provenance"]["validation_assignments_sha256"]
        != hashes["validation_assignments"]
        or outcome_metadata["provenance"]["training_experiment_sha256"]
        != hashes["training_experiment"]
        or outcome_metadata["provenance"]["training_centroids_sha256"]
        != hashes["training_centroids"]
        or outcome_metadata["provenance"]["manifest_sha256_recorded_by_task_3a"]
        != hashes["canonical_window_manifest"]
    ):
        raise FinalTestEvaluationError("Accepted input provenance checksum mismatch")
    if (
        training.get("experiment") != "chronological_training_only_kmeans"
        or training.get("fit_scope") != "TRAIN windows only"
        or training.get("input", {}).get("canonical_dataset_sha256")
        != canonical_hash
        or training.get("input", {}).get("training_assignments_sha256")
        != hashes["training_assignments"]
        or training.get("input", {}).get("centroids_sha256")
        != hashes["training_centroids"]
        or heldout.get("experiment") != "chronological_frozen_centroid_assignment"
        or heldout.get("source", {}).get("canonical_dataset_sha256")
        != canonical_hash
        or heldout.get("source", {}).get("centroids_sha256")
        != hashes["training_centroids"]
        or heldout.get("source", {}).get("training_experiment_sha256")
        != hashes["training_experiment"]
        or heldout.get("assignment", {}).get("kmeans_fit_called") is not False
        or heldout.get("assignment", {}).get("centroids_modified") is not False
    ):
        raise FinalTestEvaluationError(
            "Frozen model or TEST assignment provenance is invalid"
        )

    with paths["canonical_window_manifest"].open(
        newline="", encoding="utf-8-sig"
    ) as input_file:
        manifest_reader = csv.DictReader(input_file, strict=True)
        manifest_rows = {
            row["window_id"]: row
            for row in manifest_reader
        }
    if len(manifest_rows) != split["counts"]["total_windows"]:
        raise FinalTestEvaluationError("Manifest window count differs from Task 3A")
    assignments = _verify_test_assignments(
        _read_csv(paths["test_assignments"], "frozen TEST assignments"),
        _read_csv(paths["split_assignments"], "Task 3A split assignments"),
        manifest_rows,
        canonical_hash,
        split,
        test_counts,
    )
    expected_test_count = split["counts"]["test"]
    if expected_test_count != 4724:
        raise FinalTestEvaluationError("TEST membership differs from the accepted 3C count")

    for name in (
        "training_assignments",
        "validation_assignments",
        "training_outcomes",
        "validation_outcomes",
        "accepted_outcome_metadata",
    ):
        if protocol["provenance"][name]["sha256"] != hashes[name]:
            raise FinalTestEvaluationError(
                f"Accepted TRAIN/VALIDATION provenance mismatch for {name}"
            )
    if (
        protocol["provenance"]["accepted_outcome_metadata"]["sha256"]
        != hashes["accepted_outcome_metadata"]
    ):
        raise FinalTestEvaluationError(
            "Accepted D013 outcome metadata checksum mismatch"
        )
    return {
        "split": split,
        "protocol": protocol,
        "accepted_outcome_metadata": outcome_metadata,
        "test_cluster_counts": test_counts,
        "manifest_rows": manifest_rows,
    }, assignments, hashes


def _test_outcomes(
    assignments: Sequence[Assignment],
    candles: list[Candle],
    partition_end: int,
) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []
    for assignment in assignments:
        final_candle = candles[assignment.source_end_row_exclusive - 1]
        if not final_candle.valid or final_candle.timestamp_open is None:
            raise FinalTestEvaluationError(
                f"Invalid final candle for TEST window {assignment.window_id}"
            )
        row: dict[str, Any] = {
            "partition": assignment.partition,
            "window_id": assignment.window_id,
            "cluster": assignment.cluster,
            "source_start_row": assignment.source_start_row,
            "source_end_row_exclusive": assignment.source_end_row_exclusive,
            "final_timestamp_open": final_candle.timestamp_open,
            "final_timestamp_utc": datetime.fromtimestamp(
                final_candle.timestamp_open, timezone.utc
            ).isoformat().replace("+00:00", "Z"),
            "window_final_close": final_candle.close,
        }
        for horizon in HORIZONS:
            value, reason = _measure_outcome(
                candles,
                assignment,
                horizon,
                partition_end,
            )
            row[f"return_{horizon}_candle"] = value
            row[f"exclusion_reason_{horizon}_candle"] = reason
        outcomes.append(row)
    return outcomes


def _test_partition_summaries(
    outcomes: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    partition_size = len(outcomes)
    summaries: list[dict[str, Any]] = []
    benchmarks: list[dict[str, Any]] = []
    small_clusters: list[dict[str, Any]] = []
    overlap: list[dict[str, Any]] = []
    annual: list[dict[str, Any]] = []
    exclusions: dict[str, Any] = {}
    year_rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in outcomes:
        year_rows[
            datetime.fromtimestamp(row["final_timestamp_open"], timezone.utc).year
        ].append(row)

    for horizon in HORIZONS:
        overall = _describe(outcomes, horizon)
        benchmarks.append(
            {
                "partition": "TEST",
                "benchmark_type": "partition_overall",
                "cluster": None,
                "horizon_candles": horizon,
                "membership_count": partition_size,
                **overall,
            }
        )
        exclusions[str(horizon)] = {
            "membership_count": partition_size,
            "valid": overall["valid_observations"],
            "excluded": overall["excluded_observations"],
            "excluded_by_reason": {
                reason: overall[f"excluded_{reason}"] for reason in REASON_FIELDS
            },
            "excluded_by_cluster": {},
        }
        for cluster in range(N_CLUSTERS):
            cluster_rows = [row for row in outcomes if row["cluster"] == cluster]
            stats = _describe(cluster_rows, horizon)
            summary = {
                "partition": "TEST",
                "cluster": cluster,
                "horizon_candles": horizon,
                "membership_count": len(cluster_rows),
                "cluster_share_percentage": (
                    len(cluster_rows) / partition_size * 100
                    if partition_size
                    else None
                ),
                **stats,
                "sample_category": _sample_category(stats["valid_observations"]),
                "extreme_return_sensitivity": _sensitive(stats),
            }
            summaries.append(summary)
            benchmarks.append(
                {
                    "partition": "TEST",
                    "benchmark_type": "cluster_conditioned",
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    "membership_count": len(cluster_rows),
                    **stats,
                }
            )
            small_clusters.append(
                {
                    "partition": "TEST",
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
            selected = _select_disjoint(cluster_rows)
            selected_stats = _describe(selected, horizon)
            overlap.append(
                {
                    "partition": "TEST",
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    "original_valid_count": stats["valid_observations"],
                    "selected_count": len(selected),
                    **{
                        f"selected_{field}": selected_stats[field]
                        for field in (
                            "valid_observations",
                            "excluded_observations",
                            *STAT_FIELDS,
                            "first_timestamp_utc",
                            "final_timestamp_utc",
                            *(f"excluded_{reason}" for reason in REASON_FIELDS),
                        )
                    },
                }
            )
            exclusions[str(horizon)]["excluded_by_cluster"][str(cluster)] = {
                reason: stats[f"excluded_{reason}"] for reason in REASON_FIELDS
            }

    for year in sorted(year_rows):
        rows = year_rows[year]
        for cluster in range(N_CLUSTERS):
            cluster_rows = [row for row in rows if row["cluster"] == cluster]
            for horizon in HORIZONS:
                stats = _describe(cluster_rows, horizon)
                annual.append(
                    {
                        "year": year,
                        "partition": "TEST",
                        "cluster": cluster,
                        "horizon_candles": horizon,
                        "membership_count": len(cluster_rows),
                        "cluster_year_share_percentage": (
                            len(cluster_rows) / len(rows) * 100 if rows else None
                        ),
                        **stats,
                        "sample_category": _sample_category(
                            stats["valid_observations"]
                        ),
                    }
                )
    return {
        "summaries": summaries,
        "benchmarks": benchmarks,
        "small_clusters": small_clusters,
        "overlap": overlap,
        "annual": annual,
        "exclusions": exclusions,
    }


def _comparison_rows(
    summaries: Sequence[dict[str, str]],
    benchmarks: Sequence[dict[str, str]],
    accepted_comparisons: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    summary_map = {
        (row["partition"], int(row["cluster"]), int(row["horizon_candles"])): row
        for row in summaries
    }
    overall_map = {
        (row["partition"], int(row["horizon_candles"])): row
        for row in benchmarks
        if row["benchmark_type"] == "partition_overall"
    }
    accepted_classifications = {
        (int(row["cluster"]), int(row["horizon_candles"])): row
        for row in accepted_comparisons
    }

    def value(row: dict[str, Any], field: str) -> float | None:
        found = row.get(field)
        if found in (None, ""):
            return None
        return float(found)

    def delta(left: float | None, right: float | None) -> float | None:
        return left - right if left is not None and right is not None else None

    def sign(number: float) -> int:
        return (number > 0) - (number < 0)

    result = []
    for cluster in range(N_CLUSTERS):
        for horizon in HORIZONS:
            train = summary_map[("TRAIN", cluster, horizon)]
            validation = summary_map[("VALIDATION", cluster, horizon)]
            test = summary_map[("TEST", cluster, horizon)]
            prior = accepted_classifications[(cluster, horizon)]
            row: dict[str, Any] = {
                "cluster": cluster,
                "horizon_candles": horizon,
                "training_valid_count": int(train["valid_observations"]),
                "validation_valid_count": int(validation["valid_observations"]),
                "test_valid_count": int(test["valid_observations"]),
                "historical_classification_train_validation": prior.get(
                    "historical_classification"
                )
                or None,
                "test_extreme_return_sensitivity": test.get(
                    "extreme_return_sensitivity"
                ),
            }
            for field, output_field in (
                ("mean_return", "mean"),
                ("median_return", "median"),
                ("trimmed_mean_5pct_return", "trimmed_mean_5pct"),
                ("positive_return_percentage", "positive_rate_percentage"),
            ):
                train_value = value(train, field)
                validation_value = value(validation, field)
                test_value = value(test, field)
                row[f"training_{output_field}"] = train_value
                row[f"validation_{output_field}"] = validation_value
                row[f"test_{output_field}"] = test_value
                row[f"validation_minus_training_{output_field}"] = delta(
                    validation_value, train_value
                )
                row[f"test_minus_validation_{output_field}"] = delta(
                    test_value, validation_value
                )
                row[f"test_minus_training_{output_field}"] = delta(
                    test_value, train_value
                )
                for partition, stats in (
                    ("TRAIN", train),
                    ("VALIDATION", validation),
                    ("TEST", test),
                ):
                    overall = overall_map[(partition, horizon)]
                    row[f"{partition.lower()}_cluster_minus_benchmark_{output_field}"] = delta(
                        value(stats, field), value(overall, field)
                    )
            row["test_mean_sign_reverses_training"] = (
                None
                if value(test, "mean_return") is None
                or value(train, "mean_return") is None
                else sign(value(test, "mean_return"))
                != sign(value(train, "mean_return"))
            )
            row["test_mean_sign_reverses_validation"] = (
                None
                if value(test, "mean_return") is None
                or value(validation, "mean_return") is None
                else sign(value(test, "mean_return"))
                != sign(value(validation, "mean_return"))
            )
            test_mean_delta = row["test_cluster_minus_benchmark_mean"]
            test_rate_delta = row[
                "test_cluster_minus_benchmark_positive_rate_percentage"
            ]
            row["test_large_partition_benchmark_difference"] = (
                test_mean_delta is not None
                and abs(test_mean_delta) >= LARGE_MEAN_DIFFERENCE_THRESHOLD
            ) or (
                test_rate_delta is not None
                and abs(test_rate_delta)
                >= LARGE_POSITIVE_RATE_DIFFERENCE_PP_THRESHOLD
            )
            if horizon != PRIMARY_HORIZON:
                row["historical_classification_train_validation"] = None
            result.append(row)
    return result


def _stats_fields() -> list[str]:
    return [
        "valid_observations",
        "excluded_observations",
        *STAT_FIELDS,
        "first_timestamp_utc",
        "final_timestamp_utc",
        *(f"excluded_{reason}" for reason in REASON_FIELDS),
    ]


def _merge_accepted_rows(
    test_rows: Sequence[dict[str, Any]],
    accepted_rows: Sequence[dict[str, str]],
) -> list[dict[str, Any]]:
    return [dict(row) for row in accepted_rows] + [dict(row) for row in test_rows]


def evaluate_final_test(
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    input_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Run the final TEST evaluation after frozen input verification."""
    paths = {name: Path(path) for name, path in (input_paths or INPUT_PATHS).items()}
    resolved_output = Path(output_directory).resolve()
    if any(
        resolved_output == path.resolve()
        or resolved_output in path.resolve().parents
        or path.resolve() in resolved_output.parents
        for path in paths.values()
    ):
        raise FinalTestEvaluationError("Outputs must be separate from all inputs")
    if resolved_output.exists():
        raise FinalTestEvaluationError(
            f"Refusing to overwrite an existing output directory: {resolved_output}"
        )

    verified, assignments, hashes_before = _verify_inputs(paths)

    # This one-time clean-tree check was made at the frozen protocol commit
    # before implementation changes and before any TEST outcomes were calculated.
    repository_commit = _git_commit()
    if repository_commit != FROZEN_PROTOCOL_COMMIT:
        raise FinalTestEvaluationError("Repository commit changed after preflight")

    row_count = verified["split"]["canonical_row_count"]
    candles = _read_candles(paths["canonical_dataset"], row_count)
    test_range = verified["split"]["partitions"]["TEST"]
    if len(candles) != test_range["end_row_exclusive"]:
        raise FinalTestEvaluationError("Canonical candle count disagrees with TEST split")
    outcomes = _test_outcomes(
        assignments,
        candles,
        test_range["end_row_exclusive"],
    )
    test_results = _test_partition_summaries(outcomes)

    accepted_summaries = _read_csv(
        paths["accepted_cluster_summaries"], "accepted cluster summaries"
    )
    accepted_benchmarks = _read_csv(
        paths["accepted_partition_benchmarks"], "accepted partition benchmarks"
    )
    accepted_comparisons = _read_csv(
        paths["accepted_comparisons"], "accepted TRAIN/VALIDATION comparisons"
    )
    accepted_small = _read_csv(
        paths["accepted_small_clusters"], "accepted small-cluster classifications"
    )
    accepted_overlap = _read_csv(
        paths["accepted_overlap_sensitivity"], "accepted overlap sensitivity"
    )
    accepted_annual = _read_csv(
        paths["accepted_calendar_year_summaries"], "accepted calendar-year summaries"
    )
    summaries = _merge_accepted_rows(test_results["summaries"], accepted_summaries)
    benchmarks = _merge_accepted_rows(
        test_results["benchmarks"], accepted_benchmarks
    )
    small_clusters = _merge_accepted_rows(
        test_results["small_clusters"], accepted_small
    )
    overlap = _merge_accepted_rows(test_results["overlap"], accepted_overlap)
    annual = _merge_accepted_rows(test_results["annual"], accepted_annual)
    comparisons = _comparison_rows(
        summaries,
        benchmarks,
        accepted_comparisons,
    )

    hashes_after = {name: _sha256(path) for name, path in paths.items()}
    if hashes_after != hashes_before:
        raise FinalTestEvaluationError("A frozen input changed during evaluation")

    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "analysis": "final_held_out_TEST_descriptive_evaluation",
        "git_commit": repository_commit,
        "working_tree_clean_at_pre_evaluation_verification": (
            PRE_EVALUATION_WORKTREE_CLEAN
        ),
        "pre_evaluation_verification": {
            "protocol_and_input_integrity_passed_before_TEST_candle_read": True,
            "D013_protocol_identity": "DECISIONS.md D013; accepted protocol metadata",
            "test_assignments_verified_against": [
                "Task 3A TEST split membership",
                "canonical window manifest",
                "Task 3C cluster count metadata",
                "frozen centroid and assignment provenance",
            ],
            "test_assignments_verified_count": len(assignments),
            "centroids_modified": False,
            "model_retrained_or_tuned": False,
            "cluster_assignments_modified": False,
        },
        "horizons_candles": list(HORIZONS),
        "primary_horizon_candles": PRIMARY_HORIZON,
        "partition_window_counts": {
            "TRAIN": int(verified["protocol"]["partition_window_counts"]["TRAIN"]),
            "VALIDATION": int(
                verified["protocol"]["partition_window_counts"]["VALIDATION"]
            ),
            "TEST": len(outcomes),
        },
        "method": verified["protocol"]["method"],
        "test_outcome_counts": test_results["exclusions"],
        "isolation": {
            "test_data_read_only_after_integrity_checks": True,
            "test_returns_calculated_after_integrity_checks": True,
            "model_retrained_or_tuned": False,
            "centroids_modified": False,
            "cluster_assignments_modified": False,
            "D013_modified": False,
            "statistical_significance_calculated": False,
            "predictive_usefulness_claimed": False,
        },
        "limitations": [
            "Feature windows overlap and observations are dependent.",
            "Forward outcome intervals may overlap after source-window-disjoint selection.",
            "Non-overlapping feature windows do not make forward outcome intervals independent.",
            "Results are descriptive and do not establish predictive usefulness.",
            "Small clusters and historical regime changes limit interpretation.",
        ],
        "provenance": {
            **{
                name: {
                    "path": path.resolve().as_posix(),
                    "sha256": hashes_before[name],
                }
                for name, path in paths.items()
            },
            "evaluation_code": {
                "path": Path(__file__).resolve().as_posix(),
                "sha256": _sha256(Path(__file__)),
            },
        },
    }

    report = _build_report(
        test_results,
        comparisons,
        verified["split"],
        metadata,
    )
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True)
    outcome_fields = [
        "partition",
        "window_id",
        "cluster",
        "source_start_row",
        "source_end_row_exclusive",
        "final_timestamp_open",
        "final_timestamp_utc",
        "window_final_close",
        *[
            field
            for horizon in HORIZONS
            for field in (
                f"return_{horizon}_candle",
                f"exclusion_reason_{horizon}_candle",
            )
        ],
    ]
    _write_csv(output_directory / "test_window_outcomes.csv", outcome_fields, outcomes)
    benchmark_fields = [
        "partition",
        "benchmark_type",
        "cluster",
        "horizon_candles",
        "membership_count",
        *_stats_fields(),
    ]
    _write_csv(
        output_directory / "partition_benchmarks.csv",
        benchmark_fields,
        benchmarks,
    )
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
    _write_csv(
        output_directory / "cluster_summaries.csv",
        summary_fields,
        summaries,
    )
    _write_csv(
        output_directory / "training_validation_test_comparisons.csv",
        list(comparisons[0]),
        comparisons,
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
        small_clusters,
    )
    overlap_fields = [
        "partition",
        "cluster",
        "horizon_candles",
        "original_valid_count",
        "selected_count",
        *(f"selected_{field}" for field in _stats_fields()),
    ]
    _write_csv(
        output_directory / "overlap_sensitivity.csv",
        overlap_fields,
        overlap,
    )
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
        output_directory / "calendar_year_summaries.csv",
        annual_fields,
        annual,
    )
    _atomic_write(
        output_directory / "exclusion_counts.json",
        json.dumps(test_results["exclusions"], indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(
        output_directory / "provenance.json",
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(output_directory / "final_evaluation_report.md", report)
    return {
        "outcomes": outcomes,
        **test_results,
        "comparisons": comparisons,
        "metadata": metadata,
        "report": report,
        "output_directory": output_directory,
    }


def _build_report(
    results: dict[str, Any],
    comparisons: Sequence[dict[str, Any]],
    split: dict[str, Any],
    metadata: dict[str, Any],
) -> str:
    lines = [
        "# Week 4 Task 3E-B: Final Held-Out TEST Evaluation",
        "",
        "Final out-of-sample descriptive evaluation using frozen D013 and the "
        "accepted Task 3C assignments. No model fitting, relabeling, or "
        "protocol changes were performed.",
        "",
        f"- Protocol: {metadata['protocol_version']}.",
        f"- Frozen protocol commit: `{metadata['git_commit']}`.",
        f"- TEST windows: {metadata['partition_window_counts']['TEST']:,}.",
        "- Primary horizon: H6 (6 H4 candles / 24 hours); H1 and H3 are "
        "secondary.",
        "- Outcomes are descriptive; no predictive-usefulness or trading "
        "claim is made.",
        "",
        "## TEST partition benchmark",
        "",
        "| Horizon | Membership | Valid | Excluded | Mean | Median | Trimmed mean | "
        "Positive % | Population SD | P05 | P25 | P50 | P75 | P95 | First UTC | Last UTC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in results["benchmarks"]:
        if row["benchmark_type"] != "partition_overall":
            continue
        lines.append(
            "| "
            + " | ".join(
                str(row[field])
                for field in (
                    "horizon_candles",
                    "membership_count",
                    "valid_observations",
                    "excluded_observations",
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
                    "first_timestamp_utc",
                    "final_timestamp_utc",
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## TEST cluster results at H6",
            "",
            "| Cluster | Members | Valid | Excluded | Mean | Median | Trimmed mean | "
            "Positive % | SD | TEST benchmark mean delta | TEST benchmark positive-rate delta (pp) | "
            "Sample | Extreme sensitivity |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    summaries = {
        int(row["cluster"]): row
        for row in results["summaries"]
        if row["horizon_candles"] == PRIMARY_HORIZON
    }
    compared = {
        row["cluster"]: row
        for row in comparisons
        if row["horizon_candles"] == PRIMARY_HORIZON
    }
    for cluster in range(N_CLUSTERS):
        summary = summaries[cluster]
        comparison = compared[cluster]
        lines.append(
            "| "
            + " | ".join(
                str(value)
                for value in (
                    cluster,
                    summary["membership_count"],
                    summary["valid_observations"],
                    summary["excluded_observations"],
                    summary["mean_return"],
                    summary["median_return"],
                    summary["trimmed_mean_5pct_return"],
                    summary["positive_return_percentage"],
                    summary["population_standard_deviation"],
                    comparison["test_cluster_minus_benchmark_mean"],
                    comparison[
                        "test_cluster_minus_benchmark_positive_rate_percentage"
                    ],
                    summary["sample_category"],
                    summary["extreme_return_sensitivity"],
                )
            )
            + " |"
        )
    primary = [
        row for row in comparisons if row["horizon_candles"] == PRIMARY_HORIZON
    ]
    lines.extend(
        [
            "",
            "## TRAIN / VALIDATION / TEST comparison",
            "",
            "TRAIN and VALIDATION values and D013 classifications below are "
            "the accepted Task 3E-A summaries. TEST differences do not alter "
            "the pre-existing TRAIN/VALIDATION historical classifications.",
            "",
            "| Cluster | TRAIN mean | VALIDATION mean | TEST mean | TEST - TRAIN | "
            "TEST - VALIDATION | TEST positive % | TEST - TRAIN positive (pp) | "
            "D013 TRAIN/VALIDATION classification |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in primary:
        lines.append(
            "| "
            + " | ".join(
                str(row[field])
                for field in (
                    "cluster",
                    "training_mean",
                    "validation_mean",
                    "test_mean",
                    "test_minus_training_mean",
                    "test_minus_validation_mean",
                    "test_positive_rate_percentage",
                    "test_minus_training_positive_rate_percentage",
                    "historical_classification_train_validation",
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Exclusions by horizon",
            "",
            "| Horizon | Valid | Excluded | Partition boundary | Missing H4 interval | "
            "Invalid/unavailable source |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for horizon in HORIZONS:
        counts = results["exclusions"][str(horizon)]
        reasons = counts["excluded_by_reason"]
        lines.append(
            f"| H{horizon} | {counts['valid']} | {counts['excluded']} | "
            f"{reasons['partition_boundary']} | {reasons['missing_h4_interval']} | "
            f"{reasons['invalid_or_unavailable_source_data']} |"
        )
    overlap_h6 = [
        row
        for row in results["overlap"]
        if row["horizon_candles"] == PRIMARY_HORIZON
    ]
    lines.extend(
        [
            "",
            "## Overlap and outlier sensitivity",
            "",
            "The exact D013 greedy source-window-disjoint selection is applied "
            "within each cluster, ordered by source start row then window ID. "
            "Forward outcome intervals may still overlap, so retained windows "
            "are not necessarily independent.",
            "",
            f"- TEST H6 retained source-disjoint windows: "
            f"{sum(row['selected_count'] for row in overlap_h6):,}.",
            f"- TEST H6 selected valid outcomes: "
            f"{sum(row['selected_valid_observations'] for row in overlap_h6):,}.",
            f"- TEST H6 cluster rows sensitive to extreme returns: "
            f"{sum(bool(row['extreme_return_sensitivity']) for row in summaries.values())}.",
            "",
            "## Historical regimes",
            "",
            f"TEST final-window timestamps span calendar years "
            f"{split['partitions']['TEST']['start_timestamp_open'][:4]}–"
            f"{split['partitions']['TEST']['end_timestamp_close_exclusive'][:4]}; "
            "the calendar-year CSV groups by each window's final-window UTC timestamp. "
            "The 2024 and 2026 groups are partial years.",
            "",
            "| Year | TEST memberships | Cluster 0 share | Cluster 3 share | "
            "Cluster 6 share | Cluster 7 share | Cluster 0 H6 mean | "
            "Cluster 3 H6 mean |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    annual_h6 = {
        (int(row["year"]), int(row["cluster"])): row
        for row in results["annual"]
        if row["horizon_candles"] == PRIMARY_HORIZON
    }
    for year in sorted({year for year, _ in annual_h6}):
        year_memberships = sum(
            int(annual_h6[(year, cluster)]["membership_count"])
            for cluster in range(N_CLUSTERS)
        )
        lines.append(
            f"| {year} | {year_memberships:,} | "
            f"{annual_h6[(year, 0)]['cluster_year_share_percentage']:.2f}% | "
            f"{annual_h6[(year, 3)]['cluster_year_share_percentage']:.2f}% | "
            f"{annual_h6[(year, 6)]['cluster_year_share_percentage']:.2f}% | "
            f"{annual_h6[(year, 7)]['cluster_year_share_percentage']:.2f}% | "
            f"{annual_h6[(year, 0)]['mean_return']:.6f} | "
            f"{annual_h6[(year, 3)]['mean_return']:.6f} |"
        )
    lines.extend(
        [
            "",
            "These are uneven, dependent historical groups. Shares and means "
            "describe regime composition and outcomes; they are not "
            "independent-sample or predictive claims.",
            "",
            "## D013 interpretation and limitations",
            "",
            "Small-cluster categories and D013 descriptive thresholds were "
            "applied unchanged. The accepted TRAIN/VALIDATION historical "
            "classification is reported as frozen; TEST differences are "
            "reported descriptively and do not retroactively alter it. "
            "Feature-window overlap and overlapping forward outcomes create "
            "dependence. No confidence intervals, significance tests, or "
            "predictive-performance claims are made.",
            "",
            "## Provenance",
            "",
            f"- Canonical dataset SHA-256: "
            f"`{metadata['provenance']['canonical_dataset']['sha256']}`.",
            f"- Frozen centroid SHA-256: "
            f"`{metadata['provenance']['training_centroids']['sha256']}`.",
            f"- TEST assignment SHA-256: "
            f"`{metadata['provenance']['test_assignments']['sha256']}`.",
            "- TEST assignment integrity and all accepted input hashes passed "
            "before the canonical candles were parsed for outcomes.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run final held-out TEST evaluation under frozen D013."
    )
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args(argv)
    result = evaluate_final_test(args.output_directory)
    print(result["report"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
