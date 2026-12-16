from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.analyze_cluster_outcomes import (
    DEFAULT_OUTPUT_DIRECTORY as DEFAULT_OUTCOMES_DIRECTORY,
    HORIZONS,
    OUTCOMES_FILENAME,
    ClusterOutcomeError,
    _atomic_write,
    _read_assignments,
    _read_candles,
    _read_experiment,
    _read_manifest,
    _resolve_project_path,
    _sha256,
)
from src.analyze_temporal_robustness import (
    DEFAULT_ASSIGNMENTS_PATH,
    DEFAULT_EXPERIMENT_PATH,
    N_CLUSTERS,
    RANDOM_SEED,
)
from src.generate_bitstamp_windows import (
    INPUT_PATH as CANONICAL_DATASET_PATH,
    OUTPUT_PATH as MANIFEST_PATH,
    PROJECT_ROOT,
)


EXPECTED_WINDOWS = 31_513
WINDOW_SIZE = 60
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "cluster_robustness"
)
DEFAULT_OUTCOMES_PATH = DEFAULT_OUTCOMES_DIRECTORY / OUTCOMES_FILENAME
DEFAULT_OUTCOMES_REPORT_PATH = (
    DEFAULT_OUTCOMES_DIRECTORY / "cluster_outcomes.json"
)
ANNUAL_FILENAME = "annual_cluster_distribution.csv"
OUTLIER_FILENAME = "outlier_sensitivity_summary.csv"
NON_OVERLAPPING_FILENAME = "non_overlapping_outcome_summary.csv"
REPORT_FILENAME = "cluster_robustness.json"
MARKDOWN_REPORT_FILENAME = "report.md"


class ClusterRobustnessError(ValueError):
    """Raised when accepted Task 1 inputs fail provenance validation."""


def _percentile_type_7(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _trimmed_mean(values: Sequence[float], proportion: float = 0.05) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    trim_each_tail = math.floor(len(ordered) * proportion)
    retained = ordered[trim_each_tail : len(ordered) - trim_each_tail or None]
    return math.fsum(retained) / len(retained)


def _describe_returns(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {
            "valid_count": 0,
            "original_mean_return": None,
            "median_return": None,
            "trimmed_mean_5pct_return": None,
            "percentile_5_return": None,
            "percentile_95_return": None,
            "positive_return_percentage": None,
        }
    return {
        "valid_count": len(values),
        "original_mean_return": math.fsum(values) / len(values),
        "median_return": statistics.median(values),
        "trimmed_mean_5pct_return": _trimmed_mean(values),
        "percentile_5_return": _percentile_type_7(values, 0.05),
        "percentile_95_return": _percentile_type_7(values, 0.95),
        "positive_return_percentage": (
            sum(value > 0 for value in values) / len(values) * 100
        ),
    }


def _annual_distribution(
    outcomes: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    counts: dict[int, Counter[int]] = {}
    cluster_totals: Counter[int] = Counter()
    for row in outcomes:
        year = datetime.fromtimestamp(
            row["final_timestamp_open"],
            tz=timezone.utc,
        ).year
        cluster = row["cluster"]
        counts.setdefault(year, Counter())[cluster] += 1
        cluster_totals[cluster] += 1

    concentration: list[dict[str, Any]] = []
    for cluster in range(N_CLUSTERS):
        ranked_years = sorted(
            (
                (year, year_counts[cluster])
                for year, year_counts in counts.items()
                if year_counts[cluster] > 0
            ),
            key=lambda item: (-item[1], item[0]),
        )
        total = cluster_totals[cluster]
        dominant_year, dominant_count = (
            ranked_years[0] if ranked_years else (None, 0)
        )
        concentration.append(
            {
                "cluster": cluster,
                "cluster_window_count": total,
                "years_represented": len(ranked_years),
                "most_concentrated_year": dominant_year,
                "most_concentrated_year_window_count": dominant_count,
                "most_concentrated_year_percentage": (
                    dominant_count / total * 100 if total else None
                ),
            }
        )

    annual_rows: list[dict[str, Any]] = []
    for cluster in range(N_CLUSTERS):
        total = cluster_totals[cluster]
        concentration_row = concentration[cluster]
        for year in sorted(counts):
            year_count = counts[year][cluster]
            annual_rows.append(
                {
                    "cluster": cluster,
                    "year": year,
                    "window_count": year_count,
                    "cluster_window_count": total,
                    "percentage_of_cluster": (
                        year_count / total * 100 if total else None
                    ),
                    "most_concentrated_year": concentration_row[
                        "most_concentrated_year"
                    ],
                    "most_concentrated_year_percentage": concentration_row[
                        "most_concentrated_year_percentage"
                    ],
                }
            )
    return annual_rows, concentration


def _outcome_is_available(
    candle_timestamp_opens: Sequence[int],
    source_end_row_exclusive: int,
    horizon: int,
) -> bool:
    final_row = source_end_row_exclusive - 1
    target_row = final_row + horizon
    return target_row < len(candle_timestamp_opens) and all(
        candle_timestamp_opens[index + 1]
        == candle_timestamp_opens[index] + 14_400
        for index in range(final_row, target_row)
    )


def _select_non_overlapping(
    outcomes: Sequence[dict[str, Any]],
    horizon: int,
) -> list[dict[str, Any]]:
    ordered = sorted(
        outcomes,
        key=lambda row: (
            row["final_timestamp_open"],
            row["source_start_row"],
            row["window_id"],
        ),
    )
    selected: list[dict[str, Any]] = []
    previous_interval_end = -1
    for row in ordered:
        if row["source_start_row"] >= previous_interval_end:
            selected.append(row)
            previous_interval_end = row["source_end_row_exclusive"] + horizon
    return selected


def _outlier_summary(
    outcomes: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for cluster in range(N_CLUSTERS):
        cluster_rows = [row for row in outcomes if row["cluster"] == cluster]
        for horizon in HORIZONS:
            values = [
                row[f"return_{horizon}_candle"]
                for row in cluster_rows
                if row[f"return_{horizon}_candle"] is not None
            ]
            rows.append(
                {
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    **_describe_returns(values),
                }
            )
    return rows


def _non_overlapping_summary(
    outcomes: Sequence[dict[str, Any]],
    outlier_summary: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    original = {
        (row["cluster"], row["horizon_candles"]): row
        for row in outlier_summary
    }
    rows = []
    for cluster in range(N_CLUSTERS):
        cluster_rows = [row for row in outcomes if row["cluster"] == cluster]
        for horizon in HORIZONS:
            return_key = f"return_{horizon}_candle"
            valid_rows = [
                row for row in cluster_rows if row[return_key] is not None
            ]
            selected = _select_non_overlapping(valid_rows, horizon)
            values = [row[return_key] for row in selected]
            selected_stats = _describe_returns(values)
            baseline = original[(cluster, horizon)]
            rows.append(
                {
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    "original_valid_count": len(valid_rows),
                    "non_overlapping_count": len(selected),
                    "non_overlapping_mean_return": selected_stats[
                        "original_mean_return"
                    ],
                    "non_overlapping_median_return": selected_stats[
                        "median_return"
                    ],
                    "non_overlapping_positive_return_percentage": (
                        selected_stats["positive_return_percentage"]
                    ),
                    "mean_return_change": _difference(
                        selected_stats["original_mean_return"],
                        baseline["original_mean_return"],
                    ),
                    "median_return_change": _difference(
                        selected_stats["median_return"],
                        baseline["median_return"],
                    ),
                    "positive_return_percentage_point_change": _difference(
                        selected_stats["positive_return_percentage"],
                        baseline["positive_return_percentage"],
                    ),
                }
            )
    return rows


def _difference(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    return value - baseline


def _read_outcomes(
    path: Path,
    assignments: Sequence[Any],
    candles: Sequence[Any],
) -> list[dict[str, Any]]:
    assignment_by_id = {assignment.window_id: assignment for assignment in assignments}
    timestamps = [candle.timestamp_open for candle in candles]
    outcomes: list[dict[str, Any]] = []
    seen: set[str] = set()
    required = {
        "window_id",
        "cluster",
        "source_start_row",
        "source_end_row_exclusive",
        "final_timestamp_open",
        *(f"return_{horizon}_candle" for horizon in HORIZONS),
    }
    try:
        with path.open(newline="", encoding="utf-8-sig") as outcomes_file:
            reader = csv.DictReader(outcomes_file, strict=True)
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ClusterRobustnessError(
                    "Task 1 outcomes are missing required columns"
                )
            for row_number, raw in enumerate(reader, start=2):
                window_id = raw.get("window_id")
                assignment = assignment_by_id.get(window_id or "")
                if not window_id or window_id in seen or assignment is None:
                    raise ClusterRobustnessError(
                        f"Invalid or unknown Task 1 outcome at row {row_number}"
                    )
                try:
                    cluster = int(raw["cluster"])
                    start_row = int(raw["source_start_row"])
                    end_row = int(raw["source_end_row_exclusive"])
                    final_timestamp = int(raw["final_timestamp_open"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ClusterRobustnessError(
                        f"Invalid Task 1 outcome provenance at row {row_number}"
                    ) from exc
                if (
                    cluster != assignment.cluster
                    or start_row != assignment.source_start_row
                    or end_row != assignment.source_end_row_exclusive
                    or end_row - start_row != WINDOW_SIZE
                    or end_row > len(candles)
                    or final_timestamp != assignment.last_timestamp_open
                    or timestamps[end_row - 1] != final_timestamp
                ):
                    raise ClusterRobustnessError(
                        f"Task 1 outcome provenance does not match assignment "
                        f"for {window_id}"
                    )

                row: dict[str, Any] = {
                    "window_id": window_id,
                    "cluster": cluster,
                    "source_start_row": start_row,
                    "source_end_row_exclusive": end_row,
                    "final_timestamp_open": final_timestamp,
                }
                for horizon in HORIZONS:
                    key = f"return_{horizon}_candle"
                    raw_return = raw.get(key)
                    try:
                        value = None if raw_return in (None, "") else float(raw_return)
                    except (TypeError, ValueError) as exc:
                        raise ClusterRobustnessError(
                            f"Invalid {key} value at outcome row {row_number}"
                        ) from exc
                    available = _outcome_is_available(
                        timestamps,
                        end_row,
                        horizon,
                    )
                    if (value is not None) != available or (
                        value is not None and not math.isfinite(value)
                    ):
                        raise ClusterRobustnessError(
                            f"Task 1 outcome validity does not match canonical "
                            f"H4 continuity for {window_id} at {horizon} candles"
                        )
                    row[key] = value
                seen.add(window_id)
                outcomes.append(row)
    except csv.Error as exc:
        raise ClusterRobustnessError(
            f"Malformed Task 1 outcomes file: {path}"
        ) from exc

    if seen != assignment_by_id.keys():
        raise ClusterRobustnessError(
            f"Task 1 outcomes are missing {len(assignment_by_id.keys() - seen)} "
            "accepted assignment(s)"
        )
    if len(outcomes) != EXPECTED_WINDOWS:
        raise ClusterRobustnessError(
            f"Expected {EXPECTED_WINDOWS} Task 1 outcome rows, found {len(outcomes)}"
        )
    return outcomes


def _verify_task1_provenance(
    outcomes_report: Any,
    paths: dict[str, Path],
    hashes: dict[str, str],
) -> dict[str, Any]:
    provenance = (
        outcomes_report.get("provenance")
        if isinstance(outcomes_report, dict)
        else None
    )
    if (
        not isinstance(outcomes_report, dict)
        or outcomes_report.get("analysis")
        != "descriptive_cluster_conditioned_post_window_returns"
        or not isinstance(provenance, dict)
        or provenance.get("random_state") != RANDOM_SEED
        or provenance.get("n_clusters") != N_CLUSTERS
        or provenance.get("windows_processed") != EXPECTED_WINDOWS
        or provenance.get("assignments_retrained") is not False
        or provenance.get("clustering_fit_scope") != "full_historical_dataset"
    ):
        raise ClusterRobustnessError(
            "Task 1 report does not describe the accepted seed-42 K=8 outputs"
        )

    expected_provenance = {
        "assignments": ("assignments_path", "assignments_sha256"),
        "manifest": ("manifest_path", "manifest_sha256"),
        "canonical_dataset": ("canonical_dataset_path", "canonical_dataset_sha256"),
        "experiment": ("experiment_path", "experiment_sha256"),
    }
    for key, (path_field, hash_field) in expected_provenance.items():
        recorded_path = provenance.get(path_field)
        if (
            not isinstance(recorded_path, str)
            or _resolve_project_path(recorded_path) != paths[key].resolve()
            or provenance.get(hash_field) != hashes[key]
        ):
            raise ClusterRobustnessError(
                f"Task 1 report provenance does not match {key.replace('_', ' ')}"
            )
    return provenance


def _csv_contents(
    fieldnames: list[str],
    rows: Sequence[dict[str, Any]],
) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _markdown_report(report: dict[str, Any]) -> str:
    results = report["results"]
    lines = [
        "# Week 4 Task 2: Cluster Robustness Analysis",
        "",
        f"Accepted seed-42 K=8 observations: **{report['provenance']['windows_processed']:,} windows**.",
        "",
        "## Historical concentration",
        "",
        "| Cluster | Windows | Most concentrated year | Share of cluster |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for row in sorted(
        results["annual_concentration"],
        key=lambda item: (
            item["most_concentrated_year_percentage"] is None,
            -(item["most_concentrated_year_percentage"] or 0.0),
            item["cluster"],
        ),
    ):
        share = row["most_concentrated_year_percentage"]
        lines.append(
            f"| {row['cluster']} | {row['cluster_window_count']:,} | "
            f"{row['most_concentrated_year'] if share is not None else 'N/A'} | "
            f"{share:.2f}% |" if share is not None else
            f"| {row['cluster']} | 0 | N/A | N/A |"
        )

    lines.extend(
        [
            "",
            "## Outlier sensitivity",
            "",
            "The 5% trimmed mean sorts valid returns and removes "
            "`floor(0.05 * n)` observations from each tail; it does not "
            "interpolate trimming cutoffs. Percentiles use linear Type 7 "
            "interpolation at `(n - 1) * p`.",
            "",
            "| Cluster | Horizon | Valid | Mean | Median | Trimmed mean | P05 | P95 | Positive |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results["outlier_sensitivity"]:
        values = (
            row["original_mean_return"],
            row["median_return"],
            row["trimmed_mean_5pct_return"],
            row["percentile_5_return"],
            row["percentile_95_return"],
            row["positive_return_percentage"],
        )
        formatted = ["N/A" if value is None else f"{value:.6f}" for value in values]
        lines.append(
            f"| {row['cluster']} | {row['horizon_candles']} | "
            f"{row['valid_count']:,} | " + " | ".join(formatted) + " |"
        )

    lines.extend(
        [
            "",
            "## Non-overlapping sensitivity",
            "",
            "Observations are sorted by final-candle timestamp and greedily "
            "retained when their half-open canonical row intervals "
            "`[source_start_row, source_end_row_exclusive + horizon)` do not "
            "overlap the previously retained interval. Selection is performed "
            "independently within each cluster and horizon. Selected "
            "observations from different clusters may overlap chronologically; "
            "therefore, counts summed across clusters are not globally "
            "non-overlapping or independent. This deterministic selection "
            "depends on chronological ordering and is only a descriptive "
            "sensitivity check.",
            "",
            "| Cluster | Horizon | Original valid | Non-overlap | Mean change | Median change | Positive-rate change (pp) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in results["non_overlapping_summary"]:
        changes = (
            row["mean_return_change"],
            row["median_return_change"],
            row["positive_return_percentage_point_change"],
        )
        formatted = ["N/A" if value is None else f"{value:.6f}" for value in changes]
        lines.append(
            f"| {row['cluster']} | {row['horizon_candles']} | "
            f"{row['original_valid_count']:,} | "
            f"{row['non_overlapping_count']:,} | " + " | ".join(formatted) + " |"
        )

    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    lines.append("")
    return "\n".join(lines)


def analyze_cluster_robustness(
    assignments_path: Path = DEFAULT_ASSIGNMENTS_PATH,
    manifest_path: Path = MANIFEST_PATH,
    canonical_dataset_path: Path = CANONICAL_DATASET_PATH,
    experiment_path: Path = DEFAULT_EXPERIMENT_PATH,
    outcomes_path: Path = DEFAULT_OUTCOMES_PATH,
    outcomes_report_path: Path = DEFAULT_OUTCOMES_REPORT_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    """Describe cluster return robustness using accepted Task 1 outputs only."""
    paths = {
        "assignments": Path(assignments_path),
        "manifest": Path(manifest_path),
        "canonical_dataset": Path(canonical_dataset_path),
        "experiment": Path(experiment_path),
        "outcomes": Path(outcomes_path),
        "outcomes_report": Path(outcomes_report_path),
    }
    output_directory = Path(output_directory)
    resolved_output = output_directory.resolve()
    if any(
        resolved_output == path.resolve() or resolved_output == path.resolve().parent
        for path in paths.values()
    ):
        raise ClusterRobustnessError("Robustness outputs must use a separate directory")

    hashes_before = {key: _sha256(path) for key, path in paths.items()}
    experiment = _read_experiment(
        paths["experiment"],
        paths["assignments"],
        paths["manifest"],
    )
    experiment_input = experiment["input"]
    source_path = experiment_input.get("source_dataset_path")
    source_hash = experiment_input.get("source_dataset_sha256")
    if (
        not isinstance(source_path, str)
        or not isinstance(source_hash, str)
        or _resolve_project_path(source_path) != paths["canonical_dataset"].resolve()
        or source_hash != hashes_before["canonical_dataset"]
    ):
        raise ClusterRobustnessError(
            "Canonical source does not match accepted experiment provenance"
        )
    manifest_rows = _read_manifest(paths["manifest"])
    assignments = _read_assignments(
        paths["assignments"],
        manifest_rows,
        source_path,
        source_hash,
    )
    candles = _read_candles(paths["canonical_dataset"])

    try:
        outcomes_report = json.loads(
            paths["outcomes_report"].read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ClusterRobustnessError(
            f"Cannot read accepted Task 1 outcomes report: "
            f"{paths['outcomes_report']}"
        ) from exc
    _verify_task1_provenance(outcomes_report, paths, hashes_before)
    outcomes = _read_outcomes(paths["outcomes"], assignments, candles)

    annual_rows, concentration = _annual_distribution(outcomes)
    outlier_rows = _outlier_summary(outcomes)
    non_overlapping_rows = _non_overlapping_summary(outcomes, outlier_rows)

    hashes_after = {key: _sha256(path) for key, path in paths.items()}
    if hashes_after != hashes_before:
        raise ClusterRobustnessError("An input file changed during robustness analysis")

    report: dict[str, Any] = {
        "analysis": "week_4_task_2_cluster_robustness",
        "method": {
            "annual_grouping": (
                "UTC calendar year of the final window candle "
                "(final_timestamp_open)"
            ),
            "outcome_source": (
                "accepted Task 1 window_outcomes.csv; original return values "
                "are read only and never rewritten"
            ),
            "trimmed_mean": (
                "Sort n valid returns; remove floor(0.05*n) values from each "
                "tail, then take the arithmetic mean of the retained values."
            ),
            "percentiles": (
                "Linear Type 7 interpolation: position=(n-1)*p in sorted values."
            ),
            "positive_return_definition": "return > 0",
            "non_overlapping_intervals": (
                "For horizon h, use half-open canonical row interval "
                "[source_start_row, source_end_row_exclusive+h), including "
                "the full 60-candle input and all h future outcome candles."
            ),
            "non_overlapping_selection": (
                "Sort chronologically by final candle timestamp, then "
                "source row and window ID; greedily retain when the next "
                "interval starts at or after the last retained interval ends. "
                "Apply this selection independently within each cluster and "
                "horizon; selections from different clusters may overlap "
                "chronologically, so counts summed across clusters are not "
                "globally non-overlapping or independent."
            ),
            "h4_continuity": (
                "Reuse Task 1 valid outcomes only and verify each outcome's "
                "horizon against canonical H4 timestamps."
            ),
        },
        "provenance": {
            "assignments_path": paths["assignments"].resolve().as_posix(),
            "assignments_sha256": hashes_before["assignments"],
            "manifest_path": paths["manifest"].resolve().as_posix(),
            "manifest_sha256": hashes_before["manifest"],
            "canonical_dataset_path": paths["canonical_dataset"].resolve().as_posix(),
            "canonical_dataset_sha256": hashes_before["canonical_dataset"],
            "experiment_path": paths["experiment"].resolve().as_posix(),
            "experiment_sha256": hashes_before["experiment"],
            "task_1_outcomes_path": paths["outcomes"].resolve().as_posix(),
            "task_1_outcomes_sha256": hashes_before["outcomes"],
            "task_1_report_path": paths["outcomes_report"].resolve().as_posix(),
            "task_1_report_sha256": hashes_before["outcomes_report"],
            "random_state": RANDOM_SEED,
            "n_clusters": N_CLUSTERS,
            "windows_processed": len(outcomes),
            "assignments_retrained": False,
            "result_classification": "EXPLORATORY / IN-SAMPLE",
        },
        "results": {
            "annual_cluster_distribution": annual_rows,
            "annual_concentration": concentration,
            "outlier_sensitivity": outlier_rows,
            "non_overlapping_summary": non_overlapping_rows,
        },
        "limitations": [
            "Existing clusters were fitted globally; early assignments may be influenced by later historical observations.",
            "Results remain exploratory and in-sample; no out-of-sample predictive claims are made.",
            "Overlapping windows and outlier-sensitive returns can dominate original descriptive summaries.",
            "Non-overlapping subsets may be small.",
            "Selections are independent only within each cluster and horizon; selected observations from different clusters may overlap chronologically, so summed counts across clusters are not globally non-overlapping or independent.",
            "Chronological greedy selection depends on ordering and may introduce selection effects; it is only a descriptive sensitivity check.",
            "No statistical significance is calculated.",
            "No trading strategies or recommendations are introduced.",
        ],
    }

    _atomic_write(
        output_directory / ANNUAL_FILENAME,
        _csv_contents(
            [
                "cluster",
                "year",
                "window_count",
                "cluster_window_count",
                "percentage_of_cluster",
                "most_concentrated_year",
                "most_concentrated_year_percentage",
            ],
            annual_rows,
        ),
    )
    _atomic_write(
        output_directory / OUTLIER_FILENAME,
        _csv_contents(
            [
                "cluster",
                "horizon_candles",
                "valid_count",
                "original_mean_return",
                "median_return",
                "trimmed_mean_5pct_return",
                "percentile_5_return",
                "percentile_95_return",
                "positive_return_percentage",
            ],
            outlier_rows,
        ),
    )
    _atomic_write(
        output_directory / NON_OVERLAPPING_FILENAME,
        _csv_contents(
            [
                "cluster",
                "horizon_candles",
                "original_valid_count",
                "non_overlapping_count",
                "non_overlapping_mean_return",
                "non_overlapping_median_return",
                "non_overlapping_positive_return_percentage",
                "mean_return_change",
                "median_return_change",
                "positive_return_percentage_point_change",
            ],
            non_overlapping_rows,
        ),
    )
    _atomic_write(
        output_directory / REPORT_FILENAME,
        json.dumps(report, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(output_directory / MARKDOWN_REPORT_FILENAME, _markdown_report(report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run descriptive robustness checks on accepted Task 1 cluster "
            "outcomes; no model is retrained."
        )
    )
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT_PATH)
    parser.add_argument("--outcomes", type=Path, default=DEFAULT_OUTCOMES_PATH)
    parser.add_argument(
        "--outcomes-report",
        type=Path,
        default=DEFAULT_OUTCOMES_REPORT_PATH,
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        report = analyze_cluster_robustness(
            args.assignments,
            args.manifest,
            args.canonical,
            args.experiment,
            args.outcomes,
            args.outcomes_report,
            args.output_directory,
        )
    except (OSError, ClusterOutcomeError, ClusterRobustnessError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(
        f"Processed {report['provenance']['windows_processed']:,} accepted "
        f"Task 1 outcomes without retraining."
    )
    print(f"REPORT: {args.output_directory / REPORT_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
