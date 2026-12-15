from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from src.generate_bitstamp_windows import OUTPUT_PATH as MANIFEST_PATH
from src.generate_bitstamp_windows import PROJECT_ROOT


N_CLUSTERS = 8
RANDOM_SEED = 42
EXPECTED_WINDOWS = 31_513
DEFAULT_ASSIGNMENTS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "kmeans_k8" / "assignments.csv"
)
DEFAULT_EXPERIMENT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "kmeans_k8" / "experiment.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "task_4_temporal_robustness"
)
ANNUAL_DISTRIBUTION_FILENAME = "annual_distribution.csv"
CLUSTER_CONCENTRATION_FILENAME = "cluster_concentration.csv"
REPORT_FILENAME = "temporal_robustness.json"
MARKDOWN_REPORT_FILENAME = "report.md"


class TemporalRobustnessError(ValueError):
    """Raised when accepted clustering inputs fail provenance validation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_project_path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def jensen_shannon_distance(
    first: Sequence[int | float],
    second: Sequence[int | float],
) -> float:
    """Return base-2 Jensen-Shannon distance for two nonempty distributions."""
    if len(first) == 0 or len(first) != len(second):
        raise ValueError("distributions must have the same nonzero length")

    first_values = [float(value) for value in first]
    second_values = [float(value) for value in second]
    if any(
        not math.isfinite(value) or value < 0
        for value in (*first_values, *second_values)
    ):
        raise ValueError("distribution values must be finite and non-negative")

    first_total = math.fsum(first_values)
    second_total = math.fsum(second_values)
    if first_total <= 0 or second_total <= 0:
        raise ValueError("each distribution must have a positive total")

    first_probabilities = [value / first_total for value in first_values]
    second_probabilities = [value / second_total for value in second_values]
    midpoint = [
        (left + right) / 2
        for left, right in zip(first_probabilities, second_probabilities)
    ]

    divergence = math.fsum(
        0.5 * probability * math.log2(probability / mean)
        for probabilities in (first_probabilities, second_probabilities)
        for probability, mean in zip(probabilities, midpoint)
        if probability > 0
    )
    return math.sqrt(max(0.0, divergence))


def _read_experiment(path: Path, assignments_path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as experiment_file:
            experiment = json.load(experiment_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise TemporalRobustnessError(
            f"Cannot read accepted experiment report: {path}"
        ) from exc

    if not isinstance(experiment, dict):
        raise TemporalRobustnessError("Accepted experiment report must be an object")
    settings = experiment.get("settings")
    inputs = experiment.get("input")
    if (
        experiment.get("experiment") != "normalized_ohlc_kmeans_baseline"
        or not isinstance(settings, dict)
        or settings.get("n_clusters") != N_CLUSTERS
        or settings.get("random_state") != RANDOM_SEED
        or not isinstance(inputs, dict)
        or experiment.get("assignments_path") != assignments_path.name
        or assignments_path.resolve().parent != path.resolve().parent
    ):
        raise TemporalRobustnessError(
            "Experiment report does not describe the accepted seed-42 K=8 run"
        )
    if inputs.get("windows_processed") != EXPECTED_WINDOWS:
        raise TemporalRobustnessError(
            f"Accepted experiment must contain {EXPECTED_WINDOWS} windows"
        )

    return experiment


def _read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    required = {
        "window_id",
        "source_dataset_path",
        "source_dataset_sha256",
        "source_start_row",
        "source_end_row_exclusive",
        "start_timestamp_open",
    }
    expected: dict[str, dict[str, Any]] = {}
    try:
        with path.open(newline="", encoding="utf-8-sig") as manifest_file:
            reader = csv.DictReader(manifest_file, strict=True)
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise TemporalRobustnessError(
                    "Window manifest is missing required provenance columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                if not window_id or window_id in expected:
                    raise TemporalRobustnessError(
                        f"Invalid or duplicate manifest window_id at row {row_number}"
                    )
                try:
                    start_row = int(row["source_start_row"])
                    end_row = int(row["source_end_row_exclusive"])
                    timestamp = int(row["start_timestamp_open"])
                    year = datetime.fromtimestamp(
                        timestamp,
                        tz=timezone.utc,
                    ).year
                except (KeyError, TypeError, ValueError, OverflowError, OSError) as exc:
                    raise TemporalRobustnessError(
                        f"Invalid provenance in manifest row {row_number}"
                    ) from exc
                if (
                    start_row < 0
                    or end_row <= start_row
                    or not row.get("source_dataset_path")
                    or not row.get("source_dataset_sha256")
                ):
                    raise TemporalRobustnessError(
                        f"Invalid provenance in manifest row {row_number}"
                    )
                expected[window_id] = {
                    "source_dataset_path": row["source_dataset_path"],
                    "source_dataset_sha256": row["source_dataset_sha256"],
                    "source_start_row": start_row,
                    "source_end_row_exclusive": end_row,
                    "year": year,
                }
    except csv.Error as exc:
        raise TemporalRobustnessError(f"Malformed window manifest: {path}") from exc

    if len(expected) != EXPECTED_WINDOWS:
        raise TemporalRobustnessError(
            f"Expected {EXPECTED_WINDOWS} manifest windows, found {len(expected)}"
        )
    return expected


def _read_assignments(
    path: Path,
    expected: dict[str, dict[str, Any]],
    expected_source_path: str,
    expected_source_hash: str,
) -> tuple[dict[int, list[int]], Counter[int]]:
    required = {
        "window_id",
        "cluster",
        "source_dataset_path",
        "source_dataset_sha256",
        "source_start_row",
        "source_end_row_exclusive",
    }
    annual_counts: dict[int, list[int]] = {}
    cluster_totals: Counter[int] = Counter()
    seen: set[str] = set()
    try:
        with path.open(newline="", encoding="utf-8-sig") as assignments_file:
            reader = csv.DictReader(assignments_file, strict=True)
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise TemporalRobustnessError(
                    "Accepted assignments are missing required provenance columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                if not window_id or window_id in seen:
                    raise TemporalRobustnessError(
                        f"Invalid or duplicate assignment window_id at row {row_number}"
                    )
                manifest_row = expected.get(window_id)
                if manifest_row is None:
                    raise TemporalRobustnessError(
                        f"Assignment window is absent from manifest: {window_id}"
                    )
                try:
                    cluster = int(row["cluster"])
                    start_row = int(row["source_start_row"])
                    end_row = int(row["source_end_row_exclusive"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise TemporalRobustnessError(
                        f"Invalid assignment at row {row_number}"
                    ) from exc
                if not 0 <= cluster < N_CLUSTERS:
                    raise TemporalRobustnessError(
                        f"Invalid cluster ID at assignment row {row_number}"
                    )
                actual_provenance = (
                    row.get("source_dataset_path"),
                    row.get("source_dataset_sha256"),
                    start_row,
                    end_row,
                )
                expected_provenance = (
                    manifest_row["source_dataset_path"],
                    manifest_row["source_dataset_sha256"],
                    manifest_row["source_start_row"],
                    manifest_row["source_end_row_exclusive"],
                )
                if actual_provenance != expected_provenance or (
                    actual_provenance[0] != expected_source_path
                    or actual_provenance[1] != expected_source_hash
                ):
                    raise TemporalRobustnessError(
                        f"Assignment provenance does not match manifest for "
                        f"window_id {window_id}"
                    )

                seen.add(window_id)
                year = manifest_row["year"]
                year_counts = annual_counts.setdefault(year, [0] * N_CLUSTERS)
                year_counts[cluster] += 1
                cluster_totals[cluster] += 1
    except csv.Error as exc:
        raise TemporalRobustnessError(f"Malformed assignments file: {path}") from exc

    missing = expected.keys() - seen
    if missing:
        raise TemporalRobustnessError(
            f"Accepted assignments are missing {len(missing)} manifest window(s)"
        )
    if len(seen) != EXPECTED_WINDOWS:
        raise TemporalRobustnessError(
            f"Expected {EXPECTED_WINDOWS} assignments, found {len(seen)}"
        )
    return annual_counts, cluster_totals


def _distribution(counts: Sequence[int]) -> list[float]:
    total = sum(counts)
    return [count / total * 100 for count in counts]


def _build_summary(
    annual_counts: dict[int, list[int]],
    cluster_totals: Counter[int],
) -> dict[str, Any]:
    years = sorted(annual_counts)
    overall_counts = [
        sum(annual_counts[year][cluster] for year in years)
        for cluster in range(N_CLUSTERS)
    ]
    overall_total = sum(overall_counts)
    annual_rows: list[dict[str, Any]] = []
    for year in years:
        counts = annual_counts[year]
        total = sum(counts)
        annual_rows.append(
            {
                "year": year,
                "total_windows": total,
                "cluster_counts": {
                    str(cluster): counts[cluster]
                    for cluster in range(N_CLUSTERS)
                },
                "cluster_percentages": {
                    str(cluster): counts[cluster] / total * 100
                    for cluster in range(N_CLUSTERS)
                },
                "distinct_clusters_represented": sum(
                    count > 0 for count in counts
                ),
            }
        )

    annual_vs_overall = [
        {
            "year": year,
            "jensen_shannon_distance": jensen_shannon_distance(
                annual_counts[year],
                overall_counts,
            ),
        }
        for year in years
    ]
    annual_vs_overall.sort(
        key=lambda item: (-item["jensen_shannon_distance"], item["year"])
    )

    annual_drift = []
    for previous_year, year in zip(years, years[1:]):
        annual_drift.append(
            {
                "from_year": previous_year,
                "to_year": year,
                "calendar_year_gap": year - previous_year,
                "jensen_shannon_distance": jensen_shannon_distance(
                    annual_counts[previous_year],
                    annual_counts[year],
                ),
            }
        )
    largest_drift = sorted(
        annual_drift,
        key=lambda item: (
            -item["jensen_shannon_distance"],
            item["from_year"],
            item["to_year"],
        ),
    )

    cluster_concentration = []
    for cluster in range(N_CLUSTERS):
        cluster_by_year = {
            year: annual_counts[year][cluster]
            for year in years
            if annual_counts[year][cluster] > 0
        }
        ranked_years = sorted(
            cluster_by_year.items(),
            key=lambda item: (-item[1], item[0]),
        )
        total = cluster_totals[cluster]
        if total != sum(cluster_by_year.values()):
            raise TemporalRobustnessError(
                f"Cluster {cluster} total is inconsistent across years"
            )
        cluster_concentration.append(
            {
                "cluster": cluster,
                "total_windows": total,
                "years_represented": len(cluster_by_year),
                "dominant_year": ranked_years[0][0] if ranked_years else None,
                "dominant_year_windows": ranked_years[0][1] if ranked_years else 0,
                "dominant_year_percentage": (
                    ranked_years[0][1] / total * 100 if total else 0.0
                ),
                "top_three_years": [
                    {"year": year, "windows": count}
                    for year, count in ranked_years[:3]
                ],
                "top_three_years_windows": sum(
                    count for _, count in ranked_years[:3]
                ),
                "top_three_years_percentage": (
                    sum(count for _, count in ranked_years[:3]) / total * 100
                    if total
                    else 0.0
                ),
            }
        )

    return {
        "overall": {
            "total_windows": overall_total,
            "cluster_counts": {
                str(cluster): overall_counts[cluster]
                for cluster in range(N_CLUSTERS)
            },
            "cluster_percentages": {
                str(cluster): overall_counts[cluster] / overall_total * 100
                for cluster in range(N_CLUSTERS)
            },
        },
        "annual_distributions": annual_rows,
        "annual_vs_overall": annual_vs_overall,
        "annual_drift_between_observed_years": annual_drift,
        "cluster_concentration": cluster_concentration,
        "largest_differences": {
            "years_vs_overall": annual_vs_overall[:5],
            "observed_year_transitions": largest_drift[:5],
        },
    }


def _atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            output_file.write(contents)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _csv_contents(
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _markdown_report(report: dict[str, Any]) -> str:
    summary = report["results"]
    lines = [
        "# Task 4: Temporal Robustness Analysis",
        "",
        f"Accepted seed-42 K=8 assignments: **{summary['overall']['total_windows']:,} windows**.",
        "",
        "## Largest annual differences from the historical distribution",
        "",
        "| Year | Jensen-Shannon distance |",
        "| ---: | ---: |",
    ]
    lines.extend(
        f"| {item['year']} | {item['jensen_shannon_distance']:.6f} |"
        for item in summary["largest_differences"]["years_vs_overall"]
    )
    lines.extend(
        [
            "",
            "## Largest differences between observed-year distributions",
            "",
            "| From year | To year | Calendar-year gap | Jensen-Shannon distance |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    lines.extend(
        f"| {item['from_year']} | {item['to_year']} | "
        f"{item['calendar_year_gap']} | "
        f"{item['jensen_shannon_distance']:.6f} |"
        for item in summary["largest_differences"]["observed_year_transitions"]
    )
    concentrated = sorted(
        summary["cluster_concentration"],
        key=lambda item: (-item["dominant_year_percentage"], item["cluster"]),
    )
    lines.extend(
        [
            "",
            "## Most concentrated clusters by dominant-year share",
            "",
            "| Cluster | Dominant year | Windows in dominant year | Share of cluster | Top-three-year share |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    lines.extend(
        f"| {item['cluster']} | {item['dominant_year']} | "
        f"{item['dominant_year_windows']:,} | "
        f"{item['dominant_year_percentage']:.2f}% | "
        f"{item['top_three_years_percentage']:.2f}% |"
        for item in concentrated
    )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- These results describe calendar-year differences in assigned-window frequencies.",
            "- The distributions are not independent samples: stride-one windows overlap heavily.",
            "- Annual frequencies alone do not establish stability across independent market periods.",
            "- Early and terminal years may be incomplete.",
            "- Cluster frequencies do not establish predictive usefulness; no future outcomes or predictive labels were used.",
            "- Jensen-Shannon distances use base-2 logarithms and the square root of the divergence.",
            "- Transition distances compare adjacent observed years; any missing calendar years are identified by the year gap.",
            "",
        ]
    )
    return "\n".join(lines)


def analyze_temporal_robustness(
    assignments_path: Path = DEFAULT_ASSIGNMENTS_PATH,
    manifest_path: Path = MANIFEST_PATH,
    experiment_path: Path = DEFAULT_EXPERIMENT_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    """Summarize accepted seed-42 assignments by manifest start UTC year."""
    assignments_path = Path(assignments_path)
    manifest_path = Path(manifest_path)
    experiment_path = Path(experiment_path)
    output_directory = Path(output_directory)

    input_hashes_before = {
        "assignments": _sha256(assignments_path),
        "manifest": _sha256(manifest_path),
        "experiment": _sha256(experiment_path),
    }
    experiment = _read_experiment(experiment_path, assignments_path)
    inputs = experiment["input"]
    if _resolve_project_path(inputs.get("manifest_path", "")) != manifest_path.resolve():
        raise TemporalRobustnessError(
            "Manifest path does not match accepted experiment provenance"
        )
    if _sha256(manifest_path) != inputs.get("manifest_sha256"):
        raise TemporalRobustnessError(
            "Window manifest checksum does not match accepted experiment"
        )
    if _resolve_project_path(inputs.get("normalized_dataset_path", "")).is_file() is False:
        raise TemporalRobustnessError(
            "Accepted normalized-window dataset is missing"
        )
    normalized_path = _resolve_project_path(inputs["normalized_dataset_path"])
    if _sha256(normalized_path) != inputs.get("normalized_dataset_sha256"):
        raise TemporalRobustnessError(
            "Normalized-window dataset checksum does not match accepted experiment"
        )
    source_path_text = inputs.get("source_dataset_path")
    source_hash = inputs.get("source_dataset_sha256")
    if not isinstance(source_path_text, str) or not isinstance(source_hash, str):
        raise TemporalRobustnessError(
            "Accepted experiment is missing canonical source provenance"
        )
    source_path = _resolve_project_path(source_path_text)
    if not source_path.is_file() or _sha256(source_path) != source_hash:
        raise TemporalRobustnessError(
            "Canonical source dataset does not match accepted experiment provenance"
        )

    expected = _read_manifest(manifest_path)
    for window_id, row in expected.items():
        if (
            row["source_dataset_path"] != source_path_text
            or row["source_dataset_sha256"] != source_hash
        ):
            raise TemporalRobustnessError(
                f"Manifest source provenance is inconsistent at {window_id}"
            )

    annual_counts, cluster_totals = _read_assignments(
        assignments_path,
        expected,
        source_path_text,
        source_hash,
    )
    accepted_clusters = experiment.get("clusters")
    if not isinstance(accepted_clusters, list):
        raise TemporalRobustnessError(
            "Accepted experiment report is missing cluster totals"
        )
    accepted_totals = {
        int(item["cluster"]): int(item["window_count"])
        for item in accepted_clusters
        if isinstance(item, dict)
        and "cluster" in item
        and "window_count" in item
    }
    actual_totals = {
        cluster: cluster_totals[cluster] for cluster in range(N_CLUSTERS)
    }
    if accepted_totals != actual_totals:
        raise TemporalRobustnessError(
            "Assignment cluster totals do not match accepted experiment report"
        )

    results = _build_summary(annual_counts, cluster_totals)
    if results["overall"]["total_windows"] != EXPECTED_WINDOWS:
        raise TemporalRobustnessError(
            f"Annual counts do not sum to {EXPECTED_WINDOWS}"
        )
    input_hashes_after = {
        "assignments": _sha256(assignments_path),
        "manifest": _sha256(manifest_path),
        "experiment": _sha256(experiment_path),
    }
    if input_hashes_after != input_hashes_before:
        raise TemporalRobustnessError(
            "Accepted assignments, manifest, or experiment report changed during analysis"
        )

    report: dict[str, Any] = {
        "analysis": "task_4_temporal_robustness",
        "method": {
            "grouping": "UTC calendar year of manifest start_timestamp_open",
            "assignment_source": "accepted seed-42 K=8 assignments; no model retraining",
            "jensen_shannon_distance": (
                "square root of Jensen-Shannon divergence using base-2 logarithms"
            ),
            "annual_drift": (
                "distances between adjacent observed calendar years; gaps reported"
            ),
            "outcomes_or_predictive_labels_used": False,
        },
        "provenance": {
            "assignments_path": assignments_path.resolve().as_posix(),
            "assignments_sha256": input_hashes_before["assignments"],
            "experiment_path": experiment_path.resolve().as_posix(),
            "experiment_sha256": input_hashes_before["experiment"],
            "random_state": RANDOM_SEED,
            "n_clusters": N_CLUSTERS,
            "windows_processed": EXPECTED_WINDOWS,
            "manifest_path": manifest_path.resolve().as_posix(),
            "manifest_sha256": input_hashes_before["manifest"],
            "normalized_dataset_path": normalized_path.as_posix(),
            "normalized_dataset_sha256": inputs["normalized_dataset_sha256"],
            "source_dataset_path": source_path_text,
            "source_dataset_sha256": source_hash,
        },
        "limitations": [
            "Stride-one windows overlap heavily; annual counts are not independent samples.",
            "Early and terminal years may be incomplete.",
            "Calendar-year frequency differences do not establish stability across independent market periods.",
            "Cluster frequency stability does not establish predictive usefulness.",
            "No future outcomes or predictive labels were used.",
        ],
        "results": results,
    }

    annual_csv_rows = []
    for row in results["annual_distributions"]:
        csv_row: dict[str, Any] = {
            "year": row["year"],
            "total_windows": row["total_windows"],
            "distinct_clusters_represented": row["distinct_clusters_represented"],
        }
        for cluster in range(N_CLUSTERS):
            key = str(cluster)
            csv_row[f"cluster_{cluster}_count"] = row["cluster_counts"][key]
            csv_row[f"cluster_{cluster}_percentage"] = (
                f"{row['cluster_percentages'][key]:.10f}"
            )
        annual_csv_rows.append(csv_row)
    annual_fields = [
        "year",
        "total_windows",
        "distinct_clusters_represented",
        *[
            field
            for cluster in range(N_CLUSTERS)
            for field in (
                f"cluster_{cluster}_count",
                f"cluster_{cluster}_percentage",
            )
        ],
    ]
    concentration_fields = [
        "cluster",
        "total_windows",
        "years_represented",
        "dominant_year",
        "dominant_year_windows",
        "dominant_year_percentage",
        "top_three_years",
        "top_three_years_windows",
        "top_three_years_percentage",
    ]
    concentration_rows = []
    for row in results["cluster_concentration"]:
        concentration_rows.append(
            {
                **row,
                "dominant_year_percentage": (
                    f"{row['dominant_year_percentage']:.10f}"
                ),
                "top_three_years": ";".join(
                    f"{entry['year']}:{entry['windows']}"
                    for entry in row["top_three_years"]
                ),
                "top_three_years_percentage": (
                    f"{row['top_three_years_percentage']:.10f}"
                ),
            }
        )

    if output_directory.resolve() in {
        assignments_path.resolve().parent,
        manifest_path.resolve().parent,
        experiment_path.resolve().parent,
    }:
        raise TemporalRobustnessError(
            "Task 4 outputs must be kept in a separate directory"
        )
    output_directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        output_directory / ANNUAL_DISTRIBUTION_FILENAME,
        _csv_contents(annual_fields, annual_csv_rows),
    )
    _atomic_write(
        output_directory / CLUSTER_CONCENTRATION_FILENAME,
        _csv_contents(concentration_fields, concentration_rows),
    )
    _atomic_write(
        output_directory / REPORT_FILENAME,
        json.dumps(
            report,
            ensure_ascii=True,
            allow_nan=False,
            indent=2,
        )
        + "\n",
    )
    _atomic_write(
        output_directory / MARKDOWN_REPORT_FILENAME,
        _markdown_report(report),
    )
    report["output_directory"] = output_directory.resolve().as_posix()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze accepted seed-42 K=8 cluster frequencies by UTC year."
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=DEFAULT_ASSIGNMENTS_PATH,
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT_PATH)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        report = analyze_temporal_robustness(
            args.assignments,
            args.manifest,
            args.experiment,
            args.output_directory,
        )
    except (OSError, TemporalRobustnessError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    results = report["results"]
    print(f"WINDOWS ANALYZED: {results['overall']['total_windows']}")
    print(f"YEARS ANALYZED: {len(results['annual_distributions'])}")
    print(f"OUTPUT DIRECTORY: {report['output_directory']}")
    print(f"REPORT: {report['output_directory']}/{REPORT_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
