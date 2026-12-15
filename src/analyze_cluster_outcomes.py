from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.cluster_normalized_windows import _atomic_write
from src.generate_bitstamp_windows import (
    FOUR_HOURS_SECONDS,
    INPUT_PATH as CANONICAL_DATASET_PATH,
    OUTPUT_PATH as MANIFEST_PATH,
    PROJECT_ROOT,
)
from src.analyze_temporal_robustness import (
    DEFAULT_ASSIGNMENTS_PATH,
    DEFAULT_EXPERIMENT_PATH,
    N_CLUSTERS,
    RANDOM_SEED,
)


EXPECTED_WINDOWS = 31_513
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "cluster_outcomes"
)
HORIZONS = (1, 3, 6)
OUTCOMES_FILENAME = "window_outcomes.csv"
SUMMARY_FILENAME = "cluster_horizon_summary.csv"
REPORT_FILENAME = "cluster_outcomes.json"
_CANONICAL_COLUMNS = {"timestamp_open", "timestamp_close", "close"}
_MANIFEST_COLUMNS = {
    "window_id",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
    "window_size",
    "start_timestamp_open",
    "last_timestamp_open",
    "end_timestamp_close",
}
_ASSIGNMENT_COLUMNS = {
    "window_id",
    "cluster",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
}
_EXCLUSION_REASONS = ("end_of_dataset", "missing_h4_interval")


class ClusterOutcomeError(ValueError):
    """Raised when accepted clustering inputs fail provenance validation."""


@dataclass(frozen=True)
class Candle:
    timestamp_open: int
    close: float


@dataclass(frozen=True)
class WindowAssignment:
    window_id: str
    cluster: int
    source_start_row: int
    source_end_row_exclusive: int
    source_dataset_path: str
    source_dataset_sha256: str
    start_timestamp_open: int
    last_timestamp_open: int
    end_timestamp_close: int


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


def _read_experiment(
    path: Path,
    assignments_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as experiment_file:
            experiment = json.load(experiment_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ClusterOutcomeError(
            f"Cannot read accepted experiment report: {path}"
        ) from exc

    if not isinstance(experiment, dict):
        raise ClusterOutcomeError("Accepted experiment report must be an object")
    settings = experiment.get("settings")
    inputs = experiment.get("input")
    if (
        experiment.get("experiment") != "normalized_ohlc_kmeans_baseline"
        or not isinstance(settings, dict)
        or settings.get("n_clusters") != N_CLUSTERS
        or settings.get("random_state") != RANDOM_SEED
        or experiment.get("assignments_path") != assignments_path.name
        or assignments_path.resolve().parent != path.resolve().parent
        or not isinstance(inputs, dict)
        or inputs.get("windows_processed") != EXPECTED_WINDOWS
        or not isinstance(inputs.get("manifest_path"), str)
        or _resolve_project_path(inputs.get("manifest_path", ""))
        != manifest_path.resolve()
    ):
        raise ClusterOutcomeError(
            "Experiment report does not describe the accepted seed-42 K=8 run"
        )
    if inputs.get("manifest_sha256") != _sha256(manifest_path):
        raise ClusterOutcomeError(
            "Window manifest checksum does not match accepted experiment"
        )
    return experiment


def _read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    expected: dict[str, dict[str, Any]] = {}
    try:
        with path.open(newline="", encoding="utf-8-sig") as manifest_file:
            reader = csv.DictReader(manifest_file, strict=True)
            if (
                reader.fieldnames is None
                or not _MANIFEST_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ClusterOutcomeError(
                    "Window manifest is missing required provenance columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                if not window_id or window_id in expected:
                    raise ClusterOutcomeError(
                        f"Invalid or duplicate manifest window_id at row {row_number}"
                    )
                try:
                    start_row = int(row["source_start_row"])
                    end_row = int(row["source_end_row_exclusive"])
                    window_size = int(row["window_size"])
                    start_timestamp = int(row["start_timestamp_open"])
                    last_timestamp = int(row["last_timestamp_open"])
                    end_timestamp = int(row["end_timestamp_close"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ClusterOutcomeError(
                        f"Invalid manifest provenance at row {row_number}"
                    ) from exc
                if (
                    start_row < 0
                    or end_row - start_row != window_size
                    or window_size != 60
                    or end_timestamp != last_timestamp + FOUR_HOURS_SECONDS
                    or not row.get("source_dataset_path")
                    or not row.get("source_dataset_sha256")
                ):
                    raise ClusterOutcomeError(
                        f"Invalid manifest provenance at row {row_number}"
                    )
                expected[window_id] = {
                    "source_dataset_path": row["source_dataset_path"],
                    "source_dataset_sha256": row["source_dataset_sha256"],
                    "source_start_row": start_row,
                    "source_end_row_exclusive": end_row,
                    "start_timestamp_open": start_timestamp,
                    "last_timestamp_open": last_timestamp,
                    "end_timestamp_close": end_timestamp,
                }
    except csv.Error as exc:
        raise ClusterOutcomeError(f"Malformed window manifest: {path}") from exc

    if len(expected) != EXPECTED_WINDOWS:
        raise ClusterOutcomeError(
            f"Expected {EXPECTED_WINDOWS} manifest windows, found {len(expected)}"
        )
    return expected


def _read_assignments(
    path: Path,
    expected: dict[str, dict[str, Any]],
    expected_source_path: str,
    expected_source_hash: str,
) -> list[WindowAssignment]:
    assignments: list[WindowAssignment] = []
    seen: set[str] = set()
    try:
        with path.open(newline="", encoding="utf-8-sig") as assignments_file:
            reader = csv.DictReader(assignments_file, strict=True)
            if (
                reader.fieldnames is None
                or not _ASSIGNMENT_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ClusterOutcomeError(
                    "Accepted assignments are missing provenance columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                manifest_row = expected.get(window_id or "")
                if not window_id or window_id in seen or manifest_row is None:
                    raise ClusterOutcomeError(
                        f"Invalid or unknown assignment at row {row_number}"
                    )
                try:
                    cluster = int(row["cluster"])
                    start_row = int(row["source_start_row"])
                    end_row = int(row["source_end_row_exclusive"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ClusterOutcomeError(
                        f"Invalid assignment at row {row_number}"
                    ) from exc
                if not 0 <= cluster < N_CLUSTERS:
                    raise ClusterOutcomeError(
                        f"Invalid cluster ID at assignment row {row_number}"
                    )
                provenance = (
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
                if provenance != expected_provenance or (
                    provenance[0] != expected_source_path
                    or provenance[1] != expected_source_hash
                ):
                    raise ClusterOutcomeError(
                        f"Assignment provenance does not match manifest for {window_id}"
                    )

                seen.add(window_id)
                assignments.append(
                    WindowAssignment(
                        window_id=window_id,
                        cluster=cluster,
                        source_start_row=start_row,
                        source_end_row_exclusive=end_row,
                        source_dataset_path=expected_source_path,
                        source_dataset_sha256=expected_source_hash,
                        start_timestamp_open=manifest_row[
                            "start_timestamp_open"
                        ],
                        last_timestamp_open=manifest_row["last_timestamp_open"],
                        end_timestamp_close=manifest_row["end_timestamp_close"],
                    )
                )
    except csv.Error as exc:
        raise ClusterOutcomeError(f"Malformed assignments: {path}") from exc

    if len(seen) != len(expected):
        raise ClusterOutcomeError(
            f"Accepted assignments are missing {len(expected) - len(seen)} "
            "manifest window(s)"
        )
    return assignments


def _read_candles(path: Path) -> list[Candle]:
    candles: list[Candle] = []
    try:
        with path.open(newline="", encoding="utf-8") as canonical_file:
            reader = csv.DictReader(canonical_file, strict=True)
            if (
                reader.fieldnames is None
                or not _CANONICAL_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ClusterOutcomeError(
                    "Canonical dataset is missing required candle columns"
                )
            for row_number, row in enumerate(reader, start=2):
                try:
                    timestamp_open = int(row["timestamp_open"])
                    timestamp_close = int(row["timestamp_close"])
                    close = float(row["close"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ClusterOutcomeError(
                        f"Invalid canonical candle on CSV row {row_number}"
                    ) from exc
                if (
                    timestamp_close != timestamp_open + FOUR_HOURS_SECONDS
                    or not math.isfinite(close)
                    or close <= 0
                ):
                    raise ClusterOutcomeError(
                        f"Invalid canonical candle on CSV row {row_number}"
                    )
                candles.append(Candle(timestamp_open, close))
    except csv.Error as exc:
        raise ClusterOutcomeError(
            f"Malformed canonical dataset: {path}"
        ) from exc
    return candles


def _future_close(
    candles: list[Candle],
    assignment: WindowAssignment,
    horizon: int,
) -> tuple[float | None, str | None]:
    final_row = assignment.source_end_row_exclusive - 1
    if assignment.source_start_row < 0 or final_row >= len(candles):
        raise ClusterOutcomeError(
            f"Invalid source-row bounds for {assignment.window_id}"
        )
    if (
        candles[assignment.source_start_row].timestamp_open
        != assignment.start_timestamp_open
        or candles[final_row].timestamp_open != assignment.last_timestamp_open
    ):
        raise ClusterOutcomeError(
            f"Canonical timestamps do not match manifest for {assignment.window_id}"
        )

    target_row = final_row + horizon
    if target_row >= len(candles):
        return None, "end_of_dataset"
    if any(
        candles[row_index + 1].timestamp_open
        != candles[row_index].timestamp_open + FOUR_HOURS_SECONDS
        for row_index in range(final_row, target_row)
    ):
        return None, "missing_h4_interval"
    return candles[target_row].close, None


def _outcome_rows(
    assignments: list[WindowAssignment],
    candles: list[Candle],
) -> list[dict[str, Any]]:
    outcomes: list[dict[str, Any]] = []
    for assignment in assignments:
        final_row = assignment.source_end_row_exclusive - 1
        if final_row >= len(candles):
            raise ClusterOutcomeError(
                f"Invalid source-row bounds for {assignment.window_id}"
            )
        final_close = candles[final_row].close
        if (
            candles[assignment.source_start_row].timestamp_open
            != assignment.start_timestamp_open
            or candles[final_row].timestamp_open != assignment.last_timestamp_open
        ):
            raise ClusterOutcomeError(
                f"Canonical timestamps do not match manifest for "
                f"{assignment.window_id}"
            )

        outcome: dict[str, Any] = {
            "window_id": assignment.window_id,
            "cluster": assignment.cluster,
            "source_start_row": assignment.source_start_row,
            "source_end_row_exclusive": assignment.source_end_row_exclusive,
            "final_timestamp_open": assignment.last_timestamp_open,
            "final_close": final_close,
        }
        for horizon in HORIZONS:
            future_close, reason = _future_close(candles, assignment, horizon)
            outcome[f"return_{horizon}_candle"] = (
                None
                if future_close is None
                else (future_close / final_close) - 1
            )
            outcome[f"exclusion_reason_{horizon}_candle"] = reason
        outcomes.append(outcome)
    return outcomes


def _build_summary(
    outcomes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    summary: list[dict[str, Any]] = []
    exclusions: dict[str, dict[str, int]] = {}
    for horizon in HORIZONS:
        return_key = f"return_{horizon}_candle"
        reason_key = f"exclusion_reason_{horizon}_candle"
        label = f"{horizon}_candle"
        exclusions[label] = {
            reason: sum(row[reason_key] == reason for row in outcomes)
            for reason in _EXCLUSION_REASONS
        }
        for cluster in range(N_CLUSTERS):
            cluster_outcomes = [
                row for row in outcomes if row["cluster"] == cluster
            ]
            values = [
                row[return_key]
                for row in cluster_outcomes
                if row[return_key] is not None
            ]
            summary.append(
                {
                    "cluster": cluster,
                    "horizon_candles": horizon,
                    "valid_observations": len(values),
                    "excluded_end_of_dataset": sum(
                        row[reason_key] == "end_of_dataset"
                        for row in cluster_outcomes
                    ),
                    "excluded_missing_h4_interval": sum(
                        row[reason_key] == "missing_h4_interval"
                        for row in cluster_outcomes
                    ),
                    "mean_return": statistics.fmean(values) if values else None,
                    "median_return": statistics.median(values) if values else None,
                    "positive_return_percentage": (
                        sum(value > 0 for value in values) / len(values) * 100
                        if values
                        else None
                    ),
                    "population_standard_deviation": (
                        statistics.pstdev(values) if values else None
                    ),
                }
            )
    return summary, exclusions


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


def analyze_cluster_outcomes(
    assignments_path: Path = DEFAULT_ASSIGNMENTS_PATH,
    manifest_path: Path = MANIFEST_PATH,
    canonical_dataset_path: Path = CANONICAL_DATASET_PATH,
    experiment_path: Path = DEFAULT_EXPERIMENT_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    """Measure post-window H4 returns using accepted seed-42 assignments."""
    assignments_path = Path(assignments_path)
    manifest_path = Path(manifest_path)
    canonical_dataset_path = Path(canonical_dataset_path)
    experiment_path = Path(experiment_path)
    output_directory = Path(output_directory)
    output_files = {
        assignments_path.resolve(),
        manifest_path.resolve(),
        canonical_dataset_path.resolve(),
        experiment_path.resolve(),
    }
    if output_directory.resolve() in output_files or any(
        output_directory.resolve() == input_path.parent
        for input_path in output_files
    ):
        raise ClusterOutcomeError(
            "Outcome outputs must use a separate directory"
        )

    hashes_before = {
        "assignments": _sha256(assignments_path),
        "manifest": _sha256(manifest_path),
        "canonical_dataset": _sha256(canonical_dataset_path),
        "experiment": _sha256(experiment_path),
    }
    experiment = _read_experiment(
        experiment_path,
        assignments_path,
        manifest_path,
    )
    inputs = experiment["input"]
    expected = _read_manifest(manifest_path)
    source_path = inputs.get("source_dataset_path")
    source_hash = inputs.get("source_dataset_sha256")
    if (
        not isinstance(source_path, str)
        or not isinstance(source_hash, str)
        or _resolve_project_path(source_path) != canonical_dataset_path.resolve()
        or source_hash != hashes_before["canonical_dataset"]
    ):
        raise ClusterOutcomeError(
            "Canonical source does not match accepted experiment provenance"
        )
    for window_id, manifest_row in expected.items():
        if (
            manifest_row["source_dataset_path"] != source_path
            or manifest_row["source_dataset_sha256"] != source_hash
        ):
            raise ClusterOutcomeError(
                f"Manifest source provenance is inconsistent at {window_id}"
            )

    assignments = _read_assignments(
        assignments_path,
        expected,
        source_path,
        source_hash,
    )
    candles = _read_candles(canonical_dataset_path)
    outcomes = _outcome_rows(assignments, candles)
    summary, exclusions = _build_summary(outcomes)

    hashes_after = {
        "assignments": _sha256(assignments_path),
        "manifest": _sha256(manifest_path),
        "canonical_dataset": _sha256(canonical_dataset_path),
        "experiment": _sha256(experiment_path),
    }
    if hashes_after != hashes_before:
        raise ClusterOutcomeError("An input file changed during outcome analysis")

    report: dict[str, Any] = {
        "analysis": "descriptive_cluster_conditioned_post_window_returns",
        "method": {
            "horizons_candles": list(HORIZONS),
            "horizon_interval": "4 hours per candle",
            "return_formula": "(future_close / window_final_close) - 1",
            "standard_deviation": "population",
            "positive_return_definition": "return > 0",
            "missing_interval_policy": (
                "exclude when any adjacent H4 timestamp from the final "
                "window candle to the target is discontinuous"
            ),
        },
        "provenance": {
            "assignments_path": assignments_path.resolve().as_posix(),
            "assignments_sha256": hashes_before["assignments"],
            "experiment_path": experiment_path.resolve().as_posix(),
            "experiment_sha256": hashes_before["experiment"],
            "random_state": RANDOM_SEED,
            "n_clusters": N_CLUSTERS,
            "manifest_path": manifest_path.resolve().as_posix(),
            "manifest_sha256": hashes_before["manifest"],
            "canonical_dataset_path": canonical_dataset_path.resolve().as_posix(),
            "canonical_dataset_sha256": hashes_before["canonical_dataset"],
            "windows_processed": len(outcomes),
            "assignments_retrained": False,
            "future_candles_used_for_clustering": False,
            "future_candles_used_for_clustering_scope": (
                "Future outcome candles are not directly included as features "
                "in individual clustering windows."
            ),
            "clustering_fit_scope": "full_historical_dataset",
            "earlier_assignments_may_be_influenced_by_later_observations": True,
            "result_classification": "EXPLORATORY / IN-SAMPLE",
        },
        "observation_counts": {
            f"{horizon}_candle": {
                "total": len(outcomes),
                "valid": sum(
                    row[f"return_{horizon}_candle"] is not None
                    for row in outcomes
                ),
                "excluded": sum(
                    row[f"return_{horizon}_candle"] is None
                    for row in outcomes
                ),
                "excluded_by_reason": exclusions[f"{horizon}_candle"],
            }
            for horizon in HORIZONS
        },
        "cluster_summary": summary,
        "limitations": [
            "Future outcome candles are not directly included as features in "
            "individual clustering windows; however, K-Means centroids were "
            "fitted using the full historical dataset, so earlier cluster "
            "assignments may be influenced by later historical observations. "
            "Results are exploratory and in-sample. No claim is made that "
            "look-ahead influence is absent or that these results have "
            "predictive validity.",
            "Stride-one windows overlap heavily and observations are not independent.",
            "No statistical significance or predictive usefulness is claimed.",
            "This analysis does not define or recommend a trading strategy.",
        ],
    }

    outcome_fields = [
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
        "cluster",
        "horizon_candles",
        "valid_observations",
        "excluded_end_of_dataset",
        "excluded_missing_h4_interval",
        "mean_return",
        "median_return",
        "positive_return_percentage",
        "population_standard_deviation",
    ]
    _write_csv(
        output_directory / OUTCOMES_FILENAME,
        outcome_fields,
        outcomes,
    )
    _write_csv(
        output_directory / SUMMARY_FILENAME,
        summary_fields,
        summary,
    )
    _atomic_write(
        output_directory / REPORT_FILENAME,
        json.dumps(report, indent=2, allow_nan=False) + "\n",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Describe post-window BTC/USD H4 returns by accepted seed-42 "
            "K=8 cluster; this is exploratory, not predictive."
        )
    )
    parser.add_argument("--assignments", type=Path, default=DEFAULT_ASSIGNMENTS_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT_PATH)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        report = analyze_cluster_outcomes(
            args.assignments,
            args.manifest,
            args.canonical,
            args.experiment,
            args.output_directory,
        )
    except (OSError, ClusterOutcomeError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    for horizon, counts in report["observation_counts"].items():
        print(
            f"{horizon}: valid={counts['valid']} excluded={counts['excluded']} "
            f"reasons={json.dumps(counts['excluded_by_reason'], separators=(',', ':'))}"
        )
    print(f"SUMMARY: {args.output_directory / SUMMARY_FILENAME}")
    print(f"WINDOW OUTCOMES: {args.output_directory / OUTCOMES_FILENAME}")
    print(f"REPORT: {args.output_directory / REPORT_FILENAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
