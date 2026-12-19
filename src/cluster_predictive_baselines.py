from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.analyze_chronological_outcomes import (
    CANONICAL_DATASET_PATH,
    DEFAULT_SPLIT_BOUNDARIES_PATH,
    DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
    Assignment,
    _sha256,
)
from src.cluster_normalized_windows import KMEANS_SETTINGS, _atomic_write
from src.generate_bitstamp_windows import PROJECT_ROOT
from src.naive_baselines import (
    DEFAULT_FOLD_MANIFEST,
    DEFAULT_OUTPUT_DIRECTORY as BASELINE_DIRECTORY,
    METADATA_FILENAME as BASELINE_METADATA,
    PREDICTIONS_FILENAME as BASELINE_PREDICTIONS,
    BaselineError,
    _load_manifest,
    _probability_metrics,
    _return_metrics,
    _training_statistics,
    _validate_manifest,
)
from src.normalize_bitstamp_windows import NORMALIZED_FIELDS, OHLC_FIELDS, normalize_window
from src.walk_forward import Fold, WalkForwardError, load_inputs


DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "walk_forward_2a_3"
MIN_CLUSTER_LABELS = 30
N_CLUSTERS = 8
PREDICTIONS_FILENAME = "cluster_predictions.csv"
METRICS_FILENAME = "cluster_metrics.json"
METADATA_FILENAME = "cluster_metadata.json"
REPORT_FILENAME = "cluster_report.md"


class ClusterBaselineError(ValueError):
    """Raised when clustering inputs or results violate the evaluation contract."""


def _features(
    canonical_path: Path, windows: list[Assignment]
) -> tuple[dict[str, np.ndarray], str]:
    """Read only source rows through the last selected feature window."""
    if not windows:
        raise ClusterBaselineError("No feature windows selected")
    needed_rows = {
        row for window in windows
        for row in range(window.source_start_row, window.source_end_row_exclusive)
    }
    last_end = max(window.source_end_row_exclusive for window in windows)
    candles: dict[int, dict[str, str]] = {}
    with canonical_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames is None or not set(OHLC_FIELDS).issubset(reader.fieldnames):
            raise ClusterBaselineError("Canonical dataset is missing OHLC feature columns")
        for index, row in enumerate(islice(reader, last_end)):
            if index in needed_rows:
                candles[index] = {field: row[field] for field in OHLC_FIELDS}
    if len(candles) != len(needed_rows):
        raise ClusterBaselineError("Canonical dataset is missing selected feature rows")

    features: dict[str, np.ndarray] = {}
    digest = hashlib.sha256()
    for window in windows:
        try:
            normalized = normalize_window([
                candles[row]
                for row in range(window.source_start_row, window.source_end_row_exclusive)
            ])
            vector = np.array(
                [[candle[field] for field in NORMALIZED_FIELDS] for candle in normalized],
                dtype=np.float64,
            ).reshape(-1)
        except (KeyError, ValueError, TypeError) as exc:
            raise ClusterBaselineError(f"Invalid features for {window.window_id}") from exc
        if vector.shape != (240,) or not np.isfinite(vector).all():
            raise ClusterBaselineError(f"Invalid 240D features for {window.window_id}")
        if window.window_id in features:
            raise ClusterBaselineError("Duplicate selected feature window ID")
        features[window.window_id] = vector
        digest.update((window.window_id + "\n").encode("utf-8"))
        digest.update(vector.astype("<f8", copy=False).tobytes())
    return features, digest.hexdigest()


def _cluster_statistics(
    fold: Fold, training_assignments: dict[str, int]
) -> list[dict[str, Any]]:
    grouped: list[list[float]] = [[] for _ in range(N_CLUSTERS)]
    for sample in fold.training:
        cluster = training_assignments.get(sample.window_id)
        if cluster is None or not 0 <= cluster < N_CLUSTERS:
            raise ClusterBaselineError("Missing or invalid training assignment")
        if sample.target_row >= fold.cutoff:
            raise ClusterBaselineError("Training label is not available at cutoff")
        grouped[cluster].append(sample.target_return)
    stats = []
    for cluster, values in enumerate(grouped):
        count = len(values)
        stats.append({
            "cluster": cluster,
            "training_label_count": count,
            "mean_return": math.fsum(values) / count if count else None,
            "positive_fraction": sum(value > 0 for value in values) / count if count else None,
            "sparse": count < MIN_CLUSTER_LABELS,
        })
    return stats


def _predict(
    cluster: int | None, stats: list[dict[str, Any]], mean: float, rate: float
) -> tuple[float, float, str]:
    if cluster is None:
        return mean, rate, "unavailable_assignment"
    if not 0 <= cluster < N_CLUSTERS:
        raise ClusterBaselineError("Invalid evaluation cluster assignment")
    entry = stats[cluster]
    if entry["sparse"]:
        return mean, rate, "sparse_cluster"
    return entry["mean_return"], entry["positive_fraction"], ""


def _baseline_rows(
    path: Path, folds: list[Fold]
) -> dict[tuple[str, int, str], dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, strict=True)
        required = {
            "fold_id", "horizon", "window_id", "partition", "source_start_row",
            "source_end_row_exclusive", "target_row", "actual_return", "actual_positive",
            "zero_return_prediction", "historical_mean_return_prediction",
            "historical_positive_rate_prediction", "constant_0_5_probability_prediction",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ClusterBaselineError("Baseline predictions are missing required columns")
        rows = list(reader)
    expected = [(fold, sample) for fold in folds for sample in fold.evaluation]
    if len(rows) != len(expected):
        raise ClusterBaselineError("Baseline evaluation window count does not match folds")
    result = {}
    statistics = {
        (fold.fold_id, fold.horizon): _training_statistics(fold) for fold in folds
    }
    for row, (fold, sample) in zip(rows, expected):
        mean, rate = statistics[(fold.fold_id, fold.horizon)]
        try:
            valid = (
                row["fold_id"] == fold.fold_id
                and int(row["horizon"]) == fold.horizon
                and row["window_id"] == sample.window_id
                and row["partition"] == sample.partition
                and int(row["source_start_row"]) == sample.source_start_row
                and int(row["source_end_row_exclusive"]) == sample.source_end_row_exclusive
                and int(row["target_row"]) == sample.target_row
                and float(row["actual_return"]) == sample.target_return
                and int(row["actual_positive"]) == int(sample.target_return > 0)
                and float(row["zero_return_prediction"]) == 0.0
                and float(row["historical_mean_return_prediction"]) == mean
                and float(row["historical_positive_rate_prediction"]) == rate
                and float(row["constant_0_5_probability_prediction"]) == 0.5
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise ClusterBaselineError("Malformed baseline prediction row") from exc
        if not valid:
            raise ClusterBaselineError("Baseline predictions do not match ordered fold samples")
        key = (fold.fold_id, fold.horizon, sample.window_id)
        if key in result:
            raise ClusterBaselineError("Duplicate baseline evaluation window ID")
        result[key] = row
    return result


def _report(metrics: list[dict[str, Any]], metadata: dict[str, Any]) -> str:
    lines = [
        "# Cluster-conditioned predictive baselines",
        "",
        "Rolling VALIDATION only; overlapping windows are dependent and this is not "
        "an untouched holdout. Lower MAE, RMSE, Brier and log loss are better.",
        "Directional accuracy excludes zero actual returns; zero predictions are "
        "incorrect for nonzero actual returns. Positive means return > 0.",
        "Clusters with fewer than 30 eligible labels use fold-wide statistics.",
        "",
        "| Fold | Horizon | Eval n | Sparse fallback | Unavailable | "
        "Cluster MAE | Mean MAE | Zero MAE | Cluster RMSE | Mean RMSE | Zero RMSE | "
        "Cluster direction | Mean direction | Zero direction | "
        "Cluster Brier | Rate Brier | 0.5 Brier | Cluster log loss | Rate log loss | 0.5 log loss |",
        "|---|---:|---:|---:|---:|" + "---:|" * 15,
    ]
    def fmt(value: float | int | None) -> str:
        return "n/a" if value is None else f"{value:.6f}"

    for row in metrics:
        r, p = row["return_metrics"], row["probability_metrics"]
        counts = row["fallback_counts"]
        values = [
            r["cluster"]["mae"], r["historical_mean"]["mae"], r["zero_return"]["mae"],
            r["cluster"]["rmse"], r["historical_mean"]["rmse"], r["zero_return"]["rmse"],
            r["cluster"]["directional_accuracy"], r["historical_mean"]["directional_accuracy"],
            r["zero_return"]["directional_accuracy"], p["cluster"]["brier_score"],
            p["historical_positive_rate"]["brier_score"], p["constant_0_5"]["brier_score"],
            p["cluster"]["log_loss"], p["historical_positive_rate"]["log_loss"],
            p["constant_0_5"]["log_loss"],
        ]
        lines.append(
            f"| {row['fold_id']} | {row['horizon']} | {row['evaluation_count']} | "
            f"{counts['sparse_cluster']} | {counts['unavailable_assignment']} | "
            + " | ".join(fmt(value) for value in values) + " |"
        )
    lines.extend([
        "",
        f"Models fitted: {metadata['models_fitted']}. Native thread limit: 1. "
        "TEST features and outcomes were not parsed; canonical provenance hashes "
        "the entire file as raw bytes.",
        "",
    ])
    return "\n".join(lines)


def run_cluster_baselines(
    manifest_path: Path = DEFAULT_FOLD_MANIFEST,
    baseline_directory: Path = BASELINE_DIRECTORY,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    canonical_path: Path = CANONICAL_DATASET_PATH,
    boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    training_path: Path = DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    validation_path: Path = DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
) -> dict[str, Any]:
    manifest_path, baseline_directory, output_directory = map(
        Path, (manifest_path, baseline_directory, output_directory)
    )
    canonical_path, boundaries_path, training_path, validation_path = map(
        Path, (canonical_path, boundaries_path, training_path, validation_path)
    )
    baseline_predictions = baseline_directory / BASELINE_PREDICTIONS
    baseline_metadata = baseline_directory / BASELINE_METADATA
    inputs_paths = [manifest_path, baseline_predictions, baseline_metadata, canonical_path,
                    boundaries_path, training_path, validation_path]
    targets = [output_directory / name for name in (
        PREDICTIONS_FILENAME, METRICS_FILENAME, METADATA_FILENAME, REPORT_FILENAME
    )]
    if {path.resolve() for path in targets} & {path.resolve() for path in inputs_paths}:
        raise ClusterBaselineError("Output must not overwrite an input")
    hashes = {str(path): _sha256(path) for path in inputs_paths}
    manifest = _load_manifest(manifest_path)
    folds, input_hashes, source_manifest_hash, fold_count, horizons = _validate_manifest(
        manifest, canonical_path, boundaries_path, training_path, validation_path
    )
    metadata_baseline = _load_manifest(baseline_metadata)
    if (
        metadata_baseline.get("schema") != "naive_baselines_2a_2"
        or metadata_baseline.get("fold_manifest_file_sha256") != hashes[str(manifest_path)]
        or metadata_baseline.get("input_sha256") != input_hashes
        or metadata_baseline.get("fold_count") != fold_count
        or metadata_baseline.get("horizons") != list(horizons)
    ):
        raise ClusterBaselineError("Baseline metadata does not match accepted folds")
    baseline = _baseline_rows(baseline_predictions, folds)
    inputs, _, _ = load_inputs(canonical_path, boundaries_path, training_path, validation_path)
    windows = inputs.training + inputs.validation
    by_id = {window.window_id: window for window in windows}
    cutoff_windows = {
        fold.fold_id: [window for window in windows if window.source_end_row_exclusive <= fold.cutoff]
        for fold in folds
    }
    selected_ids = {
        window.window_id for group in cutoff_windows.values() for window in group
    } | {sample.window_id for fold in folds for sample in fold.evaluation}
    if set(by_id) & selected_ids != selected_ids:
        raise ClusterBaselineError("Fold sample has no source feature window")
    features: dict[str, np.ndarray] = {}

    def load_features(requested: list[Assignment]) -> None:
        missing = [window for window in requested if window.window_id not in features]
        if missing:
            loaded, _ = _features(canonical_path, missing)
            features.update(loaded)

    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    models: dict[str, tuple[KMeans, dict[str, int]]] = {}
    model_metadata = []
    for fold in folds:
        if fold.fold_id not in models:
            fit_windows = cutoff_windows[fold.fold_id]
            if len(fit_windows) < N_CLUSTERS:
                raise ClusterBaselineError("Insufficient cutoff feature windows for K-Means")
            load_features(fit_windows)
            matrix = np.stack([features[window.window_id] for window in fit_windows])
            model = KMeans(**KMEANS_SETTINGS)
            with threadpool_limits(limits=1):
                model.fit(matrix)
            labels = model.labels_
            if labels.shape != (len(fit_windows),) or not np.isfinite(model.cluster_centers_).all():
                raise ClusterBaselineError("Invalid fitted K-Means model")
            assignments = {
                window.window_id: int(label) for window, label in zip(fit_windows, labels)
            }
            models[fold.fold_id] = (model, assignments)
            model_metadata.append({
                "fold_id": fold.fold_id, "cutoff": fold.cutoff,
                "fit_window_count": len(fit_windows),
                "fit_window_ids_sha256": hashlib.sha256(
                    "".join(f"{window.window_id}\n" for window in fit_windows).encode("utf-8")
                ).hexdigest(),
                "centroids_sha256": hashlib.sha256(
                    model.cluster_centers_.astype("<f8", copy=False).tobytes()
                ).hexdigest(),
                "iterations": int(model.n_iter_),
            })
        model, assignments = models[fold.fold_id]
        mean, rate = _training_statistics(fold)
        stats = _cluster_statistics(fold, assignments)
        load_features([by_id[sample.window_id] for sample in fold.evaluation])
        matrix = np.stack([features[sample.window_id] for sample in fold.evaluation])
        with threadpool_limits(limits=1):
            assigned = model.predict(matrix)
        if assigned.shape != (len(fold.evaluation),):
            raise ClusterBaselineError("Invalid evaluation assignment count")
        actual, cluster_returns, cluster_probs = [], [], []
        zero_returns, mean_returns, rate_probs, constant_probs = [], [], [], []
        fallback_counts = {"sparse_cluster": 0, "unavailable_assignment": 0}
        for sample, label in zip(fold.evaluation, assigned):
            if label is not None and not isinstance(label, (int, np.integer)):
                raise ClusterBaselineError("Invalid evaluation cluster assignment")
            cluster = None if label is None else int(label)
            predicted, probability, fallback = _predict(cluster, stats, mean, rate)
            if fallback:
                fallback_counts[fallback] += 1
            base = baseline[(fold.fold_id, fold.horizon, sample.window_id)]
            actual.append(sample.target_return)
            cluster_returns.append(predicted)
            cluster_probs.append(probability)
            zero_returns.append(float(base["zero_return_prediction"]))
            mean_returns.append(float(base["historical_mean_return_prediction"]))
            rate_probs.append(float(base["historical_positive_rate_prediction"]))
            constant_probs.append(float(base["constant_0_5_probability_prediction"]))
            predictions.append({
                "fold_id": fold.fold_id, "horizon": fold.horizon,
                "window_id": sample.window_id, "partition": sample.partition,
                "source_start_row": sample.source_start_row,
                "source_end_row_exclusive": sample.source_end_row_exclusive,
                "target_row": sample.target_row, "actual_return": sample.target_return,
                "actual_positive": int(sample.target_return > 0), "cluster": cluster,
                "cluster_return_prediction": predicted,
                "cluster_positive_probability": probability, "fallback_reason": fallback,
                "zero_return_prediction": zero_returns[-1],
                "historical_mean_return_prediction": mean_returns[-1],
                "historical_positive_rate_prediction": rate_probs[-1],
                "constant_0_5_probability_prediction": constant_probs[-1],
            })
        labels = [int(value > 0) for value in actual]
        metrics.append({
            "fold_id": fold.fold_id, "horizon": fold.horizon,
            "training_count": len(fold.training), "evaluation_count": len(actual),
            "cluster_statistics": stats, "fallback_counts": fallback_counts,
            "return_metrics": {
                "cluster": _return_metrics(actual, cluster_returns),
                "historical_mean": _return_metrics(actual, mean_returns),
                "zero_return": _return_metrics(actual, zero_returns),
            },
            "probability_metrics": {
                "cluster": _probability_metrics(labels, cluster_probs),
                "historical_positive_rate": _probability_metrics(labels, rate_probs),
                "constant_0_5": _probability_metrics(labels, constant_probs),
            },
        })

    feature_hasher = hashlib.sha256()
    for window in windows:
        if window.window_id in selected_ids:
            feature_hasher.update((window.window_id + "\n").encode("utf-8"))
            feature_hasher.update(features[window.window_id].astype("<f8", copy=False).tobytes())
    metadata = {
        "schema": "cluster_predictive_baselines_2a_3",
        "fold_manifest_file_sha256": hashes[str(manifest_path)],
        "walk_forward_manifest_sha256": source_manifest_hash,
        "input_sha256": input_hashes,
        "baseline_predictions_sha256": hashes[str(baseline_predictions)],
        "baseline_metadata_sha256": hashes[str(baseline_metadata)],
        "selected_feature_sha256": feature_hasher.hexdigest(),
        "feature_representation": "60 x OHLC, first-close normalized, flattened 240D",
        "fit_feature_scope": "All TRAIN and earlier VALIDATION windows ending by cutoff",
        "cluster_statistics_scope": "Eligible training labels for each fold and horizon",
        "minimum_cluster_training_labels": MIN_CLUSTER_LABELS,
        "kmeans_settings": KMEANS_SETTINGS, "native_thread_limit": 1,
        "fold_count": fold_count, "horizons": list(horizons),
        "models_fitted": len(models), "models": model_metadata,
        "test_features_accessed": False, "test_outcomes_accessed": False,
        "canonical_checksum_scope": "entire file as raw bytes",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__, "scikit_learn_version": sklearn.__version__,
    }
    output = {"schema": "cluster_predictive_metrics_2a_3", "metadata": metadata, "folds": metrics}
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=list(predictions[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(predictions)
    if any(_sha256(path) != hashes[str(path)] for path in inputs_paths):
        raise ClusterBaselineError("An input changed during evaluation")
    for path, content in zip(targets, (
        csv_buffer.getvalue(), json.dumps(output, indent=2, allow_nan=False) + "\n",
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", _report(metrics, metadata)
    )):
        _atomic_write(path, content)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate fold-local 240D cluster baselines.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_FOLD_MANIFEST)
    parser.add_argument("--baseline-directory", type=Path, default=BASELINE_DIRECTORY)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_SPLIT_BOUNDARIES_PATH)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING_ASSIGNMENTS_PATH)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION_ASSIGNMENTS_PATH)
    args = parser.parse_args(argv)
    try:
        result = run_cluster_baselines(
            args.manifest, args.baseline_directory, args.output_directory, args.canonical,
            args.boundaries, args.training, args.validation,
        )
    except (OSError, ValueError, csv.Error, BaselineError, WalkForwardError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(f"Fitted {result['metadata']['models_fitted']} models; wrote {len(result['folds'])} fold/horizon records to {args.output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
