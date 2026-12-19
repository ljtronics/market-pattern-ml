from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.analyze_chronological_outcomes import (
    CANONICAL_DATASET_PATH,
    DEFAULT_SPLIT_BOUNDARIES_PATH,
    DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
    _sha256,
)
from src.cluster_normalized_windows import _atomic_write
from src.cluster_predictive_baselines import (
    DEFAULT_OUTPUT_DIRECTORY as CLUSTER_DIRECTORY,
    METADATA_FILENAME as CLUSTER_METADATA,
    METRICS_FILENAME as CLUSTER_METRICS,
    PREDICTIONS_FILENAME as CLUSTER_PREDICTIONS,
    _baseline_rows,
    _features,
)
from src.generate_bitstamp_windows import PROJECT_ROOT
from src.naive_baselines import (
    DEFAULT_FOLD_MANIFEST,
    DEFAULT_OUTPUT_DIRECTORY as BASELINE_DIRECTORY,
    METADATA_FILENAME as BASELINE_METADATA,
    METRICS_FILENAME as BASELINE_METRICS,
    PREDICTIONS_FILENAME as BASELINE_PREDICTIONS,
    _load_manifest,
    _return_metrics,
    _sample_ids_sha256,
    _validate_manifest,
)
from src.walk_forward import Fold, load_inputs


DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "walk_forward_2a_4"
PREDICTIONS_FILENAME = "ridge_predictions.csv"
METRICS_FILENAME = "ridge_metrics.json"
METADATA_FILENAME = "ridge_metadata.json"
REPORT_FILENAME = "ridge_report.md"
RIDGE_SETTINGS = {"alpha": 1.0, "fit_intercept": True, "solver": "svd"}


class RidgeBaselineError(ValueError):
    """Raised when Ridge inputs or results violate the evaluation contract."""


def _validate_comparison(
    folds: list[Fold], baseline_directory: Path, cluster_directory: Path,
    manifest_hash: str, input_hashes: dict[str, str], fold_count: int,
    horizons: tuple[int, ...],
) -> dict[tuple[str, int, str], dict[str, str]]:
    baseline_path = baseline_directory / BASELINE_PREDICTIONS
    baseline = _baseline_rows(baseline_path, folds)
    for path, schema in (
        (baseline_directory / BASELINE_METADATA, "naive_baselines_2a_2"),
        (cluster_directory / CLUSTER_METADATA, "cluster_predictive_baselines_2a_3"),
    ):
        metadata = _load_manifest(path)
        if (
            metadata.get("schema") != schema
            or metadata.get("fold_manifest_file_sha256") != manifest_hash
            or metadata.get("input_sha256") != input_hashes
            or metadata.get("fold_count") != fold_count
            or metadata.get("horizons") != list(horizons)
        ):
            raise RidgeBaselineError(f"Comparison metadata does not match folds: {path}")
        if schema == "cluster_predictive_baselines_2a_3" and (
            metadata.get("baseline_predictions_sha256") != _sha256(baseline_path)
            or metadata.get("baseline_metadata_sha256")
            != _sha256(baseline_directory / BASELINE_METADATA)
        ):
            raise RidgeBaselineError("Cluster provenance does not match naive baseline")

    with (cluster_directory / CLUSTER_PREDICTIONS).open(
        newline="", encoding="utf-8"
    ) as source:
        reader = csv.DictReader(source, strict=True)
        required = {
            "fold_id", "horizon", "window_id", "partition", "source_start_row",
            "source_end_row_exclusive", "target_row", "actual_return",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise RidgeBaselineError("Cluster predictions are missing cohort columns")
        expected = [(fold, sample) for fold in folds for sample in fold.evaluation]
        count = 0
        for index, row in enumerate(reader):
            count += 1
            if index >= len(expected):
                raise RidgeBaselineError("Cluster evaluation count does not match folds")
            fold, sample = expected[index]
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
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise RidgeBaselineError("Malformed cluster prediction row") from exc
            if not valid:
                raise RidgeBaselineError("Cluster predictions do not match ordered fold samples")
        if count != len(expected):
            raise RidgeBaselineError("Cluster evaluation count does not match folds")

    for path, schema, cluster in (
        (baseline_directory / BASELINE_METRICS, "naive_baseline_metrics_2a_2", False),
        (cluster_directory / CLUSTER_METRICS, "cluster_predictive_metrics_2a_3", True),
    ):
        result = _load_manifest(path)
        rows = result.get("folds")
        if result.get("schema") != schema or not isinstance(rows, list) or len(rows) != len(folds):
            raise RidgeBaselineError(f"Comparison metrics do not match folds: {path}")
        for row, fold in zip(rows, folds):
            try:
                count = row["evaluation_count"] if cluster else row["sample_counts"]["evaluation_eligible"]
                if (row["fold_id"], row["horizon"], count) != (
                    fold.fold_id, fold.horizon, len(fold.evaluation)
                ):
                    raise RidgeBaselineError(f"Comparison metric cohort mismatch: {path}")
            except (KeyError, TypeError) as exc:
                raise RidgeBaselineError(f"Malformed comparison metrics: {path}") from exc
    return baseline


def _matrix(features: dict[str, np.ndarray], samples: tuple) -> np.ndarray:
    try:
        matrix = np.stack([features[sample.window_id] for sample in samples]).astype(
            np.float64, copy=False
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RidgeBaselineError("Missing or malformed 240D features") from exc
    if matrix.shape != (len(samples), 240) or not np.isfinite(matrix).all():
        raise RidgeBaselineError("Missing, malformed, or non-finite 240D features")
    return matrix


def _pooled_metrics(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        actual = [float(row["actual_return"]) for row in rows]
        return {
            "return_metrics": {
                name: _return_metrics(
                    actual, [float(row[column]) for row in rows]
                )
                for name, column in (
                    ("ridge", "ridge_return_prediction"),
                    ("historical_mean", "historical_mean_return_prediction"),
                    ("zero_return", "zero_return_prediction"),
                )
            }
        }

    horizons = sorted({int(row["horizon"]) for row in predictions})
    return {
        "overall": summarize(predictions),
        "by_horizon": [
            {"horizon": horizon, **summarize(
                [row for row in predictions if int(row["horizon"]) == horizon]
            )}
            for horizon in horizons
        ],
    }


def _report(
    rows: list[dict[str, Any]], metadata: dict[str, Any], pooled: dict[str, Any]
) -> str:
    lines = [
        "# Ridge predictive baseline",
        "",
        "Rolling VALIDATION only; overlapping samples are dependent, not an untouched holdout.",
        "Directional accuracy excludes zero actual returns; zero predictions are incorrect.",
        "No TEST features or outcomes were parsed; the canonical file was hashed as raw bytes.",
        "",
        "| Fold | Horizon | Train | Eval | Ridge MAE | Mean MAE | Zero MAE | Ridge RMSE | Mean RMSE | Zero RMSE | Ridge direction | Mean direction | Zero direction |",
        "|---|---:|---:|---:|" + "---:|" * 9,
    ]
    for row in rows:
        metrics = row["return_metrics"]
        values = [
            metrics[name][key]
            for key in ("mae", "rmse", "directional_accuracy")
            for name in ("ridge", "historical_mean", "zero_return")
        ]
        formatted = ["n/a" if value is None else f"{value:.6f}" for value in values]
        lines.append(
            f"| {row['fold_id']} | {row['horizon']} | {row['training_count']} | "
            f"{row['evaluation_count']} | " + " | ".join(formatted) + " |"
        )
    lines.extend([
        "",
        "## Pooled comparisons",
        "",
        "Each fold/horizon evaluation occurrence is counted once; overall combines horizons.",
        "RMSE is calculated from pooled squared errors, not averaged fold RMSEs.",
        "",
        "| Horizon | Samples | Direction samples | Ridge MAE | Mean MAE | Zero MAE | Ridge RMSE | Mean RMSE | Zero RMSE | Ridge direction | Mean direction | Zero direction |",
        "|---|---:|---:|" + "---:|" * 9,
    ])
    for label, group in [
        *((str(row["horizon"]), row) for row in pooled["by_horizon"]),
        ("Overall", pooled["overall"]),
    ]:
        metrics = group["return_metrics"]
        values = [
            metrics[name][key]
            for key in ("mae", "rmse", "directional_accuracy")
            for name in ("ridge", "historical_mean", "zero_return")
        ]
        formatted = ["n/a" if value is None else f"{value:.6f}" for value in values]
        lines.append(
            f"| {label} | {metrics['ridge']['sample_count']} | "
            f"{metrics['ridge']['directional_sample_count']} | "
            + " | ".join(formatted) + " |"
        )
    lines.extend(["", f"Models fitted: {metadata['models_fitted']}.", ""])
    return "\n".join(lines)


def run_ridge_baseline(
    manifest_path: Path = DEFAULT_FOLD_MANIFEST,
    baseline_directory: Path = BASELINE_DIRECTORY,
    cluster_directory: Path = CLUSTER_DIRECTORY,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    canonical_path: Path = CANONICAL_DATASET_PATH,
    boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    training_path: Path = DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    validation_path: Path = DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
) -> dict[str, Any]:
    (manifest_path, baseline_directory, cluster_directory, output_directory,
     canonical_path, boundaries_path, training_path, validation_path) = map(
        Path, (manifest_path, baseline_directory, cluster_directory, output_directory,
               canonical_path, boundaries_path, training_path, validation_path)
    )
    input_paths = [
        manifest_path, canonical_path, boundaries_path, training_path, validation_path,
        *(baseline_directory / name for name in (BASELINE_PREDICTIONS, BASELINE_METADATA, BASELINE_METRICS)),
        *(cluster_directory / name for name in (CLUSTER_PREDICTIONS, CLUSTER_METADATA, CLUSTER_METRICS)),
    ]
    targets = [output_directory / name for name in (
        PREDICTIONS_FILENAME, METRICS_FILENAME, METADATA_FILENAME, REPORT_FILENAME
    )]
    if (output_directory.resolve() in {
        manifest_path.parent.resolve(), baseline_directory.resolve(), cluster_directory.resolve()
    } or {p.resolve() for p in targets} & {p.resolve() for p in input_paths}):
        raise RidgeBaselineError("Output must not overwrite accepted artifacts")
    hashes = {str(path): _sha256(path) for path in input_paths}
    folds, input_hashes, source_hash, fold_count, horizons = _validate_manifest(
        _load_manifest(manifest_path), canonical_path, boundaries_path, training_path, validation_path
    )
    baseline = _validate_comparison(
        folds, baseline_directory, cluster_directory, hashes[str(manifest_path)],
        input_hashes, fold_count, horizons,
    )
    inputs, _, _ = load_inputs(canonical_path, boundaries_path, training_path, validation_path)
    windows = inputs.training + inputs.validation
    selected_ids = {
        sample.window_id for fold in folds for sample in fold.training + fold.evaluation
    }
    selected = [window for window in windows if window.window_id in selected_ids]
    if len(selected) != len(selected_ids):
        raise RidgeBaselineError("Fold sample has no source feature window")
    features, feature_hash = _features(canonical_path, selected)
    predictions: list[dict[str, Any]] = []
    metrics: list[dict[str, Any]] = []
    models: list[dict[str, Any]] = []
    for fold in folds:
        if any(s.source_end_row_exclusive > fold.cutoff or s.target_row >= fold.cutoff
               for s in fold.training) or any(
            s.source_start_row < fold.cutoff or s.target_row >= fold.evaluation_end
            for s in fold.evaluation
        ):
            raise RidgeBaselineError("Fold failed chronological leakage validation")
        train = _matrix(features, fold.training)
        labels = np.asarray([s.target_return for s in fold.training], dtype=np.float64)
        if not np.isfinite(labels).all():
            raise RidgeBaselineError("Training labels must be finite")
        scaler = StandardScaler()
        model = Ridge(**RIDGE_SETTINGS)
        with threadpool_limits(limits=1):
            scaled_train = scaler.fit_transform(train)
            model.fit(scaled_train, labels)
            if not np.isfinite(model.coef_).all() or not np.isfinite(model.intercept_):
                raise RidgeBaselineError("Fitted Ridge coefficients or intercept are non-finite")
            predicted = model.predict(scaler.transform(_matrix(features, fold.evaluation)))
        if predicted.shape != (len(fold.evaluation),) or not np.isfinite(predicted).all():
            raise RidgeBaselineError("Ridge predictions are missing or non-finite")
        actual = [s.target_return for s in fold.evaluation]
        if not all(np.isfinite(actual)):
            raise RidgeBaselineError("Evaluation labels must be finite")
        base_rows = [baseline[(fold.fold_id, fold.horizon, s.window_id)] for s in fold.evaluation]
        for sample, prediction, base in zip(fold.evaluation, predicted, base_rows):
            predictions.append({
                "fold_id": fold.fold_id, "horizon": fold.horizon,
                "window_id": sample.window_id, "partition": sample.partition,
                "source_start_row": sample.source_start_row,
                "source_end_row_exclusive": sample.source_end_row_exclusive,
                "target_row": sample.target_row, "actual_return": sample.target_return,
                "ridge_return_prediction": float(prediction),
                "zero_return_prediction": float(base["zero_return_prediction"]),
                "historical_mean_return_prediction": float(base["historical_mean_return_prediction"]),
            })
        metrics.append({
            "fold_id": fold.fold_id, "horizon": fold.horizon,
            "training_count": len(fold.training), "evaluation_count": len(actual),
            "return_metrics": {
                "ridge": _return_metrics(actual, predicted.tolist()),
                "zero_return": _return_metrics(actual, [float(r["zero_return_prediction"]) for r in base_rows]),
                "historical_mean": _return_metrics(actual, [float(r["historical_mean_return_prediction"]) for r in base_rows]),
            },
        })
        models.append({
            "fold_id": fold.fold_id, "horizon": fold.horizon, "cutoff": fold.cutoff,
            "training_count": len(fold.training),
            "training_window_ids_sha256": _sample_ids_sha256(fold.training),
            "evaluation_window_ids_sha256": _sample_ids_sha256(fold.evaluation),
            "coefficients_sha256": hashlib.sha256(model.coef_.astype("<f8", copy=False).tobytes()).hexdigest(),
        })
    metadata = {
        "schema": "ridge_predictive_baseline_2a_4",
        "fold_manifest_file_sha256": hashes[str(manifest_path)],
        "walk_forward_manifest_sha256": source_hash, "input_sha256": input_hashes,
        "comparison_sha256": {str(p): hashes[str(p)] for p in input_paths[5:]},
        "selected_feature_sha256": feature_hash,
        "feature_representation": "60 x OHLC, first-close normalized, flattened 240D",
        "scaler": "StandardScaler fitted on eligible training features per fold/horizon",
        "ridge_settings": RIDGE_SETTINGS, "dtype": "float64", "native_thread_limit": 1,
        "fold_count": fold_count, "horizons": list(horizons),
        "models_fitted": len(models), "models": models,
        "prediction_count": len(predictions),
        "test_features_accessed": False, "test_outcomes_accessed": False,
        "canonical_checksum_scope": "entire file as raw bytes",
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    pooled = _pooled_metrics(predictions)
    output = {
        "schema": "ridge_predictive_metrics_2a_4", "metadata": metadata,
        "folds": metrics, "pooled": pooled,
    }
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(predictions[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(predictions)
    if any(_sha256(path) != hashes[str(path)] for path in input_paths):
        raise RidgeBaselineError("An input changed during evaluation")
    for path, content in zip(targets, (
        buffer.getvalue(), json.dumps(output, indent=2, allow_nan=False) + "\n",
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", _report(metrics, metadata, pooled)
    )):
        _atomic_write(path, content)
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the walk-forward Ridge baseline.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_FOLD_MANIFEST)
    parser.add_argument("--baseline-directory", type=Path, default=BASELINE_DIRECTORY)
    parser.add_argument("--cluster-directory", type=Path, default=CLUSTER_DIRECTORY)
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_SPLIT_BOUNDARIES_PATH)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING_ASSIGNMENTS_PATH)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION_ASSIGNMENTS_PATH)
    args = parser.parse_args(argv)
    try:
        result = run_ridge_baseline(
            args.manifest, args.baseline_directory, args.cluster_directory, args.output_directory,
            args.canonical, args.boundaries, args.training, args.validation,
        )
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(f"Fitted {result['metadata']['models_fitted']} models and wrote "
          f"{result['metadata']['prediction_count']} predictions to {args.output_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
