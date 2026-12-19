from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
from pathlib import Path
from typing import Any

from src.analyze_chronological_outcomes import (
    CANONICAL_DATASET_PATH,
    DEFAULT_SPLIT_BOUNDARIES_PATH,
    DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
    Assignment,
    _sha256,
)
from src.cluster_normalized_windows import _atomic_write
from src.generate_bitstamp_windows import PROJECT_ROOT
from src.walk_forward import (
    HORIZONS,
    DEFAULT_OUTPUT as DEFAULT_FOLD_MANIFEST,
    Fold,
    Sample,
    WalkForwardError,
    build_manifest,
    generate_folds,
    load_inputs,
)


DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "walk_forward_2a_2"
)
PROBABILITY_CLIP = 1e-15
PROBABILITY_BENCHMARK = 0.5
PREDICTIONS_FILENAME = "baseline_predictions.csv"
METRICS_FILENAME = "baseline_metrics.json"
METADATA_FILENAME = "baseline_metadata.json"
REPORT_FILENAME = "baseline_report.md"


class BaselineError(ValueError):
    """Raised when a walk-forward baseline input or result is invalid."""


def _training_statistics(fold: Fold) -> tuple[float, float]:
    if not fold.training:
        raise BaselineError(
            f"No eligible training samples for {fold.fold_id}, horizon {fold.horizon}"
        )
    returns = [sample.target_return for sample in fold.training]
    if any(not math.isfinite(value) for value in returns):
        raise BaselineError("Training returns must be finite")
    mean_return = math.fsum(returns) / len(returns)
    positive_rate = sum(value > 0 for value in returns) / len(returns)
    if not math.isfinite(mean_return):
        raise BaselineError("Historical mean return is non-finite")
    return mean_return, positive_rate


def _return_metrics(
    actual: list[float], predicted: list[float]
) -> dict[str, float | int | None]:
    if not actual or len(actual) != len(predicted):
        raise BaselineError("Return metrics require aligned, non-empty samples")
    errors = [prediction - observed for observed, prediction in zip(actual, predicted)]
    directional = [
        (observed, prediction)
        for observed, prediction in zip(actual, predicted)
        if observed != 0
    ]
    correct_directions = sum(
        (observed > 0 and prediction > 0)
        or (observed < 0 and prediction < 0)
        for observed, prediction in directional
    )
    return {
        "sample_count": len(actual),
        "mae": math.fsum(abs(error) for error in errors) / len(errors),
        "rmse": math.sqrt(math.fsum(error * error for error in errors) / len(errors)),
        "directional_accuracy": (
            correct_directions / len(directional) if directional else None
        ),
        "directional_sample_count": len(directional),
    }


def _probability_metrics(
    labels: list[int], probabilities: list[float]
) -> dict[str, float | int]:
    if not labels or len(labels) != len(probabilities):
        raise BaselineError("Probability metrics require aligned, non-empty samples")
    if any(not math.isfinite(probability) for probability in probabilities):
        raise BaselineError("Probabilities must be finite")
    clipped = [
        min(1.0 - PROBABILITY_CLIP, max(PROBABILITY_CLIP, probability))
        for probability in probabilities
    ]
    brier = math.fsum(
        (probability - label) ** 2 for label, probability in zip(labels, clipped)
    ) / len(labels)
    log_loss = -math.fsum(
        label * math.log(probability)
        + (1 - label) * math.log1p(-probability)
        for label, probability in zip(labels, clipped)
    ) / len(labels)
    return {
        "sample_count": len(labels),
        "brier_score": brier,
        "log_loss": log_loss,
        "probability_clip": PROBABILITY_CLIP,
    }


def _candidate_counts(
    fold: Fold,
    assignments: list[Assignment],
    partition_ends: dict[str, int],
) -> tuple[int, int]:
    horizon = fold.horizon
    training_candidates = sum(
        window.source_end_row_exclusive + horizon - 1 < fold.cutoff
        and window.source_end_row_exclusive + horizon - 1
        < partition_ends[window.partition]
        for window in assignments
        if window.source_end_row_exclusive <= fold.cutoff
    )
    evaluation_candidates = sum(
        window.source_start_row >= fold.cutoff
        and window.source_end_row_exclusive + horizon - 1 < fold.evaluation_end
        and window.source_end_row_exclusive + horizon - 1
        < partition_ends[window.partition]
        for window in assignments
        if window.partition == "VALIDATION"
    )
    return training_candidates, evaluation_candidates


def _sample_ids_sha256(samples: tuple[Sample, ...]) -> str:
    return hashlib.sha256(
        "".join(f"{sample.window_id}\n" for sample in samples).encode("utf-8")
    ).hexdigest()


def _validate_manifest(
    manifest: dict[str, Any],
    canonical_path: Path,
    boundaries_path: Path,
    training_path: Path,
    validation_path: Path,
) -> tuple[list[Fold], dict[str, str], str, int, tuple[int, ...]]:
    try:
        protocol = manifest["protocol"]
        fold_count = protocol["fold_count"]
        horizons_value = protocol["horizons"]
        horizons = tuple(horizons_value)
        if (
            manifest.get("schema") != "walk_forward_2a_1"
            or isinstance(fold_count, bool)
            or not isinstance(fold_count, int)
            or fold_count < 1
            or not isinstance(horizons_value, list)
            or not horizons
            or len(set(horizons)) != len(horizons)
            or any(type(horizon) is not int or horizon not in HORIZONS
                   for horizon in horizons)
        ):
            raise TypeError
    except (KeyError, TypeError, ValueError) as exc:
        raise BaselineError("Walk-forward manifest has an invalid schema or protocol") from exc

    inputs, hashes, source_manifest_sha256 = load_inputs(
        canonical_path, boundaries_path, training_path, validation_path
    )
    if (
        manifest.get("provenance_sha256") != hashes
        or manifest.get("manifest_sha256") != source_manifest_sha256
    ):
        raise BaselineError("Walk-forward manifest provenance does not match its inputs")
    expected = build_manifest(
        canonical_path, boundaries_path, training_path, validation_path,
        horizons, fold_count,
    )
    if manifest != expected:
        raise BaselineError(
            "Walk-forward manifest does not match regenerated Phase 2A-1 folds"
        )
    folds = list(generate_folds(
        inputs.candles,
        inputs.training,
        inputs.validation,
        inputs.train_end,
        inputs.validation_end,
        horizons,
        fold_count,
    ))
    return (
        folds,
        hashes,
        source_manifest_sha256,
        fold_count,
        horizons,
    )


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            manifest = json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise BaselineError(f"Cannot read walk-forward manifest: {path}") from exc
    if not isinstance(manifest, dict):
        raise BaselineError("Walk-forward manifest must contain a JSON object")
    return manifest


def _format_metric(value: float | int | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def _build_report(metrics: list[dict[str, Any]], metadata: dict[str, Any]) -> str:
    lines = [
        "# Naive Predictive Baselines",
        "",
        "Evaluation uses the accepted rolling VALIDATION folds only. It is not an "
        "untouched holdout; overlapping samples and forward labels are dependent.",
        "",
        "Directional accuracy excludes zero realised returns. For nonzero realised "
        "returns, zero predictions count as incorrect.",
        "",
        "Zero realised returns are treated as non-positive for the positive-return "
        "classification label. Log loss clips probabilities to "
        f"`[{PROBABILITY_CLIP}, {1 - PROBABILITY_CLIP}]`.",
        "",
        "The fixed 0.5 probability forecast is a no-skill reference; the historical "
        "positive-rate forecast is fitted from eligible training labels in each fold.",
        "",
        "| Fold | Horizon | Train n (excluded) | Eval n (excluded) | "
        "Zero MAE | Zero RMSE | Zero dir. acc. | Mean MAE | Mean RMSE | "
        "Mean dir. acc. | Hist. rate Brier | Hist. rate log loss | "
        "0.5 Brier | 0.5 log loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in metrics:
        counts = row["sample_counts"]
        returns = row["return_metrics"]
        probabilities = row["probability_metrics"]
        zero = returns["zero_return"]
        mean = returns["historical_mean"]
        rate = probabilities["historical_positive_rate"]
        constant = probabilities["constant_0_5"]
        lines.append(
            f"| {row['fold_id']} | {row['horizon']} | "
            f"{counts['training_eligible']} ({counts['training_excluded']}) | "
            f"{counts['evaluation_eligible']} ({counts['evaluation_excluded']}) | "
            f"{_format_metric(zero['mae'])} | {_format_metric(zero['rmse'])} | "
            f"{_format_metric(zero['directional_accuracy'])} | "
            f"{_format_metric(mean['mae'])} | {_format_metric(mean['rmse'])} | "
            f"{_format_metric(mean['directional_accuracy'])} | "
            f"{_format_metric(rate['brier_score'])} | "
            f"{_format_metric(rate['log_loss'])} | "
            f"{_format_metric(constant['brier_score'])} | "
            f"{_format_metric(constant['log_loss'])} |"
        )
    lines.extend([
        "",
        "No TEST candles or outcomes were parsed or evaluated. The canonical file "
        "was checksummed as raw bytes for accepted input provenance; candle parsing "
        "stopped at the VALIDATION boundary.",
        "",
        f"Accepted fold manifest SHA-256: `{metadata['fold_manifest_file_sha256']}`",
        "",
    ])
    return "\n".join(lines)


def run_baselines(
    manifest_path: Path = DEFAULT_FOLD_MANIFEST,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
    canonical_path: Path = CANONICAL_DATASET_PATH,
    boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    training_path: Path = DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    validation_path: Path = DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)
    input_paths = {
        "canonical": Path(canonical_path),
        "boundaries": Path(boundaries_path),
        "training_assignments": Path(training_path),
        "validation_assignments": Path(validation_path),
    }
    manifest_file_sha256 = _sha256(manifest_path)
    manifest = _load_manifest(manifest_path)
    folds, input_hashes, source_manifest_sha256, fold_count, horizons = (
        _validate_manifest(
            manifest,
            input_paths["canonical"],
            input_paths["boundaries"],
            input_paths["training_assignments"],
            input_paths["validation_assignments"],
        )
    )

    predictions: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    assignment_items = []
    inputs, _, _ = load_inputs(
        input_paths["canonical"],
        input_paths["boundaries"],
        input_paths["training_assignments"],
        input_paths["validation_assignments"],
    )
    assignment_items.extend(inputs.training)
    assignment_items.extend(inputs.validation)
    partition_ends = {
        "TRAIN": inputs.train_end,
        "VALIDATION": inputs.validation_end,
    }

    for fold in folds:
        mean_return, positive_rate = _training_statistics(fold)
        actual = [sample.target_return for sample in fold.evaluation]
        labels = [int(value > 0) for value in actual]
        zero_predictions = [0.0] * len(actual)
        mean_predictions = [mean_return] * len(actual)
        rate_predictions = [positive_rate] * len(actual)
        training_candidates, evaluation_candidates = _candidate_counts(
            fold, assignment_items, partition_ends
        )
        training_excluded = training_candidates - len(fold.training)
        evaluation_excluded = evaluation_candidates - len(fold.evaluation)
        if training_excluded < 0 or evaluation_excluded < 0:
            raise BaselineError("Eligible sample count exceeds its candidate count")

        for sample in fold.evaluation:
            predictions.append({
                "fold_id": fold.fold_id,
                "horizon": fold.horizon,
                "window_id": sample.window_id,
                "partition": sample.partition,
                "source_start_row": sample.source_start_row,
                "source_end_row_exclusive": sample.source_end_row_exclusive,
                "target_row": sample.target_row,
                "actual_return": sample.target_return,
                "actual_positive": int(sample.target_return > 0),
                "zero_return_prediction": 0.0,
                "historical_mean_return_prediction": mean_return,
                "historical_positive_rate_prediction": positive_rate,
                "constant_0_5_probability_prediction": PROBABILITY_BENCHMARK,
            })

        fold_metrics.append({
            "fold_id": fold.fold_id,
            "horizon": fold.horizon,
            "training_statistics": {
                "training_sample_count": len(fold.training),
                "training_window_ids_sha256": _sample_ids_sha256(fold.training),
                "historical_mean_return": mean_return,
                "historical_positive_rate": positive_rate,
                "positive_training_label_count": sum(value > 0 for value in (
                    sample.target_return for sample in fold.training
                )),
            },
            "sample_counts": {
                "training_candidates": training_candidates,
                "training_eligible": len(fold.training),
                "training_excluded": training_excluded,
                "evaluation_candidates": evaluation_candidates,
                "evaluation_eligible": len(fold.evaluation),
                "evaluation_excluded": evaluation_excluded,
                "evaluation_window_ids_sha256": _sample_ids_sha256(fold.evaluation),
            },
            "return_metrics": {
                "zero_return": _return_metrics(actual, zero_predictions),
                "historical_mean": _return_metrics(actual, mean_predictions),
            },
            "probability_metrics": {
                "historical_positive_rate": _probability_metrics(
                    labels, rate_predictions
                ),
                "constant_0_5": _probability_metrics(
                    labels, [PROBABILITY_BENCHMARK] * len(labels)
                ),
            },
        })

    metadata = {
        "schema": "naive_baselines_2a_2",
        "walk_forward_manifest": manifest_path.name,
        "fold_manifest_file_sha256": manifest_file_sha256,
        "walk_forward_manifest_sha256": source_manifest_sha256,
        "input_sha256": input_hashes,
        "fold_count": fold_count,
        "horizons": list(horizons),
        "evaluation_scope": "VALIDATION only; rolling walk-forward folds",
        "test_outcomes_accessed": False,
        "training_statistics_scope": (
            "Eligible training labels in each corresponding fold and horizon"
        ),
        "directional_accuracy_policy": (
            "Exclude zero realised returns; zero predictions are incorrect "
            "for every nonzero realised return"
        ),
        "positive_return_label_policy": "Return > 0 is positive; zero is non-positive",
        "probability_clip": PROBABILITY_CLIP,
        "probability_benchmark": PROBABILITY_BENCHMARK,
        "python_version": platform.python_version(),
    }
    metrics_output = {
        "schema": "naive_baseline_metrics_2a_2",
        "metadata": metadata,
        "folds": fold_metrics,
    }
    prediction_fields = [
        "fold_id",
        "horizon",
        "window_id",
        "partition",
        "source_start_row",
        "source_end_row_exclusive",
        "target_row",
        "actual_return",
        "actual_positive",
        "zero_return_prediction",
        "historical_mean_return_prediction",
        "historical_positive_rate_prediction",
        "constant_0_5_probability_prediction",
    ]
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        csv_buffer, fieldnames=prediction_fields, lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(predictions)
    report = _build_report(fold_metrics, metadata)

    for name, path in input_paths.items():
        if _sha256(path) != input_hashes[name]:
            raise BaselineError("An input changed during baseline evaluation")
    if _sha256(manifest_path) != manifest_file_sha256:
        raise BaselineError("Walk-forward manifest changed during baseline evaluation")
    output_directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(
        output_directory / PREDICTIONS_FILENAME, csv_buffer.getvalue()
    )
    _atomic_write(
        output_directory / METRICS_FILENAME,
        json.dumps(metrics_output, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(
        output_directory / METADATA_FILENAME,
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(output_directory / REPORT_FILENAME, report)
    return metrics_output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate naive baselines on accepted TRAIN/VALIDATION walk-forward "
            "folds without parsing TEST outcomes."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_FOLD_MANIFEST)
    parser.add_argument(
        "--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY
    )
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument(
        "--boundaries", type=Path, default=DEFAULT_SPLIT_BOUNDARIES_PATH
    )
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING_ASSIGNMENTS_PATH)
    parser.add_argument(
        "--validation", type=Path, default=DEFAULT_VALIDATION_ASSIGNMENTS_PATH
    )
    args = parser.parse_args(argv)
    try:
        result = run_baselines(
            args.manifest,
            args.output_directory,
            args.canonical,
            args.boundaries,
            args.training,
            args.validation,
        )
    except (OSError, BaselineError, WalkForwardError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(
        f"Evaluated {len(result['folds'])} fold/horizon records; "
        f"wrote outputs to {args.output_directory}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
