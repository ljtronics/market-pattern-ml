from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.autoencoder_model import Autoencoder, INPUT_DIM, LATENT_DIM
from src.train_autoencoder import (
    DEFAULT_OUTPUT_DIRECTORY,
    EXPECTED_PARTITION_COUNTS,
    FEATURE_ORDER,
    TrainingData,
    _sha256,
    load_training_data,
)


CHECKPOINT_PATH = DEFAULT_OUTPUT_DIRECTORY / "best_checkpoint.pt"
EXTRACTION_DIRECTORY = DEFAULT_OUTPUT_DIRECTORY / "latent_extraction"
EXTRACTION_ARCHITECTURE = "240 -> 128 -> 64 -> 16 -> 64 -> 128 -> 240"
EXTRACTION_MODEL_CONFIGURATION = {
    "input_features": INPUT_DIM,
    "encoder": [INPUT_DIM, 128, 64, LATENT_DIM],
    "decoder": [LATENT_DIM, 64, 128, INPUT_DIM],
    "activation": "ReLU after hidden linear layers",
    "latent_activation": "linear",
    "output_activation": "linear",
    "parameter_dtype": "float32",
}
class LatentExtractionError(ValueError):
    """Raised when accepted inputs fail the latent-extraction contract."""


@dataclass(frozen=True)
class LatentPartition:
    window_ids: tuple[str, ...]
    vectors: torch.Tensor


@dataclass(frozen=True)
class LatentVectors:
    training: LatentPartition
    validation: LatentPartition


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            result = json.load(input_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise LatentExtractionError(
            f"Cannot read {description}: {path}"
        ) from exc
    if not isinstance(result, dict):
        raise LatentExtractionError(f"{description} must be a JSON object")
    return result


def _validate_provenance(provenance: dict[str, Any]) -> None:
    counts = provenance.get("window_counts")
    feature_definition = provenance.get("feature_definition")
    if not isinstance(counts, dict) or not isinstance(feature_definition, dict):
        raise LatentExtractionError("Accepted dataset provenance is incomplete")
    if (
        counts.get("loaded_train_windows") != EXPECTED_PARTITION_COUNTS["TRAIN"]
        or counts.get("loaded_validation_windows")
        != EXPECTED_PARTITION_COUNTS["VALIDATION"]
        or counts.get("used_test_windows") != 0
        or counts.get("used_boundary_crossing_windows") != 0
    ):
        raise LatentExtractionError(
            "Accepted dataset provenance does not match the extraction partitions"
        )
    if (
        feature_definition.get("window_shape") != [60, 4]
        or feature_definition.get("flattened_features") != INPUT_DIM
        or feature_definition.get("field_order") != list(FEATURE_ORDER)
        or feature_definition.get("flattening_order")
        != "candle-major; each candle is open, high, low, close"
        or feature_definition.get("normalization")
        != (
            "Accepted per-window first-candle-close normalized OHLC; "
            "no normalization recalculated."
        )
    ):
        raise LatentExtractionError(
            "Accepted feature provenance does not match the D014 input contract"
        )


def load_accepted_checkpoint(
    checkpoint_path: Path,
    artifact_directory: Path,
    input_provenance: dict[str, Any],
) -> tuple[Autoencoder, dict[str, Any], str]:
    """Safely load and validate the accepted epoch-23 D014 checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    artifact_directory = Path(artifact_directory)
    checkpoint_hash_before = _sha256(checkpoint_path)
    try:
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise LatentExtractionError(
            f"Cannot safely load accepted checkpoint: {checkpoint_path}"
        ) from exc
    if not isinstance(payload, dict) or set(payload) != {"state_dict", "metadata"}:
        raise LatentExtractionError("Checkpoint payload has an invalid shape")

    state_dict = payload["state_dict"]
    metadata = payload["metadata"]
    if not isinstance(state_dict, dict) or not isinstance(metadata, dict):
        raise LatentExtractionError("Checkpoint contents are invalid")
    if (
        metadata.get("experiment") != "D014_train_only_autoencoder_reconstruction"
        or metadata.get("architecture") != EXTRACTION_ARCHITECTURE
        or metadata.get("best_epoch") != 23
        or metadata.get("model_configuration")
        != EXTRACTION_MODEL_CONFIGURATION
    ):
        raise LatentExtractionError(
            "Checkpoint does not match the accepted D014 epoch-23 model"
        )

    accepted_config = _read_json(
        artifact_directory / "training_config.json",
        "accepted training configuration",
    )
    expected_training_configuration = {
        "seed": 42,
        "device": "cpu",
        "batch_size": 256,
        "max_epochs": 200,
        "learning_rate": 0.001,
        "patience": 15,
        "min_delta": 1e-6,
        "num_threads": 1,
        "loss": "mean squared error",
        "optimizer": "Adam",
        "shuffle": True,
        "keep_final_partial_batch": True,
        "deterministic_algorithms": True,
        "random_seeds": {
            "python": 42,
            "numpy": 42,
            "pytorch": 42,
            "training_sampler": 42,
        },
    }
    if (
        accepted_config != expected_training_configuration
        or metadata.get("training_configuration") != accepted_config
    ):
        raise LatentExtractionError(
            "Checkpoint training configuration does not match accepted D014 config"
        )

    accepted_provenance = _read_json(
        artifact_directory / "dataset_provenance.json",
        "accepted training provenance",
    )
    _validate_provenance(input_provenance)
    if (
        accepted_provenance != input_provenance
        or metadata.get("dataset_provenance") != input_provenance
    ):
        raise LatentExtractionError(
            "Checkpoint provenance does not match accepted input provenance"
        )

    try:
        with (artifact_directory / "training_history.csv").open(
            newline="",
            encoding="utf-8",
        ) as history_file:
            history = list(csv.DictReader(history_file))
        best_history_epoch = None
        best_history_loss = math.inf
        for row in history:
            validation_loss = float(row["validation_reconstruction_mse"])
            if validation_loss < best_history_loss - accepted_config["min_delta"]:
                best_history_epoch = row
                best_history_loss = validation_loss
        if best_history_epoch is None:
            raise LatentExtractionError(
                "Accepted training history has no finite best epoch"
            )
        if int(best_history_epoch["epoch"]) != 23:
            raise LatentExtractionError(
                "Accepted training history does not identify epoch 23 as best"
            )
        if not math.isclose(
            float(best_history_epoch["validation_reconstruction_mse"]),
            float(metadata["best_validation_loss"]),
            rel_tol=0.0,
            abs_tol=1e-15,
        ):
            raise LatentExtractionError(
                "Checkpoint validation loss does not match accepted training history"
            )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, LatentExtractionError):
            raise
        raise LatentExtractionError(
            "Accepted training history is invalid"
        ) from exc

    model = Autoencoder()
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError) as exc:
        raise LatentExtractionError(
            "Checkpoint state does not match the D014 model"
        ) from exc
    if any(
        parameter.dtype != torch.float32
        or parameter.device.type != "cpu"
        or not torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    ):
        raise LatentExtractionError(
            "Checkpoint contains non-finite or incorrectly typed parameters"
        )
    model.eval()
    checkpoint_hash_after = _sha256(checkpoint_path)
    if checkpoint_hash_after != checkpoint_hash_before:
        raise LatentExtractionError("Checkpoint changed while being loaded")
    return model, metadata, checkpoint_hash_before


def _extract_partition(
    model: Autoencoder,
    window_ids: tuple[str, ...],
    features: torch.Tensor,
    partition: str,
    batch_size: int = 1024,
) -> LatentPartition:
    if partition not in ("TRAIN", "VALIDATION"):
        raise LatentExtractionError(
            "Only TRAIN and VALIDATION partitions may be extracted"
        )
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not window_ids:
        raise LatentExtractionError(f"{partition} must contain at least one window")
    if any(not isinstance(window_id, str) or not window_id for window_id in window_ids):
        raise LatentExtractionError(f"{partition} window IDs must be unique strings")
    if len(window_ids) != len(set(window_ids)):
        raise LatentExtractionError(f"{partition} window IDs must be unique strings")
    if (
        not isinstance(features, torch.Tensor)
        or features.dtype != torch.float32
        or features.device.type != "cpu"
        or features.ndim != 2
        or tuple(features.shape) != (len(window_ids), INPUT_DIM)
    ):
        raise LatentExtractionError(
            f"{partition} features must have shape (windows, {INPUT_DIM}) "
            "and dtype torch.float32"
        )
    if not torch.isfinite(features).all().item():
        raise LatentExtractionError(f"{partition} features are not finite")

    vectors: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(window_ids), batch_size):
            batch = model.encode(features[start:start + batch_size])
            if tuple(batch.shape) != (
                min(batch_size, len(window_ids) - start),
                LATENT_DIM,
            ):
                raise LatentExtractionError(
                    f"{partition} encoder returned an invalid latent shape"
                )
            if not torch.isfinite(batch).all().item():
                raise LatentExtractionError(
                    f"{partition} encoder returned non-finite coordinates"
                )
            vectors.append(batch.cpu().clone())
    return LatentPartition(
        window_ids=window_ids,
        vectors=torch.cat(vectors, dim=0),
    )


def extract_latent_vectors(data: TrainingData, model: Autoencoder) -> LatentVectors:
    """Extract frozen encoder vectors, retaining each accepted partition's order."""
    model.eval()
    parameter_snapshot = {
        name: parameter.detach().clone()
        for name, parameter in model.state_dict().items()
    }
    result = LatentVectors(
        training=_extract_partition(
            model,
            data.training_ids,
            data.training_values,
            "TRAIN",
        ),
        validation=_extract_partition(
            model,
            data.validation_ids,
            data.validation_values,
            "VALIDATION",
        ),
    )
    if any(
        not torch.equal(parameter_snapshot[name], parameter)
        for name, parameter in model.state_dict().items()
    ):
        raise LatentExtractionError("Encoder parameters changed during inference")
    return result


def _validate_extraction_inputs(data: TrainingData) -> None:
    _validate_provenance(data.provenance)
    for partition, ids, features, expected_count in (
        (
            "TRAIN",
            data.training_ids,
            data.training_values,
            EXPECTED_PARTITION_COUNTS["TRAIN"],
        ),
        (
            "VALIDATION",
            data.validation_ids,
            data.validation_values,
            EXPECTED_PARTITION_COUNTS["VALIDATION"],
        ),
    ):
        if len(ids) != expected_count or len(set(ids)) != expected_count:
            raise LatentExtractionError(
                f"{partition} IDs do not match the accepted window count"
            )
        if (
            features.dtype != torch.float32
            or tuple(features.shape) != (expected_count, INPUT_DIM)
            or not torch.isfinite(features).all().item()
        ):
            raise LatentExtractionError(
                f"{partition} features do not match the accepted input shape"
            )
        selected_rows = [
            row
            for row in data.selected_provenance
            if row.get("partition") == partition
        ]
        if tuple(row.get("window_id") for row in selected_rows) != ids:
            raise LatentExtractionError(
                f"{partition} feature IDs do not match Task 3A assignments"
            )
        starts = [row.get("source_start_row") for row in selected_rows]
        if any(
            not isinstance(start, int)
            or isinstance(start, bool)
            or (index > 0 and start <= starts[index - 1])
            for index, start in enumerate(starts)
        ):
            raise LatentExtractionError(
                f"{partition} windows are not in chronological order"
            )


def _sample_indices(count: int) -> tuple[int, ...]:
    return tuple(sorted({0, count // 4, count // 2, (3 * count) // 4, count - 1}))


def _independent_checks(
    checkpoint_path: Path,
    training_data: TrainingData,
    vectors: LatentVectors,
) -> list[dict[str, Any]]:
    try:
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
        independent_model = Autoencoder()
        independent_model.load_state_dict(payload["state_dict"], strict=True)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise LatentExtractionError(
            "Independent checkpoint reload failed"
        ) from exc
    independent_model.eval()

    checks: list[dict[str, Any]] = []
    for partition, ids, features, saved in (
        (
            "TRAIN",
            training_data.training_ids,
            training_data.training_values,
            vectors.training,
        ),
        (
            "VALIDATION",
            training_data.validation_ids,
            training_data.validation_values,
            vectors.validation,
        ),
    ):
        indices = _sample_indices(len(ids))
        selected = features[list(indices)]
        with torch.inference_mode():
            independently_calculated = independent_model.encoder(selected)
        expected = saved.vectors[list(indices)]
        if not torch.allclose(
            independently_calculated,
            expected,
            rtol=0.0,
            atol=1e-6,
        ):
            raise LatentExtractionError(
                f"Independent {partition} encoder checks do not match saved vectors"
            )
        for index, actual in zip(indices, independently_calculated):
            checks.append(
                {
                    "partition": partition,
                    "window_id": ids[index],
                    "index": index,
                    "max_absolute_difference": float(
                        (actual - saved.vectors[index]).abs().max().item()
                    ),
                }
            )
    return checks


def _csv_text(partition: str, values: LatentPartition) -> str:
    output = tempfile.SpooledTemporaryFile(
        mode="w+",
        newline="",
        encoding="utf-8",
    )
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["window_id", "partition"] + [
        f"latent_{index:02d}" for index in range(LATENT_DIM)
    ])
    for window_id, vector in zip(values.window_ids, values.vectors.tolist()):
        writer.writerow([window_id, partition] + [float(value) for value in vector])
    output.seek(0)
    result = output.read()
    output.close()
    return result


def _validate_serialized_partition(
    path: Path,
    partition: str,
    expected: LatentPartition,
) -> None:
    expected_columns = ["window_id", "partition"] + [
        f"latent_{index:02d}" for index in range(LATENT_DIM)
    ]
    try:
        with path.open(newline="", encoding="utf-8") as input_file:
            reader = csv.DictReader(input_file)
            if reader.fieldnames != expected_columns:
                raise LatentExtractionError(
                    f"{partition} output has unexpected columns"
                )
            rows = list(reader)
    except (OSError, csv.Error) as exc:
        raise LatentExtractionError(
            f"Cannot validate {partition} latent output"
        ) from exc
    if len(rows) != len(expected.window_ids):
        raise LatentExtractionError(f"{partition} output has missing vectors")
    observed_ids: list[str] = []
    for row, expected_id in zip(rows, expected.window_ids):
        if row.get("window_id") != expected_id or row.get("partition") != partition:
            raise LatentExtractionError(
                f"{partition} output window mapping or membership is incorrect"
            )
        observed_ids.append(row["window_id"])
        try:
            coordinates = [float(row[column]) for column in expected_columns[2:]]
        except (TypeError, ValueError) as exc:
            raise LatentExtractionError(
                f"{partition} output contains invalid coordinates"
            ) from exc
        if len(coordinates) != LATENT_DIM or not all(
            math.isfinite(coordinate) for coordinate in coordinates
        ):
            raise LatentExtractionError(
                f"{partition} output contains non-finite coordinates"
            )
    if len(observed_ids) != len(set(observed_ids)):
        raise LatentExtractionError(f"{partition} output contains duplicate IDs")


def _json_text(value: Any) -> str:
    return json.dumps(
        value,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"


def _training_artifact_hashes(artifact_directory: Path) -> dict[str, str]:
    return {
        path.name: _sha256(path)
        for path in sorted(artifact_directory.iterdir())
        if path.is_file()
    }


def _report_text(metadata: dict[str, Any]) -> str:
    samples = metadata["independent_inference_checks"]
    lines = [
        "# D014 Latent Extraction Report",
        "",
        "- Extraction only; no retraining, TEST features, outcomes, or returns used.",
        "- Checkpoint: accepted D014 epoch 23.",
        "- Feature input: accepted normalized 60-candle OHLC, candle-major "
        "`[open, high, low, close]`; normalization was not recalculated.",
        f"- TRAIN vectors: {metadata['partition_counts']['TRAIN']}",
        f"- VALIDATION vectors: {metadata['partition_counts']['VALIDATION']}",
        f"- Latent dimensions: {LATENT_DIM}",
        "- Deterministic inference repeat: "
        f"{metadata['deterministic_inference_verified']}",
        "- Checkpoint unchanged: "
        f"{metadata['checkpoint_unchanged']}",
        "- Accepted training artifacts unchanged: "
        f"{metadata['training_artifacts_unchanged']}",
        "",
        "## Independent Checkpoint Reload",
        "",
        "| Partition | Window ID | Maximum absolute difference |",
        "|---|---|---:|",
    ]
    lines.extend(
        f"| {sample['partition']} | `{sample['window_id']}` | "
        f"{sample['max_absolute_difference']:.9g} |"
        for sample in samples
    )
    lines.append("")
    return "\n".join(lines)


def extract_and_save(
    output_directory: Path = EXTRACTION_DIRECTORY,
    artifact_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> dict[str, Any]:
    """Validate accepted artifacts, extract, verify, then publish without overwrite."""
    output_directory = Path(output_directory)
    artifact_directory = Path(artifact_directory)
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite latent extraction outputs: {output_directory}"
        )
    training_artifact_hashes_before = _training_artifact_hashes(artifact_directory)
    data = load_training_data()
    _validate_extraction_inputs(data)
    model, checkpoint_metadata, checkpoint_hash = load_accepted_checkpoint(
        artifact_directory / "best_checkpoint.pt",
        artifact_directory,
        data.provenance,
    )
    state_before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    first_pass = extract_latent_vectors(data, model)
    second_pass = extract_latent_vectors(data, model)
    deterministic = (
        torch.equal(first_pass.training.vectors, second_pass.training.vectors)
        and torch.equal(first_pass.validation.vectors, second_pass.validation.vectors)
    )
    if not deterministic:
        raise LatentExtractionError("Repeated inference was not deterministic")
    vectors = first_pass
    checks = _independent_checks(
        artifact_directory / "best_checkpoint.pt",
        data,
        vectors,
    )
    checkpoint_unchanged = (
        _sha256(artifact_directory / "best_checkpoint.pt") == checkpoint_hash
        and all(
            torch.equal(state_before[name], value)
            for name, value in model.state_dict().items()
        )
    )
    if not checkpoint_unchanged:
        raise LatentExtractionError("Checkpoint or encoder state changed")
    training_artifact_hashes_after = _training_artifact_hashes(artifact_directory)
    training_artifacts_unchanged = (
        training_artifact_hashes_after == training_artifact_hashes_before
    )
    if not training_artifacts_unchanged:
        raise LatentExtractionError("Accepted training artifacts changed")

    metadata: dict[str, Any] = {
        "experiment": "D014_frozen_encoder_latent_extraction",
        "architecture": checkpoint_metadata["architecture"],
        "best_epoch": checkpoint_metadata["best_epoch"],
        "checkpoint_path": (
            artifact_directory / "best_checkpoint.pt"
        ).resolve().relative_to(Path.cwd().resolve()).as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_unchanged": checkpoint_unchanged,
        "training_artifacts_unchanged": training_artifacts_unchanged,
        "model_configuration": checkpoint_metadata["model_configuration"],
        "training_configuration": checkpoint_metadata["training_configuration"],
        "partition_counts": {
            "TRAIN": len(vectors.training.window_ids),
            "VALIDATION": len(vectors.validation.window_ids),
            "TEST_processed": 0,
            "BOUNDARY_CROSSING_processed": 0,
        },
        "latent_dimensions": LATENT_DIM,
        "feature_definition": data.provenance["feature_definition"],
        "chronological_order_verified": True,
        "input_provenance": data.provenance,
        "output_files": {},
        "deterministic_inference_verified": deterministic,
        "independent_inference_checks": checks,
    }
    output_texts = {
        "train_latent_vectors.csv": _csv_text("TRAIN", vectors.training),
        "validation_latent_vectors.csv": _csv_text(
            "VALIDATION",
            vectors.validation,
        ),
    }
    metadata["output_files"] = {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest()
        for name, text in output_texts.items()
    }
    metadata_text = _json_text(metadata)
    report_text = _report_text(metadata)

    output_directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output_directory.name}.",
        dir=output_directory.parent,
    ) as temporary_name:
        temporary_directory = Path(temporary_name)
        for filename, text in output_texts.items():
            output_path = temporary_directory / filename
            output_path.write_text(
                text,
                encoding="utf-8",
                newline="",
            )
            if filename == "train_latent_vectors.csv":
                _validate_serialized_partition(
                    output_path,
                    "TRAIN",
                    vectors.training,
                )
            elif filename == "validation_latent_vectors.csv":
                _validate_serialized_partition(
                    output_path,
                    "VALIDATION",
                    vectors.validation,
                )
        (temporary_directory / "extraction_metadata.json").write_text(
            metadata_text,
            encoding="utf-8",
            newline="",
        )
        (temporary_directory / "extraction_report.md").write_text(
            report_text,
            encoding="utf-8",
            newline="",
        )
        if output_directory.exists():
            raise FileExistsError(
                f"Refusing to overwrite latent extraction outputs: "
                f"{output_directory}"
            )
        os.rename(temporary_directory, output_directory)
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract D014 latent vectors for TRAIN and VALIDATION only."
    )
    parser.parse_args(argv)
    try:
        metadata = extract_and_save()
    except (LatentExtractionError, OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(f"TRAIN VECTORS: {metadata['partition_counts']['TRAIN']}")
    print(f"VALIDATION VECTORS: {metadata['partition_counts']['VALIDATION']}")
    print(f"LATENT DIMENSIONS: {metadata['latent_dimensions']}")
    print(f"OUTPUT: {EXTRACTION_DIRECTORY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
