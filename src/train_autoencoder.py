from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import sklearn
import threadpoolctl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.autoencoder_model import Autoencoder, INPUT_DIM, SEED
from src.generate_bitstamp_windows import DEFAULT_WINDOW_SIZE, PROJECT_ROOT
from src.normalize_bitstamp_windows import (
    NORMALIZED_FIELDS,
    OUTPUT_PATH as NORMALIZED_DATASET_PATH,
)


DEFAULT_SPLIT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chronological_validation"
)
DEFAULT_ASSIGNMENTS_PATH = DEFAULT_SPLIT_DIRECTORY / "window_assignments.csv"
DEFAULT_BOUNDARIES_PATH = DEFAULT_SPLIT_DIRECTORY / "split_boundaries.json"
DEFAULT_HELDOUT_METADATA_PATH = (
    DEFAULT_SPLIT_DIRECTORY / "heldout_assignment_metadata.json"
)
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "autoencoder_16"
)
CANONICAL_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h.csv"
MANIFEST_PATH = PROJECT_ROOT / "data" / "processed" / "bitstamp_btcusd_4h_windows.csv"

FEATURE_ORDER = ("open", "high", "low", "close")
PARTITIONS = ("TRAIN", "VALIDATION", "TEST")
EXPECTED_PARTITION_COUNTS = {
    "TRAIN": 22_006,
    "VALIDATION": 4_665,
    "TEST": 4_724,
    "BOUNDARY_CROSSING": 118,
}


class AutoencoderTrainingError(ValueError):
    """Raised when training inputs or results violate the D014 contract."""


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = SEED
    device: str = "cpu"
    batch_size: int = 256
    max_epochs: int = 200
    learning_rate: float = 0.001
    patience: int = 15
    min_delta: float = 1e-6
    num_threads: int = 1

    def __post_init__(self) -> None:
        if self.seed != SEED:
            raise ValueError(f"seed must remain {SEED}")
        if self.device != "cpu":
            raise ValueError("D014 training must use CPU")
        if self.batch_size != 256:
            raise ValueError("D014 batch_size must remain 256")
        if not 1 <= self.max_epochs <= 200:
            raise ValueError("max_epochs must be between 1 and 200")
        if self.learning_rate != 0.001:
            raise ValueError("D014 learning_rate must remain 0.001")
        if self.patience != 15:
            raise ValueError("D014 patience must remain 15")
        if self.min_delta != 1e-6:
            raise ValueError("D014 min_delta must remain 1e-6")
        if self.num_threads != 1:
            raise ValueError("D014 CPU thread count must remain 1")


@dataclass(frozen=True)
class TrainingData:
    training_ids: tuple[str, ...]
    training_values: torch.Tensor
    validation_ids: tuple[str, ...]
    validation_values: torch.Tensor
    selected_provenance: tuple[dict[str, Any], ...]
    provenance: dict[str, Any]


@dataclass
class TrainingResult:
    model: Autoencoder
    history: list[dict[str, float | int]]
    best_epoch: int
    best_validation_loss: float
    early_stopping_reason: str
    final_training_mse: float
    final_validation_mse: float


class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-6) -> None:
        if patience < 1:
            raise ValueError("patience must be positive")
        if min_delta < 0:
            raise ValueError("min_delta must not be negative")
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = math.inf
        self.best_epoch: int | None = None
        self.best_state_dict: dict[str, torch.Tensor] | None = None
        self.epochs_without_improvement = 0

    def step(
        self,
        validation_loss: float,
        epoch: int,
        model: nn.Module,
    ) -> bool:
        if not math.isfinite(validation_loss):
            raise AutoencoderTrainingError(
                f"Validation loss is not finite at epoch {epoch}"
            )
        if validation_loss < self.best_loss - self.min_delta:
            self.best_loss = validation_loss
            self.best_epoch = epoch
            self.best_state_dict = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number {value}")


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as input_file:
            result = json.load(input_file, parse_constant=_reject_json_constant)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise AutoencoderTrainingError(
            f"Cannot read {description}: {path}"
        ) from exc
    if not isinstance(result, dict):
        raise AutoencoderTrainingError(f"{description} must be a JSON object")
    return result


def _read_assignments(
    assignments_path: Path,
    boundaries: dict[str, Any],
    expected_counts: Mapping[str, int],
) -> dict[str, dict[str, Any]]:
    try:
        split_counts = boundaries["counts"]
        provenance = boundaries["provenance"]
        partition_ranges = boundaries["partitions"]
        if boundaries.get("split_planner") != "chronological_window_split":
            raise TypeError
        canonical_row_count = boundaries["canonical_row_count"]
        if not isinstance(canonical_row_count, int):
            raise TypeError
    except (KeyError, TypeError) as exc:
        raise AutoencoderTrainingError(
            "Task 3A split metadata is missing its counts or boundaries"
        ) from exc

    assignments: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    required_columns = {
        "window_id",
        "partition",
        "source_start_row",
        "source_end_row_exclusive",
        "window_size",
        "source_dataset_path",
        "source_dataset_sha256",
    }
    try:
        with assignments_path.open(
            newline="",
            encoding="utf-8-sig",
        ) as input_file:
            reader = csv.DictReader(input_file, strict=True)
            if reader.fieldnames is None or not required_columns.issubset(
                reader.fieldnames
            ):
                raise AutoencoderTrainingError(
                    "Task 3A assignments are missing required columns"
                )
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                partition = row.get("partition")
                if (
                    not window_id
                    or partition not in (*PARTITIONS, "BOUNDARY_CROSSING")
                    or window_id in assignments
                    or row.get("source_dataset_path")
                    != provenance.get("canonical_dataset_path")
                    or row.get("source_dataset_sha256")
                    != provenance.get("canonical_dataset_sha256")
                ):
                    raise AutoencoderTrainingError(
                        f"Invalid or duplicate assignment at row {row_number}"
                    )
                try:
                    start = int(row["source_start_row"])
                    end = int(row["source_end_row_exclusive"])
                    window_size = int(row["window_size"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise AutoencoderTrainingError(
                        f"Invalid source range in assignment row {row_number}"
                    ) from exc
                if (
                    start < 0
                    or end > canonical_row_count
                    or end - start != DEFAULT_WINDOW_SIZE
                    or window_size != DEFAULT_WINDOW_SIZE
                ):
                    raise AutoencoderTrainingError(
                        f"Invalid 60-candle range in assignment row {row_number}"
                    )

                wholly_contained = []
                for candidate in PARTITIONS:
                    interval = partition_ranges.get(candidate)
                    if not isinstance(interval, dict):
                        raise AutoencoderTrainingError(
                            f"Missing {candidate} row interval"
                        )
                    if (
                        start >= interval.get("start_row", -1)
                        and end <= interval.get("end_row_exclusive", -1)
                    ):
                        wholly_contained.append(candidate)
                expected_partition = (
                    wholly_contained[0] if len(wholly_contained) == 1 else None
                )
                if partition == "BOUNDARY_CROSSING":
                    if expected_partition is not None:
                        raise AutoencoderTrainingError(
                            f"Boundary-crossing assignment is contained in a "
                            f"partition: {window_id}"
                        )
                elif expected_partition != partition:
                    raise AutoencoderTrainingError(
                        f"Assignment partition conflicts with its source rows: "
                        f"{window_id}"
                    )

                assignments[window_id] = {
                    "partition": partition,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                    "source_dataset_path": row["source_dataset_path"],
                    "source_dataset_sha256": row["source_dataset_sha256"],
                }
                counts[partition] += 1
    except csv.Error as exc:
        raise AutoencoderTrainingError(
            f"Malformed Task 3A assignment CSV: {assignments_path}"
        ) from exc

    for partition, expected in expected_counts.items():
        if counts[partition] != expected or split_counts.get(
            partition.lower()
        ) != expected:
            raise AutoencoderTrainingError(
                f"Task 3A {partition} count mismatch: found {counts[partition]}, "
                f"expected {expected}"
            )
    if len(assignments) != split_counts.get("total_windows"):
        raise AutoencoderTrainingError(
            "Task 3A assignment rows do not match the total window count"
        )
    if counts["TRAIN"] + counts["VALIDATION"] + counts["TEST"] != split_counts.get(
        "assigned_windows"
    ):
        raise AutoencoderTrainingError(
            "Task 3A assigned window total does not match partition counts"
        )
    if split_counts.get("all_windows_accounted_for") is not True:
        raise AutoencoderTrainingError(
            "Task 3A metadata does not account for every window"
        )
    return assignments


def _finite_window(record: dict[str, Any], window_id: str) -> np.ndarray:
    values = record.get("normalized_ohlc")
    if not isinstance(values, list) or len(values) != DEFAULT_WINDOW_SIZE:
        raise AutoencoderTrainingError(
            f"{window_id}: expected {DEFAULT_WINDOW_SIZE} normalized candles"
        )
    for candle_index, candle in enumerate(values):
        if not isinstance(candle, list) or len(candle) != len(FEATURE_ORDER):
            raise AutoencoderTrainingError(
                f"{window_id}: candle {candle_index} must contain "
                "open, high, low, close"
            )
        if any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in candle
        ):
            raise AutoencoderTrainingError(
                f"{window_id}: non-numeric feature at candle {candle_index}"
            )
    try:
        result = np.asarray(values, dtype=np.float32)
    except (OverflowError, TypeError, ValueError) as exc:
        raise AutoencoderTrainingError(
            f"{window_id}: normalized features cannot be represented as float32"
        ) from exc
    if result.shape != (DEFAULT_WINDOW_SIZE, len(FEATURE_ORDER)):
        raise AutoencoderTrainingError(
            f"{window_id}: expected shape (60, 4), found {result.shape}"
        )
    if not np.isfinite(result).all():
        raise AutoencoderTrainingError(
            f"{window_id}: normalized features contain non-finite values"
        )
    return result.reshape(INPUT_DIM)


def load_training_data(
    normalized_dataset_path: Path = NORMALIZED_DATASET_PATH,
    assignments_path: Path = DEFAULT_ASSIGNMENTS_PATH,
    boundaries_path: Path = DEFAULT_BOUNDARIES_PATH,
    heldout_metadata_path: Path = DEFAULT_HELDOUT_METADATA_PATH,
    canonical_path: Path = CANONICAL_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
    project_root: Path = PROJECT_ROOT,
    expected_counts: Mapping[str, int] = EXPECTED_PARTITION_COUNTS,
) -> TrainingData:
    """Load only assigned TRAIN and VALIDATION features in accepted input order."""
    normalized_feature_order = tuple(
        field.removeprefix("normalized_") for field in NORMALIZED_FIELDS
    )
    if normalized_feature_order != FEATURE_ORDER:
        raise AutoencoderTrainingError(
            "Accepted normalized feature order is not candle-major OHLC"
        )
    paths = {
        "normalized_dataset": Path(normalized_dataset_path),
        "split_assignments": Path(assignments_path),
        "split_boundaries": Path(boundaries_path),
        "heldout_metadata": Path(heldout_metadata_path),
        "canonical_dataset": Path(canonical_path),
        "manifest": Path(manifest_path),
    }
    hashes_before = {name: _sha256(path) for name, path in paths.items()}
    boundaries = _read_json(paths["split_boundaries"], "Task 3A split boundaries")
    boundary_provenance = boundaries.get("provenance", {})
    if not isinstance(boundary_provenance, dict):
        raise AutoencoderTrainingError("Task 3A split provenance is invalid")
    if (
        hashes_before["canonical_dataset"]
        != boundary_provenance.get("canonical_dataset_sha256")
        or hashes_before["manifest"] != boundary_provenance.get("manifest_sha256")
    ):
        raise AutoencoderTrainingError(
            "Canonical dataset or manifest checksum does not match Task 3A"
        )

    heldout_metadata = _read_json(
        paths["heldout_metadata"],
        "accepted chronological input metadata",
    )
    heldout_source = heldout_metadata.get("source", {})
    if not isinstance(heldout_source, dict):
        raise AutoencoderTrainingError(
            "Accepted chronological input metadata has invalid provenance"
        )
    for hash_name, metadata_name in (
        ("normalized_dataset_sha256", "normalized_dataset"),
        ("split_assignments_sha256", "split_assignments"),
        ("split_boundaries_sha256", "split_boundaries"),
    ):
        if heldout_source.get(hash_name) != hashes_before[metadata_name]:
            raise AutoencoderTrainingError(
                f"{metadata_name} checksum does not match accepted metadata"
            )

    assignments = _read_assignments(
        paths["split_assignments"],
        boundaries,
        expected_counts,
    )
    selected_assignments = {
        window_id: assignment
        for window_id, assignment in assignments.items()
        if assignment["partition"] in ("TRAIN", "VALIDATION")
    }
    selected_ids: dict[str, list[str]] = {
        "TRAIN": [],
        "VALIDATION": [],
    }
    selected_values: dict[str, list[np.ndarray]] = {
        "TRAIN": [],
        "VALIDATION": [],
    }
    selected_provenance: list[dict[str, Any]] = []
    seen: set[str] = set()

    try:
        with paths["normalized_dataset"].open(encoding="utf-8") as dataset_file:
            for line_number, line in enumerate(dataset_file, start=1):
                try:
                    record = json.loads(
                        line,
                        parse_constant=_reject_json_constant,
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    raise AutoencoderTrainingError(
                        f"Invalid normalized JSON on line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise AutoencoderTrainingError(
                        f"Normalized dataset line {line_number} must be an object"
                    )
                window_id = record.get("window_id")
                if not isinstance(window_id, str) or not window_id:
                    raise AutoencoderTrainingError(
                        f"Normalized dataset line {line_number} has invalid ID"
                    )
                if window_id in seen:
                    raise AutoencoderTrainingError(
                        f"Duplicate normalized window ID: {window_id}"
                    )
                assignment = assignments.get(window_id)
                if assignment is None:
                    raise AutoencoderTrainingError(
                        f"Unknown normalized window ID: {window_id}"
                    )
                for field in ("source_dataset_path", "source_dataset_sha256"):
                    if record.get(field) != assignment[field]:
                        raise AutoencoderTrainingError(
                            f"{field} does not match Task 3A for {window_id}"
                        )
                for field in (
                    "source_start_row",
                    "source_end_row_exclusive",
                ):
                    value = record.get(field)
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value != assignment[field]
                    ):
                        raise AutoencoderTrainingError(
                            f"{field} does not match Task 3A for {window_id}"
                        )
                seen.add(window_id)

                partition = assignment["partition"]
                if partition not in selected_values:
                    continue
                flattened = _finite_window(record, window_id)
                selected_ids[partition].append(window_id)
                selected_values[partition].append(flattened)
                selected_provenance.append(
                    {
                        "window_id": window_id,
                        "partition": partition,
                        "source_start_row": assignment["source_start_row"],
                        "source_end_row_exclusive": assignment[
                            "source_end_row_exclusive"
                        ],
                        "source_dataset_path": assignment["source_dataset_path"],
                        "source_dataset_sha256": assignment[
                            "source_dataset_sha256"
                        ],
                    }
                )
    except UnicodeDecodeError as exc:
        raise AutoencoderTrainingError(
            f"Normalized dataset is not valid UTF-8: {paths['normalized_dataset']}"
        ) from exc

    if assignments.keys() != seen:
        missing_count = len(assignments.keys() - seen)
        raise AutoencoderTrainingError(
            f"Normalized dataset is missing {missing_count} assigned windows"
        )
    for partition in ("TRAIN", "VALIDATION"):
        actual = len(selected_ids[partition])
        if actual != expected_counts[partition]:
            raise AutoencoderTrainingError(
                f"{partition} feature count is {actual}; "
                f"expected {expected_counts[partition]}"
            )
        expected_ids = {
            window_id
            for window_id, assignment in selected_assignments.items()
            if assignment["partition"] == partition
        }
        if set(selected_ids[partition]) != expected_ids:
            raise AutoencoderTrainingError(
                f"{partition} feature IDs do not exactly match assignments"
            )

    hashes_after = {name: _sha256(path) for name, path in paths.items()}
    if hashes_after != hashes_before:
        raise AutoencoderTrainingError(
            "One or more training inputs changed while being loaded"
        )

    def make_tensor(partition: str) -> torch.Tensor:
        values = np.stack(selected_values[partition]).astype(np.float32, copy=False)
        if values.shape[1] != INPUT_DIM or not np.isfinite(values).all():
            raise AutoencoderTrainingError(
                f"{partition} matrix must contain finite 240-feature windows"
            )
        return torch.from_numpy(values)

    provenance = {
        "inputs": {
            name: {
                "path": path.resolve().relative_to(Path(project_root).resolve()).as_posix(),
                "sha256": hashes_before[name],
            }
            for name, path in paths.items()
        },
        "canonical_dataset_sha256": hashes_before["canonical_dataset"],
        "manifest_sha256": hashes_before["manifest"],
        "normalized_dataset_sha256": hashes_before["normalized_dataset"],
        "split_assignments_sha256": hashes_before["split_assignments"],
        "split_boundaries_sha256": hashes_before["split_boundaries"],
        "partition_row_boundaries": {
            partition: {
                "start_row": boundaries["partitions"][partition]["start_row"],
                "end_row_exclusive": boundaries["partitions"][partition][
                    "end_row_exclusive"
                ],
            }
            for partition in PARTITIONS
        },
        "window_counts": {
            **{partition.lower(): int(expected_counts[partition]) for partition in expected_counts},
            "loaded_train_windows": len(selected_ids["TRAIN"]),
            "loaded_validation_windows": len(selected_ids["VALIDATION"]),
            "used_test_windows": 0,
            "used_boundary_crossing_windows": 0,
        },
        "selected_window_ids_sha256": {
            partition.lower(): hashlib.sha256(
                ("\n".join(selected_ids[partition]) + "\n").encode("utf-8")
            ).hexdigest()
            for partition in ("TRAIN", "VALIDATION")
        },
        "feature_definition": {
            "window_shape": [DEFAULT_WINDOW_SIZE, len(FEATURE_ORDER)],
            "flattened_features": INPUT_DIM,
            "field_order": list(FEATURE_ORDER),
            "flattening_order": (
                "candle-major; each candle is open, high, low, close"
            ),
            "normalization": (
                "Accepted per-window first-candle-close normalized OHLC; "
                "no normalization recalculated."
            ),
            "volume_included": False,
        },
    }
    return TrainingData(
        training_ids=tuple(selected_ids["TRAIN"]),
        training_values=make_tensor("TRAIN"),
        validation_ids=tuple(selected_ids["VALIDATION"]),
        validation_values=make_tensor("VALIDATION"),
        selected_provenance=tuple(selected_provenance),
        provenance=provenance,
    )


def _validate_matrix(values: torch.Tensor, name: str) -> None:
    if not isinstance(values, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if values.ndim != 2 or values.shape[1] != INPUT_DIM or values.shape[0] == 0:
        raise ValueError(
            f"{name} must have non-empty shape (n, {INPUT_DIM}); "
            f"received {tuple(values.shape)}"
        )
    if values.dtype != torch.float32:
        raise TypeError(f"{name} must have dtype torch.float32")
    if values.device.type != "cpu":
        raise ValueError(f"{name} must be on CPU")
    if not torch.isfinite(values).all().item():
        raise ValueError(f"{name} contains non-finite values")


def configure_determinism(config: TrainingConfig) -> None:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.num_threads)
    torch.use_deterministic_algorithms(True)


def evaluate_reconstruction_mse(
    model: nn.Module,
    values: torch.Tensor,
    batch_size: int = 256,
) -> float:
    _validate_matrix(values, "evaluation values")
    model.eval()
    loader = DataLoader(
        TensorDataset(values),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    squared_error_sum = 0.0
    sample_count = 0
    criterion = nn.MSELoss(reduction="mean")
    with torch.no_grad():
        for (batch,) in loader:
            reconstruction = model(batch)
            if reconstruction.shape != batch.shape:
                raise AutoencoderTrainingError(
                    "Autoencoder reconstruction shape does not match input"
                )
            if not torch.isfinite(reconstruction).all().item():
                raise AutoencoderTrainingError(
                    "Autoencoder produced a non-finite reconstruction"
                )
            squared_error_sum += float(criterion(reconstruction, batch).item()) * len(
                batch
            )
            sample_count += len(batch)
    return squared_error_sum / sample_count


def train_autoencoder(
    training_values: torch.Tensor,
    validation_values: torch.Tensor,
    config: TrainingConfig = TrainingConfig(),
) -> TrainingResult:
    _validate_matrix(training_values, "training values")
    _validate_matrix(validation_values, "validation values")
    configure_determinism(config)
    model = Autoencoder()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.MSELoss(reduction="mean")
    sampler_generator = torch.Generator(device="cpu")
    sampler_generator.manual_seed(config.seed)
    training_loader = DataLoader(
        TensorDataset(training_values),
        batch_size=config.batch_size,
        shuffle=True,
        generator=sampler_generator,
        drop_last=False,
        num_workers=0,
    )
    early_stopping = EarlyStopping(
        patience=config.patience,
        min_delta=config.min_delta,
    )
    history: list[dict[str, float | int]] = []

    with threadpoolctl.threadpool_limits(limits=config.num_threads):
        for epoch in range(1, config.max_epochs + 1):
            model.train()
            squared_error_sum = 0.0
            sample_count = 0
            for (batch,) in training_loader:
                optimizer.zero_grad(set_to_none=True)
                reconstruction = model(batch)
                loss = criterion(reconstruction, batch)
                loss.backward()
                optimizer.step()
                squared_error_sum += float(loss.item()) * len(batch)
                sample_count += len(batch)
            training_loss = squared_error_sum / sample_count
            validation_loss = evaluate_reconstruction_mse(
                model,
                validation_values,
                config.batch_size,
            )
            history.append(
                {
                    "epoch": epoch,
                    "training_reconstruction_mse": training_loss,
                    "validation_reconstruction_mse": validation_loss,
                }
            )
            if early_stopping.step(validation_loss, epoch, model):
                break

    if early_stopping.best_state_dict is None or early_stopping.best_epoch is None:
        raise AutoencoderTrainingError("Training did not produce a best checkpoint")
    model.load_state_dict(early_stopping.best_state_dict)
    model.eval()
    final_training_mse = evaluate_reconstruction_mse(
        model,
        training_values,
        config.batch_size,
    )
    final_validation_mse = evaluate_reconstruction_mse(
        model,
        validation_values,
        config.batch_size,
    )
    reason = (
        "patience_exhausted"
        if early_stopping.epochs_without_improvement >= config.patience
        else "maximum_epochs_reached"
    )
    return TrainingResult(
        model=model,
        history=history,
        best_epoch=early_stopping.best_epoch,
        best_validation_loss=early_stopping.best_loss,
        early_stopping_reason=reason,
        final_training_mse=final_training_mse,
        final_validation_mse=final_validation_mse,
    )


def _state_dicts_equal(
    first: Mapping[str, torch.Tensor],
    second: Mapping[str, torch.Tensor],
) -> bool:
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def _environment_metadata(config: TrainingConfig) -> dict[str, Any]:
    with threadpoolctl.threadpool_limits(limits=config.num_threads):
        native_pools = [
            {
                key: item.get(key)
                for key in ("user_api", "internal_api", "prefix", "version", "num_threads")
            }
            for item in threadpoolctl.threadpool_info()
        ]
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "pytorch_version": str(torch.__version__),
        "pytorch_build": {
            "cuda_version": torch.version.cuda,
            "git_version": torch.version.git_version,
        },
        "numpy_version": np.__version__,
        "scikit_learn_version": sklearn.__version__,
        "threadpoolctl_version": threadpoolctl.__version__,
        "cpu": {
            "processor": platform.processor(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "torch_intraop_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "native_thread_pools_limited_to": config.num_threads,
            "native_thread_pools": native_pools,
        },
    }


def _example_errors(
    model: Autoencoder,
    window_ids: tuple[str, ...],
    values: torch.Tensor,
    partition: str,
) -> list[dict[str, Any]]:
    selected_indices = sorted({0, len(window_ids) // 2, len(window_ids) - 1})
    model.eval()
    examples = []
    with torch.no_grad():
        for index in selected_indices:
            source = values[index : index + 1]
            reconstruction = model(source)
            if not torch.isfinite(reconstruction).all().item():
                raise AutoencoderTrainingError(
                    f"{partition} reconstruction is non-finite for "
                    f"{window_ids[index]}"
                )
            mse = float(torch.mean((reconstruction - source) ** 2).item())
            examples.append(
                {
                    "partition": partition,
                    "window_id": window_ids[index],
                    "reconstruction_mse": mse,
                }
            )
    return examples


def _json_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        indent=2,
    ) + "\n"


def _provenance_csv(rows: tuple[dict[str, Any], ...]) -> str:
    buffer = io.StringIO(newline="")
    columns = [
        "window_id",
        "partition",
        "source_start_row",
        "source_end_row_exclusive",
        "source_dataset_path",
        "source_dataset_sha256",
    ]
    writer = csv.DictWriter(
        buffer,
        fieldnames=columns,
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _history_csv(history: list[dict[str, float | int]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        buffer,
        fieldnames=[
            "epoch",
            "training_reconstruction_mse",
            "validation_reconstruction_mse",
        ],
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(history)
    return buffer.getvalue()


def _build_report(metadata: dict[str, Any], examples: list[dict[str, Any]]) -> str:
    config = metadata["training_configuration"]
    environment = metadata["environment"]
    counts = metadata["dataset_provenance"]["window_counts"]
    lines = [
        "# D014 Autoencoder Training Report",
        "",
        "Reconstruction learning only. No TEST features, TEST outcomes, future "
        "returns, or latent-vector exports were used or generated.",
        "",
        "## Data isolation",
        "",
        f"- TRAIN windows: {counts['loaded_train_windows']:,}",
        f"- VALIDATION windows: {counts['loaded_validation_windows']:,}",
        f"- TEST windows used: {counts['used_test_windows']}",
        f"- Boundary-crossing windows used: "
        f"{counts['used_boundary_crossing_windows']}",
        "- Feature order: candle-major `[open, high, low, close]`",
        "- Input: accepted normalized 60 × 4 OHLC windows; normalization was "
        "not recalculated",
        "",
        "## Training configuration",
        "",
        f"- Seed: {config['seed']}",
        f"- Device: {config['device']}",
        f"- Batch size: {config['batch_size']} (final partial batch retained)",
        f"- Maximum epochs: {config['max_epochs']}",
        f"- Loss: {config['loss']}",
        f"- Optimizer: {config['optimizer']}",
        f"- Learning rate: {config['learning_rate']}",
        f"- Early stopping: patience={config['patience']}, "
        f"min_delta={config['min_delta']}",
        "- Deterministic PyTorch algorithms: enabled",
        f"- CPU threads: {environment['cpu']['torch_intraop_threads']} intra-op; "
        f"native pools limited to {environment['cpu']['native_thread_pools_limited_to']}",
        "",
        "## Results",
        "",
        f"- Best validation epoch: {metadata['best_epoch']}",
        f"- Best validation MSE: {metadata['best_validation_loss']:.12g}",
        f"- Final TRAIN reconstruction MSE: "
        f"{metadata['final_training_mse']:.12g}",
        f"- Final VALIDATION reconstruction MSE: "
        f"{metadata['final_validation_mse']:.12g}",
        f"- Total epochs executed: {metadata['total_epochs_executed']}",
        f"- Early-stopping reason: `{metadata['early_stopping_reason']}`",
        f"- Repeated full-data run identical: "
        f"{metadata['determinism_verification']['identical']}",
        "",
        "## Deterministically selected reconstruction examples",
        "",
        "| Partition | Window ID | Reconstruction MSE |",
        "|---|---|---:|",
    ]
    for example in examples:
        lines.append(
            f"| {example['partition']} | `{example['window_id']}` | "
            f"{example['reconstruction_mse']:.12g} |"
        )
    lines.extend(
        [
            "",
            "## Environment",
            "",
            f"- Python: {environment['python_version']}",
            f"- PyTorch: {environment['pytorch_version']}",
            f"- NumPy: {environment['numpy_version']}",
            f"- scikit-learn: {environment['scikit_learn_version']}",
            f"- threadpoolctl: {environment['threadpoolctl_version']}",
            f"- CPU: {environment['cpu']['processor'] or environment['cpu']['machine']}",
            "",
            "These MSE values describe reconstruction fit only and do not "
            "establish predictive utility.",
            "",
        ]
    )
    return "\n".join(lines)


def save_training_artifacts(
    output_directory: Path,
    data: TrainingData,
    result: TrainingResult,
    config: TrainingConfig,
    determinism_verified: bool,
) -> dict[str, Any]:
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {output_directory}"
        )
    output_directory.parent.mkdir(parents=True, exist_ok=True)

    run_metadata: dict[str, Any] = {
        "experiment": "D014_train_only_autoencoder_reconstruction",
        "architecture": "240 -> 128 -> 64 -> 16 -> 64 -> 128 -> 240",
        "training_configuration": {
            **asdict(config),
            "loss": "mean squared error",
            "optimizer": "Adam",
            "shuffle": True,
            "keep_final_partial_batch": True,
            "deterministic_algorithms": True,
            "random_seeds": {
                "python": config.seed,
                "numpy": config.seed,
                "pytorch": config.seed,
                "training_sampler": config.seed,
            },
        },
        "model_configuration": {
            "input_features": INPUT_DIM,
            "encoder": [INPUT_DIM, 128, 64, 16],
            "decoder": [16, 64, 128, INPUT_DIM],
            "activation": "ReLU after hidden linear layers",
            "latent_activation": "linear",
            "output_activation": "linear",
            "parameter_dtype": "float32",
        },
        "environment": _environment_metadata(config),
        "dataset_provenance": data.provenance,
        "best_epoch": result.best_epoch,
        "best_validation_loss": result.best_validation_loss,
        "final_training_mse": result.final_training_mse,
        "final_validation_mse": result.final_validation_mse,
        "total_epochs_executed": len(result.history),
        "early_stopping_reason": result.early_stopping_reason,
        "determinism_verification": {
            "method": "two full TRAIN/VALIDATION runs with the same seed/config",
            "identical": determinism_verified,
        },
    }
    examples = _example_errors(
        result.model,
        data.training_ids,
        data.training_values,
        "TRAIN",
    ) + _example_errors(
        result.model,
        data.validation_ids,
        data.validation_values,
        "VALIDATION",
    )
    report = _build_report(run_metadata, examples)

    with tempfile.TemporaryDirectory(
        prefix=f".{output_directory.name}.",
        dir=output_directory.parent,
    ) as temporary_directory:
        temporary_path = Path(temporary_directory)
        (temporary_path / "training_config.json").write_text(
            _json_text(run_metadata["training_configuration"]),
            encoding="utf-8",
        )
        (temporary_path / "environment.json").write_text(
            _json_text(run_metadata["environment"]),
            encoding="utf-8",
        )
        (temporary_path / "dataset_provenance.json").write_text(
            _json_text(data.provenance),
            encoding="utf-8",
        )
        (temporary_path / "selected_window_provenance.csv").write_text(
            _provenance_csv(data.selected_provenance),
            encoding="utf-8",
            newline="",
        )
        (temporary_path / "training_history.csv").write_text(
            _history_csv(result.history),
            encoding="utf-8",
            newline="",
        )
        (temporary_path / "reconstruction_examples.json").write_text(
            _json_text(examples),
            encoding="utf-8",
        )
        (temporary_path / "training_report.md").write_text(
            report,
            encoding="utf-8",
            newline="",
        )
        torch.save(
            {
                "state_dict": {
                    name: value.detach().cpu()
                    for name, value in result.model.state_dict().items()
                },
                "metadata": run_metadata,
            },
            temporary_path / "best_checkpoint.pt",
        )
        os.rename(temporary_path, output_directory)
    return run_metadata


def load_best_checkpoint(
    checkpoint_path: Path,
) -> tuple[Autoencoder, dict[str, Any]]:
    """Load a trusted-format state dictionary using PyTorch's safe loader."""
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(payload, dict) or set(payload) != {"state_dict", "metadata"}:
        raise AutoencoderTrainingError("Checkpoint payload has an invalid shape")
    state_dict = payload["state_dict"]
    metadata = payload["metadata"]
    if not isinstance(state_dict, dict) or not isinstance(metadata, dict):
        raise AutoencoderTrainingError("Checkpoint contents are invalid")
    model = Autoencoder()
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def train_and_save(
    config: TrainingConfig = TrainingConfig(),
) -> dict[str, Any]:
    if DEFAULT_OUTPUT_DIRECTORY.exists():
        raise FileExistsError(
            "Refusing to overwrite existing output directory: "
            f"{DEFAULT_OUTPUT_DIRECTORY}"
        )
    data = load_training_data()
    first_result = train_autoencoder(
        data.training_values,
        data.validation_values,
        config,
    )
    repeated_result = train_autoencoder(
        data.training_values,
        data.validation_values,
        config,
    )
    identical = (
        first_result.history == repeated_result.history
        and first_result.best_epoch == repeated_result.best_epoch
        and first_result.best_validation_loss
        == repeated_result.best_validation_loss
        and first_result.final_training_mse == repeated_result.final_training_mse
        and first_result.final_validation_mse
        == repeated_result.final_validation_mse
        and _state_dicts_equal(
            first_result.model.state_dict(),
            repeated_result.model.state_dict(),
        )
    )
    if not identical:
        raise AutoencoderTrainingError(
            "Repeated full-data training runs were not identical"
        )
    return save_training_artifacts(
        DEFAULT_OUTPUT_DIRECTORY,
        data,
        first_result,
        config,
        determinism_verified=identical,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train the D014 autoencoder on TRAIN with VALIDATION stopping."
    )
    parser.parse_args(argv)
    try:
        metadata = train_and_save()
    except (AutoencoderTrainingError, OSError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(f"TRAIN WINDOWS: {metadata['dataset_provenance']['window_counts']['loaded_train_windows']}")
    print(
        "VALIDATION WINDOWS: "
        f"{metadata['dataset_provenance']['window_counts']['loaded_validation_windows']}"
    )
    print(f"BEST EPOCH: {metadata['best_epoch']}")
    print(f"BEST VALIDATION MSE: {metadata['best_validation_loss']:.12g}")
    print(f"FINAL TRAIN MSE: {metadata['final_training_mse']:.12g}")
    print(f"FINAL VALIDATION MSE: {metadata['final_validation_mse']:.12g}")
    print(f"EPOCHS EXECUTED: {metadata['total_epochs_executed']}")
    print(f"EARLY STOPPING: {metadata['early_stopping_reason']}")
    print(f"DETERMINISM VERIFIED: {metadata['determinism_verification']['identical']}")
    print(f"OUTPUT: {DEFAULT_OUTPUT_DIRECTORY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
