from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from src.analyze_chronological_outcomes import (
    CANONICAL_DATASET_PATH,
    DEFAULT_SPLIT_BOUNDARIES_PATH,
    DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
    WINDOW_SIZE,
    Assignment,
    Candle,
    ChronologicalOutcomeError,
    _measure_outcome,
    _read_assignments,
    _read_candles,
    _read_split_boundaries,
    _sha256,
)
from src.generate_bitstamp_windows import FOUR_HOURS_SECONDS, PROJECT_ROOT


HORIZONS = (1, 6, 24)
DEFAULT_FOLDS = 5
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "walk_forward_2a_1" / "folds.json"
)


class WalkForwardError(ValueError):
    """Raised when a walk-forward input or fold is invalid."""


@dataclass(frozen=True)
class Sample:
    window_id: str
    partition: str
    source_start_row: int
    source_end_row_exclusive: int
    target_row: int
    target_return: float


@dataclass(frozen=True)
class Fold:
    fold_id: str
    horizon: int
    cutoff: int
    evaluation_end: int
    training: tuple[Sample, ...]
    evaluation: tuple[Sample, ...]


@dataclass(frozen=True)
class WalkForwardInputs:
    candles: list[Candle]
    training: list[Assignment]
    validation: list[Assignment]
    train_end: int
    validation_end: int


def _validate_inputs(
    candles: list[Candle],
    training: list[Assignment],
    validation: list[Assignment],
    train_end: int,
    validation_end: int,
) -> None:
    if not 0 < train_end < validation_end or len(candles) != validation_end:
        raise WalkForwardError("Invalid TRAIN/VALIDATION boundaries or candle count")
    gaps = [0]
    previous: int | None = None
    for candle in candles:
        timestamp = candle.timestamp_open
        if (
            not candle.valid or timestamp is None or candle.close is None
            or not math.isfinite(candle.close) or candle.close <= 0
        ):
            raise WalkForwardError("Invalid canonical candle in TRAIN/VALIDATION")
        if previous is not None and timestamp <= previous:
            raise WalkForwardError("Canonical timestamps must be strictly increasing")
        gaps.append(gaps[-1] + int(
            previous is not None and timestamp != previous + FOUR_HOURS_SECONDS
        ))
        previous = timestamp
    seen: set[str] = set()
    for partition, windows, lower, upper in (
        ("TRAIN", training, 0, train_end),
        ("VALIDATION", validation, train_end, validation_end),
    ):
        previous_start = -1
        for window in windows:
            start, end = window.source_start_row, window.source_end_row_exclusive
            if (
                window.partition != partition
                or not lower <= start < end <= upper
                or end - start != WINDOW_SIZE
                or not window.window_id
                or start <= previous_start
                or window.window_id in seen
                or gaps[end] != gaps[start + 1]
            ):
                raise WalkForwardError(
                    f"Invalid, unordered, duplicate, or discontinuous {partition} window"
                )
            previous_start = start
            seen.add(window.window_id)


def _samples(
    windows: list[Assignment],
    candles: list[Candle],
    horizon: int,
    lower: int,
    upper: int,
    partition_ends: dict[str, int],
) -> tuple[Sample, ...]:
    samples = []
    for window in windows:
        start, end = window.source_start_row, window.source_end_row_exclusive
        target_row = end + horizon - 1
        if start < lower or target_row >= upper:
            continue
        value, reason = _measure_outcome(
            candles, window, horizon, min(upper, partition_ends[window.partition])
        )
        if reason is not None:
            continue
        if value is None or not math.isfinite(value):
            raise WalkForwardError("Outcome return is missing or non-finite")
        samples.append(Sample(
            window.window_id, window.partition, start, end, target_row, value
        ))
    return tuple(samples)


def generate_folds(
    candles: list[Candle],
    training: list[Assignment],
    validation: list[Assignment],
    train_end: int,
    validation_end: int,
    horizons: tuple[int, ...] = HORIZONS,
    fold_count: int = DEFAULT_FOLDS,
) -> Iterator[Fold]:
    """Yield separate training and evaluation samples, without fitting a model."""
    if (
        not isinstance(fold_count, int)
        or isinstance(fold_count, bool)
        or fold_count < 1
        or not horizons
        or len(set(horizons)) != len(horizons)
        or any(type(h) is not int or h not in HORIZONS for h in horizons)
    ):
        raise WalkForwardError("Invalid fold count or prediction horizons")
    _validate_inputs(candles, training, validation, train_end, validation_end)
    if validation_end - train_end < fold_count:
        raise WalkForwardError("Insufficient VALIDATION rows for the requested folds")

    all_windows = training + validation
    partition_ends = {"TRAIN": train_end, "VALIDATION": validation_end}
    for fold_number in range(fold_count):
        start = train_end + (validation_end - train_end) * fold_number // fold_count
        end = train_end + (validation_end - train_end) * (fold_number + 1) // fold_count
        for horizon in horizons:
            train_samples = _samples(
                all_windows, candles, horizon, 0, start, partition_ends
            )
            evaluation_samples = _samples(
                validation, candles, horizon, start, end, partition_ends
            )
            if not train_samples or not evaluation_samples:
                raise WalkForwardError(
                    f"Insufficient eligible data for fold {fold_number + 1}, "
                    f"horizon {horizon}: training={len(train_samples)}, "
                    f"evaluation={len(evaluation_samples)}"
                )
            if any(
                sample.source_end_row_exclusive > start
                or sample.target_row >= start
                for sample in train_samples
            ) or any(
                sample.source_start_row < start or sample.target_row >= end
                for sample in evaluation_samples
            ):
                raise WalkForwardError("Fold failed leakage validation")
            yield Fold(
                f"fold_{fold_number + 1:02d}", horizon, start, end,
                train_samples, evaluation_samples,
            )


def _timestamp(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_inputs(
    canonical_path: Path = CANONICAL_DATASET_PATH,
    boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    training_path: Path = DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    validation_path: Path = DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
) -> tuple[WalkForwardInputs, dict[str, str], str | None]:
    """Load accepted TRAIN/VALIDATION inputs, without parsing TEST candles."""
    paths = {
        "canonical": Path(canonical_path),
        "boundaries": Path(boundaries_path),
        "training_assignments": Path(training_path),
        "validation_assignments": Path(validation_path),
    }
    hashes = {name: _sha256(path) for name, path in paths.items()}
    boundaries = _read_split_boundaries(paths["boundaries"])
    if hashes["canonical"] != boundaries["canonical_dataset_sha256"]:
        raise WalkForwardError("Canonical dataset checksum does not match split metadata")
    train_start, train_end = boundaries["ranges"]["TRAIN"]
    validation_start, validation_end = boundaries["ranges"]["VALIDATION"]
    if train_start != 0 or validation_start != train_end:
        raise WalkForwardError("TRAIN and VALIDATION boundaries are not contiguous")
    candles = _read_candles(paths["canonical"], validation_end)
    training = _read_assignments(
        paths["training_assignments"], "TRAIN", boundaries["canonical_dataset_path"],
        boundaries["canonical_dataset_sha256"], (0, train_end),
    )
    validation = _read_assignments(
        paths["validation_assignments"], "VALIDATION", boundaries["canonical_dataset_path"],
        boundaries["canonical_dataset_sha256"], (train_end, validation_end),
    )
    if (
        len(training) != boundaries["counts"]["TRAIN"]
        or len(validation) != boundaries["counts"]["VALIDATION"]
    ):
        raise WalkForwardError("Assignment counts do not match split metadata")
    for window in training + validation:
        expected_id = (
            f"{boundaries['canonical_dataset_sha256']}:4h:{WINDOW_SIZE}:"
            f"{candles[window.source_start_row].timestamp_open}"
        )
        if window.window_id != expected_id:
            raise WalkForwardError("Window ID does not match canonical source row")
    return (
        WalkForwardInputs(candles, training, validation, train_end, validation_end),
        hashes,
        boundaries["manifest_sha256"],
    )


def _sample_ids_sha256(samples: tuple[Sample, ...]) -> str:
    return hashlib.sha256(
        "".join(f"{sample.window_id}\n" for sample in samples).encode("utf-8")
    ).hexdigest()


def build_manifest(
    canonical_path: Path = CANONICAL_DATASET_PATH,
    boundaries_path: Path = DEFAULT_SPLIT_BOUNDARIES_PATH,
    training_path: Path = DEFAULT_TRAINING_ASSIGNMENTS_PATH,
    validation_path: Path = DEFAULT_VALIDATION_ASSIGNMENTS_PATH,
    horizons: tuple[int, ...] = HORIZONS,
    fold_count: int = DEFAULT_FOLDS,
) -> dict:
    """Build a reproducible manifest using only TRAIN/VALIDATION outcomes."""
    paths = {
        "canonical": Path(canonical_path),
        "boundaries": Path(boundaries_path),
        "training_assignments": Path(training_path),
        "validation_assignments": Path(validation_path),
    }
    inputs, hashes, manifest_sha256 = load_inputs(
        canonical_path, boundaries_path, training_path, validation_path
    )
    records = []
    for fold in generate_folds(
        inputs.candles, inputs.training, inputs.validation, inputs.train_end,
        inputs.validation_end, horizons, fold_count,
    ):
        start_timestamp = inputs.candles[fold.cutoff].timestamp_open
        end_timestamp = inputs.candles[fold.evaluation_end - 1].timestamp_open
        if start_timestamp is None or end_timestamp is None:
            raise WalkForwardError("Fold boundary has an invalid timestamp")
        records.append({
            "fold_id": fold.fold_id,
            "prediction_horizon": fold.horizon,
            "training_cutoff_row_exclusive": fold.cutoff,
            "training_cutoff_utc": _timestamp(start_timestamp),
            "training_sample_count": len(fold.training),
            "training_window_ids_sha256": _sample_ids_sha256(fold.training),
            "evaluation_start_row": fold.cutoff,
            "evaluation_end_row_exclusive": fold.evaluation_end,
            "evaluation_start_utc": _timestamp(start_timestamp),
            "evaluation_end_utc_exclusive": _timestamp(end_timestamp + FOUR_HOURS_SECONDS),
            "evaluation_sample_count": len(fold.evaluation),
            "evaluation_window_ids_sha256": _sample_ids_sha256(fold.evaluation),
            "leakage_validation": "passed",
        })
    if any(_sha256(path) != hashes[name] for name, path in paths.items()):
        raise WalkForwardError("An input changed during fold generation")
    return {
        "schema": "walk_forward_2a_1",
        "provenance_sha256": hashes,
        "manifest_sha256": manifest_sha256,
        "protocol": {
            "row_convention": "zero-based half-open",
            "fold_count": fold_count,
            "horizons": list(horizons),
            "fold_schedule": "equal-row consecutive VALIDATION blocks",
            "training": "TRAIN and earlier VALIDATION windows with partition-bounded labels before cutoff",
            "evaluation": "VALIDATION windows and targets fully contained in the block",
            "features": "raw or stateless per-window normalization; no fitted model states",
            "outcome": "close[e + h - 1] / close[e - 1] - 1; contiguous H4 candles",
            "canonical_checksum_scope": "entire file, without parsing TEST candles",
        },
        "folds": records,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate walk-forward fold manifests.")
    parser.add_argument("--canonical", type=Path, default=CANONICAL_DATASET_PATH)
    parser.add_argument("--boundaries", type=Path, default=DEFAULT_SPLIT_BOUNDARIES_PATH)
    parser.add_argument("--training", type=Path, default=DEFAULT_TRAINING_ASSIGNMENTS_PATH)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION_ASSIGNMENTS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fold-count", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--horizons", type=int, nargs="+", default=list(HORIZONS))
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(
            args.canonical, args.boundaries, args.training, args.validation,
            tuple(args.horizons), args.fold_count,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(manifest, output, indent=2, allow_nan=False)
            output.write("\n")
    except (OSError, ChronologicalOutcomeError, WalkForwardError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(f"Generated {len(manifest['folds'])} fold/horizon records in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
