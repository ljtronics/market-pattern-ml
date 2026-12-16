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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from src.generate_bitstamp_windows import (
    DEFAULT_WINDOW_SIZE,
    OUTPUT_PATH as MANIFEST_PATH,
    PROJECT_ROOT,
)
from src.normalize_bitstamp_windows import OUTPUT_PATH as NORMALIZED_DATASET_PATH


N_CLUSTERS = 8
RANDOM_SEED = 42
N_INIT = 10
MAX_ITER = 300
TOLERANCE = 1e-4
KMEANS_SETTINGS = {
    "n_clusters": N_CLUSTERS,
    "random_state": RANDOM_SEED,
    "n_init": N_INIT,
    "max_iter": MAX_ITER,
    "tol": TOLERANCE,
    "init": "k-means++",
    "algorithm": "lloyd",
}
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "kmeans_k8"
)
ASSIGNMENTS_FILENAME = "assignments.csv"
REPORT_FILENAME = "experiment.json"
_MANIFEST_COLUMNS = {
    "window_id",
    "source_dataset_path",
    "source_dataset_sha256",
    "source_start_row",
    "source_end_row_exclusive",
    "window_size",
}


class ClusteringError(ValueError):
    """Raised when normalized windows cannot safely be clustered."""


@dataclass(frozen=True)
class ClusteringSummary:
    windows_processed: int
    cluster_sizes: dict[int, int]
    inertia: float
    assignments_path: Path
    report_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON number {value}")


def _read_manifest(path: Path) -> dict[str, dict[str, Any]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as manifest_file:
            reader = csv.DictReader(manifest_file, strict=True)
            if (
                reader.fieldnames is None
                or not _MANIFEST_COLUMNS.issubset(reader.fieldnames)
            ):
                raise ClusteringError(
                    "Manifest is missing required provenance columns"
                )

            expected: dict[str, dict[str, Any]] = {}
            source_path: str | None = None
            source_hash: str | None = None
            for row_number, row in enumerate(reader, start=2):
                window_id = row.get("window_id")
                dataset_path = row.get("source_dataset_path")
                dataset_hash = row.get("source_dataset_sha256")
                if not window_id or not dataset_path or not dataset_hash:
                    raise ClusteringError(
                        f"Manifest row {row_number} has incomplete provenance"
                    )
                if source_path is None:
                    source_path, source_hash = dataset_path, dataset_hash
                if dataset_path != source_path or dataset_hash != source_hash:
                    raise ClusteringError(
                        f"Inconsistent source identity in manifest row "
                        f"{row_number}"
                    )
                if window_id in expected:
                    raise ClusteringError(
                        f"Duplicate window_id in manifest: {window_id}"
                    )
                try:
                    start = int(row["source_start_row"])
                    end = int(row["source_end_row_exclusive"])
                    window_size = int(row["window_size"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ClusteringError(
                        f"Invalid source range in manifest row {row_number}"
                    ) from exc
                if (
                    start < 0
                    or end - start != DEFAULT_WINDOW_SIZE
                    or window_size != DEFAULT_WINDOW_SIZE
                ):
                    raise ClusteringError(
                        f"Manifest row {row_number} is not a valid "
                        f"{DEFAULT_WINDOW_SIZE}-candle window"
                    )
                expected[window_id] = {
                    "source_dataset_path": dataset_path,
                    "source_dataset_sha256": dataset_hash,
                    "source_start_row": start,
                    "source_end_row_exclusive": end,
                }
    except csv.Error as exc:
        raise ClusteringError(f"Malformed manifest: {path}") from exc

    if not expected:
        raise ClusteringError("Manifest contains no windows")
    return expected


def _finite_window(record: dict[str, Any], line_number: int) -> list[float]:
    values = record.get("normalized_ohlc")
    if not isinstance(values, list) or len(values) != DEFAULT_WINDOW_SIZE:
        raise ClusteringError(
            f"Normalized dataset line {line_number} must contain exactly "
            f"{DEFAULT_WINDOW_SIZE} candles"
        )

    flattened: list[float] = []
    for candle_index, candle in enumerate(values):
        if not isinstance(candle, list) or len(candle) != 4:
            raise ClusteringError(
                f"Normalized dataset line {line_number}, candle "
                f"{candle_index} must contain four OHLC values"
            )
        for value in candle:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ClusteringError(
                    f"Normalized dataset line {line_number} contains a "
                    "non-numeric OHLC value"
                )
            try:
                number = float(value)
            except (OverflowError, ValueError) as exc:
                raise ClusteringError(
                    f"Normalized dataset line {line_number} contains an "
                    "unrepresentable OHLC value"
                ) from exc
            if not math.isfinite(number):
                raise ClusteringError(
                    f"Normalized dataset line {line_number} contains a "
                    "non-finite OHLC value"
                )
            flattened.append(number)
    return flattened


def _load_windows(
    dataset_path: Path,
    expected: dict[str, dict[str, Any]],
) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    window_ids: list[str] = []
    matrix: list[list[float]] = []
    provenance: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        with dataset_path.open(encoding="utf-8") as dataset_file:
            for line_number, line in enumerate(dataset_file, start=1):
                try:
                    record = json.loads(
                        line,
                        parse_constant=_reject_json_constant,
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ClusteringError(
                        f"Invalid JSON on normalized dataset line {line_number}"
                    ) from exc
                if not isinstance(record, dict):
                    raise ClusteringError(
                        f"Normalized dataset line {line_number} must be an "
                        "object"
                    )
                window_id = record.get("window_id")
                if not isinstance(window_id, str) or not window_id:
                    raise ClusteringError(
                        f"Normalized dataset line {line_number} has an "
                        "invalid window_id"
                    )
                if window_id in seen:
                    raise ClusteringError(
                        f"Duplicate window_id in normalized dataset: "
                        f"{window_id}"
                    )
                expected_provenance = expected.get(window_id)
                if expected_provenance is None:
                    raise ClusteringError(
                        f"Unknown window_id in normalized dataset: {window_id}"
                    )
                for field, expected_value in expected_provenance.items():
                    actual_value = record.get(field)
                    if field in {
                        "source_start_row",
                        "source_end_row_exclusive",
                    }:
                        if isinstance(actual_value, bool) or not isinstance(
                            actual_value, int
                        ):
                            raise ClusteringError(
                                f"Invalid {field} for window_id {window_id}"
                            )
                    if actual_value != expected_value:
                        raise ClusteringError(
                            f"{field} does not match the manifest for "
                            f"window_id {window_id}"
                        )

                seen.add(window_id)
                window_ids.append(window_id)
                matrix.append(_finite_window(record, line_number))
                provenance.append(expected_provenance)
    except UnicodeDecodeError as exc:
        raise ClusteringError(
            f"Normalized dataset is not valid UTF-8: {dataset_path}"
        ) from exc

    missing = expected.keys() - seen
    if missing:
        raise ClusteringError(
            f"Normalized dataset is missing {len(missing)} manifest window(s)"
        )
    return window_ids, np.asarray(matrix, dtype=np.float64), provenance


def _non_overlapping_episode_ids(
    window_ids: list[str],
    provenance: list[dict[str, Any]],
    labels: np.ndarray,
    cluster: int,
) -> list[str]:
    candidates = [
        (
            provenance[index]["source_end_row_exclusive"],
            provenance[index]["source_start_row"],
            window_ids[index],
        )
        for index, label in enumerate(labels)
        if int(label) == cluster
    ]
    candidates.sort()
    selected: list[str] = []
    previous_end = -1
    for end, start, window_id in candidates:
        if start >= previous_end:
            selected.append(window_id)
            previous_end = end
    return selected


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


def cluster_normalized_windows(
    dataset_path: Path = NORMALIZED_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> ClusteringSummary:
    """Fit the reproducible K=8 baseline to flattened normalized OHLC windows."""
    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)
    if output_directory.resolve() in {
        dataset_path.resolve().parent,
        manifest_path.resolve().parent,
    }:
        raise ClusteringError(
            "Clustering outputs must use a separate output directory"
        )

    dataset_hash_before = _sha256(dataset_path)
    manifest_hash_before = _sha256(manifest_path)
    expected = _read_manifest(manifest_path)
    window_ids, matrix, provenance = _load_windows(dataset_path, expected)
    if len(window_ids) < N_CLUSTERS:
        raise ClusteringError(
            f"K-means requires at least {N_CLUSTERS} input windows"
        )
    if matrix.shape != (len(expected), DEFAULT_WINDOW_SIZE * 4):
        raise ClusteringError(
            f"Expected an N x {DEFAULT_WINDOW_SIZE * 4} input matrix"
        )
    if not np.isfinite(matrix).all():
        raise ClusteringError("Input matrix contains non-finite values")

    settings = KMEANS_SETTINGS.copy()
    model = KMeans(**settings)
    with threadpool_limits(limits=1):
        labels = model.fit_predict(matrix)
        distances = model.transform(matrix)
    centroids = model.cluster_centers_
    if len(labels) != len(expected) or len(set(window_ids)) != len(expected):
        raise ClusteringError("Not every expected window was assigned once")
    if centroids.shape != (N_CLUSTERS, DEFAULT_WINDOW_SIZE * 4):
        raise ClusteringError("K-means did not produce exactly eight centroids")
    if not np.isfinite(centroids).all() or not math.isfinite(model.inertia_):
        raise ClusteringError("K-means produced non-finite results")
    if np.any(labels < 0) or np.any(labels >= N_CLUSTERS):
        raise ClusteringError("K-means produced an invalid cluster assignment")

    sizes = Counter(int(label) for label in labels)
    cluster_sizes = {
        cluster: sizes.get(cluster, 0) for cluster in range(N_CLUSTERS)
    }
    if sum(cluster_sizes.values()) != len(expected):
        raise ClusteringError("Cluster sizes do not sum to the input count")

    cluster_reports = []
    for cluster in range(N_CLUSTERS):
        episode_ids = _non_overlapping_episode_ids(
            window_ids,
            provenance,
            labels,
            cluster,
        )
        members = [
            index
            for index, label in enumerate(labels)
            if int(label) == cluster
        ]
        nearest_members = sorted(
            members,
            key=lambda index: (
                float(distances[index, cluster]),
                window_ids[index],
            ),
        )[:3]
        cluster_reports.append(
            {
                "cluster": cluster,
                "window_count": cluster_sizes[cluster],
                "distinct_non_overlapping_episode_count": len(episode_ids),
                "non_overlapping_episode_window_ids": episode_ids,
                "nearest_members": [
                    {
                        "window_id": window_ids[index],
                        "distance": float(distances[index, cluster]),
                    }
                    for index in nearest_members
                ],
                "centroid_ohlc": centroids[cluster]
                .reshape(DEFAULT_WINDOW_SIZE, 4)
                .tolist(),
            }
        )

    if (
        _sha256(dataset_path) != dataset_hash_before
        or _sha256(manifest_path) != manifest_hash_before
    ):
        raise ClusteringError(
            "Normalized dataset or manifest changed during clustering"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    assignments_path = output_directory / ASSIGNMENTS_FILENAME
    report_path = output_directory / REPORT_FILENAME
    assignments_output = io.StringIO(newline="")
    writer = csv.writer(assignments_output)
    writer.writerow(
        [
            "window_id",
            "cluster",
            "source_dataset_path",
            "source_dataset_sha256",
            "source_start_row",
            "source_end_row_exclusive",
        ]
    )
    for window_id, label, source in zip(window_ids, labels, provenance):
        writer.writerow(
            [
                window_id,
                int(label),
                source["source_dataset_path"],
                source["source_dataset_sha256"],
                source["source_start_row"],
                source["source_end_row_exclusive"],
            ]
        )

    report = {
        "experiment": "normalized_ohlc_kmeans_baseline",
        "input": {
            "normalized_dataset_path": dataset_path.resolve().as_posix(),
            "normalized_dataset_sha256": dataset_hash_before,
            "source_dataset_path": next(iter(expected.values()))[
                "source_dataset_path"
            ],
            "source_dataset_sha256": next(iter(expected.values()))[
                "source_dataset_sha256"
            ],
            "manifest_path": manifest_path.resolve().as_posix(),
            "manifest_sha256": manifest_hash_before,
            "windows_processed": len(expected),
            "window_shape": [DEFAULT_WINDOW_SIZE, 4],
            "flattened_features": DEFAULT_WINDOW_SIZE * 4,
            "field_order": ["open", "high", "low", "close"],
            "volume_included": False,
            "additional_scaling_or_weighting": False,
        },
        "settings": {
            **settings,
            "scikit_learn_version": sklearn.__version__,
            "native_thread_limit": 1,
        },
        "inertia": float(model.inertia_),
        "clusters": cluster_reports,
        "assignments_path": assignments_path.name,
    }
    _atomic_write(
        assignments_path,
        assignments_output.getvalue(),
    )
    _atomic_write(
        report_path,
        json.dumps(
            report,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n",
    )
    return ClusteringSummary(
        windows_processed=len(expected),
        cluster_sizes=cluster_sizes,
        inertia=float(model.inertia_),
        assignments_path=assignments_path,
        report_path=report_path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cluster normalized 60-candle OHLC windows with K-means."
    )
    parser.add_argument("--dataset", type=Path, default=NORMALIZED_DATASET_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
    )
    args = parser.parse_args(argv)
    try:
        summary = cluster_normalized_windows(
            args.dataset,
            args.manifest,
            args.output_directory,
        )
    except (OSError, ClusteringError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(f"WINDOWS PROCESSED: {summary.windows_processed}")
    print(
        "CLUSTER SIZES: "
        + json.dumps(
            {str(key): value for key, value in summary.cluster_sizes.items()},
            separators=(",", ":"),
        )
    )
    print(f"INERTIA: {summary.inertia}")
    print(f"ASSIGNMENTS: {summary.assignments_path}")
    print(f"REPORT: {summary.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
