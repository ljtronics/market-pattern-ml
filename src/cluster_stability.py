from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.cluster_normalized_windows import (
    MAX_ITER,
    N_CLUSTERS,
    N_INIT,
    TOLERANCE,
    ClusteringError,
    _atomic_write,
    _load_windows,
    _read_manifest,
    _sha256,
)
from src.generate_bitstamp_windows import (
    DEFAULT_WINDOW_SIZE,
    OUTPUT_PATH as MANIFEST_PATH,
    PROJECT_ROOT,
)
from src.normalize_bitstamp_windows import OUTPUT_PATH as NORMALIZED_DATASET_PATH


RANDOM_SEEDS = (42, 43, 44, 45, 46)
BASELINE_OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "kmeans_k8"
DEFAULT_OUTPUT_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "kmeans_k8_stability"
)
REPORT_FILENAME = "stability.json"


@dataclass(frozen=True)
class StabilitySummary:
    windows_processed: int
    cluster_sizes: dict[int, dict[int, int]]
    pairwise_ari: dict[str, float]
    mean_ari: float
    minimum_ari: float
    maximum_ari: float
    report_path: Path


def _overlaps_path(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def cluster_stability(
    dataset_path: Path = NORMALIZED_DATASET_PATH,
    manifest_path: Path = MANIFEST_PATH,
    output_directory: Path = DEFAULT_OUTPUT_DIRECTORY,
) -> StabilitySummary:
    """Compare K=8 assignments across the five required random seeds."""
    dataset_path = Path(dataset_path)
    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)
    resolved_output = output_directory.resolve()
    if _overlaps_path(resolved_output, BASELINE_OUTPUT_DIRECTORY.resolve()):
        raise ClusteringError(
            "Stability outputs must be separate from the accepted baseline"
        )
    if resolved_output in {
        dataset_path.resolve().parent,
        manifest_path.resolve().parent,
    }:
        raise ClusteringError(
            "Stability outputs must use a separate output directory"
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

    labels_by_seed: dict[int, np.ndarray] = {}
    cluster_sizes: dict[int, dict[int, int]] = {}
    settings = {
        "n_clusters": N_CLUSTERS,
        "n_init": N_INIT,
        "max_iter": MAX_ITER,
        "tol": TOLERANCE,
        "init": "k-means++",
        "algorithm": "lloyd",
    }
    with threadpool_limits(limits=1):
        for seed in RANDOM_SEEDS:
            labels = KMeans(random_state=seed, **settings).fit_predict(matrix)
            if len(labels) != len(expected):
                raise ClusteringError(
                    f"Seed {seed} did not assign every input window"
                )
            if np.any(labels < 0) or np.any(labels >= N_CLUSTERS):
                raise ClusteringError(
                    f"Seed {seed} produced an invalid cluster assignment"
                )
            labels_by_seed[seed] = labels
            counts = Counter(int(label) for label in labels)
            cluster_sizes[seed] = {
                cluster: counts.get(cluster, 0)
                for cluster in range(N_CLUSTERS)
            }
            if sum(cluster_sizes[seed].values()) != len(expected):
                raise ClusteringError(
                    f"Cluster sizes for seed {seed} do not sum to input count"
                )

    pairwise_ari = {
        f"{first}-{second}": float(
            adjusted_rand_score(labels_by_seed[first], labels_by_seed[second])
        )
        for first, second in combinations(RANDOM_SEEDS, 2)
    }
    scores = list(pairwise_ari.values())
    mean_ari = float(np.mean(scores))
    minimum_ari = min(scores)
    maximum_ari = max(scores)

    if (
        _sha256(dataset_path) != dataset_hash_before
        or _sha256(manifest_path) != manifest_hash_before
    ):
        raise ClusteringError(
            "Normalized dataset or manifest changed during clustering"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    run_reports = []
    for seed in RANDOM_SEEDS:
        assignments_path = output_directory / f"assignments_seed_{seed}.csv"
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
        for window_id, label, source in zip(
            window_ids,
            labels_by_seed[seed],
            provenance,
        ):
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
        _atomic_write(assignments_path, assignments_output.getvalue())
        run_reports.append(
            {
                "seed": seed,
                "cluster_sizes": {
                    str(cluster): count
                    for cluster, count in cluster_sizes[seed].items()
                },
                "assignments_path": assignments_path.name,
            }
        )

    report_path = output_directory / REPORT_FILENAME
    report = {
        "experiment": "normalized_ohlc_kmeans_cluster_stability",
        "input": {
            "normalized_dataset_path": dataset_path.resolve().as_posix(),
            "normalized_dataset_sha256": dataset_hash_before,
            "manifest_path": manifest_path.resolve().as_posix(),
            "manifest_sha256": manifest_hash_before,
            "windows_processed": len(expected),
            "window_shape": [DEFAULT_WINDOW_SIZE, 4],
            "flattened_features": DEFAULT_WINDOW_SIZE * 4,
            "field_order": ["open", "high", "low", "close"],
            "volume_included": False,
            "outcome_data_used": False,
        },
        "settings": {
            **settings,
            "random_seeds": list(RANDOM_SEEDS),
            "scikit_learn_version": sklearn.__version__,
            "native_thread_limit": 1,
        },
        "runs": run_reports,
        "pairwise_adjusted_rand_index": [
            {
                "seed_a": int(pair.split("-")[0]),
                "seed_b": int(pair.split("-")[1]),
                "ari": score,
            }
            for pair, score in pairwise_ari.items()
        ],
        "ari_summary": {
            "mean": mean_ari,
            "minimum": minimum_ari,
            "maximum": maximum_ari,
        },
    }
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
    return StabilitySummary(
        windows_processed=len(expected),
        cluster_sizes=cluster_sizes,
        pairwise_ari=pairwise_ari,
        mean_ari=mean_ari,
        minimum_ari=minimum_ari,
        maximum_ari=maximum_ari,
        report_path=report_path,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare normalized-window K=8 clustering across seeds."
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
        summary = cluster_stability(
            args.dataset,
            args.manifest,
            args.output_directory,
        )
    except (OSError, ClusteringError, ValueError) as exc:
        parser.exit(1, f"ERROR: {exc}\n")

    print(f"WINDOWS PROCESSED: {summary.windows_processed}")
    for seed in RANDOM_SEEDS:
        print(
            f"SEED {seed} CLUSTER SIZES: "
            + json.dumps(
                {
                    str(key): value
                    for key, value in summary.cluster_sizes[seed].items()
                },
                separators=(",", ":"),
            )
        )
    print(f"PAIRWISE ARI: {json.dumps(summary.pairwise_ari)}")
    print(
        "ARI MEAN/MIN/MAX: "
        f"{summary.mean_ari:.12f} / "
        f"{summary.minimum_ari:.12f} / "
        f"{summary.maximum_ari:.12f}"
    )
    print(f"REPORT: {summary.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
