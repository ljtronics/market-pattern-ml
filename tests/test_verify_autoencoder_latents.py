import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.autoencoder_model import LATENT_DIM
from src.verify_autoencoder_latents import (
    FLOAT32_INFERENCE_TOLERANCE,
    NEAR_DUPLICATE_TOLERANCE,
    NEAR_ZERO_VARIANCE_THRESHOLD,
    LatentVerificationError,
    _read_latent_csv,
    _validate_extraction_metadata,
    dimension_statistics,
    duplicate_summary,
    euclidean_distance,
    reconstruction_mse,
    sample_pair_indices,
    vector_norm_summary,
)


class TestVerifyAutoencoderLatents(unittest.TestCase):
    def test_dimension_statistics_and_zero_variance_threshold(self):
        values = np.zeros((3, LATENT_DIM), dtype=np.float64)
        values[:, 0] = [0.0, 1.0, 2.0]
        values[:, 1] = 7.0

        stats = dimension_statistics(values)

        self.assertEqual(len(stats), LATENT_DIM)
        self.assertEqual(stats[0]["mean"], 1.0)
        self.assertAlmostEqual(stats[0]["standard_deviation"], np.sqrt(2.0 / 3.0))
        self.assertEqual(stats[0]["minimum"], 0.0)
        self.assertEqual(stats[0]["maximum"], 2.0)
        self.assertAlmostEqual(stats[0]["variance"], 2.0 / 3.0)
        self.assertFalse(stats[0]["near_zero_variance"])
        self.assertEqual(stats[1]["variance"], 0.0)
        self.assertTrue(stats[1]["near_zero_variance"])
        self.assertEqual(NEAR_ZERO_VARIANCE_THRESHOLD, 1e-12)

    def test_duplicate_and_near_duplicate_counts_use_l2_tolerance(self):
        first = np.zeros(LATENT_DIM)
        exact = first.copy()
        near = first.copy()
        near[0] = 5e-6
        separate = first.copy()
        separate[0] = 0.01

        summary = duplicate_summary(np.stack([first, exact, near, separate]))

        self.assertEqual(summary["exact_duplicate_rows_beyond_first"], 1)
        self.assertEqual(summary["exact_duplicate_pair_count"], 1)
        self.assertEqual(summary["near_duplicate_pair_count_excluding_exact"], 2)
        self.assertEqual(summary["near_duplicate_euclidean_tolerance"], 1e-5)
        self.assertEqual(NEAR_DUPLICATE_TOLERANCE, 1e-5)

    def test_euclidean_distance_is_symmetric_zero_and_finite(self):
        first = np.zeros(LATENT_DIM)
        second = np.zeros(LATENT_DIM)
        second[2] = 3.0
        second[7] = 4.0

        self.assertEqual(euclidean_distance(first, second), 5.0)
        self.assertEqual(euclidean_distance(second, first), 5.0)
        self.assertEqual(euclidean_distance(first, first), 0.0)
        self.assertTrue(np.isfinite(euclidean_distance(first, second)))

    def test_vector_norm_distribution(self):
        values = np.zeros((2, LATENT_DIM))
        values[0, 0] = 1.0
        values[1, 0] = 2.0

        summary = vector_norm_summary(values)

        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["minimum"], 1.0)
        self.assertEqual(summary["median"], 1.5)
        self.assertEqual(summary["maximum"], 2.0)

    def test_pair_sampling_is_deterministic_unique_and_bounded(self):
        first = sample_pair_indices(20, maximum_pairs=50, seed=123)
        second = sample_pair_indices(20, maximum_pairs=50, seed=123)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 50)
        self.assertEqual(len(set(first)), 50)
        self.assertTrue(all(left < right for left, right in first))
        self.assertEqual(len(sample_pair_indices(3, maximum_pairs=10)), 3)
        self.assertEqual(sample_pair_indices(1), ())

    def test_reconstruction_mse(self):
        original = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        reconstructed = np.asarray([[2.0, 2.0], [3.0, 2.0]])

        self.assertEqual(reconstruction_mse(original, reconstructed), 1.25)

    def test_checkpoint_and_latent_artifact_checksums_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "train.csv"
            validation_path = root / "validation.csv"
            train_path.write_text("TRAIN vectors\n", encoding="utf-8")
            validation_path.write_text("VALIDATION vectors\n", encoding="utf-8")
            checkpoint_hash = "a" * 64
            metadata = {
                "experiment": "D014_frozen_encoder_latent_extraction",
                "latent_dimensions": LATENT_DIM,
                "checkpoint_sha256": checkpoint_hash,
                "partition_counts": {
                    "TRAIN": 22_006,
                    "VALIDATION": 4_665,
                    "TEST_processed": 0,
                    "BOUNDARY_CROSSING_processed": 0,
                },
                "output_files": {
                    "train_latent_vectors.csv": hashlib.sha256(
                        train_path.read_bytes()
                    ).hexdigest(),
                    "validation_latent_vectors.csv": hashlib.sha256(
                        validation_path.read_bytes()
                    ).hexdigest(),
                },
            }

            _validate_extraction_metadata(
                metadata,
                checkpoint_hash,
                {"TRAIN": train_path, "VALIDATION": validation_path},
            )
            metadata["checkpoint_sha256"] = "b" * 64
            with self.assertRaisesRegex(LatentVerificationError, "checkpoint"):
                _validate_extraction_metadata(
                    metadata,
                    checkpoint_hash,
                    {"TRAIN": train_path, "VALIDATION": validation_path},
                )

    def test_latent_csv_rejects_test_partition(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latents.csv"
            columns = ["window_id", "partition"] + [
                f"latent_{index:02d}" for index in range(LATENT_DIM)
            ]
            with path.open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.writer(output_file, lineterminator="\n")
                writer.writerow(columns)
                writer.writerow(["test-id", "TEST"] + [0.0] * LATENT_DIM)

            with self.assertRaisesRegex(
                LatentVerificationError,
                "another partition",
            ):
                _read_latent_csv(path, "TRAIN", ["test-id"])

    def test_latent_csv_rejects_test_as_requested_partition(self):
        with self.assertRaisesRegex(LatentVerificationError, "TEST"):
            _read_latent_csv(Path("unused.csv"), "TEST", [])

    def test_documented_float32_tolerance_is_explicit(self):
        self.assertEqual(FLOAT32_INFERENCE_TOLERANCE, 1e-6)


if __name__ == "__main__":
    unittest.main()
