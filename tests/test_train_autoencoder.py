import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from src.train_autoencoder import (
    AutoencoderTrainingError,
    EarlyStopping,
    TrainingConfig,
    _finite_window,
    evaluate_reconstruction_mse,
    load_best_checkpoint,
    load_training_data,
    save_training_artifacts,
    train_autoencoder,
)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestTrainAutoencoder(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        processed = self.root / "data" / "processed"
        self.dataset_path = processed / "normalized.jsonl"
        self.assignments_path = (
            processed / "chronological_validation" / "window_assignments.csv"
        )
        self.boundaries_path = (
            processed / "chronological_validation" / "split_boundaries.json"
        )
        self.heldout_metadata_path = (
            processed
            / "chronological_validation"
            / "heldout_assignment_metadata.json"
        )
        self.canonical_path = processed / "canonical.csv"
        self.manifest_path = processed / "windows.csv"
        for path in (
            self.dataset_path,
            self.assignments_path,
            self.boundaries_path,
            self.heldout_metadata_path,
            self.canonical_path,
            self.manifest_path,
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
        self.canonical_path.write_text("canonical fixture\n", encoding="utf-8")
        self.manifest_path.write_text("manifest fixture\n", encoding="utf-8")
        self.write_inputs()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def write_inputs(self):
        canonical_hash = _sha256(self.canonical_path)
        manifest_hash = _sha256(self.manifest_path)
        assigned_rows = [
            ("train-1", "TRAIN", 0),
            ("train-2", "TRAIN", 1),
            ("validation-1", "VALIDATION", 100),
            ("validation-2", "VALIDATION", 101),
            ("test-1", "TEST", 200),
            ("boundary-1", "BOUNDARY_CROSSING", 70),
        ]
        with self.assignments_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=[
                    "window_id",
                    "partition",
                    "source_start_row",
                    "source_end_row_exclusive",
                    "window_size",
                    "source_dataset_path",
                    "source_dataset_sha256",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            for window_id, partition, start in assigned_rows:
                writer.writerow(
                    {
                        "window_id": window_id,
                        "partition": partition,
                        "source_start_row": start,
                        "source_end_row_exclusive": start + 60,
                        "window_size": 60,
                        "source_dataset_path": "data/processed/canonical.csv",
                        "source_dataset_sha256": canonical_hash,
                    }
                )

        dataset_records = []
        for index, (window_id, partition, start) in enumerate(assigned_rows):
            dataset_records.append(
                {
                    "window_id": window_id,
                    "source_dataset_path": "data/processed/canonical.csv",
                    "source_dataset_sha256": canonical_hash,
                    "source_start_row": start,
                    "source_end_row_exclusive": start + 60,
                    "normalized_ohlc": (
                        [[index + offset / 100, index + offset / 100 + 0.1,
                          index + offset / 100 + 0.2, index + offset / 100 + 0.3]
                         for offset in range(60)]
                        if partition in ("TRAIN", "VALIDATION")
                        else "must not be loaded as a feature"
                    ),
                }
            )
        self.dataset_path.write_text(
            "".join(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
                for record in dataset_records
            ),
            encoding="utf-8",
        )
        boundaries = {
            "split_planner": "chronological_window_split",
            "canonical_row_count": 300,
            "partitions": {
                "TRAIN": {"start_row": 0, "end_row_exclusive": 100},
                "VALIDATION": {"start_row": 100, "end_row_exclusive": 200},
                "TEST": {"start_row": 200, "end_row_exclusive": 300},
            },
            "counts": {
                "total_windows": len(assigned_rows),
                "assigned_windows": 5,
                "boundary_crossing": 1,
                "train": 2,
                "validation": 2,
                "test": 1,
                "all_windows_accounted_for": True,
            },
            "provenance": {
                "canonical_dataset_path": "data/processed/canonical.csv",
                "canonical_dataset_sha256": canonical_hash,
                "manifest_path": "data/processed/windows.csv",
                "manifest_sha256": manifest_hash,
            },
        }
        self.boundaries_path.write_text(
            json.dumps(boundaries),
            encoding="utf-8",
        )
        heldout_metadata = {
            "source": {
                "normalized_dataset_sha256": _sha256(self.dataset_path),
                "split_assignments_sha256": _sha256(self.assignments_path),
                "split_boundaries_sha256": _sha256(self.boundaries_path),
            }
        }
        self.heldout_metadata_path.write_text(
            json.dumps(heldout_metadata),
            encoding="utf-8",
        )

    def load_fixture(self):
        return load_training_data(
            normalized_dataset_path=self.dataset_path,
            assignments_path=self.assignments_path,
            boundaries_path=self.boundaries_path,
            heldout_metadata_path=self.heldout_metadata_path,
            canonical_path=self.canonical_path,
            manifest_path=self.manifest_path,
            project_root=self.root,
            expected_counts={
                "TRAIN": 2,
                "VALIDATION": 2,
                "TEST": 1,
                "BOUNDARY_CROSSING": 1,
            },
        )

    def test_selects_only_train_and_validation_ids_and_skips_test_features(self):
        data = self.load_fixture()

        self.assertEqual(data.training_ids, ("train-1", "train-2"))
        self.assertEqual(
            data.validation_ids,
            ("validation-1", "validation-2"),
        )
        self.assertEqual(tuple(data.training_values.shape), (2, 240))
        self.assertEqual(tuple(data.validation_values.shape), (2, 240))
        self.assertEqual(
            data.provenance["window_counts"]["used_test_windows"],
            0,
        )
        self.assertEqual(
            data.provenance["window_counts"]["used_boundary_crossing_windows"],
            0,
        )
        self.assertTrue(
            all(
                row["partition"] in ("TRAIN", "VALIDATION")
                for row in data.selected_provenance
            )
        )

    def test_feature_flattening_preserves_candle_major_ohlc_order(self):
        values = [[0.11, 0.22, 0.33, 0.44], [0.55, 0.66, 0.77, 0.88]]
        values.extend([[1.0, 1.0, 1.0, 1.0] for _ in range(58)])

        flattened = _finite_window({"normalized_ohlc": values}, "example")

        for actual, expected in zip(
            flattened[:8],
            [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.88],
        ):
            self.assertAlmostEqual(float(actual), expected, places=6)

    def test_mse_is_mean_over_all_feature_values_and_validation_is_eval_no_grad(self):
        class RecordingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.was_training = None
                self.grad_enabled = None

            def forward(self, values):
                self.was_training = self.training
                self.grad_enabled = torch.is_grad_enabled()
                return torch.zeros_like(values)

        values = torch.full((3, 240), 2.0, dtype=torch.float32)
        model = RecordingModel()

        mse = evaluate_reconstruction_mse(model, values, batch_size=2)

        self.assertEqual(mse, 4.0)
        self.assertFalse(model.was_training)
        self.assertFalse(model.grad_enabled)

    def test_early_stopping_uses_strict_min_delta_and_patience(self):
        model = nn.Linear(1, 1)
        stopper = EarlyStopping(patience=2, min_delta=1e-6)

        self.assertFalse(stopper.step(1.0, 1, model))
        self.assertFalse(stopper.step(0.9999995, 2, model))
        self.assertTrue(stopper.step(0.9999995, 3, model))
        self.assertEqual(stopper.best_epoch, 1)
        self.assertEqual(stopper.epochs_without_improvement, 2)

    def test_best_checkpoint_is_restored_after_later_validation_regression(self):
        values = torch.arange(5 * 240, dtype=torch.float32).reshape(5, 240) / 1000
        training = values[:4].contiguous()
        validation = values[4:].contiguous()
        def fit(losses, epochs):
            config_for_run = TrainingConfig(max_epochs=epochs)
            calls = iter([*losses, 0.5, 0.6])
            with patch(
                "src.train_autoencoder.evaluate_reconstruction_mse",
                side_effect=list(calls),
            ):
                return train_autoencoder(training, validation, config_for_run)

        full = fit([0.4, 0.3, 0.31, 0.32], 4)
        best_epoch_only = fit([0.4, 0.3], 2)

        self.assertEqual(full.best_epoch, 2)
        self.assertEqual(full.best_validation_loss, 0.3)
        for name, value in full.model.state_dict().items():
            self.assertTrue(torch.equal(value, best_epoch_only.model.state_dict()[name]))

    def test_same_seed_repeats_synthetic_training_exactly(self):
        training = torch.linspace(0, 1, 4 * 240).reshape(4, 240)
        validation = torch.linspace(1, 2, 2 * 240).reshape(2, 240)
        config = TrainingConfig(max_epochs=3)

        first = train_autoencoder(training, validation, config)
        second = train_autoencoder(training, validation, config)

        self.assertEqual(first.history, second.history)
        self.assertEqual(first.best_epoch, second.best_epoch)
        self.assertEqual(first.final_training_mse, second.final_training_mse)
        self.assertEqual(first.final_validation_mse, second.final_validation_mse)
        for name, value in first.model.state_dict().items():
            self.assertTrue(torch.equal(value, second.model.state_dict()[name]))

    def test_input_provenance_mismatch_is_rejected(self):
        with self.dataset_path.open("a", encoding="utf-8") as output_file:
            output_file.write("{}\n")

        with self.assertRaisesRegex(
            AutoencoderTrainingError,
            "checksum does not match accepted metadata",
        ):
            self.load_fixture()

    def test_safe_checkpoint_save_load_and_no_overwrite(self):
        data = self.load_fixture()
        result = train_autoencoder(
            data.training_values,
            data.validation_values,
            TrainingConfig(max_epochs=1),
        )
        output = self.root / "artifacts"
        save_training_artifacts(
            output,
            data,
            result,
            TrainingConfig(max_epochs=1),
            determinism_verified=True,
        )
        restored, metadata = load_best_checkpoint(output / "best_checkpoint.pt")

        with torch.no_grad():
            expected = result.model(data.validation_values)
            actual = restored(data.validation_values)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(metadata["best_epoch"], result.best_epoch)
        with self.assertRaises(FileExistsError):
            save_training_artifacts(
                output,
                data,
                result,
                TrainingConfig(max_epochs=1),
                determinism_verified=True,
            )


if __name__ == "__main__":
    unittest.main()
