import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.autoencoder_model import Autoencoder, INPUT_DIM, LATENT_DIM
from src.extract_autoencoder_latents import (
    EXTRACTION_ARCHITECTURE,
    EXTRACTION_MODEL_CONFIGURATION,
    LatentExtractionError,
    _independent_checks,
    extract_latent_vectors,
    load_accepted_checkpoint,
)
from src.train_autoencoder import TrainingData, _finite_window


TRAINING_CONFIGURATION = {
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


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestExtractAutoencoderLatents(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.model = Autoencoder()
        self.training_ids = ("train-first", "train-middle", "train-last")
        self.validation_ids = ("validation-first", "validation-last")
        self.training_values = torch.linspace(
            0.0, 1.0, len(self.training_ids) * INPUT_DIM, dtype=torch.float32
        ).reshape(len(self.training_ids), INPUT_DIM)
        self.validation_values = torch.linspace(
            1.0, 2.0, len(self.validation_ids) * INPUT_DIM, dtype=torch.float32
        ).reshape(len(self.validation_ids), INPUT_DIM)
        self.data = TrainingData(
            training_ids=self.training_ids,
            training_values=self.training_values,
            validation_ids=self.validation_ids,
            validation_values=self.validation_values,
            selected_provenance=(),
            provenance={},
        )

    def test_extracts_ordered_float32_latents_for_each_partition(self):
        extracted = extract_latent_vectors(self.data, self.model)

        self.assertEqual(extracted.training.window_ids, self.training_ids)
        self.assertEqual(extracted.validation.window_ids, self.validation_ids)
        self.assertEqual(tuple(extracted.training.vectors.shape), (3, LATENT_DIM))
        self.assertEqual(
            tuple(extracted.validation.vectors.shape),
            (2, LATENT_DIM),
        )
        self.assertEqual(extracted.training.vectors.dtype, torch.float32)
        self.assertEqual(extracted.validation.vectors.dtype, torch.float32)
        with torch.inference_mode():
            self.assertTrue(
                torch.equal(
                    extracted.training.vectors,
                    self.model.encoder(self.training_values),
                )
            )
            self.assertTrue(
                torch.equal(
                    extracted.validation.vectors,
                    self.model.encoder(self.validation_values),
                )
            )
        self.assertTrue(torch.isfinite(extracted.training.vectors).all().item())
        self.assertTrue(torch.isfinite(extracted.validation.vectors).all().item())

    def test_extraction_is_deterministic_and_does_not_change_weights(self):
        original_state = {
            name: value.clone() for name, value in self.model.state_dict().items()
        }

        first = extract_latent_vectors(self.data, self.model)
        second = extract_latent_vectors(self.data, self.model)

        self.assertTrue(torch.equal(first.training.vectors, second.training.vectors))
        self.assertTrue(
            torch.equal(first.validation.vectors, second.validation.vectors)
        )
        self.assertTrue(
            all(
                torch.equal(original_state[name], value)
                for name, value in self.model.state_dict().items()
            )
        )
        self.assertFalse(self.model.training)

    def test_encoder_runs_without_gradients(self):
        gradient_states = []
        original_encode = self.model.encode

        def recording_encode(values):
            gradient_states.append(torch.is_grad_enabled())
            return original_encode(values)

        with patch.object(self.model, "encode", side_effect=recording_encode):
            extract_latent_vectors(self.data, self.model)

        self.assertTrue(gradient_states)
        self.assertFalse(any(gradient_states))

    def test_invalid_ids_shapes_dtypes_and_nonfinite_features_are_rejected(self):
        with self.assertRaisesRegex(LatentExtractionError, "unique strings"):
            invalid = TrainingData(
                training_ids=("duplicate", "duplicate"),
                training_values=self.training_values[:2],
                validation_ids=self.validation_ids,
                validation_values=self.validation_values,
                selected_provenance=(),
                provenance={},
            )
            extract_latent_vectors(invalid, self.model)

        with self.assertRaisesRegex(LatentExtractionError, "shape"):
            invalid = TrainingData(
                training_ids=self.training_ids,
                training_values=self.training_values[:, :-1],
                validation_ids=self.validation_ids,
                validation_values=self.validation_values,
                selected_provenance=(),
                provenance={},
            )
            extract_latent_vectors(invalid, self.model)

        with self.assertRaisesRegex(LatentExtractionError, "dtype"):
            invalid = TrainingData(
                training_ids=self.training_ids,
                training_values=self.training_values.double(),
                validation_ids=self.validation_ids,
                validation_values=self.validation_values,
                selected_provenance=(),
                provenance={},
            )
            extract_latent_vectors(invalid, self.model)

        invalid_values = self.training_values.clone()
        invalid_values[0, 0] = float("nan")
        with self.assertRaisesRegex(LatentExtractionError, "not finite"):
            invalid = TrainingData(
                training_ids=self.training_ids,
                training_values=invalid_values,
                validation_ids=self.validation_ids,
                validation_values=self.validation_values,
                selected_provenance=(),
                provenance={},
            )
            extract_latent_vectors(invalid, self.model)

    def test_feature_flattening_is_candle_major_open_high_low_close(self):
        candles = [
            [0.11, 0.22, 0.33, 0.44],
            [0.55, 0.66, 0.77, 0.88],
        ] + [[1.0, 1.0, 1.0, 1.0] for _ in range(58)]

        features = _finite_window({"normalized_ohlc": candles}, "ordered")

        for actual, expected in zip(
            features[:8].tolist(),
            [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77, 0.88],
        ):
            self.assertAlmostEqual(actual, expected, places=6)

    def test_independent_checkpoint_reload_matches_endpoints_and_intermediates(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "best_checkpoint.pt"
            torch.save({"state_dict": self.model.state_dict()}, checkpoint_path)

            checks = _independent_checks(
                checkpoint_path,
                self.data,
                extract_latent_vectors(self.data, self.model),
            )

        self.assertEqual(
            {(row["partition"], row["window_id"]) for row in checks},
            {
                ("TRAIN", "train-first"),
                ("TRAIN", "train-middle"),
                ("TRAIN", "train-last"),
                ("VALIDATION", "validation-first"),
                ("VALIDATION", "validation-last"),
            },
        )
        self.assertTrue(
            all(row["max_absolute_difference"] == 0.0 for row in checks)
        )

    def _write_checkpoint_bundle(self, directory, *, architecture=None, provenance=None):
        directory.mkdir(parents=True, exist_ok=True)
        provenance = provenance or {
            "window_counts": {
                "loaded_train_windows": 22_006,
                "loaded_validation_windows": 4_665,
                "used_test_windows": 0,
                "used_boundary_crossing_windows": 0,
            },
            "feature_definition": {
                "window_shape": [60, 4],
                "flattened_features": 240,
                "field_order": ["open", "high", "low", "close"],
                "flattening_order": (
                    "candle-major; each candle is open, high, low, close"
                ),
                "normalization": (
                    "Accepted per-window first-candle-close normalized OHLC; "
                    "no normalization recalculated."
                ),
            },
        }
        metadata = {
            "experiment": "D014_train_only_autoencoder_reconstruction",
            "architecture": architecture or EXTRACTION_ARCHITECTURE,
            "best_epoch": 23,
            "best_validation_loss": 0.2,
            "model_configuration": EXTRACTION_MODEL_CONFIGURATION,
            "training_configuration": TRAINING_CONFIGURATION,
            "dataset_provenance": provenance,
        }
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "metadata": metadata,
            },
            directory / "best_checkpoint.pt",
        )
        (directory / "training_config.json").write_text(
            json.dumps(TRAINING_CONFIGURATION),
            encoding="utf-8",
        )
        (directory / "dataset_provenance.json").write_text(
            json.dumps(provenance),
            encoding="utf-8",
        )
        (directory / "training_history.csv").write_text(
            "epoch,training_reconstruction_mse,validation_reconstruction_mse\n"
            "22,0.3,0.3\n23,0.2,0.2\n",
            encoding="utf-8",
        )
        return provenance

    def test_checkpoint_loading_uses_safe_torch_load_and_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_directory = Path(directory)
            provenance = self._write_checkpoint_bundle(artifact_directory)
            checkpoint_path = artifact_directory / "best_checkpoint.pt"
            checkpoint_hash = _sha256(checkpoint_path)
            original_torch_load = torch.load

            with patch(
                "src.extract_autoencoder_latents.torch.load",
                wraps=original_torch_load,
            ) as load:
                model, metadata, actual_hash = load_accepted_checkpoint(
                    checkpoint_path,
                    artifact_directory,
                    provenance,
                )

            self.assertTrue(load.call_args.kwargs["weights_only"])
            self.assertFalse(model.training)
            self.assertEqual(metadata["best_epoch"], 23)
            self.assertEqual(actual_hash, checkpoint_hash)
            self.assertEqual(_sha256(checkpoint_path), checkpoint_hash)
            self.assertTrue(
                all(
                    torch.isfinite(parameter).all().item()
                    for parameter in model.parameters()
                )
            )

    def test_checkpoint_architecture_or_provenance_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact_directory = Path(directory)
            provenance = self._write_checkpoint_bundle(
                artifact_directory,
                architecture="different model",
            )
            with self.assertRaisesRegex(LatentExtractionError, "epoch-23"):
                load_accepted_checkpoint(
                    artifact_directory / "best_checkpoint.pt",
                    artifact_directory,
                    provenance,
                )

        with tempfile.TemporaryDirectory() as directory:
            artifact_directory = Path(directory)
            provenance = self._write_checkpoint_bundle(artifact_directory)
            changed_provenance = dict(provenance)
            changed_provenance["source"] = "not accepted"
            with self.assertRaisesRegex(LatentExtractionError, "provenance"):
                load_accepted_checkpoint(
                    artifact_directory / "best_checkpoint.pt",
                    artifact_directory,
                    changed_provenance,
                )

    def test_partition_mapping_does_not_merge_validation_into_training(self):
        extracted = extract_latent_vectors(self.data, self.model)

        self.assertEqual(
            set(extracted.training.window_ids).intersection(
                extracted.validation.window_ids
            ),
            set(),
        )
        self.assertEqual(extracted.training.window_ids, self.training_ids)
        self.assertEqual(extracted.validation.window_ids, self.validation_ids)


if __name__ == "__main__":
    unittest.main()
