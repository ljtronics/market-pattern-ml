import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from src.autoencoder_model import Autoencoder, INPUT_DIM, LATENT_DIM, SEED


class TestAutoencoderModel(unittest.TestCase):
    def setUp(self):
        self.model = Autoencoder()

    def test_architecture_dimensions_and_activations_match_d014(self):
        encoder_layers = list(self.model.encoder)
        decoder_layers = list(self.model.decoder)

        self.assertEqual(
            [type(layer) for layer in encoder_layers],
            [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear],
        )
        self.assertEqual(
            [(layer.in_features, layer.out_features)
             for layer in encoder_layers if isinstance(layer, nn.Linear)],
            [(240, 128), (128, 64), (64, 16)],
        )
        self.assertEqual(
            [type(layer) for layer in decoder_layers],
            [nn.Linear, nn.ReLU, nn.Linear, nn.ReLU, nn.Linear],
        )
        self.assertEqual(
            [(layer.in_features, layer.out_features)
             for layer in decoder_layers if isinstance(layer, nn.Linear)],
            [(16, 64), (64, 128), (128, 240)],
        )
        self.assertEqual(INPUT_DIM, 240)
        self.assertEqual(LATENT_DIM, 16)
        self.assertEqual(sum(parameter.numel()
                             for parameter in self.model.parameters()), 80512)
        self.assertTrue(
            all(parameter.device.type == "cpu"
                for parameter in self.model.parameters())
        )
        self.assertTrue(
            all(parameter.dtype == torch.float32
                for parameter in self.model.parameters())
        )

    def test_encode_decode_and_forward_shapes_for_single_and_large_batches(self):
        for batch_size in (1, 256):
            with self.subTest(batch_size=batch_size):
                inputs = torch.randn(batch_size, INPUT_DIM, dtype=torch.float32)
                latent = self.model.encode(inputs)
                reconstruction = self.model.decode(latent)

                self.assertEqual(latent.shape, (batch_size, LATENT_DIM))
                self.assertEqual(
                    reconstruction.shape,
                    (batch_size, INPUT_DIM),
                )
                self.assertEqual(
                    self.model(inputs).shape,
                    (batch_size, INPUT_DIM),
                )

    def test_outputs_are_finite(self):
        inputs = torch.randn(256, INPUT_DIM, dtype=torch.float32)

        self.assertTrue(torch.isfinite(self.model.encode(inputs)).all().item())
        self.assertTrue(torch.isfinite(self.model(inputs)).all().item())

    def test_invalid_input_shapes_and_types_raise_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model.encode(torch.randn(INPUT_DIM))
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model.encode(torch.randn(2, 3, INPUT_DIM))
        with self.assertRaisesRegex(ValueError, "240 features"):
            self.model.encode(torch.randn(2, INPUT_DIM - 1))
        with self.assertRaisesRegex(ValueError, "16 features"):
            self.model.decode(torch.randn(2, LATENT_DIM + 1))
        with self.assertRaisesRegex(TypeError, "torch.Tensor"):
            self.model.encode([[0.0] * INPUT_DIM])
        with self.assertRaisesRegex(TypeError, "torch.float32"):
            self.model.encode(torch.zeros(1, INPUT_DIM, dtype=torch.float64))

    def test_initialization_is_reproducible_without_advancing_global_rng(self):
        torch.manual_seed(SEED + 1)
        expected_next_value = torch.rand(1)
        torch.manual_seed(SEED + 1)

        first = Autoencoder()
        actual_next_value = torch.rand(1)
        second = Autoencoder()

        self.assertTrue(torch.equal(expected_next_value, actual_next_value))
        for first_value, second_value in zip(
            first.state_dict().values(),
            second.state_dict().values(),
        ):
            self.assertTrue(torch.equal(first_value, second_value))

    def test_state_dict_reload_preserves_inference(self):
        inputs = torch.randn(8, INPUT_DIM, dtype=torch.float32)
        self.model.eval()
        with torch.inference_mode():
            expected = self.model(inputs)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "autoencoder.pt"
            torch.save(self.model.state_dict(), checkpoint)
            restored = Autoencoder()
            state_dict = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True,
            )
            restored.load_state_dict(state_dict)
            restored.eval()
            with torch.inference_mode():
                actual = restored(inputs)

        self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()
