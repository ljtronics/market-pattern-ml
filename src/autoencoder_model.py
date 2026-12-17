import torch
from torch import nn


INPUT_DIM = 240
LATENT_DIM = 16
SEED = 42


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            self.encoder = nn.Sequential(
                nn.Linear(INPUT_DIM, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, LATENT_DIM),
            )
            self.decoder = nn.Sequential(
                nn.Linear(LATENT_DIM, 64),
                nn.ReLU(),
                nn.Linear(64, 128),
                nn.ReLU(),
                nn.Linear(128, INPUT_DIM),
            )

        self.to(device=torch.device("cpu"), dtype=torch.float32)

    @staticmethod
    def _validate_input(x, expected_features, name):
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if x.ndim != 2:
            raise ValueError(
                f"{name} must have shape (batch_size, {expected_features}); "
                f"received {tuple(x.shape)}"
            )
        if x.shape[1] != expected_features:
            raise ValueError(
                f"{name} must have {expected_features} features; "
                f"received {x.shape[1]}"
            )
        if x.dtype != torch.float32:
            raise TypeError(f"{name} must have dtype torch.float32")

    def encode(self, x):
        self._validate_input(x, INPUT_DIM, "x")
        return self.encoder(x)

    def decode(self, z):
        self._validate_input(z, LATENT_DIM, "z")
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))
