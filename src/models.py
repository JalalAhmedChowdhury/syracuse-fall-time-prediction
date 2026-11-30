"""Residue-class lookup and neural-network regression models."""

import numpy as np
import torch
from torch import nn


class ResidueMedianLookup:
    """Predict the median training target for each residue modulo 2**K."""

    def __init__(self, bit_window: int = 16):
        if not 1 <= bit_window <= 63:
            raise ValueError("bit_window must be between 1 and 63")
        self.bit_window = bit_window
        self.modulus = 1 << bit_window

    def fit(self, ns, targets):
        """Learn residue-class medians from the training data."""
        ns = np.asarray(ns, dtype=np.int64).reshape(-1)
        targets = np.asarray(targets, dtype=np.float64).reshape(-1)

        if len(ns) == 0 or len(ns) != len(targets):
            raise ValueError("ns and targets must have equal, nonzero lengths")

        groups = {}
        for n, target in zip(ns, targets):
            residue = int(n) % self.modulus
            if residue not in groups:
                groups[residue] = []
            groups[residue].append(float(target))

        self.medians_ = {
            residue: float(np.median(values))
            for residue, values in groups.items()
        }
        self.fallback_ = float(np.median(targets))
        return self

    def predict(self, ns) -> np.ndarray:
        """Predict using stored medians, or the overall median if unseen."""
        if not hasattr(self, "medians_"):
            raise RuntimeError("Call fit before predict")

        ns = np.asarray(ns, dtype=np.int64).reshape(-1)
        return np.array([
            self.medians_.get(int(n) % self.modulus, self.fallback_)
            for n in ns
        ], dtype=np.float64)


class FallTimeMLP(nn.Module):
    """A two-hidden-layer network for predicting log fall time."""

    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)
