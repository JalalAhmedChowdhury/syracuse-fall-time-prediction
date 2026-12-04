"""Train a neural network and use it to predict log fall times."""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .models import FallTimeMLP


def train_mlp(
    X_train, y_train, hidden_dim: int = 256, epochs: int = 60,
    batch_size: int = 2048, learning_rate: float = 0.003, seed: int = 42,
) -> FallTimeMLP:
    """Train a neural network to predict log fall time from feature vectors."""
    X = torch.as_tensor(np.asarray(X_train, dtype=np.float32))
    y = torch.as_tensor(np.asarray(y_train, dtype=np.float32).reshape(-1))

    if X.ndim != 2 or len(X) == 0 or len(X) != len(y):
        raise ValueError("X_train must be a nonempty 2D array matching y_train in length")

    torch.manual_seed(seed)
    model = FallTimeMLP(input_dim=X.shape[1], hidden_dim=hidden_dim)

    loader = DataLoader(
        TensorDataset(X, y), batch_size=batch_size, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()

    for _ in range(epochs):
        model.train()
        for features, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(features), targets)
            loss.backward()
            optimizer.step()

    return model


def predict_mlp(model: FallTimeMLP, X, batch_size: int = 4096) -> np.ndarray:
    """Predict log fall times in batches without updating model parameters."""
    X = np.asarray(X, dtype=np.float32)
    model.eval()
    results = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            features = torch.from_numpy(X[start:start + batch_size])
            results.append(model(features).numpy())

    return np.concatenate(results) if results else np.empty(0, dtype=np.float32)