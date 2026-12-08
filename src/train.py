"""Train a neural network to predict log fall times"""

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .models import FallTimeMLP


def train_mlp(
    X_train, y_train, hidden_dim: int, epochs: int,
    batch_size: int, learning_rate: float, seed: int,
    validation=None
) -> FallTimeMLP:
    """Train an MLP, retaining the best epoch if validation data is provided"""
    X = torch.as_tensor(np.asarray(X_train, dtype=np.float32))
    y = torch.as_tensor(np.asarray(y_train, dtype=np.float32).reshape(-1))
    if X.ndim != 2 or len(X) == 0 or len(X) != len(y):
        raise ValueError("X_train must be a nonempty 2D array matching y_train in length")

    val_loader = None
    if validation is not None:
        X_val, y_val = validation
        X_val = torch.as_tensor(np.asarray(X_val, dtype=np.float32))
        y_val = torch.as_tensor(np.asarray(y_val, dtype=np.float32).reshape(-1))
        if (X_val.ndim != 2 or len(X_val) == 0 or
                X_val.shape[1] != X.shape[1] or len(X_val) != len(y_val)):
            raise ValueError("Validation features and targets have incompatible shapes")
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=4096)

    torch.manual_seed(seed)
    model = FallTimeMLP(input_dim=X.shape[1], hidden_dim=hidden_dim)
    loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = torch.nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    for _ in range(epochs):
        model.train()
        for features, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(features), targets)
            loss.backward()
            optimizer.step()

        if val_loader is not None:
            model.eval()
            # Accumulate squared errors over all validation batches
            total_error = 0.0
            with torch.no_grad():
                for features, targets in val_loader:
                    total_error += torch.sum((model(features) - targets) ** 2).item()
            val_mse = total_error / len(y_val)
            if val_mse < best_loss:
                best_loss = val_mse
                # Copy the best parameters so later training updates cannot alter them
                best_state = {
                    name: value.clone() for name, value in model.state_dict().items()
                }

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_mlp(model: FallTimeMLP, X, batch_size: int = 4096) -> np.ndarray:
    """Predict log fall times in batches without updating model parameters"""
    X = np.asarray(X, dtype=np.float32)
    model.eval()
    results = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            features = torch.from_numpy(X[start : start + batch_size])
            results.append(model(features).numpy())

    return np.concatenate(results) if results else np.empty(0, dtype=np.float32)