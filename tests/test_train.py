"""Tests for training and predicting with the neural network."""

import numpy as np
import pytest
import torch

from src.features import build_feature_matrix
from src.models import FallTimeMLP
from src.train import predict_mlp, train_mlp


def test_training_reduces_error():
    X = build_feature_matrix([3, 5, 7, 11], bit_window=4)
    y = np.log([2, 1, 4, 3]).astype(np.float32)

    torch.manual_seed(1)
    untrained = FallTimeMLP(input_dim=6, hidden_dim=16)
    error_before = np.mean((predict_mlp(untrained, X) - y) ** 2)

    trained = train_mlp(
        X, y, hidden_dim=16, epochs=100, batch_size=4,
        learning_rate=0.01, seed=1
    )
    predictions = predict_mlp(trained, X, batch_size=2)
    error_after = np.mean((predictions - y) ** 2)

    assert predictions.shape == (4,)
    assert error_after < error_before
    assert predict_mlp(trained, X[:1]).shape == (1,)


def test_invalid_training_shapes():
    settings = dict(
        hidden_dim=16, epochs=1, batch_size=4,
        learning_rate=0.01, seed=1
    )
    with pytest.raises(ValueError):
        train_mlp(np.zeros((3, 2)), np.zeros(2), **settings)
    with pytest.raises(ValueError):
        train_mlp(
            np.zeros((3, 2)), np.zeros(3),
            validation=(np.zeros((2, 3)), np.zeros(2)), **settings
        )