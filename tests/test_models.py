"""Tests for the residue-class lookup and neural network."""

import numpy as np
import pytest
import torch

from src.models import FallTimeMLP, ResidueMedianLookup


def test_lookup_uses_residue_medians():
    model = ResidueMedianLookup(bit_window=2)
    model.fit([3, 7, 11, 5], np.log([2, 4, 3, 1]))
    np.testing.assert_allclose(
        model.predict([3, 7, 11, 5]), np.log([3, 3, 3, 1])
    )


def test_lookup_fallback_for_unseen_residues():
    model = ResidueMedianLookup(bit_window=3)
    model.fit([3, 11, 5], np.log([2, 3, 1]))
    np.testing.assert_allclose(
        model.predict([3, 7, 13]),
        [(np.log(2) + np.log(3)) / 2, np.log(2), 0.0],
    )


def test_lookup_invalid_usage():
    with pytest.raises(ValueError):
        ResidueMedianLookup(bit_window=0)
    with pytest.raises(ValueError):
        ResidueMedianLookup().fit([3, 5], [1.0])
    with pytest.raises(RuntimeError):
        ResidueMedianLookup().predict([3])


def test_mlp_output_shape():
    model = FallTimeMLP(input_dim=22)
    assert model(torch.zeros(3, 22)).shape == (3,)
    assert model(torch.zeros(1, 22)).shape == (1,)