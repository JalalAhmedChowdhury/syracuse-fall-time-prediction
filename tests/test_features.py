"""Tests for bit and valuation features."""

import numpy as np
import pytest

from src.features import build_feature_matrix, nu2_vec
from src.syracuse import nu2


def test_vector_valuations():
    values = np.arange(1, 65)
    expected = [nu2(int(n)) for n in values]
    np.testing.assert_array_equal(nu2_vec(values), expected)


def test_feature_values():
    features = build_feature_matrix([5, 7], bit_window=4)
    assert features.tolist() == [
        [1, 0, 1, 0, 4, 1],
        [1, 1, 1, 0, 1, 3],
    ]

    bits_only = build_feature_matrix(
        [5], bit_window=4, with_scalars=False
    )
    assert bits_only.tolist() == [[1, 0, 1, 0]]


def test_feature_shapes():
    assert build_feature_matrix([3, 5, 7], bit_window=20).shape == (3, 22)
    assert build_feature_matrix(
        [3, 5, 7], bit_window=20, with_scalars=False
    ).shape == (3, 20)


def test_features_depend_only_on_low_bits():
    features = build_feature_matrix([15, 31, 5, 21], bit_window=4)

    np.testing.assert_array_equal(features[0], features[1])
    np.testing.assert_array_equal(features[2], features[3])
    assert features[0, -1] == 4


def test_invalid_inputs():
    with pytest.raises(ValueError):
        nu2_vec([0, 24])

    for n in (0, 1, 2, 4, -3):
        with pytest.raises(ValueError):
            build_feature_matrix([n])

    for width in (0, 64):
        with pytest.raises(ValueError):
            build_feature_matrix([5], bit_window=width)


def test_int64_overflow_protection():
    n = 2**62 + 1

    with pytest.raises(ValueError, match="too large"):
        build_feature_matrix([n])

    assert build_feature_matrix(
        [n], with_scalars=False
    ).shape == (1, 20)


def test_full_63_bit_window():
    n = 2**62 + 1
    bits = build_feature_matrix([n], bit_window=63, with_scalars=False)

    assert bits.shape == (1, 63)
    assert bits[0, 0] == 1
    assert bits[0, 62] == 1