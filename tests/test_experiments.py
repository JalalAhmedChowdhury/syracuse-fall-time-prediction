"""Tests for dataset loading, splitting, and evaluation"""

import numpy as np
import pytest

from src.experiments import (
    errors, exact_match_percentage, load_dataset,
    residue_coverage_percentage, split_indices
)


def test_load_dataset(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text(
        "n,sigma,log_sigma,A_sigma\n"
        "3,2,0.69314718056,5\n"
        "5,1,0.0,4\n",
        encoding="utf-8",
    )

    ns, targets = load_dataset(path)
    np.testing.assert_array_equal(ns, [3, 5])
    np.testing.assert_allclose(targets, [np.log(2), 0])


def test_split_indices():
    train, val, test = split_indices(100, seed=0)

    assert (len(train), len(val), len(test)) == (70, 15, 15)
    combined = np.concatenate((train, val, test))
    np.testing.assert_array_equal(np.sort(combined), np.arange(100))
    np.testing.assert_array_equal(train, split_indices(100, seed=0)[0])


def test_errors():
    mae, mse = errors([0, 2], [1, 0])
    assert mae == pytest.approx(1.5)
    assert mse == pytest.approx(2.5)

    with pytest.raises(ValueError):
        errors([0, 2], [1])


def test_exact_match_percentage():
    actual = np.log([1, 2, 4])
    predicted = np.log([1.2, 2.4, 3.3])
    assert exact_match_percentage(actual, predicted) == pytest.approx(200 / 3)
    assert exact_match_percentage(
        np.log([2, 3, 4, 5, 6, 7, 8, 1001]),
        np.log([1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 1000.5]),
    ) == 100.0

    with pytest.raises(ValueError):
        exact_match_percentage(actual, predicted[:2])


def test_residue_coverage_percentage():
    assert residue_coverage_percentage([3, 5], [11, 7, 13, 9], 3) == 50.0
    assert residue_coverage_percentage([3, 5], [7, 9], 20) == 0.0