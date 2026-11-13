"""Tests for Syracuse map and fall-time calculations."""
import pytest

from src.syracuse import fall_time, nu2, syr, syr_orbit, valuation_profile


def test_nu2():
    assert nu2(1) == 0
    assert nu2(12) == 2
    assert nu2(24) == 3
    assert nu2(3*13 + 1) == 3
    assert nu2(64) == 6


def test_nu2_invalid_input():
    for m in (0, -8):
        with pytest.raises(ValueError):
            nu2(m)


def test_syr():
    assert syr(1) == 1
    assert syr(3) == 5
    assert syr(5) == 1
    assert syr(7) == 11
    assert syr(11) == 17


def test_syr_invalid_input():
    for n in (0, -3, 4):
        with pytest.raises(ValueError):
            syr(n)


def test_syr_orbit():
    assert syr_orbit(7, 0) == [7]
    assert syr_orbit(7, 4) == [7, 11, 17, 13, 5]
    assert syr_orbit(5, 2) == [5, 1, 1]


def test_syr_orbit_invalid_input():
    with pytest.raises(ValueError):
        syr_orbit(7, -1)
    with pytest.raises(ValueError):
        syr_orbit(4, 0)


def test_valuation_profile():
    assert valuation_profile(3) == (2, 5)
    assert valuation_profile(5) == (1, 4)
    assert valuation_profile(7) == (4, 7)
    assert valuation_profile(9) == (1, 2)
    assert valuation_profile(11) == (3, 6)


def test_fall_time():
    assert fall_time(3) == 2
    assert fall_time(5) == 1
    assert fall_time(7) == 4
    assert fall_time(9) == 1
    assert fall_time(11) == 3


def test_invalid_profile_inputs():
    for n in (1, 4):
        with pytest.raises(ValueError):
            valuation_profile(n)
    with pytest.raises(ValueError):
        valuation_profile(7, max_iter=0)


def test_iteration_cap():
    with pytest.raises(RuntimeError):
        valuation_profile(7, max_iter=3)


def test_mod_four_property():
    # For odd n >= 3, sigma(n) = 1 exactly when n = 1 (mod 4).
    for n in range(3, 1001, 2):
        assert (fall_time(n) == 1) == (n % 4 == 1)


def test_trailing_ones_bound():
    # Lemma: sigma(n) >= nu2(n + 1).
    for n in range(3, 1001, 2):
        assert fall_time(n) >= nu2(n + 1)


def test_valuation_budget():
    # At the first fall, 2**A_sigma > 3**sigma.
    for n in range(3, 1001, 2):
        sigma, A_sigma = valuation_profile(n)
        assert 2**A_sigma > 3**sigma
