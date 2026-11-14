"""Low-order binary digits and two capped 2-adic valuations."""

import numpy as np

from .config import BIT_WINDOW


def nu2_vec(values) -> np.ndarray:
    """Compute 2-adic valuations of positive int64 integers in an array."""
    values = np.asarray(values, dtype=np.int64)
    if np.any(values <= 0):
        raise ValueError("nu2_vec expects positive integers")

    return np.rint(np.log2(values & -values)).astype(np.float32)


def build_feature_matrix(
    ns, bit_window: int = BIT_WINDOW, with_scalars: bool = True
) -> np.ndarray:
    """Return the lowest K bits, optionally followed by two capped valuations.

    Capping at K ensures that all features depend only on n modulo 2**K.
    """
    if not 1 <= bit_window <= 63:
        raise ValueError("bit_window must be between 1 and 63")

    n = np.asarray(ns, dtype=np.int64).reshape(-1)
    if np.any((n < 3) | (n % 2 == 0)):
        raise ValueError("Features expect odd starting integers n >= 3")

    # Ensure 3*n + 1 fits within the signed int64 range.
    if with_scalars and np.any(n > (np.iinfo(np.int64).max - 1) // 3):
        raise ValueError("n is too large for computing 3*n+1 with int64")

    bits = ((n[:, None] >> np.arange(bit_window)) & 1).astype(np.float32)

    if not with_scalars:
        return bits

    scalars = np.column_stack((
        np.minimum(nu2_vec(3 * n + 1), bit_window),
        np.minimum(nu2_vec(n + 1), bit_window),
    ))

    return np.column_stack((bits, scalars))