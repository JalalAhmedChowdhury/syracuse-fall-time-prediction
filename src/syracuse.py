"""Syracuse map and fall time for positive odd integers."""



def nu2(m: int) -> int:
    """Return the largest integer a such that 2**a divides m.

    Consider m = 24 = 00011000 in binary. Flipping its bits gives
    flip(m) = 11100111, and adding 1 gives its negative in 8-bit
    two's complement: -m = flip(m) + 1 = 11101000.

    The three trailing zeros become ones when flipped. Adding 1
    changes them back to zeros and turns the next bit into 1,
    where the carry stops. All higher bits remain inverted.
    Consequently, taking the bitwise AND gives
    m & -m = 00011000 & 11101000 = 00001000 = 8 = 2**3.
    In general, m & -m gives 2**a, and its bit length minus one
    gives the required exponent a.
    """
    if m <= 0:
        raise ValueError(f"nu2 expects a positive integer, got {m}")
    return (m & -m).bit_length() - 1


def syr(n: int) -> int:
    """Return one Syracuse step: (3n + 1) / 2**nu2(3n + 1)."""
    if n <= 0 or n % 2 == 0:
        raise ValueError(f"syr expects a positive odd integer, got {n}")

    m = 3 * n + 1
    # Right-shifting m by a bits is equivalent to m // 2**a.
    # For example, 40 = 101000 in binary, and shifting it right
    # by nu2(40) = 3 positions gives 101 = 5 = 40 // 2**3.
    return m >> nu2(m)


def valuation_profile(n: int, max_iter: int = 100_000) -> tuple[int, int]:
    """Return (sigma(n), A_sigma(n)), where A counts total halvings.

    The iteration cap prevents an indefinite search if no fall is found.
    Although the Collatz conjecture remains open, the existence of a fall
    has been computationally verified for every integer in our datasets,
    well within this cap.
    """
    if n < 3 or n % 2 == 0:
        raise ValueError(f"valuation_profile expects an odd n >= 3, got {n}")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    current = n
    total_halvings = 0
    for j in range(1, max_iter + 1):
        m = 3 * current + 1
        a = nu2(m)
        total_halvings += a
        current = m >> a
        if current < n:
            return j, total_halvings
    raise RuntimeError(f"No fall found for n={n} within {max_iter} steps")


def fall_time(n: int, max_iter: int = 100_000) -> int:
    """Return the first j >= 1 for which Syr**j(n) < n."""
    return valuation_profile(n, max_iter)[0]


def syr_orbit(n: int, steps: int) -> list[int]:
    """Return [n, Syr^1(n), ..., Syr^steps(n)]."""
    if n <= 0 or n % 2 == 0:
        raise ValueError(f"syr_orbit expects a positive odd integer, got {n}")
    if steps < 0:
        raise ValueError("steps must be nonnegative")

    orbit = [n]
    current = n
    for _ in range(steps):
        current = syr(current)
        orbit.append(current)
    return orbit
