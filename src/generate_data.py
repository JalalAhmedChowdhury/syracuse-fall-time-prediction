"""Generate the main and higher-range Syracuse datasets.

Run with: python -m src.generate_data
"""

import csv
import math
from pathlib import Path

from .config import N_MAIN, N_HIGH_START, N_HIGH_SPAN
from .syracuse import valuation_profile


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def write_range(path: Path, lo: int, hi: int) -> int:
    """Write (n, sigma, log_sigma, A_sigma) for odd n in [lo, hi]."""
    start = lo if lo % 2 == 1 else lo + 1

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", "sigma", "log_sigma", "A_sigma"])

        for n in range(start, hi + 1, 2):
            (sigma, A) = valuation_profile(n)
            writer.writerow([n, sigma, math.log(sigma), A])

    return len(range(start, hi + 1, 2))


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    for filename, lo, hi in [
        ("main_dataset.csv", 3, N_MAIN),
        ("highrange_dataset.csv", N_HIGH_START, N_HIGH_START + N_HIGH_SPAN),
    ]:
        rows = write_range(DATA_DIR / filename, lo, hi)
        print(f"{filename}: {rows:,} rows")


if __name__ == "__main__":
    main()