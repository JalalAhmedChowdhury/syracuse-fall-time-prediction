"""Analyze training median and 16-bit lookup.

Run with: python -m src.low_bit_analysis
"""

import numpy as np
import pandas as pd

from .experiments import ROOT, split_indices
from .syracuse import nu2


LOOKUP_BITS = 16
MODULUS = 1 << LOOKUP_BITS


def satisfies_valuation_conditions(n, s, A_s):
    """Check the valuation inequalities in the fall-time proposition."""
    if A_s > LOOKUP_BITS:
        return False

    current = n
    total = 0
    for j in range(1, s):
        value = 3 * current + 1
        a = nu2(value)
        total = total + a
        if 2**total > 3**j:
            return False
        current = value >> a
    return True


def main():
    main_data = pd.read_csv(ROOT / "data" / "main_dataset.csv")
    high_data = pd.read_csv(ROOT / "data" / "highrange_dataset.csv")
    train_idx, _, test_idx = split_indices(len(main_data))
    train = main_data.iloc[train_idx]

    summary = []
    # To explain the median of all training targets
    count = int((train["sigma"] == 1).sum())
    median = float(np.median(train["log_sigma"]))
    summary.append(
        f"Training integers with fall time 1: {count:,} of {len(train):,} "
        f"({count / len(train):.2%})"
    )
    summary.append(f"Training median of log fall times: {median:g}")

    representatives = {}
    for row in train.itertuples(index=False):
        n = int(row.n)
        residue = n % MODULUS
        if residue not in representatives or n < representatives[residue][0]:
            representatives[residue] = (n, int(row.sigma), int(row.A_sigma))

    odd_classes = MODULUS // 2
    summary.append(
        f"Odd residue classes in training: {len(representatives):,} of {odd_classes:,}"
    )
    if len(representatives) != odd_classes:
        raise AssertionError("Not every odd residue class occurs in training")

    # Check the valuation inequalities for the smallest training integer in each class.
    qualifying = {}
    for residue, (n, s, A_s) in representatives.items():
        if satisfies_valuation_conditions(n, s, A_s):
            qualifying[residue] = (n, s)

    summary.append(f"Residue classes satisfying the conditions: {len(qualifying):,}")

    for name, data in (
        ("Main test", main_data.iloc[test_idx]),
        ("Higher-range test", high_data),
    ):
        covered = 0
        for row in data.itertuples(index=False):
            n = int(row.n)
            result = qualifying.get(n % MODULUS)
            if result is None:
                continue
            (m, s) = result
            if n > m:
                covered += 1
                if int(row.sigma) != s:
                    raise AssertionError(f"Fall time disagrees with proposition for n={n}")
        summary.append(
            f"{name} integers covered by the proposition: "
            f"{covered:,} of {len(data):,} ({covered / len(data):.2%})"
        )

    summary.append(
        "Correct predictions in every complete block above 1,000,001: "
        f"at least {len(qualifying):,} of {odd_classes:,} "
        f"({len(qualifying) / odd_classes:.2%})"
    )

    output = "\n".join(summary) + "\n"
    output_path = ROOT / "results" / "low_bit_analysis.txt"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()