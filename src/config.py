"""Dataset ranges and bit feature lengths used in the experiments."""

N_MAIN = 1_000_001
N_HIGH_START = 10_000_000
N_HIGH_SPAN = 200_000

BIT_WINDOW = 20
WIDE_BIT_LENGTH = (N_HIGH_START + N_HIGH_SPAN).bit_length()