"""Compare Syracuse fall-time predictors on held-out data"""

import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

from .config import BIT_WINDOW
from .features import build_feature_matrix
from .models import ResidueMedianLookup
from .train import predict_mlp, train_mlp


ROOT = Path(__file__).resolve().parents[1]
SEED = 0
EPOCHS = 60

# (hidden units, learning rate, batch size)
MLP_CONFIGS = [
    (128, 0.003, 2048),
    (128, 0.001, 2048),
    (128, 0.010, 2048),
    (128, 0.003, 1024),
    (128, 0.003, 4096),
    (64, 0.003, 2048),
    (256, 0.003, 2048),
]


def load_dataset(path):
    """Read starting integers and log fall times from a generated CSV"""
    ns, targets = [], []
    with open(path, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            ns.append(int(row["n"]))
            targets.append(float(row["log_sigma"]))

    if not ns:
        raise ValueError(f"Empty dataset: {path}")

    return np.asarray(ns, dtype=np.int64), np.asarray(targets)


def split_indices(size: int, seed: int = SEED):
    """Split row indices into 70% training, 15% validation, 15% test"""
    if size < 3:
        raise ValueError("Need at least three examples")

    indices = np.random.default_rng(seed).permutation(size)
    val_size = max(1, round(0.15 * size))
    test_size = max(1, round(0.15 * size))
    train_size = size - val_size - test_size

    return (
        indices[:train_size],
        indices[train_size:train_size + val_size],
        indices[train_size + val_size:],
    )


def errors(y_true, y_pred):
    """Return mean absolute error and mean squared error"""
    actual = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Target array and prediction array must have same nonzero length")

    diff = actual - predicted
    return float(np.mean(np.abs(diff))), float(np.mean(diff**2))


def exact_match_percentage(y_true, y_pred):
    """Percentage of predictions matching the integer fall time"""
    actual = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Target array and prediction array must have same nonzero length")

    true_times = np.rint(np.exp(actual))

    # Round predicted fall times to the nearest integer, with halfway values rounded up.
    estimated_times = np.exp(predicted)
    lower_times = np.floor(estimated_times)
    predicted_times = np.maximum(
        1, lower_times + (predicted >= np.log(lower_times + 0.5))
    )
    return 100 * float(np.mean(true_times == predicted_times))


def residue_coverage_percentage(train_n, test_n, bit_window):
    """Percentage of test integers whose residues occur in training"""
    modulus = 1 << bit_window
    train_residues = np.unique(np.asarray(train_n) % modulus)
    test_residues = np.asarray(test_n) % modulus
    return 100 * float(np.mean(np.isin(test_residues, train_residues)))


def run_experiments():
    main_n, main_y = load_dataset(ROOT / "data" / "main_dataset.csv")
    high_n, high_y = load_dataset(ROOT / "data" / "highrange_dataset.csv")
    train_idx, val_idx, test_idx = split_indices(len(main_n))

    n_train, y_train = main_n[train_idx], main_y[train_idx]
    n_val, y_val = main_n[val_idx], main_y[val_idx]
    n_test, y_test = main_n[test_idx], main_y[test_idx]

    X_train = build_feature_matrix(n_train, bit_window=BIT_WINDOW)
    X_val = build_feature_matrix(n_val, bit_window=BIT_WINDOW)
    X_test = build_feature_matrix(n_test, bit_window=BIT_WINDOW)
    X_high = build_feature_matrix(high_n, bit_window=BIT_WINDOW)

    linear = LinearRegression().fit(X_train, y_train)
    lookup16 = ResidueMedianLookup(bit_window=16).fit(n_train, y_train)
    lookup_full = ResidueMedianLookup(bit_window=BIT_WINDOW).fit(n_train, y_train)

    output = ROOT / "results"
    output.mkdir(exist_ok=True)

    best_model, best_config, best_mse = None, None, float("inf")
    tuning_rows = []
    for hidden_dim, learning_rate, batch_size in MLP_CONFIGS:
        print(
            f"Training MLP: hidden={hidden_dim}, "
            f"lr={learning_rate}, batch={batch_size}", flush=True
        )
        model = train_mlp(
            X_train, y_train, hidden_dim=hidden_dim, epochs=EPOCHS,
            learning_rate=learning_rate, batch_size=batch_size, seed=SEED,
            validation=(X_val, y_val)
        )
        mae, mse = errors(y_val, predict_mlp(model, X_val))
        tuning_rows.append([hidden_dim, learning_rate, batch_size, mae, mse])
        print(f"  validation MAE={mae:.5f}, MSE={mse:.5f}", flush=True)
        if mse < best_mse:
            best_model = model
            best_config = (hidden_dim, learning_rate, batch_size)
            best_mse = mse

    with open(output / "tuning.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "hidden_dim", "learning_rate", "batch_size",
            "validation_mae", "validation_mse",
        ])
        writer.writerows(tuning_rows)

    print(
        f"Selected MLP: hidden={best_config[0]}, "
        f"lr={best_config[1]}, batch={best_config[2]}"
    )

    bits_train = build_feature_matrix(
        n_train, bit_window=BIT_WINDOW, with_scalars=False
    )
    bits_val = build_feature_matrix(
        n_val, bit_window=BIT_WINDOW, with_scalars=False
    )
    bits_test = build_feature_matrix(
        n_test, bit_window=BIT_WINDOW, with_scalars=False
    )
    bits_high = build_feature_matrix(
        high_n, bit_window=BIT_WINDOW, with_scalars=False
    )
    bits_model = train_mlp(
        bits_train, y_train, hidden_dim=best_config[0], epochs=EPOCHS,
        learning_rate=best_config[1], batch_size=best_config[2], seed=SEED,
        validation=(bits_val, y_val)
    )

    train_median = float(np.median(y_train))
    predictions = [
        ("training_median", np.full(len(y_test), train_median),
         np.full(len(high_y), train_median)),
        ("linear", linear.predict(X_test), linear.predict(X_high)),
        ("lookup_16", lookup16.predict(n_test), lookup16.predict(high_n)),
        (f"lookup_{BIT_WINDOW}", lookup_full.predict(n_test),
         lookup_full.predict(high_n)),
        ("mlp", predict_mlp(best_model, X_test),
         predict_mlp(best_model, X_high)),
        ("mlp_bits_only", predict_mlp(bits_model, bits_test),
         predict_mlp(bits_model, bits_high)),
    ]

    rows = []
    for name, pred_test, pred_high in predictions:
        for dataset, ns, actual, predicted in (
            ("main_test", n_test, y_test, pred_test),
            ("high_range", high_n, high_y, pred_high),
        ):
            mae, mse = errors(actual, predicted)
            exact_pct = exact_match_percentage(actual, predicted)
            coverage_pct = ""
            if name == "lookup_16":
                coverage_pct = residue_coverage_percentage(n_train, ns, 16)
            elif name == f"lookup_{BIT_WINDOW}":
                coverage_pct = residue_coverage_percentage(n_train, ns, BIT_WINDOW)

            rows.append([name, dataset, mae, mse, exact_pct, coverage_pct])
            message = (
                f"{name:14s} {dataset:11s} MAE={mae:.5f} "
                f"MSE={mse:.5f} exact={exact_pct:.2f}%"
            )
            if coverage_pct != "":
                message += f" coverage={coverage_pct:.2f}%"
            print(message)

    with open(output / "metrics.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "model", "dataset", "mae", "mse", "exact_match_pct", "residue_coverage_pct"
        ])
        writer.writerows(rows)


if __name__ == "__main__":
    run_experiments()