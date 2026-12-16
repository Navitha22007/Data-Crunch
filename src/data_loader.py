import os
import pandas as pd
import numpy as np

def load_data(data_dir="."):
    """
    Load X and y parquet files from data_dir.
    Downcasts feature columns to float32 to conserve memory.
    Verifies ID and moon alignment between X and y.
    """
    x_path = os.path.join(data_dir, "X.reduced.small", "X.reduced.parquet")
    y_path = os.path.join(data_dir, "y.reduced.small", "y.reduced.parquet")

    if not os.path.exists(x_path):
        raise FileNotFoundError(f"X file not found at: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"y file not found at: {y_path}")

    print(f"Loading X dataset from {x_path}...")
    X = pd.read_parquet(x_path)
    print(f"Loading y dataset from {y_path}...")
    y = pd.read_parquet(y_path)

    # Verify ID and moon alignment
    assert len(X) == len(y), f"Row count mismatch: X has {len(X)} rows, y has {len(y)} rows."
    assert (X['id'] == y['id']).all(), "ID mismatch between X and y!"
    assert (X['moon'] == y['moon']).all(), "Moon mismatch between X and y!"

    # Memory optimization: cast Feature_ columns to float32
    feature_cols = [col for col in X.columns if col.startswith("Feature_")]
    X[feature_cols] = X[feature_cols].astype(np.float32)

    print(f"Successfully loaded datasets.")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Unique moons: {X['moon'].nunique()} (range: {X['moon'].min()} to {X['moon'].max()})")

    return X, y
