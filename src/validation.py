import pandas as pd
import numpy as np

def create_moon_split(df, train_start=652, train_end=751, embargo_moons=4, val_start=756, val_end=781):
    """
    Creates leakage-safe train, embargo, and validation masks based on moon column.

    Parameters:
    - df: DataFrame containing 'moon' column
    - train_start: start moon for training (inclusive)
    - train_end: end moon for training (inclusive)
    - embargo_moons: number of embargo moons following training period
    - val_start: start moon for validation (inclusive)
    - val_end: end moon for validation (inclusive)

    Returns:
    - train_mask, embargo_mask, val_mask (boolean pandas Series)
    """
    assert "moon" in df.columns, "DataFrame must contain a 'moon' column."

    moons = df["moon"]

    embargo_start = train_end + 1
    embargo_end = train_end + embargo_moons
    assert embargo_start == 752 and embargo_end == 755, f"Expected embargo 752..755, got {embargo_start}..{embargo_end}"
    assert val_start == 756 and val_end == 781, f"Expected validation 756..781, got {val_start}..{val_end}"

    train_mask = (moons >= train_start) & (moons <= train_end)
    embargo_mask = (moons >= embargo_start) & (moons <= embargo_end)
    val_mask = (moons >= val_start) & (moons <= val_end)

    # Verification: set disjunction of moon IDs
    train_moons_set = set(df.loc[train_mask, "moon"].unique())
    embargo_moons_set = set(df.loc[embargo_mask, "moon"].unique())
    val_moons_set = set(df.loc[val_mask, "moon"].unique())

    assert train_moons_set.isdisjoint(embargo_moons_set), "Train and Embargo moons overlap!"
    assert train_moons_set.isdisjoint(val_moons_set), "Train and Validation moons overlap!"
    assert embargo_moons_set.isdisjoint(val_moons_set), "Embargo and Validation moons overlap!"

    # Verification: row counts
    n_train = train_mask.sum()
    n_embargo = embargo_mask.sum()
    n_val = val_mask.sum()
    total_rows = len(df)

    assert n_train + n_embargo + n_val == total_rows, (
        f"Row count mismatch! n_train ({n_train}) + n_embargo ({n_embargo}) + "
        f"n_val ({n_val}) = {n_train + n_embargo + n_val} != total ({total_rows})"
    )

    return train_mask, embargo_mask, val_mask


def print_split_diagnostics(df, train_mask, embargo_mask, val_mask):
    """
    Prints detailed validation split diagnostics.
    """
    train_moons = sorted(df.loc[train_mask, "moon"].unique())
    embargo_moons = sorted(df.loc[embargo_mask, "moon"].unique())
    val_moons = sorted(df.loc[val_mask, "moon"].unique())

    n_train = train_mask.sum()
    n_embargo = embargo_mask.sum()
    n_val = val_mask.sum()
    total_rows = len(df)

    print("\n================ VALIDATION SPLIT DIAGNOSTICS ================")
    print(f"TRAIN:      Moons {train_moons[0]} -> {train_moons[-1]} ({len(train_moons)} moons) | {n_train:,} rows ({n_train/total_rows:.2%})")
    print(f"EMBARGO:    Moons {embargo_moons[0]} -> {embargo_moons[-1]} ({len(embargo_moons)} moons)  | {n_embargo:,} rows ({n_embargo/total_rows:.2%})")
    print(f"VALIDATION: Moons {val_moons[0]} -> {val_moons[-1]} ({len(val_moons)} moons) | {n_val:,} rows ({n_val/total_rows:.2%})")
    print("--------------------------------------------------------------")
    print(f"Total rows: {total_rows:,} | Verification: {n_train} + {n_embargo} + {n_val} = {n_train + n_embargo + n_val}")
    print("==============================================================\n")
