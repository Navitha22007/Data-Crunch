import sys
from src.data_loader import load_data
from src.validation import create_moon_split, print_split_diagnostics

def main():
    print("Executing Stage 1: Leakage-safe Validation Split Check...\n")
    X, y = load_data(".")

    train_mask, embargo_mask, val_mask = create_moon_split(
        X,
        train_start=652,
        train_end=751,
        embargo_moons=4,
        val_start=756,
        val_end=781
    )

    print_split_diagnostics(X, train_mask, embargo_mask, val_mask)
    print("Stage 1 Validation Split Verification SUCCESSFUL!")

if __name__ == "__main__":
    main()
