import time
import os
import numpy as np
import pandas as pd
from src.data_loader import load_data
from src.validation import create_moon_split
from src.features import (
    get_feature_cols,
    scale_features_train_only,
    select_top_features_train
)
from src.models import RidgeModel
from src.evaluation import evaluate_predictions, log_experiment

def main():
    print("Executing Stage 6: Train-Only Feature Selection Experiment...\n", flush=True)
    start_time = time.time()

    # 1. Load data
    X, y = load_data(".")

    # 2. Validation split
    train_mask, embargo_mask, val_mask = create_moon_split(X)
    all_feature_cols = get_feature_cols(X)

    X_train_full = X.loc[train_mask]
    y_train = y.loc[train_mask, "target"]

    X_val_full = X.loc[val_mask]
    y_val_df = y.loc[val_mask].copy()

    # Feature counts to test
    feature_counts = [20, 50, 100, 200, 500, 1150]
    results_list = []

    print("\n================ FEATURE SELECTION EXPERIMENTS ================", flush=True)

    for k in feature_counts:
        exp_start = time.time()
        print(f"\n--- Testing Top {k} Features ---", flush=True)
        
        # Select top k features using TRAINING DATA ONLY
        selected_cols = select_top_features_train(
            X_train_full, y_train, feature_cols=all_feature_cols, top_k=k
        )

        # Scale selected features (fit on train only)
        X_tr_scaled, X_va_scaled, _ = scale_features_train_only(
            X_train_full, X_val_full, selected_cols
        )

        # Train Ridge model
        model = RidgeModel(alpha=100.0, random_state=42)
        model.fit(X_tr_scaled, y_train.values)

        # Predict & evaluate
        val_preds = model.predict(X_va_scaled)
        exp_runtime = time.time() - exp_start

        metrics, _ = evaluate_predictions(
            y_val_df, val_preds, model_name=f"Ridge (Top {k} Features)"
        )

        results_list.append({
            "k": k,
            "pooled_pearson": metrics["pooled_pearson"],
            "mean_monthly_pearson": metrics["mean_monthly_pearson"],
            "median_monthly_pearson": metrics["median_monthly_pearson"],
            "pos_moons": metrics["positive_moons"],
            "neg_moons": metrics["negative_moons"]
        })

        # Log to experiments/results.csv
        exp_data = {
            "experiment_name": f"stage_6_top_{k}_features",
            "model": "Ridge(alpha=100.0)",
            "features_used": k,
            "transformation": "StandardScaler (Train-only)",
            "hyperparameters": "alpha=100.0",
            "training_moons": "652-751",
            "validation_moons": "756-781",
            "pooled_pearson": metrics["pooled_pearson"],
            "mean_monthly_pearson": metrics["mean_monthly_pearson"],
            "median_monthly_pearson": metrics["median_monthly_pearson"],
            "positive_moons": metrics["positive_moons"],
            "negative_moons": metrics["negative_moons"],
            "runtime_sec": round(exp_runtime, 2),
            "notes": f"Feature selection top {k} features based strictly on training moon correlation"
        }
        log_experiment(os.path.join("experiments", "results.csv"), exp_data)

    print("\n================ STAGE 6 FEATURE SELECTION COMPARISON ================", flush=True)
    print(f"{'Feature Count':<14} | {'Pooled Pearson':<14} | {'Mean Monthly':<14} | {'Pos/Neg Moons':<14}", flush=True)
    print("-" * 65, flush=True)
    for res in results_list:
        print(f"{res['k']:<14} | {res['pooled_pearson']:<14.6f} | {res['mean_monthly_pearson']:<14.6f} | {res['pos_moons']}/{res['neg_moons']:<14}", flush=True)
    print("======================================================================\n", flush=True)

if __name__ == "__main__":
    main()
