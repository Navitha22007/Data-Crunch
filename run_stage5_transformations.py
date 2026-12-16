import time
import os
import numpy as np
import pandas as pd
from src.data_loader import load_data
from src.validation import create_moon_split
from src.features import (
    get_feature_cols,
    scale_features_train_only,
    transform_cross_sectional_rank,
    transform_cross_sectional_zscore
)
from src.models import RidgeModel
from src.evaluation import evaluate_predictions, log_experiment

def evaluate_transformation(X_df, y_df, train_mask, val_mask, feature_cols, exp_name, transform_name, alpha=100.0):
    start_time = time.time()
    
    X_train_raw = X_df.loc[train_mask]
    y_train = y_df.loc[train_mask, "target"].values

    X_val_raw = X_df.loc[val_mask]
    y_val_df = y_df.loc[val_mask].copy()

    # Scale using scaler fit ONLY on training data
    X_train_scaled, X_val_scaled, _ = scale_features_train_only(
        X_train_raw, X_val_raw, feature_cols
    )

    model = RidgeModel(alpha=alpha, random_state=42)
    model.fit(X_train_scaled, y_train)

    val_preds = model.predict(X_val_scaled)
    runtime = time.time() - start_time

    metrics, per_moon_df = evaluate_predictions(y_val_df, val_preds, model_name=f"Ridge ({transform_name})")

    exp_data = {
        "experiment_name": exp_name,
        "model": f"Ridge(alpha={alpha})",
        "features_used": len(feature_cols),
        "transformation": transform_name,
        "hyperparameters": f"alpha={alpha}",
        "training_moons": "652-751",
        "validation_moons": "756-781",
        "pooled_pearson": metrics["pooled_pearson"],
        "mean_monthly_pearson": metrics["mean_monthly_pearson"],
        "median_monthly_pearson": metrics["median_monthly_pearson"],
        "positive_moons": metrics["positive_moons"],
        "negative_moons": metrics["negative_moons"],
        "runtime_sec": round(runtime, 2),
        "notes": f"Ridge regression with {transform_name} features"
    }

    log_experiment(os.path.join("experiments", "results.csv"), exp_data)
    return metrics, per_moon_df


def main():
    print("Executing Stage 5: Cross-Sectional Feature Transformations Experiment...\n")

    # 1. Load data
    X_raw, y = load_data(".")

    # 2. Validation split
    train_mask, embargo_mask, val_mask = create_moon_split(X_raw)
    feature_cols = get_feature_cols(X_raw)

    results_summary = []

    # Experiment A: Raw features (already run, but evaluating cleanly)
    print("\n--- EXPERIMENT 5A: RAW FEATURES ---")
    metrics_raw, _ = evaluate_transformation(
        X_raw, y, train_mask, val_mask, feature_cols,
        exp_name="stage_5_raw_ridge",
        transform_name="Raw Features"
    )
    results_summary.append(("Raw Features", metrics_raw))

    # Experiment B: Cross-Sectional Rank Features
    print("\n--- EXPERIMENT 5B: CROSS-SECTIONAL RANK FEATURES ---")
    X_rank = transform_cross_sectional_rank(X_raw, feature_cols)
    metrics_rank, _ = evaluate_transformation(
        X_rank, y, train_mask, val_mask, feature_cols,
        exp_name="stage_5_rank_ridge",
        transform_name="Cross-Sectional Rank"
    )
    results_summary.append(("Cross-Sectional Rank", metrics_rank))

    # Experiment C: Cross-Sectional Z-score Features
    print("\n--- EXPERIMENT 5C: CROSS-SECTIONAL Z-SCORE FEATURES ---")
    X_zscore = transform_cross_sectional_zscore(X_raw, feature_cols)
    metrics_zscore, _ = evaluate_transformation(
        X_zscore, y, train_mask, val_mask, feature_cols,
        exp_name="stage_5_zscore_ridge",
        transform_name="Cross-Sectional Z-Score"
    )
    results_summary.append(("Cross-Sectional Z-Score", metrics_zscore))

    # Display comparison table
    print("\n================ STAGE 5 FEATURE TRANSFORMATION COMPARISON ================")
    print(f"{'Transformation':<26} | {'Pooled Pearson':<14} | {'Mean Monthly':<14} | {'Pos/Neg Moons':<14}")
    print("-" * 75)
    for name, m in results_summary:
        print(f"{name:<26} | {m['pooled_pearson']:<14.6f} | {m['mean_monthly_pearson']:<14.6f} | {m['positive_moons']}/{m['negative_moons']:<14}")
    print("==========================================================================\n")

if __name__ == "__main__":
    main()
