import time
import os
import numpy as np
from src.data_loader import load_data
from src.validation import create_moon_split
from src.features import get_feature_cols, scale_features_train_only
from src.models import RidgeModel
from src.evaluation import evaluate_predictions, log_experiment

def main():
    print("Executing Stage 3 & 4: Ridge Regression Model Experiment...\n")
    start_time = time.time()

    # 1. Load data
    X, y = load_data(".")

    # 2. Validation split
    train_mask, embargo_mask, val_mask = create_moon_split(X)

    feature_cols = get_feature_cols(X)
    print(f"Total predictive features: {len(feature_cols)}")

    X_train_raw = X.loc[train_mask]
    y_train = y.loc[train_mask, "target"].values

    X_val_raw = X.loc[val_mask]
    y_val_df = y.loc[val_mask].copy()

    # 3. Scaling strictly fit on training data ONLY
    X_train_scaled, X_val_scaled, scaler = scale_features_train_only(
        X_train_raw, X_val_raw, feature_cols
    )

    # 4. Train Ridge Model on training data ONLY
    alpha = 100.0
    model = RidgeModel(alpha=alpha, random_state=42)
    model.fit(X_train_scaled, y_train)

    # 5. Predict on untouched validation data
    print("Predicting on validation set...")
    val_preds = model.predict(X_val_scaled)

    runtime = time.time() - start_time

    # 6. Evaluate predictions
    metrics, per_moon_df = evaluate_predictions(y_val_df, val_preds, model_name=model.name)

    # 7. Log experiment results
    exp_data = {
        "experiment_name": "stage_3_ridge_raw_scaled",
        "model": f"Ridge(alpha={alpha})",
        "features_used": len(feature_cols),
        "transformation": "StandardScaler (Train-only)",
        "hyperparameters": f"alpha={alpha}",
        "training_moons": "652-751",
        "validation_moons": "756-781",
        "pooled_pearson": metrics["pooled_pearson"],
        "mean_monthly_pearson": metrics["mean_monthly_pearson"],
        "median_monthly_pearson": metrics["median_monthly_pearson"],
        "positive_moons": metrics["positive_moons"],
        "negative_moons": metrics["negative_moons"],
        "runtime_sec": round(runtime, 2),
        "notes": "Ridge regression on all 1150 raw features standardized on training set"
    }

    log_experiment(os.path.join("experiments", "results.csv"), exp_data)
    print("Stage 3 & 4 Ridge Execution COMPLETE!")

if __name__ == "__main__":
    main()
