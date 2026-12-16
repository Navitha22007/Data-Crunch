import time
import os
import numpy as np
import pandas as pd
from src.data_loader import load_data
from src.validation import create_moon_split
from src.features import get_feature_cols, scale_features_train_only
from src.models import RidgeModel, ElasticNetModel, LightGBMModel, XGBoostModel
from src.evaluation import evaluate_predictions, log_experiment

def main():
    print("Executing Stage 7: Stronger Models (Ridge vs ElasticNet vs LightGBM vs XGBoost)...\n", flush=True)

    # 1. Load data
    X, y = load_data(".")

    # 2. Validation split
    train_mask, embargo_mask, val_mask = create_moon_split(X)
    feature_cols = get_feature_cols(X)

    X_train_raw = X.loc[train_mask]
    y_train = y.loc[train_mask, "target"].values

    X_val_raw = X.loc[val_mask]
    y_val_df = y.loc[val_mask].copy()

    # 3. Scale features fit ONLY on training data
    X_tr_scaled, X_va_scaled, _ = scale_features_train_only(
        X_train_raw, X_val_raw, feature_cols
    )

    models_to_test = [
        ("ridge", RidgeModel(alpha=100.0, random_state=42), "alpha=100.0"),
        ("elasticnet", ElasticNetModel(alpha=0.01, l1_ratio=0.15, random_state=42), "alpha=0.01, l1_ratio=0.15"),
        ("lightgbm", LightGBMModel(n_estimators=200, learning_rate=0.03, max_depth=4, colsample_bytree=0.5, subsample=0.8, reg_lambda=10.0, random_state=42), "n_est=200, lr=0.03, depth=4, colsample=0.5"),
        ("xgboost", XGBoostModel(n_estimators=200, learning_rate=0.03, max_depth=4, colsample_bytree=0.5, subsample=0.8, reg_lambda=10.0, random_state=42), "n_est=200, lr=0.03, depth=4, colsample=0.5")
    ]

    val_preds_dict = {}
    summary_results = []

    # Directory for storing validation predictions for Stage 8
    preds_dir = os.path.join("experiments", "val_preds")
    os.makedirs(preds_dir, exist_ok=True)

    for key, model_inst, hyper_str in models_to_test:
        t_start = time.time()
        print(f"\n================ TRAINING MODEL: {model_inst.name} ================", flush=True)

        model_inst.fit(X_tr_scaled, y_train)
        preds = model_inst.predict(X_va_scaled)
        runtime = time.time() - t_start

        # Save validation predictions for Stage 8 ensembling
        val_preds_dict[key] = preds
        np.save(os.path.join(preds_dir, f"preds_{key}.npy"), preds)

        metrics, _ = evaluate_predictions(y_val_df, preds, model_name=model_inst.name)

        summary_results.append({
            "key": key,
            "name": model_inst.name,
            "pooled_pearson": metrics["pooled_pearson"],
            "mean_monthly_pearson": metrics["mean_monthly_pearson"],
            "median_monthly_pearson": metrics["median_monthly_pearson"],
            "pos_moons": metrics["positive_moons"],
            "neg_moons": metrics["negative_moons"],
            "runtime_sec": round(runtime, 2)
        })

        # Log to experiments/results.csv
        exp_data = {
            "experiment_name": f"stage_7_{key}",
            "model": model_inst.name,
            "features_used": len(feature_cols),
            "transformation": "StandardScaler (Train-only)",
            "hyperparameters": hyper_str,
            "training_moons": "652-751",
            "validation_moons": "756-781",
            "pooled_pearson": metrics["pooled_pearson"],
            "mean_monthly_pearson": metrics["mean_monthly_pearson"],
            "median_monthly_pearson": metrics["median_monthly_pearson"],
            "positive_moons": metrics["positive_moons"],
            "negative_moons": metrics["negative_moons"],
            "runtime_sec": round(runtime, 2),
            "notes": f"Stage 7 evaluation of {model_inst.name}"
        }
        log_experiment(os.path.join("experiments", "results.csv"), exp_data)

    print("\n================ STAGE 7 MODEL COMPARISON SUMMARY ================", flush=True)
    print(f"{'Model':<35} | {'Pooled Pearson':<14} | {'Mean Monthly':<14} | {'Pos/Neg Moons':<14}", flush=True)
    print("-" * 84, flush=True)
    for res in summary_results:
        print(f"{res['name']:<35} | {res['pooled_pearson']:<14.6f} | {res['mean_monthly_pearson']:<14.6f} | {res['pos_moons']}/{res['neg_moons']:<14}", flush=True)
    print("===================================================================\n", flush=True)

if __name__ == "__main__":
    main()
