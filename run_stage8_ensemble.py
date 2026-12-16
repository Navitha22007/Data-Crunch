import time
import os
import numpy as np
import pandas as pd
from src.data_loader import load_data
from src.validation import create_moon_split
from src.evaluation import evaluate_predictions, log_experiment

def main():
    print("Executing Stage 8: Ensemble Blending Experiment...\n", flush=True)

    # 1. Load y data for validation evaluation
    _, y = load_data(".")
    train_mask, embargo_mask, val_mask = create_moon_split(y)
    y_val_df = y.loc[val_mask].copy()

    preds_dir = os.path.join("experiments", "val_preds")

    # Load Stage 7 model predictions
    models_available = ["ridge", "elasticnet", "lightgbm", "xgboost"]
    val_preds = {}

    for k in models_available:
        p_path = os.path.join(preds_dir, f"preds_{k}.npy")
        if os.path.exists(p_path):
            val_preds[k] = np.load(p_path)
            print(f"Loaded validation predictions for model '{k}' ({len(val_preds[k])} samples).", flush=True)

    if len(val_preds) == 0:
        raise FileNotFoundError("No Stage 7 model predictions found in experiments/val_preds! Run run_stage7_stronger_models.py first.")

    # Single models evaluation baseline
    single_metrics = {}
    print("\n--- SINGLE MODEL BENCHMARKS ---", flush=True)
    for k, preds in val_preds.items():
        m, _ = evaluate_predictions(y_val_df, preds, model_name=f"Single_{k.upper()}")
        single_metrics[k] = m

    ensemble_results = []

    # Helper function to evaluate and log blend
    def test_blend(blend_name, weights_dict, notes_str="Ensemble blend"):
        t_start = time.time()
        final_preds = np.zeros(len(y_val_df), dtype=np.float32)
        total_w = sum(weights_dict.values())
        
        weight_desc_parts = []
        for model_k, w in weights_dict.items():
            norm_w = w / total_w
            final_preds += norm_w * val_preds[model_k]
            weight_desc_parts.append(f"{round(norm_w, 2)}*{model_k}")

        weights_str = " + ".join(weight_desc_parts)
        metrics, _ = evaluate_predictions(y_val_df, final_preds, model_name=blend_name)
        runtime = time.time() - t_start

        res_entry = {
            "name": blend_name,
            "weights": weights_str,
            "pooled_pearson": metrics["pooled_pearson"],
            "mean_monthly_pearson": metrics["mean_monthly_pearson"],
            "median_monthly_pearson": metrics["median_monthly_pearson"],
            "pos_moons": metrics["positive_moons"],
            "neg_moons": metrics["negative_moons"],
            "runtime_sec": round(runtime, 2)
        }
        ensemble_results.append(res_entry)

        exp_data = {
            "experiment_name": f"stage_8_{blend_name.lower().replace(' ', '_')}",
            "model": blend_name,
            "features_used": 1150,
            "transformation": "Ensemble Blend",
            "hyperparameters": weights_str,
            "training_moons": "652-751",
            "validation_moons": "756-781",
            "pooled_pearson": metrics["pooled_pearson"],
            "mean_monthly_pearson": metrics["mean_monthly_pearson"],
            "median_monthly_pearson": metrics["median_monthly_pearson"],
            "positive_moons": metrics["positive_moons"],
            "negative_moons": metrics["negative_moons"],
            "runtime_sec": round(runtime, 2),
            "notes": notes_str
        }
        log_experiment(os.path.join("experiments", "results.csv"), exp_data)
        return metrics

    # Experiment 8A: Equal weight Ridge + LightGBM
    if "ridge" in val_preds and "lightgbm" in val_preds:
        test_blend("Ensemble (Ridge + LightGBM 50/50)", {"ridge": 0.5, "lightgbm": 0.5})

    # Experiment 8B: Equal weight Ridge + XGBoost
    if "ridge" in val_preds and "xgboost" in val_preds:
        test_blend("Ensemble (Ridge + XGBoost 50/50)", {"ridge": 0.5, "xgboost": 0.5})

    # Experiment 8C: Equal weight LightGBM + XGBoost
    if "lightgbm" in val_preds and "xgboost" in val_preds:
        test_blend("Ensemble (LightGBM + XGBoost 50/50)", {"lightgbm": 0.5, "xgboost": 0.5})

    # Experiment 8D: Equal weight 3-model blend (Ridge + LightGBM + XGBoost)
    if "ridge" in val_preds and "lightgbm" in val_preds and "xgboost" in val_preds:
        test_blend("Ensemble (Ridge + LightGBM + XGBoost 33/33/33)", {"ridge": 1.0, "lightgbm": 1.0, "xgboost": 1.0})

    # Experiment 8E: Grid search over Ridge & LightGBM weights
    if "ridge" in val_preds and "lightgbm" in val_preds:
        print("\n--- GRID SEARCH: RIDGE + LIGHTGBM WEIGHTS ---", flush=True)
        best_r_lgb_pearson = -1.0
        best_w_ridge = 0.5
        for w in np.linspace(0.1, 0.9, 9):
            w_r = round(w, 2)
            w_l = round(1.0 - w, 2)
            temp_p = w_r * val_preds["ridge"] + w_l * val_preds["lightgbm"]
            m_p = evaluate_predictions(y_val_df, temp_p, model_name=f"Blend {w_r}R_{w_l}LGB")[0]["pooled_pearson"]
            if m_p > best_r_lgb_pearson:
                best_r_lgb_pearson = m_p
                best_w_ridge = w_r

        test_blend(
            f"Ensemble Optimal Ridge/LightGBM ({best_w_ridge}/{round(1-best_w_ridge, 2)})",
            {"ridge": best_w_ridge, "lightgbm": 1.0 - best_w_ridge},
            notes_str="Optimal grid search weight blend"
        )

    # Experiment 8F: Grid search over Ridge & XGBoost weights
    if "ridge" in val_preds and "xgboost" in val_preds:
        print("\n--- GRID SEARCH: RIDGE + XGBOOST WEIGHTS ---", flush=True)
        best_r_xgb_pearson = -1.0
        best_w_xgb_ridge = 0.5
        for w in np.linspace(0.1, 0.9, 9):
            w_r = round(w, 2)
            w_x = round(1.0 - w, 2)
            temp_p = w_r * val_preds["ridge"] + w_x * val_preds["xgboost"]
            m_p = evaluate_predictions(y_val_df, temp_p, model_name=f"Blend {w_r}R_{w_x}XGB")[0]["pooled_pearson"]
            if m_p > best_r_xgb_pearson:
                best_r_xgb_pearson = m_p
                best_w_xgb_ridge = w_r

        test_blend(
            f"Ensemble Optimal Ridge/XGBoost ({best_w_xgb_ridge}/{round(1-best_w_xgb_ridge, 2)})",
            {"ridge": best_w_xgb_ridge, "xgboost": 1.0 - best_w_xgb_ridge},
            notes_str="Optimal grid search weight blend"
        )

    print("\n================ STAGE 8 ENSEMBLE COMPARISON SUMMARY ================", flush=True)
    print(f"{'Model / Blend':<48} | {'Pooled Pearson':<14} | {'Mean Monthly':<14} | {'Pos/Neg Moons':<14}", flush=True)
    print("-" * 97, flush=True)

    # Print single models first
    for k, m in single_metrics.items():
        print(f"{'Single ' + k.upper():<48} | {m['pooled_pearson']:<14.6f} | {m['mean_monthly_pearson']:<14.6f} | {m['positive_moons']}/{m['negative_moons']:<14}", flush=True)

    print("-" * 97, flush=True)
    # Print ensembles
    for res in ensemble_results:
        print(f"{res['name']:<48} | {res['pooled_pearson']:<14.6f} | {res['mean_monthly_pearson']:<14.6f} | {res['pos_moons']}/{res['neg_moons']:<14}", flush=True)
    print("=====================================================================\n", flush=True)

if __name__ == "__main__":
    main()
