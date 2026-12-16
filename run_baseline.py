import time
import os
from src.data_loader import load_data
from src.validation import create_moon_split
from src.models import TrivialBaselineModel
from src.evaluation import evaluate_predictions, log_experiment

def main():
    print("Executing Stage 2: Trivial Baseline Experiment...\n")
    start_time = time.time()

    X, y = load_data(".")
    train_mask, embargo_mask, val_mask = create_moon_split(X)

    y_val = y.loc[val_mask].copy()

    model = TrivialBaselineModel()
    model.fit(None, None)
    preds = model.predict(y_val)

    runtime = time.time() - start_time

    metrics, per_moon_df = evaluate_predictions(y_val, preds, model_name=model.name)

    exp_data = {
        "experiment_name": "stage_2_trivial_baseline",
        "model": "TrivialBaseline",
        "features_used": 0,
        "transformation": "None",
        "hyperparameters": "None",
        "training_moons": "652-751",
        "validation_moons": "756-781",
        "pooled_pearson": metrics["pooled_pearson"],
        "mean_monthly_pearson": metrics["mean_monthly_pearson"],
        "median_monthly_pearson": metrics["median_monthly_pearson"],
        "positive_moons": metrics["positive_moons"],
        "negative_moons": metrics["negative_moons"],
        "runtime_sec": round(runtime, 2),
        "notes": "Predict constant 0 for all validation stocks"
    }

    log_experiment(os.path.join("experiments", "results.csv"), exp_data)
    print("Stage 2 Trivial Baseline Execution COMPLETE!")

if __name__ == "__main__":
    main()
