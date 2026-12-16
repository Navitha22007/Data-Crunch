import os
import pandas as pd
import numpy as np
from scipy.stats import pearsonr

def calculate_pooled_pearson(y_true, y_pred):
    """
    Computes overall (pooled) Pearson correlation.
    Handles constant/zero predictions safely.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if np.all(y_pred == y_pred[0]) or np.all(y_true == y_true[0]):
        return 0.0

    r, _ = pearsonr(y_true, y_pred)
    if np.isnan(r):
        return 0.0
    return float(r)


def calculate_per_moon_pearson(df_val, target_col="target", pred_col="pred"):
    """
    Calculates per-moon Pearson correlation and stock count.
    """
    records = []
    for moon, group in df_val.groupby("moon"):
        y_t = group[target_col].values
        y_p = group[pred_col].values
        n_stocks = len(group)

        if np.all(y_p == y_p[0]) or np.all(y_t == y_t[0]):
            corr = 0.0
        else:
            corr, _ = pearsonr(y_t, y_p)
            if np.isnan(corr):
                corr = 0.0

        records.append({
            "moon": int(moon),
            "pearson": float(corr),
            "n_stocks": int(n_stocks)
        })

    return pd.DataFrame(records)


def evaluate_predictions(y_val_df, y_pred, model_name="Model"):
    """
    Comprehensive evaluation function returning statistics and per-moon breakdown.
    """
    df_eval = y_val_df[["moon", "target"]].copy()
    df_eval["pred"] = y_pred

    pooled_pearson = calculate_pooled_pearson(df_eval["target"].values, df_eval["pred"].values)
    per_moon_df = calculate_per_moon_pearson(df_eval, target_col="target", pred_col="pred")

    pearson_vals = per_moon_df["pearson"].values
    mean_pearson = float(np.mean(pearson_vals))
    median_pearson = float(np.median(pearson_vals))
    std_pearson = float(np.std(pearson_vals))
    pos_moons = int(np.sum(pearson_vals > 0))
    neg_moons = int(np.sum(pearson_vals < 0))
    zero_moons = int(np.sum(pearson_vals == 0))

    metrics = {
        "model_name": model_name,
        "pooled_pearson": pooled_pearson,
        "mean_monthly_pearson": mean_pearson,
        "median_monthly_pearson": median_pearson,
        "std_monthly_pearson": std_pearson,
        "positive_moons": pos_moons,
        "negative_moons": neg_moons,
        "zero_moons": zero_moons,
        "total_moons": len(per_moon_df)
    }

    print(f"\n================ EVALUATION RESULTS: {model_name} ================")
    print(f"Pooled Pearson:         {pooled_pearson:.6f}")
    print(f"Mean Monthly Pearson:   {mean_pearson:.6f}")
    print(f"Median Monthly Pearson: {median_pearson:.6f}")
    print(f"Std Monthly Pearson:    {std_pearson:.6f}")
    print(f"Positive Moons:         {pos_moons} / {len(per_moon_df)}")
    print(f"Negative Moons:         {neg_moons} / {len(per_moon_df)}")
    if zero_moons > 0:
        print(f"Zero Moons:             {zero_moons} / {len(per_moon_df)}")

    print("\n--- PER-MOON PEARSON CORRELATION TABLE ---")
    print(f"{'Moon':<8} | {'Pearson':<12} | {'Stocks':<8}")
    print("-" * 34)
    for _, row in per_moon_df.iterrows():
        print(f"{int(row['moon']):<8} | {row['pearson']:<12.6f} | {int(row['n_stocks']):<8}")
    print("=================================================================\n")

    return metrics, per_moon_df


def log_experiment(results_csv_path, exp_data):
    """
    Logs experiment metrics to experiments/results.csv.
    """
    headers = [
        "experiment_name", "model", "features_used", "transformation",
        "hyperparameters", "training_moons", "validation_moons",
        "pooled_pearson", "mean_monthly_pearson", "median_monthly_pearson",
        "positive_moons", "negative_moons", "runtime_sec", "notes"
    ]

    os.makedirs(os.path.dirname(results_csv_path), exist_ok=True)
    write_header = not os.path.exists(results_csv_path)

    df_row = pd.DataFrame([exp_data])
    for h in headers:
        if h not in df_row.columns:
            df_row[h] = ""

    df_row = df_row[headers]
    df_row.to_csv(results_csv_path, mode="a", index=False, header=write_header)
    print(f"Logged experiment '{exp_data.get('experiment_name')}' to {results_csv_path}")
