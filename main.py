import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import xgboost as xgb

def train(X_train, y_train, model_directory_path="resources", loop_moon=None, embargo=None):
    """
    Use the already-trained competition model.
    Crunch calls train(), but the trained artifacts are already present.
    """
    print("Using existing trained model artifacts...", flush=True)

    os.makedirs(model_directory_path, exist_ok=True)

    required_files = [
        "scaler.joblib",
        "ridge.joblib",
        "xgb.joblib",
    ]

    for filename in required_files:
        path = os.path.join(model_directory_path, filename)

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Required model artifact not found: {path}"
            )

        print(f"Found: {path}", flush=True)

    print("Existing model artifacts are ready.", flush=True)




def infer(X_test, model_directory_path="resources", loop_moon=None, embargo=None):
    """
    CrunchDAO Official Infer Function.
    Loads serialized artifacts from model_directory_path, processes X_test,
    and returns predictions using our 0.20 Ridge + 0.80 XGBoost Ensemble.
    Returns DataFrame containing moon, id, prediction.
    """
    feature_cols = [c for c in X_test.columns if c.startswith("Feature_")]

    scaler_path = os.path.join(model_directory_path, "scaler.joblib")
    ridge_path = os.path.join(model_directory_path, "ridge.joblib")
    xgb_path = os.path.join(model_directory_path, "xgb.joblib")

    if not os.path.exists(scaler_path) or not os.path.exists(ridge_path) or not os.path.exists(xgb_path):
        raise FileNotFoundError(f"Model artifacts missing from '{model_directory_path}'. Run train() first.")

    scaler = joblib.load(scaler_path)
    ridge = joblib.load(ridge_path)
    xgb_model = joblib.load(xgb_path)

    # Preprocess test features
    X_te_scaled = scaler.transform(X_test[feature_cols].astype(np.float32)).astype(np.float32)

    # Generate predictions
    p_ridge = ridge.predict(X_te_scaled)
    p_xgb = xgb_model.predict(X_te_scaled)

    # 0.20 Ridge + 0.80 XGBoost Ensemble
    ensemble_preds = (0.20 * p_ridge + 0.80 * p_xgb).astype(np.float32)

    # Format output DataFrame containing moon, id, prediction
    out_dict = {}

    if "moon" in X_test.columns:
        out_dict["moon"] = X_test["moon"].values
    elif loop_moon is not None:
        out_dict["moon"] = loop_moon

    if "id" in X_test.columns:
        out_dict["id"] = X_test["id"].values

    out_dict["prediction"] = ensemble_preds

    result = pd.DataFrame(out_dict)
    return result
