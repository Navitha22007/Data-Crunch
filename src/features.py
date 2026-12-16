import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, rankdata

def get_feature_cols(df):
    """
    Returns list of feature column names starting with 'Feature_'.
    """
    return [col for col in df.columns if col.startswith("Feature_")]


def scale_features_train_only(X_train, X_val, feature_cols=None):
    """
    Fits StandardScaler strictly on X_train feature columns,
    and transforms both X_train and X_val.
    Returns float32 arrays to optimize memory.
    """
    if feature_cols is None:
        feature_cols = get_feature_cols(X_train)

    scaler = StandardScaler()
    print(f"Fitting StandardScaler on {len(feature_cols)} training features...", flush=True)

    X_train_scaled = scaler.fit_transform(X_train[feature_cols]).astype(np.float32)
    print("Transforming validation features using training scaler...", flush=True)
    X_val_scaled = scaler.transform(X_val[feature_cols]).astype(np.float32)

    return X_train_scaled, X_val_scaled, scaler


def transform_cross_sectional_rank(df, feature_cols=None):
    """
    Transforms feature columns into percentile ranks (0 to 1) per moon.
    Calculated strictly within each moon independently.
    Uses scipy rankdata for high performance.
    """
    if feature_cols is None:
        feature_cols = get_feature_cols(df)

    print(f"Computing cross-sectional rank transformation for {len(feature_cols)} features across {df['moon'].nunique()} moons...", flush=True)
    
    col_dict = {}
    if "id" in df.columns:
        col_dict["id"] = df["id"].values
    col_dict["moon"] = df["moon"].values

    # Store group index arrays for fast lookup
    moon_indices = list(df.groupby("moon", sort=False).indices.values())

    for col in feature_cols:
        arr = df[col].values
        ranked_arr = np.empty(len(df), dtype=np.float32)
        for idxs in moon_indices:
            vals = arr[idxs]
            n = len(vals)
            if n <= 1:
                ranked_arr[idxs] = 0.5
            else:
                # Scipy rankdata average method, normalized to (0, 1]
                ranked_arr[idxs] = (rankdata(vals, method="average") / n).astype(np.float32)
        col_dict[col] = ranked_arr

    df_ranked = pd.DataFrame(col_dict)
    print("Cross-sectional rank transformation complete.", flush=True)
    return df_ranked


def transform_cross_sectional_zscore(df, feature_cols=None):
    """
    Transforms feature columns into Z-scores (mean=0, std=1) per moon.
    Calculated strictly within each moon independently.
    Vectorized per moon using pure numpy.
    """
    if feature_cols is None:
        feature_cols = get_feature_cols(df)

    print(f"Computing cross-sectional Z-score transformation for {len(feature_cols)} features across {df['moon'].nunique()} moons...", flush=True)
    
    col_dict = {}
    if "id" in df.columns:
        col_dict["id"] = df["id"].values
    col_dict["moon"] = df["moon"].values

    moon_indices = list(df.groupby("moon", sort=False).indices.values())

    for col in feature_cols:
        arr = df[col].values
        z_arr = np.empty(len(df), dtype=np.float32)
        for idxs in moon_indices:
            vals = arr[idxs]
            std = np.std(vals)
            if std > 1e-8:
                z_arr[idxs] = ((vals - np.mean(vals)) / std).astype(np.float32)
            else:
                z_arr[idxs] = 0.0
        col_dict[col] = z_arr

    df_zscore = pd.DataFrame(col_dict)
    print("Cross-sectional Z-score transformation complete.", flush=True)
    return df_zscore


def select_top_features_train(X_train, y_train, feature_cols=None, top_k=1150):
    """
    Ranks feature columns by absolute Pearson correlation with y_train using TRAINING DATA ONLY.
    Returns top_k feature names sorted by importance.
    """
    if feature_cols is None:
        feature_cols = get_feature_cols(X_train)

    if top_k >= len(feature_cols):
        return feature_cols

    print(f"Computing feature-target absolute Pearson correlation on training set ({len(X_train)} rows)...", flush=True)
    corrs = []
    y_vec = y_train.values if isinstance(y_train, pd.Series) else y_train

    for col in feature_cols:
        x_vec = X_train[col].values
        if np.all(x_vec == x_vec[0]):
            r = 0.0
        else:
            r, _ = pearsonr(x_vec, y_vec)
            if np.isnan(r):
                r = 0.0
        corrs.append((col, abs(r)))

    corrs.sort(key=lambda x: x[1], reverse=True)
    selected_features = [col for col, corr in corrs[:top_k]]
    
    print(f"Top {top_k} features selected based on training set correlation.", flush=True)
    print(f"Top 5 selected features & absolute correlations: {[(col, round(c, 5)) for col, c in corrs[:5]]}", flush=True)
    return selected_features
