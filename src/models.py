import numpy as np
from sklearn.linear_model import Ridge, ElasticNet
import lightgbm as lgb
import xgboost as xgb

class TrivialBaselineModel:
    """
    Trivial baseline model predicting 0 for all samples.
    """
    def __init__(self):
        self.name = "TrivialBaseline (All 0s)"

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=np.float32)


class RidgeModel:
    """
    Ridge Regression model.
    """
    def __init__(self, alpha=100.0, random_state=42):
        self.alpha = alpha
        self.random_state = random_state
        self.name = f"Ridge (alpha={alpha})"
        self.model = Ridge(alpha=alpha, random_state=random_state)

    def fit(self, X_train, y_train):
        print(f"Training Ridge regression model (alpha={self.alpha})...", flush=True)
        self.model.fit(X_train, y_train)
        print("Ridge training complete.", flush=True)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.asarray(preds, dtype=np.float32)


class ElasticNetModel:
    """
    ElasticNet Regression model.
    """
    def __init__(self, alpha=0.01, l1_ratio=0.15, random_state=42):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.random_state = random_state
        self.name = f"ElasticNet (alpha={alpha}, l1_ratio={l1_ratio})"
        self.model = ElasticNet(
            alpha=alpha,
            l1_ratio=l1_ratio,
            random_state=random_state,
            max_iter=1000
        )

    def fit(self, X_train, y_train):
        print(f"Training ElasticNet model (alpha={self.alpha}, l1_ratio={self.l1_ratio})...", flush=True)
        self.model.fit(X_train, y_train)
        print("ElasticNet training complete.", flush=True)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.asarray(preds, dtype=np.float32)


class LightGBMModel:
    """
    LightGBM Regressor with regularized parameters for noisy financial data.
    """
    def __init__(
        self,
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=10.0,
        random_state=42
    ):
        self.name = f"LightGBM (n_est={n_estimators}, lr={learning_rate}, depth={max_depth})"
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1
        )

    def fit(self, X_train, y_train):
        print(f"Training LightGBM model ({self.name})...", flush=True)
        self.model.fit(X_train, y_train)
        print("LightGBM training complete.", flush=True)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.asarray(preds, dtype=np.float32)


class XGBoostModel:
    """
    XGBoost Regressor with regularized parameters for noisy financial data.
    """
    def __init__(
        self,
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=10.0,
        random_state=42
    ):
        self.name = f"XGBoost (n_est={n_estimators}, lr={learning_rate}, depth={max_depth})"
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0
        )

    def fit(self, X_train, y_train):
        print(f"Training XGBoost model ({self.name})...", flush=True)
        self.model.fit(X_train, y_train)
        print("XGBoost training complete.", flush=True)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return np.asarray(preds, dtype=np.float32)
