import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the datasets
X = pd.read_parquet("X.reduced.small/X.reduced.parquet")
y = pd.read_parquet("y.reduced.small/y.reduced.parquet")

print("\n========== X DATA ==========")
print("Shape:", X.shape)

print("\nColumns:")
print(X.columns.tolist())

print("\nFirst 5 rows:")
print(X.head())

print("\n========== Y DATA ==========")
print("Shape:", y.shape)

print("\nColumns:")
print(y.columns.tolist())

print("\nFirst 5 rows:")
print(y.head())

print("\n========== MISSING VALUES ==========")
print("X missing values:", X.isnull().sum())
print("Y missing values:", y.isnull().sum())

print("\n========== DUPLICATE VALUES ==========")
print("X duplicate rows:", X.duplicated().sum())
print("Y duplicate rows:", y.duplicated().sum())

print("\n========== MOONS ==========")
if "moon" in X.columns:
    print("X moons:", X["moon"].min(), "to", X["moon"].max())
    print("Number of X moons:", X["moon"].nunique())

if "moon" in y.columns:
    print("Y moons:", y["moon"].min(), "to", y["moon"].max())
    print("Number of Y moons:", y["moon"].nunique())

print("\n========== IDS ==========")
if "id" in X.columns:
    print("X unique IDs:", X["id"].nunique())

if "id" in y.columns:
    print("Y unique IDs:", y["id"].nunique())

print("\n========== TARGET DESCRIBE ==========")
print(y["target"].describe())

print("\n========== FIRST 10 FEATURES ==========")
print(X[[f"Feature_{i}" for i in range(1, 11)]].describe())    


feature_cols = [col for col in X.columns if col.startswith("Feature_")]

corr = X[feature_cols].corrwith(y["target"])

top_features = corr.abs().sort_values(ascending=False).head(20).index

heatmap_data = X[list(top_features)].copy()
heatmap_data["target"] = y["target"]

plt.figure(figsize=(14, 10))
sns.heatmap(
    heatmap_data.corr(),
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Heatmap - Top 20 Features")
plt.tight_layout()
plt.show()

feature_cols = [col for col in X.columns if col.startswith("Feature_")]

corr = X[feature_cols].corrwith(y["target"])

print("\n========== CORRELATION WITH TARGET ==========")

print("Highest positive:")
print(corr.sort_values(ascending=False).head(10))

print("\nMost negative:")
print(corr.sort_values().head(10))

print("\nHighest absolute correlation:")
print(corr.abs().sort_values(ascending=False).head(20))

print("\nMaximum absolute correlation:",
      corr.abs().max())