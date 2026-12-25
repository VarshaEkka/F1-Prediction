
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor


# 1. Paths

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "validation_dataset.csv"
MODEL_PATH = ROOT / "models" / "catboost_baseline.cbm"
REPORT_DIR = ROOT / "reports"

df = pd.read_csv(DATA_PATH)

print("\n--- CATBOOST PREDICTION ERROR ANALYSIS ---")


# 2. Prepare features

TARGET = "FinishPosition"

EXCLUDED = [TARGET, "Race", "Date"]

features = [
    col for col in df.columns
    if col not in EXCLUDED
]

categorical = [
    "DriverId",
    "ConstructorId",
    "CircuitId"
]

X = df[features].copy()

for col in categorical:
    X[col] = X[col].fillna("__MISSING__").astype(str)


# 3. Predict

model = CatBoostRegressor()
model.load_model(MODEL_PATH)

df["RawPrediction"] = model.predict(X)

# Rank predictions within each race
df["PredictedPosition"] = (
    df.groupby(["Year", "Round"])["RawPrediction"]
    .rank(method="first", ascending=True)
)

df["PredictionError"] = (
    df["PredictedPosition"] - df[TARGET]
)

df["AbsoluteError"] = df["PredictionError"].abs()

# Add race outcome status for diagnostic purposes only.
# Status must never be used as a model feature.

full_data = pd.read_csv(
    ROOT / "data" / "processed" / "driver_race_features.csv"
)

status_data = full_data[
    ["Year", "Round", "DriverId", "Status"]
].drop_duplicates(
    subset=["Year", "Round", "DriverId"]
)

df = df.merge(
    status_data,
    on=["Year", "Round", "DriverId"],
    how="left",
    validate="one_to_one"
)

print("\n--- ERROR BY RACE STATUS ---")

status_errors = (
    df.groupby("Status")
    .agg(
        MAE=("AbsoluteError", "mean"),
        MeanError=("PredictionError", "mean"),
        Samples=("DriverId", "count")
    )
    .reset_index()
    .sort_values("MAE", ascending=False)
)

print(status_errors.to_string(index=False))

print("\n--- LARGEST ERRORS WITH RACE STATUS ---")

print(
    df.sort_values("AbsoluteError", ascending=False)[
        ["Year", "Round", "Race", "DriverId", "Status",
         "GridPositionClean", "FinishPosition",
         "PredictedPosition", "PredictionError"]
    ].head(20).to_string(index=False)
)

# 4. Worst individual predictions

print("\n--- 20 LARGEST INDIVIDUAL ERRORS ---")

worst = df.sort_values(
    "AbsoluteError",
    ascending=False
)

columns = ["Year", "Round", "Race", "DriverId", "ConstructorId",
           "GridPositionClean", "QualifyingPosition", "FinishPosition",
           "PredictedPosition", "PredictionError"]

print(worst[columns].head(20).to_string(index=False))


# 5. Race-level error analysis

race_errors = (
    df.groupby(["Year", "Round", "Race"])
    .agg(
        MAE=("AbsoluteError", "mean"),
        RMSE=("PredictionError", lambda x: np.sqrt(np.mean(x ** 2))),
        Drivers=("DriverId", "count")
    )
    .reset_index()
    .sort_values("MAE", ascending=False)
)

print("\n--- 10 MOST DIFFICULT RACES ---")
print(race_errors.head(10).to_string(index=False))


# 6. Error by starting grid position

grid_errors = (
    df.dropna(subset=["GridPositionClean"])
    .groupby("GridPositionClean")
    .agg(
        MAE=("AbsoluteError", "mean"),
        MeanError=("PredictionError", "mean"),
        Samples=("DriverId", "count")
    )
    .reset_index()
    .sort_values("GridPositionClean")
)

print("\n--- ERROR BY GRID POSITION ---")
print(grid_errors.to_string(index=False))


# 7. Save reports

REPORT_DIR.mkdir(parents=True, exist_ok=True)

df[columns + ["RawPrediction", "AbsoluteError"]].to_csv(
    REPORT_DIR / "individual_prediction_errors.csv",
    index=False
)

race_errors.to_csv(
    REPORT_DIR / "race_prediction_errors.csv",
    index=False
)

grid_errors.to_csv(
    REPORT_DIR / "grid_position_errors.csv",
    index=False
)

print("\nError analysis reports saved.")
print("\nPrediction error analysis completed.")
