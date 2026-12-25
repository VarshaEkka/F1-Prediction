
import pandas as pd
from pathlib import Path

INPUT_PATH = "data/processed/driver_race_dataset.csv"
OUTPUT_PATH = "data/processed/driver_race_features.csv"

print("Loading integrated dataset...")

df = pd.read_csv(INPUT_PATH)

# Ensure dates and numeric columns are usable
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

numeric_columns = [
    "FinishPosition",
    "Points",
    "QualifyingPosition",
    "GridPosition"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Sort chronologically before calculating historical features
df = df.sort_values(
    ["Date", "Year", "Round", "DriverId"]
).reset_index(drop=True)

print("Building historical driver features...")

driver_group = df.groupby("DriverId", sort=False)

# Previous race result
df["PreviousFinishPosition"] = (
    driver_group["FinishPosition"].shift(1)
)

# Rolling average finishing positions
df["DriverAvgFinishLast3"] = (
    driver_group["FinishPosition"]
    .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
)

df["DriverAvgFinishLast5"] = (
    driver_group["FinishPosition"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

# Rolling average points
df["DriverAvgPointsLast3"] = (
    driver_group["Points"]
    .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
)

df["DriverAvgPointsLast5"] = (
    driver_group["Points"]
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
)

# Number of previous race starts
df["DriverRacesBeforeRace"] = (
    driver_group.cumcount()
)

# Historical wins and podiums (integer counts)
df["HistoricalDriverWinsBeforeRace"] = (
    driver_group["FinishPosition"]
    .transform(
        lambda s: s.eq(1).astype(int).shift(1).fillna(0).cumsum()
    )
)

df["HistoricalDriverPodiumsBeforeRace"] = (
    driver_group["FinishPosition"]
    .transform(
        lambda s: s.le(3).astype(int).shift(1).fillna(0).cumsum()
    )
)

# Corrected grid position for modelling
df["GridPositionClean"] = df["GridPosition"].replace(
    0, float("nan")
)

# Save the feature dataset
Path("data/processed").mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

# Validation
new_features = [
    "PreviousFinishPosition",
    "DriverAvgFinishLast3",
    "DriverAvgFinishLast5",
    "DriverAvgPointsLast3",
    "DriverAvgPointsLast5",
    "DriverRacesBeforeRace",
    "HistoricalDriverWinsBeforeRace",
    "HistoricalDriverPodiumsBeforeRace",
    "GridPositionClean"
]

print("\n--- FEATURE VALIDATION ---")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Duplicate driver-race records:",
      df.duplicated(["Year", "Round", "DriverId"]).sum())

print("\nNew feature columns:")
print(df[new_features].head(10).to_string(index=False))

print("\nMissing values in new features:")
print(df[new_features].isna().sum().to_string())

print("\nSaved to:", OUTPUT_PATH)
print("\nDriver feature engineering completed.")

print("\n--- HISTORICAL COUNT VALIDATION ---")

print(
    df[
        [
            "HistoricalDriverWinsBeforeRace",
            "HistoricalDriverPodiumsBeforeRace"
        ]
    ].dtypes
)

print(
    df[
        [
            "HistoricalDriverWinsBeforeRace",
            "HistoricalDriverPodiumsBeforeRace"
        ]
    ].describe()
)