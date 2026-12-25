import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "driver_race_features.csv"
)

df = pd.read_csv(DATA_PATH)

print("\n--- FEATURE DATASET VALIDATION ---")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nDuplicate driver-race records:")
print(df.duplicated(
    subset=["Year", "Round", "DriverId"]
).sum())

driver_features = [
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

constructor_features = [
    "ConstructorPreviousAvgFinish",
    "ConstructorPreviousPoints",
    "ConstructorAvgFinishLast3",
    "ConstructorAvgFinishLast5",
    "ConstructorAvgPointsLast3",
    "ConstructorAvgPointsLast5",
    "ConstructorRacesBeforeRace",
    "HistoricalConstructorWinsBeforeRace",
    "HistoricalConstructorPodiumsBeforeRace"
]

print("\nDriver features present:")
for col in driver_features:
    print(f"{col}: {col in df.columns}")

print("\nConstructor features present:")
for col in constructor_features:
    print(f"{col}: {col in df.columns}")

print("\nOriginal standings columns preserved:")
for col in [
    "DriverPositionBeforeRace",
    "DriverPointsBeforeRace",
    "ConstructorPositionBeforeRace",
    "ConstructorPointsBeforeRace",
    "ConstructorWinsBeforeRace"
]:
    print(f"{col}: {col in df.columns}")

print("\nFeature dataset shape:", df.shape)