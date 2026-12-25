
import pandas as pd

INPUT_PATH = "data/processed/driver_race_features.csv"
OUTPUT_PATH = "data/processed/driver_race_features.csv"

print("Loading driver feature dataset...")

df = pd.read_csv(INPUT_PATH)
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Ensure numeric values
df["FinishPosition"] = pd.to_numeric(
    df["FinishPosition"], errors="coerce"
)
df["Points"] = pd.to_numeric(
    df["Points"], errors="coerce"
)

print("Aggregating constructor performance by race...")

# One record per constructor per Grand Prix
constructor_races = (
    df.groupby(
        ["Year", "Round", "Date", "ConstructorId"],
        as_index=False
    )
    .agg(
        ConstructorRaceAvgFinish=("FinishPosition", "mean"),
        ConstructorRacePoints=("Points", "sum"),
        ConstructorRaceWins=(
            "FinishPosition",
            lambda s: s.eq(1).sum()
        ),
        ConstructorRacePodiums=(
            "FinishPosition",
            lambda s: s.le(3).sum()
        )
    )
)

# Sort constructor race records chronologically
constructor_races = constructor_races.sort_values(
    ["Date", "Year", "Round", "ConstructorId"]
).reset_index(drop=True)

group = constructor_races.groupby(
    "ConstructorId", sort=False
)

print("Building historical constructor features...")

# Previous race performance
constructor_races["ConstructorPreviousAvgFinish"] = (
    group["ConstructorRaceAvgFinish"].shift(1)
)

constructor_races["ConstructorPreviousPoints"] = (
    group["ConstructorRacePoints"].shift(1)
)

# Rolling average finishing positions
constructor_races["ConstructorAvgFinishLast3"] = (
    group["ConstructorRaceAvgFinish"]
    .transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
)

constructor_races["ConstructorAvgFinishLast5"] = (
    group["ConstructorRaceAvgFinish"]
    .transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
)

# Rolling average points
constructor_races["ConstructorAvgPointsLast3"] = (
    group["ConstructorRacePoints"]
    .transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
)

constructor_races["ConstructorAvgPointsLast5"] = (
    group["ConstructorRacePoints"]
    .transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
)

# Number of previous races
constructor_races["ConstructorRacesBeforeRace"] = (
    group.cumcount()
)

# Historical wins and podiums
constructor_races["HistoricalConstructorWinsBeforeRace"] = (
    group["ConstructorRaceWins"]
    .transform(
        lambda s: s.shift(1).fillna(0).cumsum()
    )
)

constructor_races["HistoricalConstructorPodiumsBeforeRace"] = (
    group["ConstructorRacePodiums"]
    .transform(
        lambda s: s.shift(1).fillna(0).cumsum()
    )
)

# Features to merge back into driver-level dataset
feature_columns = [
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

merge_columns = [
    "Year", "Round", "ConstructorId"
] + feature_columns

columns_to_remove = []

for col in df.columns:
    if col.endswith(("_x", "_y")) and "Constructor" in col:
        columns_to_remove.append(col)

    elif col in feature_columns:
        columns_to_remove.append(col)

df = df.drop(columns=columns_to_remove, errors="ignore")

df = df.merge(
    constructor_races[merge_columns],
    on=["Year", "Round", "ConstructorId"],
    how="left",
    validate="many_to_one"
)

# Save updated feature dataset
df.to_csv(OUTPUT_PATH, index=False)

print("\n--- CONSTRUCTOR FEATURE VALIDATION ---")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print(
    "Duplicate driver-race records:",
    df.duplicated(["Year", "Round", "DriverId"]).sum()
)

print("\n--- DEBUG: CONSTRUCTOR COLUMNS ---")
print("Expected features:")
print(feature_columns)

print("\nActual merged columns:")
print([
    col for col in df.columns
    if "Constructor" in col
])
print("\nNew constructor features:")
print(df[feature_columns].head(10).to_string(index=False))

print("\nMissing values:")
print(df[feature_columns].isna().sum().to_string())

print("\nSaved to:", OUTPUT_PATH)
print("\nConstructor feature engineering completed.")
