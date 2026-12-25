
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "driver_race_features.csv"
)

PITSTOP_PATH = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "pit_stops_clean.csv"
)

print("Loading driver feature dataset...")
df = pd.read_csv(FEATURE_PATH)

df = df.drop(
    columns=[
        "DriverPreviousAvgPitStopTime",
        "DriverPreviousBestPitStopTime",
        "DriverPreviousPitStops",
        "DriverPreviousPitStopRaces",
        "ConstructorPreviousAvgPitStopTime",
        "ConstructorPreviousBestPitStopTime"
    ],
    errors="ignore"
)

print("Loading pit-stop dataset...")
pitstops = pd.read_csv(PITSTOP_PATH)

pitstops["DurationSeconds"] = pd.to_numeric(
    pitstops["DurationSeconds"], errors="coerce"
)

# Aggregate all stops into one record per driver per race.
driver_race_pits = (
    pitstops.groupby(
        ["Year", "Round", "DriverId"],
        as_index=False
    )
    .agg(
        RaceAvgPitStopTime=("DurationSeconds", "mean"),
        RaceBestPitStopTime=("DurationSeconds", "min"),
        RacePitStopCount=("DurationSeconds", "count")
    )
)

# Build driver historical features.
print("Building historical driver pit-stop features...")

driver_race_pits = driver_race_pits.sort_values(
    ["Year", "Round", "DriverId"]
).reset_index(drop=True)

driver_group = driver_race_pits.groupby(
    "DriverId",
    sort=False
)

driver_race_pits["DriverPreviousAvgPitStopTime"] = (
    driver_group["RaceAvgPitStopTime"]
    .transform(lambda s: s.shift(1).expanding().mean())
)

driver_race_pits["DriverPreviousBestPitStopTime"] = (
    driver_group["RaceBestPitStopTime"]
    .transform(lambda s: s.shift(1).expanding().min())
)

driver_race_pits["DriverPreviousPitStops"] = (
    driver_group["RacePitStopCount"]
    .transform(
        lambda s: s.shift(1).fillna(0).cumsum()
    )
)

driver_race_pits["DriverPreviousPitStopRaces"] = (
    driver_group["RacePitStopCount"]
    .transform(
        lambda s: (
            s.gt(0).astype(int).shift(1).fillna(0).cumsum()
        )
    )
)

driver_features = [
    "DriverPreviousAvgPitStopTime",
    "DriverPreviousBestPitStopTime",
    "DriverPreviousPitStops",
    "DriverPreviousPitStopRaces"
]

driver_history = driver_race_pits[
    ["Year", "Round", "DriverId"] + driver_features
]

# Build constructor-level pit-stop performance.
print("Building historical constructor pit-stop features...")

# Attach the constructor to each driver-race pit-stop record.
constructor_lookup = df[
    ["Year", "Round", "DriverId", "ConstructorId"]
].drop_duplicates()

driver_race_pits = driver_race_pits.merge(
    constructor_lookup,
    on=["Year", "Round", "DriverId"],
    how="left",
    validate="one_to_one"
)

# Aggregate individual pit stops by constructor and race.
constructor_lookup = df[
    ["Year", "Round", "DriverId", "ConstructorId"]
].drop_duplicates()

pitstops_with_constructor = pitstops.merge(
    constructor_lookup,
    on=["Year", "Round", "DriverId"],
    how="left",
    validate="many_to_one"
)

constructor_race_pits = (
    pitstops_with_constructor.groupby(
        ["Year", "Round", "ConstructorId"],
        as_index=False
    )
    .agg(
        ConstructorRaceAvgPitStopTime=("DurationSeconds", "mean"),
        ConstructorRaceBestPitStopTime=("DurationSeconds", "min")
    )
)

constructor_race_pits = constructor_race_pits.sort_values(
    ["Year", "Round", "ConstructorId"]
).reset_index(drop=True)

constructor_group = constructor_race_pits.groupby(
    "ConstructorId",
    sort=False
)

constructor_race_pits["ConstructorPreviousAvgPitStopTime"] = (
    constructor_group["ConstructorRaceAvgPitStopTime"]
    .transform(lambda s: s.shift(1).expanding().mean())
)

constructor_race_pits["ConstructorPreviousBestPitStopTime"] = (
    constructor_group["ConstructorRaceBestPitStopTime"]
    .transform(lambda s: s.shift(1).expanding().min())
)

constructor_features = [
    "ConstructorPreviousAvgPitStopTime",
    "ConstructorPreviousBestPitStopTime"
]

constructor_history = constructor_race_pits[
    ["Year", "Round", "ConstructorId"] + constructor_features
]

# Merge historical features into the main dataset.
print("Merging historical pit-stop features...")

df = df.merge(
    driver_history,
    on=["Year", "Round", "DriverId"],
    how="left",
    validate="one_to_one"
)

df = df.merge(
    constructor_history,
    on=["Year", "Round", "ConstructorId"],
    how="left",
    validate="many_to_one"
)

# Drivers without previous pit-stop history receive zero counts.
count_features = [
    "DriverPreviousPitStops",
    "DriverPreviousPitStopRaces"
]

df[count_features] = df[count_features].fillna(0)

all_features = driver_features + constructor_features

print("\n--- PIT-STOP FEATURE VALIDATION ---")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print(
    "Duplicate driver-race records:",
    df.duplicated(
        subset=["Year", "Round", "DriverId"]
    ).sum()
)

print("\nMissing values:")
print(df[all_features].isna().sum())

print("\nSample features:")
print(
    df[all_features].head(10).to_string(index=False)
)

df.to_csv(FEATURE_PATH, index=False)

print("\nSaved to:", FEATURE_PATH)
print("\nPit-stop feature engineering completed.")
