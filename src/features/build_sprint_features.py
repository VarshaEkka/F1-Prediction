
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "driver_race_features.csv"
)

SPRINT_PATH = (
    PROJECT_ROOT
    / "data"
    / "interim"
    / "sprint_results_clean.csv"
)

print("Loading driver feature dataset...")
df = pd.read_csv(FEATURE_PATH)

print("Loading sprint dataset...")
sprint = pd.read_csv(SPRINT_PATH)

# Remove previously generated sprint features if rebuilding.
all_features = [
    "DriverPreviousSprintAvgFinish",
    "DriverPreviousSprintAvgPoints",
    "DriverPreviousSprintRaces",
    "DriverPreviousSprintWins",
    "DriverPreviousSprintPodiums",
    "ConstructorPreviousSprintAvgFinish",
    "ConstructorPreviousSprintPoints",
    "ConstructorPreviousSprintWins"
]

df = df.drop(columns=all_features, errors="ignore")

# Convert sprint result columns to numeric.
numeric_columns = [
    "SprintFinishPosition",
    "SprintPoints"
]

for col in numeric_columns:
    sprint[col] = pd.to_numeric(
        sprint[col], errors="coerce"
    )

# Treat invalid/non-positive finishing positions as missing.
sprint.loc[
    sprint["SprintFinishPosition"] <= 0,
    "SprintFinishPosition"
] = float("nan")

sprint = sprint.sort_values(
    ["Year", "Round", "DriverId"]
).reset_index(drop=True)

# --------------------------------------------------
# DRIVER HISTORICAL SPRINT FEATURES
# --------------------------------------------------

print("Building historical driver sprint features...")

driver_group = sprint.groupby(
    "DriverId",
    sort=False
)

sprint["DriverPreviousSprintAvgFinish"] = (
    driver_group["SprintFinishPosition"]
    .transform(
        lambda s: s.shift(1).expanding().mean()
    )
)

sprint["DriverPreviousSprintAvgPoints"] = (
    driver_group["SprintPoints"]
    .transform(
        lambda s: s.shift(1).expanding().mean()
    )
)

sprint["DriverPreviousSprintRaces"] = (
    driver_group["SprintFinishPosition"]
    .transform(
        lambda s: (
            s.notna()
            .astype(int)
            .shift(1)
            .fillna(0)
            .cumsum()
        )
    )
)

sprint["DriverPreviousSprintWins"] = (
    driver_group["SprintFinishPosition"]
    .transform(
        lambda s: (
            s.eq(1)
            .astype(int)
            .shift(1)
            .fillna(0)
            .cumsum()
        )
    )
)

sprint["DriverPreviousSprintPodiums"] = (
    driver_group["SprintFinishPosition"]
    .transform(
        lambda s: (
            s.le(3)
            .astype(int)
            .shift(1)
            .fillna(0)
            .cumsum()
        )
    )
)

driver_features = [
    "DriverPreviousSprintAvgFinish",
    "DriverPreviousSprintAvgPoints",
    "DriverPreviousSprintRaces",
    "DriverPreviousSprintWins",
    "DriverPreviousSprintPodiums"
]

driver_history = sprint[
    ["Year", "Round", "DriverId"] + driver_features
].copy()

# --------------------------------------------------
# CONSTRUCTOR HISTORICAL SPRINT FEATURES
# --------------------------------------------------

print("Building historical constructor sprint features...")

constructor_races = (
    sprint.groupby(
        ["Year", "Round", "ConstructorId"],
        as_index=False
    )
    .agg(
        ConstructorSprintAvgFinish=(
            "SprintFinishPosition", "mean"
        ),
        ConstructorSprintPoints=(
            "SprintPoints", "sum"
        ),
        ConstructorSprintWins=(
            "SprintFinishPosition",
            lambda s: s.eq(1).sum()
        )
    )
)

constructor_races = constructor_races.sort_values(
    ["Year", "Round", "ConstructorId"]
).reset_index(drop=True)

constructor_group = constructor_races.groupby(
    "ConstructorId",
    sort=False
)

constructor_races["ConstructorPreviousSprintAvgFinish"] = (
    constructor_group["ConstructorSprintAvgFinish"]
    .transform(
        lambda s: s.shift(1).expanding().mean()
    )
)

constructor_races["ConstructorPreviousSprintPoints"] = (
    constructor_group["ConstructorSprintPoints"]
    .transform(
        lambda s: s.shift(1).expanding().sum()
    )
)

constructor_races["ConstructorPreviousSprintWins"] = (
    constructor_group["ConstructorSprintWins"]
    .transform(
        lambda s: s.shift(1).fillna(0).cumsum()
    )
)

constructor_features = [
    "ConstructorPreviousSprintAvgFinish",
    "ConstructorPreviousSprintPoints",
    "ConstructorPreviousSprintWins"
]

constructor_history = constructor_races[
    ["Year", "Round", "ConstructorId"] + constructor_features
].copy()

# --------------------------------------------------
# MERGE HISTORICAL FEATURES
# --------------------------------------------------

print("Merging sprint features...")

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

# No previous sprint history means zero previous events/wins/podiums.
count_features = [
    "DriverPreviousSprintRaces",
    "DriverPreviousSprintWins",
    "DriverPreviousSprintPodiums",
    "ConstructorPreviousSprintPoints",
    "ConstructorPreviousSprintWins"
]

df[count_features] = df[count_features].fillna(0)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

print("\n--- SPRINT FEATURE VALIDATION ---")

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

print("\nSample sprint features:")
print(
    df[all_features].head(10).to_string(index=False)
)

print("\nHistorical sprint activity:")
print(
    "Maximum previous sprint races:",
    df["DriverPreviousSprintRaces"].max()
)

print(
    "Rows with previous sprint experience:",
    (df["DriverPreviousSprintRaces"] > 0).sum()
)

df.to_csv(FEATURE_PATH, index=False)

print("\nSaved to:", FEATURE_PATH)
print("\nSprint feature engineering completed.")
