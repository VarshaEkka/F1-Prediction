
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "driver_race_features.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling_dataset.csv"
)

df = pd.read_csv(INPUT_PATH)

print("\n--- PREPARING MODELLING DATASET ---")

# 1. Convert qualifying times into numeric seconds

def parse_lap_time(value):
    if pd.isna(value):
        return float("nan")

    value = str(value).strip()

    if value in {"", "\\N", "nan", "NaN", "None"}:
        return float("nan")

    try:
        if ":" in value:
            minutes, seconds = value.split(":", 1)
            return int(minutes) * 60 + float(seconds)

        return float(value)

    except (ValueError, TypeError):
        return float("nan")


time_columns = {
    "Q1Time": "Q1TimeSeconds",
    "Q2Time": "Q2TimeSeconds",
    "Q3Time": "Q3TimeSeconds"
}

for original_col, new_col in time_columns.items():
    df[new_col] = df[original_col].apply(parse_lap_time)

    print(f"\n{original_col} conversion:")
    print("Original non-missing:", df[original_col].notna().sum())
    print("Converted non-missing:", df[new_col].notna().sum())
    print("Examples:", df[new_col].dropna().head(5).tolist())

# 2. Convert boolean-like columns into numeric values

boolean_columns = [
    "DriverPositionMissingBeforeRace",
    "DriverHasPointsBeforeRace",
    "ConstructorPositionMissingBeforeRace",
    "ConstructorHasPointsBeforeRace"
]

for col in boolean_columns:
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0
        })
    )

# 3. Define allowed model features

feature_columns = [
    # Season and race progression
    "Year",
    "Round",

    # Driver, constructor and circuit identity
    "DriverId",
    "ConstructorId",
    "CircuitId",

    # Qualifying and starting grid
    "QualifyingPosition",
    "GridPositionClean",
    "Q1TimeSeconds",
    "Q2TimeSeconds",
    "Q3TimeSeconds",

    # Pre-race championship standings
    "DriverPositionBeforeRace",
    "DriverPointsBeforeRace",
    "DriverWinsBeforeRace",
    "DriverPositionMissingBeforeRace",
    "DriverHasPointsBeforeRace",

    "ConstructorPositionBeforeRace",
    "ConstructorPointsBeforeRace",
    "ConstructorWinsBeforeRace",
    "ConstructorPositionMissingBeforeRace",
    "ConstructorHasPointsBeforeRace",

    # Historical driver performance
    "PreviousFinishPosition",
    "DriverAvgFinishLast3",
    "DriverAvgFinishLast5",
    "DriverAvgPointsLast3",
    "DriverAvgPointsLast5",
    "DriverRacesBeforeRace",
    "HistoricalDriverWinsBeforeRace",
    "HistoricalDriverPodiumsBeforeRace",

    # Historical constructor performance
    "ConstructorPreviousAvgFinish",
    "ConstructorPreviousPoints",
    "ConstructorAvgFinishLast3",
    "ConstructorAvgFinishLast5",
    "ConstructorAvgPointsLast3",
    "ConstructorAvgPointsLast5",
    "ConstructorRacesBeforeRace",
    "HistoricalConstructorWinsBeforeRace",
    "HistoricalConstructorPodiumsBeforeRace",

    # Driver circuit history
    "DriverTrackAvgFinishBeforeRace",
    "DriverTrackBestFinishBeforeRace",
    "DriverTrackRacesBeforeRace",
    "DriverTrackPodiumsBeforeRace",

    # Historical pit-stop performance
    "DriverPreviousAvgPitStopTime",
    "DriverPreviousBestPitStopTime",
    "DriverPreviousPitStops",
    "DriverPreviousPitStopRaces",
    "ConstructorPreviousAvgPitStopTime",
    "ConstructorPreviousBestPitStopTime",

    # Historical sprint performance
    "DriverPreviousSprintAvgFinish",
    "DriverPreviousSprintAvgPoints",
    "DriverPreviousSprintRaces",
    "DriverPreviousSprintWins",
    "DriverPreviousSprintPodiums",
    "ConstructorPreviousSprintAvgFinish",
    "ConstructorPreviousSprintPoints",
    "ConstructorPreviousSprintWins"
]

# 4. Keep race metadata separately for later evaluation

metadata_columns = [
    "Race",
    "Date"
]

target_column = "FinishPosition"

required_columns = (
    feature_columns
    + metadata_columns
    + [target_column]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# 5. Build modelling dataset

model_df = df[
    feature_columns
    + metadata_columns
    + [target_column]
].copy()

# 6. Validate the result

print("\nDataset shape:", model_df.shape)

print("\nNumber of model features:", len(feature_columns))

print("\nTarget missing values:")
print(model_df[target_column].isna().sum())

print("\nTarget distribution:")
print(model_df[target_column].value_counts().sort_index())

print("\nMissing values in model features:")
missing_summary = model_df[feature_columns].isna().sum()
print(missing_summary[missing_summary > 0])

print("\nCategorical features:")
print(
    model_df[feature_columns]
    .select_dtypes(include=["object", "str"])
    .columns.tolist()
)

# Check duplicate driver-race records
duplicates = model_df.duplicated(
    subset=["Year", "Round", "DriverId"]
).sum()

print("\nDuplicate driver-race records:", duplicates)

if duplicates > 0:
    raise ValueError("Duplicate driver-race records detected.")

if model_df[target_column].isna().any():
    raise ValueError("Target contains missing values.")

# 7. Save

model_df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved modelling dataset:")
print(OUTPUT_PATH)

print("\nModelling dataset preparation completed.")
