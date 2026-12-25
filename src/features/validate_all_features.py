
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

feature_groups = {
    "Driver": [
        "PreviousFinishPosition",
        "DriverAvgFinishLast3",
        "DriverAvgFinishLast5",
        "DriverAvgPointsLast3",
        "DriverAvgPointsLast5",
        "DriverRacesBeforeRace",
        "HistoricalDriverWinsBeforeRace",
        "HistoricalDriverPodiumsBeforeRace",
        "GridPositionClean"
    ],

    "Constructor": [
        "ConstructorPreviousAvgFinish",
        "ConstructorPreviousPoints",
        "ConstructorAvgFinishLast3",
        "ConstructorAvgFinishLast5",
        "ConstructorAvgPointsLast3",
        "ConstructorAvgPointsLast5",
        "ConstructorRacesBeforeRace",
        "HistoricalConstructorWinsBeforeRace",
        "HistoricalConstructorPodiumsBeforeRace"
    ],

    "Track": [
        "DriverTrackAvgFinishBeforeRace",
        "DriverTrackBestFinishBeforeRace",
        "DriverTrackRacesBeforeRace",
        "DriverTrackPodiumsBeforeRace"
    ],

    "Pit Stop": [
        "DriverPreviousAvgPitStopTime",
        "DriverPreviousBestPitStopTime",
        "DriverPreviousPitStops",
        "DriverPreviousPitStopRaces",
        "ConstructorPreviousAvgPitStopTime",
        "ConstructorPreviousBestPitStopTime"
    ],
    
    "Sprint": [
        "DriverPreviousSprintAvgFinish",
        "DriverPreviousSprintAvgPoints",
        "DriverPreviousSprintRaces",
        "DriverPreviousSprintWins",
        "DriverPreviousSprintPodiums",
        "ConstructorPreviousSprintAvgFinish",
        "ConstructorPreviousSprintPoints",
        "ConstructorPreviousSprintWins"
    ]
}

print("\n--- COMPLETE FEATURE VALIDATION ---")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print(
    "Duplicate driver-race records:",
    df.duplicated(
        subset=["Year", "Round", "DriverId"]
    ).sum()
)

for group, features in feature_groups.items():
    present = [col for col in features if col in df.columns]
    missing = [col for col in features if col not in df.columns]

    print(f"\n{group} features: {len(present)}/{len(features)}")
    print("Missing columns:", missing)

    if present:
        print("Missing values:")
        print(df[present].isna().sum())

print("\nUnexpected merge suffix columns:")
print([
    col for col in df.columns
    if col.endswith(("_x", "_y"))
])

print("\nTarget variable check:")
print("FinishPosition exists:", "FinishPosition" in df.columns)

print("\nFeature dataset validation completed.")
