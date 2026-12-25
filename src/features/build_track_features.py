import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "driver_race_features.csv"
)

OUTPUT_PATH = INPUT_PATH

print("Loading feature dataset...")
df = pd.read_csv(INPUT_PATH)

df["Date"] = pd.to_datetime(df["Date"])
df["FinishPosition"] = pd.to_numeric(
    df["FinishPosition"], errors="coerce"
)

print("Building historical track features...")

df = df.sort_values(
    ["Date", "Year", "Round", "DriverId"]
).reset_index(drop=True)

grouped = df.groupby(
    ["DriverId", "CircuitId"],
    sort=False
)

df["DriverTrackAvgFinishBeforeRace"] = (
    grouped["FinishPosition"]
    .transform(
        lambda s: s.shift(1).expanding().mean()
    )
)

df["DriverTrackBestFinishBeforeRace"] = (
    grouped["FinishPosition"]
    .transform(
        lambda s: s.shift(1).expanding().min()
    )
)

df["DriverTrackRacesBeforeRace"] = (
    grouped["FinishPosition"]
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

df["DriverTrackPodiumsBeforeRace"] = (
    grouped["FinishPosition"]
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

track_features = [
    "DriverTrackAvgFinishBeforeRace",
    "DriverTrackBestFinishBeforeRace",
    "DriverTrackRacesBeforeRace",
    "DriverTrackPodiumsBeforeRace"
]

print("\n--- TRACK FEATURE VALIDATION ---")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print(
    "Duplicate driver-race records:",
    df.duplicated(
        subset=["Year", "Round", "DriverId"]
    ).sum()
)

print("\nMissing values:")
print(df[track_features].isna().sum())

print("\nSample features:")
print(df[track_features].head(10).to_string(index=False))

print("\n--- TRACK HISTORY CHECK ---")

print(
    "Maximum previous track races:",
    df["DriverTrackRacesBeforeRace"].max()
)

print(
    "Rows with previous track experience:",
    (df["DriverTrackRacesBeforeRace"] > 0).sum()
)

print(
    "Maximum historical track podiums:",
    df["DriverTrackPodiumsBeforeRace"].max()
)

print("\nExperienced driver examples:")

print(
    df.loc[
        df["DriverTrackRacesBeforeRace"] > 0,
        [
            "Year",
            "Race",
            "Abbreviation",
            "DriverTrackRacesBeforeRace",
            "DriverTrackAvgFinishBeforeRace",
            "DriverTrackBestFinishBeforeRace",
            "DriverTrackPodiumsBeforeRace"
        ]
    ].head(10).to_string(index=False)
)

df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved to:", OUTPUT_PATH)
print("\nTrack feature engineering completed.")