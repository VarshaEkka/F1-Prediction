
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "all_seasons_results.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "race_results_clean.csv"


def clean_race_results():

    print("Loading raw race results...")

    df = pd.read_csv(RAW_FILE)

    original_rows = len(df)

    # Convert date column
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Ensure numerical columns have correct types
    numeric_columns = [
        "Year",
        "Round",
        "DriverNumber",
        "GridPosition",
        "FinishPosition",
        "Points",
        "Laps",
        "RaceTimeMillis",
        "FastestLapNumber",
        "FastestLapRank",
        "FastestLapSpeed"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Standardize text columns without changing missing values
    text_columns = [
        "Race",
        "DriverId",
        "Abbreviation",
        "FullName",
        "Nationality",
        "TeamName",
        "ConstructorId",
        "ClassifiedPosition",
        "Status",
        "RaceTime",
        "FastestLapTime"
    ]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    # Check duplicate race-driver records
    duplicates = df.duplicated(
        subset=["Year", "Round", "DriverId"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate race-driver records."
        )

    # Sort chronologically
    df = df.sort_values(
        by=["Year", "Round", "FinishPosition", "DriverId"],
        na_position="last"
    ).reset_index(drop=True)

    # Save cleaned dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nRace results cleaning completed.")
    print(f"Original rows: {original_rows}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Duplicate records: {duplicates}")
    print(f"Missing FinishPosition: {df['FinishPosition'].isna().sum()}")
    print(f"Missing Points: {df['Points'].isna().sum()}")
    print(f"Missing RaceTimeMillis: {df['RaceTimeMillis'].isna().sum()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    clean_race_results()
