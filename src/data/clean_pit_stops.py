
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "all_seasons_pit_stops.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "pit_stops_clean.csv"


def clean_pit_stops():

    print("Loading pit-stop data...")

    df = pd.read_csv(RAW_FILE)
    original_rows = len(df)

    # Convert date
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Convert numerical columns
    numeric_columns = [
        "Year",
        "Round",
        "StopNumber",
        "Lap",
        "DurationSeconds"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Clean text columns
    text_columns = [
        "Race",
        "DriverId",
        "PitStopTime"
    ]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    # Check duplicate records
    duplicates = df.duplicated(
        subset=["Year", "Round", "DriverId", "StopNumber"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate pit-stop records."
        )

    # Sort chronologically
    df = df.sort_values(
        by=["Year", "Round", "DriverId", "StopNumber"]
    ).reset_index(drop=True)

    # Save cleaned dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nPit-stop cleaning completed.")
    print(f"Original rows: {original_rows}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Duplicates: {duplicates}")
    print(
        "Missing DurationSeconds:",
        df["DurationSeconds"].isna().sum()
    )

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    clean_pit_stops()
