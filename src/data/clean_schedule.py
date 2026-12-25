
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "all_seasons_schedule.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "schedule_clean.csv"


def clean_schedule():

    print("Loading race schedule...")

    df = pd.read_csv(RAW_FILE)
    original_rows = len(df)

    # Convert date and time
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True)
    df["Time"] = df["Time"].astype("string").str.strip()

    # Convert numerical columns
    for column in ["Year", "Round"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Clean text columns
    text_columns = [
        "Race",
        "Circuit",
        "CircuitId",
        "Country",
        "City",
        "RaceURL"
    ]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    # Check duplicate race entries
    duplicates = df.duplicated(
        subset=["Year", "Round"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate schedule entries."
        )

    # Sort chronologically
    df = df.sort_values(
        by=["Year", "Round"]
    ).reset_index(drop=True)

    # Save cleaned dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSchedule cleaning completed.")
    print(f"Original rows: {original_rows}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Duplicates: {duplicates}")
    print(f"Missing values:\n{df.isna().sum()}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    clean_schedule()
