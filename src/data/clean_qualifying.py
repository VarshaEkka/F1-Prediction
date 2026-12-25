
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "all_seasons_qualifying.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "qualifying_clean.csv"


def clean_qualifying():

    print("Loading qualifying data...")

    df = pd.read_csv(RAW_FILE)

    original_rows = len(df)

    # Convert date
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Convert numerical columns
    numeric_columns = [
        "Year",
        "Round",
        "DriverNumber",
        "QualifyingPosition"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Standardize text columns
    text_columns = [
        "Race",
        "DriverId",
        "Abbreviation",
        "FullName",
        "Nationality",
        "TeamName",
        "ConstructorId",
        "Q1Time",
        "Q2Time",
        "Q3Time"
    ]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    # Check duplicate records
    duplicates = df.duplicated(
        subset=["Year", "Round", "DriverId"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate qualifying records."
        )

    # Sort chronologically
    df = df.sort_values(
        by=[
            "Year",
            "Round",
            "QualifyingPosition",
            "DriverId"
        ],
        na_position="last"
    ).reset_index(drop=True)

    # Save cleaned data
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nQualifying cleaning completed.")
    print(f"Original rows: {original_rows}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Duplicates: {duplicates}")

    for column in ["Q1Time", "Q2Time", "Q3Time"]:
        print(f"Missing {column}: {df[column].isna().sum()}")

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    clean_qualifying()
