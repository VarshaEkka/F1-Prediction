
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "all_seasons_sprint_results.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "sprint_results_clean.csv"


def clean_sprint_results():

    print("Loading sprint results...")

    df = pd.read_csv(RAW_FILE)
    original_rows = len(df)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    numeric_columns = [
        "Year",
        "Round",
        "DriverNumber",
        "SprintGridPosition",
        "SprintFinishPosition",
        "SprintPoints",
        "SprintLaps",
        "SprintTimeMillis",
        "FastestLapRank"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    text_columns = [
        "Race",
        "DriverId",
        "Abbreviation",
        "FullName",
        "TeamName",
        "ConstructorId",
        "SprintClassifiedPosition",
        "SprintStatus",
        "SprintTime",
        "FastestLapTime"
    ]

    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    duplicates = df.duplicated(
        subset=["Year", "Round", "DriverId"]
    ).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate sprint records."
        )

    df = df.sort_values(
        by=[
            "Year",
            "Round",
            "SprintFinishPosition",
            "DriverId"
        ],
        na_position="last"
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nSprint results cleaning completed.")
    print(f"Original rows: {original_rows}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Duplicates: {duplicates}")

    for column in [
        "SprintTime",
        "SprintTimeMillis",
        "FastestLapRank",
        "FastestLapTime"
    ]:
        print(f"Missing {column}: {df[column].isna().sum()}")

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    clean_sprint_results()
