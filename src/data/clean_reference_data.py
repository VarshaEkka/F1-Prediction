
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "interim"


def clean_reference_file(filename, output_name, key_column):

    input_file = RAW_DIR / filename
    output_file = OUTPUT_DIR / output_name

    print(f"\nCleaning {filename}...")

    df = pd.read_csv(input_file)
    original_rows = len(df)

    # Clean text columns
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = df[column].astype("string").str.strip()

    # Convert driver number when available
    if "DriverNumber" in df.columns:
        df["DriverNumber"] = pd.to_numeric(
            df["DriverNumber"], errors="coerce"
        )

    # Check duplicate identifiers
    duplicates = df.duplicated(subset=[key_column]).sum()

    if duplicates:
        raise ValueError(
            f"Found {duplicates} duplicate {key_column} values."
        )

    # Sort by identifier
    df = df.sort_values(
        by=key_column
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    print(f"Original rows: {original_rows}")
    print(f"Cleaned rows: {len(df)}")
    print(f"Duplicates: {duplicates}")
    print(f"Missing values:\n{df.isna().sum()}")
    print(f"Output: {output_file}")


def main():

    clean_reference_file(
        "drivers_reference.csv",
        "drivers_reference_clean.csv",
        "DriverId"
    )

    clean_reference_file(
        "circuits_reference.csv",
        "circuits_reference_clean.csv",
        "CircuitId"
    )

    print("\nReference data cleaning completed.")


if __name__ == "__main__":
    main()
