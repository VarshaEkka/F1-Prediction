
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "interim"

FILES = {
    "schedule_clean.csv": ["Year", "Round"],
    "race_results_clean.csv": ["Year", "Round", "DriverId"],
    "qualifying_clean.csv": ["Year", "Round", "DriverId"],
    "sprint_results_clean.csv": ["Year", "Round", "DriverId"],
    "pit_stops_clean.csv": ["Year", "Round", "DriverId", "StopNumber"],
    "driver_standings_clean.csv": ["Year", "Round", "DriverId"],
    "constructor_standings_clean.csv": ["Year", "Round", "ConstructorId"],
    "drivers_reference_clean.csv": ["DriverId"],
    "circuits_reference_clean.csv": ["CircuitId"]
}


def audit():

    print("INTERIM DATA QUALITY AUDIT")

    all_passed = True

    for filename, keys in FILES.items():

        filepath = DATA_DIR / filename

        print(f"\n{filename}")

        if not filepath.exists():
            print("ERROR: File not found!")
            all_passed = False
            continue

        df = pd.read_csv(filepath)

        print(f"Rows: {len(df)}")
        print(f"Columns: {len(df.columns)}")

        missing_keys = [col for col in keys if col not in df.columns]

        if missing_keys:
            print(f"ERROR: Missing key columns: {missing_keys}")
            all_passed = False
            continue

        duplicates = df.duplicated(subset=keys).sum()

        print(f"Duplicate keys: {duplicates}")

        if duplicates > 0:
            all_passed = False

        missing = df.isna().sum()
        missing = missing[missing > 0]

        if len(missing):
            print("Missing values:")
            print(missing.to_string())
        else:
            print("Missing values: None")

        if "Year" in df.columns:
            print(
                "Seasons:",
                sorted(df["Year"].dropna().unique().tolist())
            )

        print("Status:", "PASS" if duplicates == 0 else "CHECK")

    if all_passed:
        print("AUDIT PASSED: No missing files or duplicate keys.")
    else:
        print("AUDIT NEEDS ATTENTION: Review the errors above.")

if __name__ == "__main__":
    audit()
