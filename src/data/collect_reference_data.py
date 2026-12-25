
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

RESULTS_FILE = RAW_DIR / "all_seasons_results.csv"
QUALIFYING_FILE = RAW_DIR / "all_seasons_qualifying.csv"
SCHEDULE_FILE = RAW_DIR / "all_seasons_schedule.csv"


def collect_reference_data():

    results = pd.read_csv(RESULTS_FILE)
    qualifying = pd.read_csv(QUALIFYING_FILE)
    schedule = pd.read_csv(SCHEDULE_FILE)

    # 1. DRIVER INFORMATION

    driver_columns = [
        "DriverId",
        "DriverNumber",
        "Abbreviation",
        "FullName",
        "Nationality"
    ]

    drivers = pd.concat(
        [
            results[driver_columns],
            qualifying[driver_columns]
        ],
        ignore_index=True
    )

    drivers = (
        drivers.dropna(subset=["DriverId"])
        .drop_duplicates(subset=["DriverId"])
        .sort_values("DriverId")
        .reset_index(drop=True)
    )

    drivers.to_csv(
        RAW_DIR / "drivers_reference.csv",
        index=False
    )

    # 2. CIRCUIT INFORMATION

    circuit_columns = [
        "CircuitId",
        "Circuit",
        "Country",
        "City"
    ]

    circuits = (
        schedule[circuit_columns]
        .dropna(subset=["CircuitId"])
        .drop_duplicates(subset=["CircuitId"])
        .sort_values("CircuitId")
        .reset_index(drop=True)
    )

    circuits.to_csv(
        RAW_DIR / "circuits_reference.csv",
        index=False
    )

    print("REFERENCE DATA COLLECTION COMPLETE")

    print("\nUnique drivers:", len(drivers))
    print("Unique circuits:", len(circuits))

    print("\nDriver sample:")
    print(drivers.head())

    print("\nCircuit sample:")
    print(circuits.head())

    print("\nSaved files:")
    print("drivers_reference.csv")
    print("circuits_reference.csv")


if __name__ == "__main__":
    collect_reference_data()
