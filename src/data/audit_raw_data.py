
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

FILES = {
    "Schedule": "all_seasons_schedule.csv",
    "Results": "all_seasons_results.csv",
    "Qualifying": "all_seasons_qualifying.csv",
    "Sprint": "all_seasons_sprint_results.csv",
    "Pit Stops": "all_seasons_pit_stops.csv",
    "Driver Standings": "all_seasons_driver_standings.csv",
    "Constructor Standings": "all_seasons_constructor_standings.csv",
    "Drivers Reference": "drivers_reference.csv",
    "Circuits Reference": "circuits_reference.csv"
}


def audit_raw_data():

    datasets = {}

    print("F1 RAW DATA AUDIT")
    
    # 1. LOAD DATASETS
    
    for name, filename in FILES.items():

        filepath = RAW_DIR / filename

        if not filepath.exists():
            print(f"\nMISSING FILE: {filename}")
            continue

        df = pd.read_csv(filepath)
        datasets[name] = df

        print(f"\n{name}")
        print("Shape:", df.shape)
        print("Columns:", len(df.columns))

    # 2. SEASON COVERAGE

    print("SEASON COVERAGE")

    for name, df in datasets.items():

        if "Year" in df.columns:

            print(f"\n{name}")
            print(df.groupby("Year").size().to_string())

    # 3. DUPLICATE CHECKS

    duplicate_checks = {
        "Schedule": ["Year", "Round"],
        "Results": ["Year", "Round", "DriverId"],
        "Qualifying": ["Year", "Round", "DriverId"],
        "Sprint": ["Year", "Round", "DriverId"],
        "Pit Stops": [
            "Year", "Round", "DriverId", "StopNumber"
        ],
        "Driver Standings": [
            "Year", "Round", "DriverId"
        ],
        "Constructor Standings": [
            "Year", "Round", "ConstructorId"
        ],
        "Drivers Reference": ["DriverId"],
        "Circuits Reference": ["CircuitId"]
    }

    print("DUPLICATE CHECKS")

    for name, columns in duplicate_checks.items():

        if name not in datasets:
            continue

        df = datasets[name]

        duplicates = df.duplicated(columns).sum()

        print(f"{name}: {duplicates} duplicates")

    # 4. MISSING VALUES

    print("MISSING VALUE CHECKS")

    for name, df in datasets.items():

        missing = df.isna().sum()
        missing = missing[missing > 0]

        print(f"\n{name}")

        if missing.empty:
            print("No missing values.")
        else:
            print(missing.to_string())

    # 5. RACE RESULTS VS SCHEDULE

    if "Schedule" in datasets and "Results" in datasets:

        schedule = datasets["Schedule"]
        results = datasets["Results"]

        print("SCHEDULE VS RACE RESULTS")
        
        schedule_keys = schedule[
            ["Year", "Round"]
        ].drop_duplicates()

        result_keys = results[
            ["Year", "Round"]
        ].drop_duplicates()

        missing_results = schedule_keys.merge(
            result_keys,
            on=["Year", "Round"],
            how="left",
            indicator=True
        )

        missing_results = missing_results[
            missing_results["_merge"] == "left_only"
        ]

        print("Scheduled races without results:")
        print(missing_results[["Year", "Round"]].to_string(index=False))

        print("Count:", len(missing_results))

    # 6. RESULTS VS QUALIFYING

    if "Results" in datasets and "Qualifying" in datasets:

        results = datasets["Results"]
        qualifying = datasets["Qualifying"]

        print("RESULTS VS QUALIFYING")

        keys = ["Year", "Round", "DriverId"]

        unmatched_results = results.merge(
            qualifying[keys],
            on=keys,
            how="left",
            indicator=True
        )

        unmatched_qualifying = qualifying.merge(
            results[keys],
            on=keys,
            how="left",
            indicator=True
        )

        print(
            "Race-result records without qualifying:",
            (unmatched_results["_merge"] == "left_only").sum()
        )

        print(
            "Qualifying records without race results:",
            (unmatched_qualifying["_merge"] == "left_only").sum()
        )

    # 7. REFERENCE DATA CHECKS

    print("REFERENCE DATA CHECKS")

    if "Results" in datasets and "Drivers Reference" in datasets:

        result_drivers = set(
            datasets["Results"]["DriverId"].dropna()
        )

        reference_drivers = set(
            datasets["Drivers Reference"]["DriverId"].dropna()
        )

        missing_drivers = result_drivers - reference_drivers

        print("Drivers missing from reference:", len(missing_drivers))
        print(missing_drivers)

    if "Schedule" in datasets and "Circuits Reference" in datasets:

        schedule_circuits = set(
            datasets["Schedule"]["CircuitId"].dropna()
        )

        reference_circuits = set(
            datasets["Circuits Reference"]["CircuitId"].dropna()
        )

        missing_circuits = schedule_circuits - reference_circuits

        print("Circuits missing from reference:", len(missing_circuits))
        print(missing_circuits)

    # 8. FINAL SUMMARY

    print("RAW DATA AUDIT FINISHED")

    print("Datasets loaded:", len(datasets), "/", len(FILES))
    print("No source files were modified.")


if __name__ == "__main__":
    audit_raw_data()
