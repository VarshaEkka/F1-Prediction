
import pandas as pd
from pathlib import Path

from src.data.api_client import get_all_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2019, 2027)


def collect_sprint_results():

    all_sprint_results = []

    for year in YEARS:

        print(f"\nCollecting sprint results: {year}")

        races = get_all_results(f"{year}/sprint")

        if not races:
            print(f"No sprint events found for {year}.")
            continue

        for race in races:

            race_name = race["raceName"]
            round_number = int(race["round"])
            date = race["date"]

            for result in race.get("SprintResults", []):

                driver = result["Driver"]
                constructor = result.get("Constructor", {})

                time_data = result.get("Time", {})
                fastest_lap = result.get("FastestLap", {})

                all_sprint_results.append({

                    "Year": year,
                    "Round": round_number,
                    "Race": race_name,
                    "Date": date,

                    "DriverId": driver["driverId"],
                    "DriverNumber": driver.get("permanentNumber"),
                    "Abbreviation": driver.get("code"),

                    "FullName": (
                        driver.get("givenName", "")
                        + " "
                        + driver.get("familyName", "")
                    ).strip(),

                    "TeamName": constructor.get("name"),
                    "ConstructorId": constructor.get("constructorId"),

                    "SprintGridPosition": result.get("grid"),
                    "SprintFinishPosition": result.get("position"),
                    "SprintClassifiedPosition": result.get("positionText"),

                    "SprintPoints": result.get("points"),
                    "SprintLaps": result.get("laps"),
                    "SprintStatus": result.get("status"),

                    "SprintTime": time_data.get("time"),
                    "SprintTimeMillis": time_data.get("millis"),

                    "FastestLapRank": fastest_lap.get("rank"),
                    "FastestLapTime": fastest_lap.get("Time", {}).get("time")

                })

        print(f"Completed {year}")

    df = pd.DataFrame(all_sprint_results)

    if df.empty:
        print("\nNo sprint results were returned.")
        return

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

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    output_file = OUTPUT_DIR / "all_seasons_sprint_results.csv"

    df.to_csv(output_file, index=False)

    print("SPRINT DATA COLLECTION COMPLETE")

    print("Total records:", len(df))
    print("Total seasons:", df["Year"].nunique())
    print("Total sprint events:", df.groupby("Year")["Round"].nunique().sum())

    print("\nRecords per season:")
    print(df.groupby("Year").size())

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    collect_sprint_results()
