
import pandas as pd
from pathlib import Path

from src.data.api_client import get_all_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2019, 2027)


def collect_results():

    all_results = []

    for year in YEARS:

        print(f"\nCollecting race results: {year}")

        races = get_all_results(f"{year}/results")

        for race in races:

            race_name = race["raceName"]
            round_number = int(race["round"])
            date = race["date"]

            for result in race.get("Results", []):

                driver = result["Driver"]
                constructor = result["Constructor"]

                time_data = result.get("Time", {})

                fastest_lap = result.get("FastestLap", {})

                all_results.append({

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

                    "Nationality": driver.get("nationality"),

                    "TeamName": constructor["name"],
                    "ConstructorId": constructor["constructorId"],

                    "GridPosition": result.get("grid"),
                    "FinishPosition": result.get("position"),
                    "ClassifiedPosition": result.get("positionText"),

                    "Points": result.get("points"),
                    "Laps": result.get("laps"),
                    "Status": result.get("status"),

                    "RaceTime": time_data.get("time"),
                    "RaceTimeMillis": time_data.get("millis"),

                    "FastestLapNumber": fastest_lap.get("lap"),
                    "FastestLapRank": fastest_lap.get("rank"),
                    "FastestLapTime": (
                        fastest_lap.get("Time", {}).get("time")
                    ),
                    "FastestLapSpeed": (
                        fastest_lap.get("AverageSpeed", {}).get("speed")
                    )

                })

        print(f"Completed {year}")

    df = pd.DataFrame(all_results)

    numeric_columns = [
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

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    output_file = OUTPUT_DIR / "all_seasons_results.csv"

    df.to_csv(output_file, index=False)

    print("RACE RESULTS COLLECTION COMPLETE")

    print("Total records:", len(df))
    print("Total seasons:", df["Year"].nunique())
    print("Total races:", df.groupby("Year")["Race"].nunique().sum())

    print("\nRecords per season:")
    print(df.groupby("Year").size())

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    collect_results()
