
import pandas as pd
from pathlib import Path

from src.data.api_client import get_all_results

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2019, 2027)


def collect_qualifying():

    all_qualifying = []

    for year in YEARS:

        print(f"\nCollecting qualifying data: {year}")

        races = get_all_results(f"{year}/qualifying")

        for race in races:

            race_name = race["raceName"]
            round_number = int(race["round"])
            date = race["date"]

            for result in race.get("QualifyingResults", []):

                driver = result["Driver"]
                constructor = result["Constructor"]

                all_qualifying.append({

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

                    "QualifyingPosition": result.get("position"),

                    "Q1Time": result.get("Q1"),
                    "Q2Time": result.get("Q2"),
                    "Q3Time": result.get("Q3")

                })

        print(f"Completed {year}")

    df = pd.DataFrame(all_qualifying)

    numeric_columns = [
        "Year",
        "Round",
        "DriverNumber",
        "QualifyingPosition"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    output_file = OUTPUT_DIR / "all_seasons_qualifying.csv"

    df.to_csv(output_file, index=False)

    print("QUALIFYING DATA COLLECTION COMPLETE")

    print("Total records:", len(df))
    print("Total seasons:", df["Year"].nunique())
    print("Total races:", df.groupby("Year")["Race"].nunique().sum())

    print("\nRecords per season:")
    print(df.groupby("Year").size())

    print("\nMissing values:")
    print(df[["Q1Time", "Q2Time", "Q3Time"]].isna().sum())

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    collect_qualifying()
