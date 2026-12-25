
import pandas as pd
from pathlib import Path
import time

from src.data.api_client import get_api_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SCHEDULE_FILE = RAW_DIR / "all_seasons_schedule.csv"
OUTPUT_FILE = RAW_DIR / "all_seasons_driver_standings.csv"


def collect_driver_standings():

    schedule = pd.read_csv(SCHEDULE_FILE)

    all_standings = []

    events = schedule[["Year", "Round"]].drop_duplicates()

    for _, event in events.iterrows():

        year = int(event["Year"])
        round_number = int(event["Round"])

        print(f"Collecting driver standings: {year} Round {round_number}")

        data = get_api_data(
            f"{year}/{round_number}/driverStandings",
            params={"limit": 100}
        )

        races = data["MRData"]["StandingsTable"].get("StandingsLists", [])

        for standings_list in races:

            for standing in standings_list.get("DriverStandings", []):

                driver = standing["Driver"]
                constructor = standing.get("Constructors", [])

                team_names = [
                    team["name"] for team in constructor
                ]

                all_standings.append({

                    "Year": year,
                    "Round": round_number,

                    "DriverId": driver["driverId"],
                    "DriverNumber": driver.get("permanentNumber"),
                    "Abbreviation": driver.get("code"),

                    "FullName": (
                        driver.get("givenName", "")
                        + " "
                        + driver.get("familyName", "")
                    ).strip(),

                    "Nationality": driver.get("nationality"),

                    "TeamName": ", ".join(team_names),

                    "Position": standing.get("position"),
                    "Points": standing.get("points"),
                    "Wins": standing.get("wins")

                })

        time.sleep(0.3)

    df = pd.DataFrame(all_standings)

    if df.empty:
        print("No driver standings returned.")
        return

    numeric_columns = [
        "Year",
        "Round",
        "DriverNumber",
        "Position",
        "Points",
        "Wins"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.to_csv(OUTPUT_FILE, index=False)

    print("DRIVER STANDINGS COLLECTION COMPLETE")

    print("Total records:", len(df))
    print("Total seasons:", df["Year"].nunique())

    print("\nRecords per season:")
    print(df.groupby("Year").size())

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    collect_driver_standings()
