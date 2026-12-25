
import pandas as pd
from pathlib import Path
import time

from src.data.api_client import get_api_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SCHEDULE_FILE = RAW_DIR / "all_seasons_schedule.csv"
OUTPUT_FILE = RAW_DIR / "all_seasons_pit_stops.csv"


def collect_pit_stops():

    schedule = pd.read_csv(SCHEDULE_FILE)

    all_stops = []

    for _, event in schedule.iterrows():

        year = int(event["Year"])
        round_number = int(event["Round"])

        print(f"Collecting pit stops: {year} Round {round_number}")

        data = get_api_data(
            f"{year}/{round_number}/pitstops",
            params={"limit": 100}
        )

        races = data["MRData"]["RaceTable"].get("Races", [])

        for race in races:

            for stop in race.get("PitStops", []):

                all_stops.append({

                    "Year": year,
                    "Round": round_number,
                    "Race": race["raceName"],
                    "Date": race["date"],

                    "DriverId": stop.get("driverId"),
                    "StopNumber": stop.get("stop"),
                    "Lap": stop.get("lap"),
                    "PitStopTime": stop.get("time"),
                    "DurationSeconds": stop.get("duration")

                })

        time.sleep(0.3)

    df = pd.DataFrame(all_stops)

    if df.empty:
        print("No pit-stop records returned.")
        return

    numeric_columns = [
        "Year",
        "Round",
        "StopNumber",
        "Lap",
        "DurationSeconds"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.to_csv(OUTPUT_FILE, index=False)

    print("PIT STOP COLLECTION COMPLETE")

    print("Total pit stops:", len(df))
    print("Total seasons:", df["Year"].nunique())
    print("Total races:", df.groupby("Year")["Round"].nunique().sum())

    print("\nRecords per season:")
    print(df.groupby("Year").size())

    print("\nSaved to:", OUTPUT_FILE)


if __name__ == "__main__":
    collect_pit_stops()