
import pandas as pd
from pathlib import Path

from src.data.api_client import get_api_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

YEARS = range(2019, 2027)


def collect_schedule():

    all_events = []

    for year in YEARS:

        print(f"\nFetching schedule: {year}")

        data = get_api_data(f"{year}")

        races = data["MRData"]["RaceTable"]["Races"]

        for race in races:

            circuit = race["Circuit"]
            location = circuit["Location"]

            all_events.append({

                "Year": year,
                "Round": int(race["round"]),
                "Race": race["raceName"],
                "Circuit": circuit["circuitName"],
                "CircuitId": circuit["circuitId"],
                "Country": location["country"],
                "City": location["locality"],
                "Date": race["date"],
                "Time": race.get("time"),
                "RaceURL": race.get("url")

            })

        print(f"Found {len(races)} scheduled races.")

    df = pd.DataFrame(all_events)

    df.to_csv(
        OUTPUT_DIR / "all_seasons_schedule.csv",
        index=False
    )

    print("\nSchedule collection complete!")
    print("Total races:", len(df))


if __name__ == "__main__":
    collect_schedule()
