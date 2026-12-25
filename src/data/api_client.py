
import requests
import time
from pathlib import Path

BASE_URL = "https://api.jolpi.ca/ergast/f1"

HEADERS = {
    "User-Agent": "F1RacePrediction/1.0"
}

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "external" / "api_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def get_api_data(endpoint, params=None):

    url = f"{BASE_URL}/{endpoint.strip('/')}.json"

    for attempt in range(5):

        try:
            response = requests.get(
                url,
                headers=HEADERS,
                params=params,
                timeout=30
            )

            if response.status_code == 429:
                wait = int(response.headers.get("Retry-After", 10))
                print(f"Rate limited. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            response.raise_for_status()

            return response.json()

        except requests.RequestException as error:

            print(f"Request failed: {error}")

            if attempt == 4:
                raise

            time.sleep(2 ** attempt)

    raise RuntimeError("API request failed after retries")


def get_all_results(endpoint):

    all_races = []
    offset = 0
    limit = 100

    while True:

        data = get_api_data(
            endpoint,
            params={
                "limit": limit,
                "offset": offset
            }
        )

        mr_data = data["MRData"]

        race_table = mr_data["RaceTable"]

        races = race_table.get("Races", [])

        all_races.extend(races)

        total = int(mr_data["total"])
        offset += int(mr_data["limit"])

        print(f"Retrieved {min(offset, total)} / {total}")

        if offset >= total or not races:
            break

        time.sleep(0.3)

    return all_races
