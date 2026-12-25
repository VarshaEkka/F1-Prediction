
from src.data.api_client import JolpicaClient

client = JolpicaClient()

print("Connecting to Jolpica F1 API...")

try:
    data = client.get("2026.json")

    races = data["MRData"]["RaceTable"]["Races"]

    print("\nConnection successful!")
    print("Season: 2026")
    print("Scheduled races:", len(races))

    print("\nFirst five races:")

    for race in races[:5]:
        print(
            race["round"],
            "-",
            race["raceName"],
            "-",
            race["date"]
        )

except Exception as error:
    print("\nConnection failed:", error)
