
import pandas as pd

df = pd.read_csv("data/processed/driver_race_dataset.csv")

print("\n--- GRID POSITION ZERO ---")
grid_zero = df[df["GridPosition"] == 0]
print("Count:", len(grid_zero))
print(
    grid_zero[
        ["Year", "Round", "Race", "Abbreviation",
         "FullName", "GridPosition", "FinishPosition"]
    ].to_string(index=False)
)

print("\n--- MISSING DRIVER STANDINGS ---")
driver_missing = df[df["DriverPositionBeforeRace"].isna()]
print("Count:", len(driver_missing))
print(
    driver_missing[
        ["Year", "Round", "Race", "Abbreviation",
         "FullName", "DriverPositionBeforeRace",
         "DriverPointsBeforeRace"]
    ].to_string(index=False)
)

print("\n--- MISSING CONSTRUCTOR STANDINGS ---")
constructor_missing = df[
    df["ConstructorPositionBeforeRace"].isna()
]
print("Count:", len(constructor_missing))
print(
    constructor_missing[
        ["Year", "Round", "Race", "Abbreviation",
         "TeamName", "ConstructorPositionBeforeRace",
         "ConstructorPointsBeforeRace"]
    ].to_string(index=False)
)

print("\n--- MISSING STANDINGS BY SEASON ---")
print(
    df.groupby("Year")[
        ["DriverPositionBeforeRace",
         "ConstructorPositionBeforeRace"]
    ].apply(lambda x: x.isna().sum()).to_string()
)
