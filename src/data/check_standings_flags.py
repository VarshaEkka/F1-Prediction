
import pandas as pd

df = pd.read_csv("data/processed/driver_race_dataset.csv")

print("--- DRIVER STANDINGS MISSINGNESS ---")

missing_driver = df[df["DriverPositionBeforeRace"].isna()]

print("\nDriver standings flag distribution:")
print(
    missing_driver["DriverPositionMissingBeforeRace"]
    .value_counts(dropna=False)
)

print("\nDriver points availability:")
print(
    missing_driver["DriverPointsBeforeRace"]
    .isna()
    .value_counts()
)

print("\nExamples where points exist but position is missing:")
print(
    missing_driver[
        missing_driver["DriverPointsBeforeRace"].notna()
    ][
        ["Year", "Round", "Abbreviation", "FullName",
         "DriverPointsBeforeRace",
         "DriverPositionMissingBeforeRace",
         "DriverHasPointsBeforeRace"]
    ].head(15).to_string(index=False)
)

print("\n--- GRID ZERO DETAILS ---")
print(
    df[df["GridPosition"] == 0][
        ["Year", "Round", "Abbreviation", "QualifyingPosition",
         "GridPosition", "Status"]
    ].head(20).to_string(index=False)
)
