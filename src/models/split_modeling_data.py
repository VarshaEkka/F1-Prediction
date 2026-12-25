
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "modeling_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

df = pd.read_csv(INPUT_PATH)

print("\n--- CHRONOLOGICAL DATASET SPLITTING ---")

# Define season ranges
train_years = list(range(2019, 2025))
validation_years = [2025]
test_years = [2026]

# Split by season, never randomly
train_df = df[df["Year"].isin(train_years)].copy()
validation_df = df[df["Year"].isin(validation_years)].copy()
test_df = df[df["Year"].isin(test_years)].copy()

# Check that every record belongs to exactly one split
total_rows = (
    len(train_df)
    + len(validation_df)
    + len(test_df)
)

if total_rows != len(df):
    raise ValueError(
        "Some records are missing or assigned to multiple splits."
    )

# Check that all expected seasons are present
for name, dataset, expected_years in [
    ("Training", train_df, train_years),
    ("Validation", validation_df, validation_years),
    ("Testing", test_df, test_years)
]:
    actual_years = sorted(dataset["Year"].unique().tolist())

    if actual_years != expected_years:
        raise ValueError(
            f"{name} season mismatch. "
            f"Expected {expected_years}, got {actual_years}"
        )

# Save datasets
train_path = OUTPUT_DIR / "train_dataset.csv"
validation_path = OUTPUT_DIR / "validation_dataset.csv"
test_path = OUTPUT_DIR / "test_dataset.csv"

train_df.to_csv(train_path, index=False)
validation_df.to_csv(validation_path, index=False)
test_df.to_csv(test_path, index=False)

# Display split summary
print("\n--- SPLIT SUMMARY ---")

for name, dataset in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    print(f"\n{name} dataset:")
    print("Rows:", len(dataset))
    print("Seasons:", sorted(dataset["Year"].unique()))
    print("Unique races:", dataset[["Year", "Round"]].drop_duplicates().shape[0])
    print("Drivers:", dataset["DriverId"].nunique())
    print("Missing targets:", dataset["FinishPosition"].isna().sum())

# Check race overlap
train_races = set(
    zip(train_df["Year"], train_df["Round"])
)

validation_races = set(
    zip(validation_df["Year"], validation_df["Round"])
)

test_races = set(
    zip(test_df["Year"], test_df["Round"])
)

assert train_races.isdisjoint(validation_races)
assert train_races.isdisjoint(test_races)
assert validation_races.isdisjoint(test_races)

print("\nRace overlap check: PASSED")

# Check total rows
print("\nTotal original rows:", len(df))
print("Total split rows:", total_rows)

print("\nSaved files:")
print(train_path)
print(validation_path)
print(test_path)

print("\nChronological splitting completed successfully.")
