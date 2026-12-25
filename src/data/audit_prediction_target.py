import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "driver_race_features.csv"

df = pd.read_csv(DATA_PATH)

print("\n--- TARGET VARIABLE AUDIT ---")

# Convert a copy of the target to numeric for inspection
finish = pd.to_numeric(df["FinishPosition"], errors="coerce")

print("\n1. FinishPosition data type:")
print(df["FinishPosition"].dtype)

print("\n2. FinishPosition value counts:")
print(finish.value_counts(dropna=False).sort_index())

print("\n3. Missing FinishPosition:")
print(finish.isna().sum())

print("\n4. Zero or negative FinishPosition:")
print((finish <= 0).sum())

print("\n5. Status value counts:")
print(df["Status"].value_counts(dropna=False).to_string())

print("\n6. FinishPosition grouped by Status:")
audit = df.assign(FinishPositionNumeric=finish)

status_summary = (
    audit.groupby("Status", dropna=False)
    .agg(
        TotalEntries=("DriverId", "size"),
        ValidPositions=("FinishPositionNumeric", "count"),
        MissingPositions=("FinishPositionNumeric", lambda x: x.isna().sum()),
        AveragePosition=("FinishPositionNumeric", "mean")
    )
    .sort_values("TotalEntries", ascending=False)
)

print(status_summary.to_string())

print("\n7. Examples with missing, zero, or negative positions:")
problem_rows = df[
    finish.isna() | (finish <= 0)
][
    ["Year", "Round", "Race", "Abbreviation",
     "TeamName", "FinishPosition", "ClassifiedPosition", "Status"]
]

print(problem_rows.head(20).to_string(index=False))
print(f"\nTotal unusual entries: {len(problem_rows)}")

print("\nTarget audit completed. Original dataset was not modified.")