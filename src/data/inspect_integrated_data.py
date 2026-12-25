
import pandas as pd

DATA_PATH = "data/processed/driver_race_dataset.csv"

print("Loading integrated dataset...")
df = pd.read_csv(DATA_PATH)

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- ALL COLUMNS ---")
for column in df.columns:
    print(column)

print("\n--- DATA TYPES ---")
print(df.dtypes.to_string())

print("\n--- FIRST 5 ROWS ---")
print(df.head().to_string())

print("\n--- MISSING VALUES ---")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print(missing.to_string())

print("\n--- NUMERIC SUMMARY ---")
print(df.describe().to_string())

print("\n--- SEASON DISTRIBUTION ---")
print(df["Year"].value_counts().sort_index().to_string())
