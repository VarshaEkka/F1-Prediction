
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "driver_race_features.csv"
)

df = pd.read_csv(DATA_PATH)

print("\n--- MODEL FEATURE INSPECTION ---")

print("\nDataset shape:")
print(df.shape)

print("\nAll columns:")
for i, col in enumerate(df.columns, start=1):
    print(f"{i:02d}. {col} ({df[col].dtype})")

print("\nQualifying time examples:")
for col in ["Q1Time", "Q2Time", "Q3Time"]:
    if col in df.columns:
        print(f"\n{col}:")
        print(df[col].dropna().head(10).tolist())

print("\nCategorical columns:")
print(df.select_dtypes(include=["object"]).columns.tolist())

print("\nTarget distribution:")
print(df["FinishPosition"].value_counts().sort_index())

print("\nSeason distribution:")
print(df["Year"].value_counts().sort_index())

print("\nInspection completed.")
