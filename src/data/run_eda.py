
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load integrated dataset
df = pd.read_csv("data/processed/driver_race_dataset.csv")

# Create output folder
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Temporary correction for analysis only
df["GridPositionClean"] = df["GridPosition"].replace(0, pd.NA)
df["GridPositionClean"] = pd.to_numeric(
    df["GridPositionClean"], errors="coerce"
)

print("Starting Exploratory Data Analysis...")

# 1. Distribution of finishing positions
plt.figure(figsize=(10, 6))
df["FinishPosition"].value_counts().sort_index().plot(
    kind="bar"
)
plt.title("Distribution of Race Finishing Positions")
plt.xlabel("Finishing Position")
plt.ylabel("Number of Drivers")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "finish_position_distribution.png")
plt.close()

# 2. Qualifying position vs finishing position
plt.figure(figsize=(9, 6))
plt.scatter(
    df["QualifyingPosition"],
    df["FinishPosition"],
    alpha=0.4
)
plt.title("Qualifying Position vs Race Finishing Position")
plt.xlabel("Qualifying Position")
plt.ylabel("Finishing Position")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "qualifying_vs_finish.png")
plt.close()

# 3. Average finishing position by season
season_performance = (
    df.groupby("Year")["FinishPosition"]
    .mean()
)

plt.figure(figsize=(9, 5))
season_performance.plot(marker="o")
plt.title("Average Finishing Position by Season")
plt.xlabel("Season")
plt.ylabel("Average Finishing Position")
plt.xticks(season_performance.index)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "average_finish_by_season.png")
plt.close()

# 4. Starting grid vs finishing position
plt.figure(figsize=(9, 6))
plt.scatter(
    df["GridPositionClean"],
    df["FinishPosition"],
    alpha=0.4
)
plt.title("Starting Grid vs Race Finishing Position")
plt.xlabel("Starting Grid Position (zero treated as missing)")
plt.ylabel("Finishing Position")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "grid_vs_finish.png")
plt.close()

print("\nEDA completed.")
print("Charts saved in:", OUTPUT_DIR.resolve())

print("\nAverage finishing position by season:")
print(season_performance.round(2).to_string())

print("\nNumber of zero grid values excluded from grid chart:",
      (df["GridPosition"] == 0).sum())
