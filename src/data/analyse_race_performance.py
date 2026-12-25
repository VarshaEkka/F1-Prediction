
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_csv("data/processed/driver_race_dataset.csv")

OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Treat grid position zero as missing
df["GridPositionClean"] = pd.to_numeric(
    df["GridPosition"].replace(0, float("nan")),
    errors="coerce"
)
# Calculate positions gained or lost
df["PositionsGained"] = (
    df["GridPositionClean"] - df["FinishPosition"]
)

# 1. Distribution of positions gained/lost
plt.figure(figsize=(10, 6))
df["PositionsGained"].dropna().hist(
    bins=25, edgecolor="black"
)
plt.title("Distribution of Positions Gained or Lost")
plt.xlabel("Positions Gained (+) / Lost (-)")
plt.ylabel("Number of Driver-Race Records")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "positions_gained_distribution.png")
plt.close()

# 2. Average positions gained by season
season_gain = df.groupby("Year")["PositionsGained"].mean()

plt.figure(figsize=(9, 5))
season_gain.plot(marker="o")
plt.axhline(0, linestyle="--")
plt.title("Average Positions Gained by Season")
plt.xlabel("Season")
plt.ylabel("Average Positions Gained")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "positions_gained_by_season.png")
plt.close()

# 3. Correlation between qualifying, grid and finish
correlations = df[
    ["QualifyingPosition", "GridPositionClean", "FinishPosition"]
].corr(method="spearman")

print("\n--- SPEARMAN CORRELATION ---")
print(correlations.round(3))

# 4. Top 10 position gainers
print("\n--- TOP 10 POSITION GAINERS ---")
print(
    df.nlargest(10, "PositionsGained")[
        ["Year", "Race", "Abbreviation",
         "GridPositionClean", "FinishPosition",
         "PositionsGained"]
    ].to_string(index=False)
)

print("\n--- AVERAGE POSITIONS GAINED BY SEASON ---")
print(season_gain.round(3).to_string())

print("\nAnalysis completed.")
print("Charts saved in:", OUTPUT_DIR.resolve())
