
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

INTERIM_DIR.mkdir(parents=True, exist_ok=True)


def clean_standings(input_file, output_file):
    df = pd.read_csv(RAW_DIR / input_file)

    # Convert numeric columns safely
    df["Position"] = pd.to_numeric(df["Position"], errors="coerce").astype("Int64")
    df["Points"] = pd.to_numeric(df["Points"], errors="coerce")
    df["Wins"] = pd.to_numeric(df["Wins"], errors="coerce").fillna(0).astype("Int64")

    # Preserve missing positions instead of inventing rankings
    df["PositionMissing"] = df["Position"].isna()
    df["HasChampionshipPoints"] = df["Points"].fillna(0) > 0

    # Standardize ordering
    df = df.sort_values(["Year", "Round"]).reset_index(drop=True)

    output_path = INTERIM_DIR / output_file
    df.to_csv(output_path, index=False)

    print(f"\nCreated: {output_path.name}")
    print(f"Rows: {len(df)}")
    print(f"Missing positions preserved: {df['PositionMissing'].sum()}")
    print(f"Rows with championship points: {df['HasChampionshipPoints'].sum()}")


if __name__ == "__main__":
    clean_standings(
        "all_seasons_driver_standings.csv",
        "driver_standings_clean.csv"
    )

    clean_standings(
        "all_seasons_constructor_standings.csv",
        "constructor_standings_clean.csv"
    )

    print("\nStandings cleaning completed.")
