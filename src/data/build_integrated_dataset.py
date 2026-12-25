
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "interim"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

def load_data(filename):
    return pd.read_csv(DATA_DIR / filename)


def prepare_pre_race_standings(standings, schedule, entity_column, prefix):
    """
    Move standings recorded after a race to the next race.
    Final standings of a season become pre-season standings
    for the following season.
    """

    max_rounds = (
        schedule.groupby("Year")["Round"]
        .max()
        .to_dict()
    )

    pre_race = standings.copy()

    target_year = []
    target_round = []

    for _, row in pre_race.iterrows():

        year = int(row["Year"])
        round_number = int(row["Round"])

        season_last_round = max_rounds.get(year)

        if season_last_round is None:
            target_year.append(None)
            target_round.append(None)

        elif round_number < season_last_round:
            target_year.append(year)
            target_round.append(round_number + 1)

        else:
            target_year.append(year + 1)
            target_round.append(1)

    pre_race["TargetYear"] = target_year
    pre_race["TargetRound"] = target_round

    pre_race = pre_race.rename(columns={
        "Position": f"{prefix}PositionBeforeRace",
        "Points": f"{prefix}PointsBeforeRace",
        "Wins": f"{prefix}WinsBeforeRace",
        "PositionMissing": f"{prefix}PositionMissingBeforeRace",
        "HasChampionshipPoints": f"{prefix}HasPointsBeforeRace"
    })

    columns = [
        "TargetYear",
        "TargetRound",
        entity_column,
        f"{prefix}PositionBeforeRace",
        f"{prefix}PointsBeforeRace",
        f"{prefix}WinsBeforeRace",
        f"{prefix}PositionMissingBeforeRace",
        f"{prefix}HasPointsBeforeRace"
    ]

    return pre_race[columns]


def build_dataset():

    print("Loading cleaned datasets...")

    results = load_data("race_results_clean.csv")
    qualifying = load_data("qualifying_clean.csv")
    schedule = load_data("schedule_clean.csv")

    driver_standings = load_data("driver_standings_clean.csv")
    constructor_standings = load_data("constructor_standings_clean.csv")

    # 1. Prepare race schedule information

    schedule_columns = [
        "Year",
        "Round",
        "Circuit",
        "CircuitId",
        "Country",
        "City",
        "Date",
        "Time"
    ]

    schedule_info = schedule[schedule_columns].copy()

    schedule_info = schedule_info.rename(columns={
        "Date": "ScheduledDate",
        "Time": "ScheduledTime"
    })

    # 2. Prepare qualifying information

    qualifying_columns = [
        "Year",
        "Round",
        "DriverId",
        "QualifyingPosition",
        "Q1Time",
        "Q2Time",
        "Q3Time"
    ]

    qualifying_info = qualifying[qualifying_columns].copy()

    # 3. Prepare driver standings before each race

    driver_pre_race = prepare_pre_race_standings(
        driver_standings,
        schedule,
        "DriverId",
        "Driver"
    )

    # 4. Prepare constructor standings before each race

    constructor_pre_race = prepare_pre_race_standings(
        constructor_standings,
        schedule,
        "ConstructorId",
        "Constructor"
    )

    # 5. Start with race results

    df = results.copy()

    # 6. Merge schedule

    df = df.merge(
        schedule_info,
        on=["Year", "Round"],
        how="left",
        validate="many_to_one",
        indicator="_schedule_match"
    )

    if not (df["_schedule_match"] == "both").all():
        raise ValueError("Some race results have no matching schedule.")

    df = df.drop(columns="_schedule_match")

    # 7. Merge qualifying

    df = df.merge(
        qualifying_info,
        on=["Year", "Round", "DriverId"],
        how="left",
        validate="one_to_one"
    )

    # 8. Merge pre-race driver standings

    df = df.merge(
        driver_pre_race,
        left_on=["Year", "Round", "DriverId"],
        right_on=["TargetYear", "TargetRound", "DriverId"],
        how="left",
        validate="many_to_one"
    )

    df = df.drop(columns=["TargetYear", "TargetRound"])

    # 9. Merge pre-race constructor standings

    df = df.merge(
        constructor_pre_race,
        left_on=["Year", "Round", "ConstructorId"],
        right_on=["TargetYear", "TargetRound", "ConstructorId"],
        how="left",
        validate="many_to_one"
    )

    df = df.drop(columns=["TargetYear", "TargetRound"])

    # 10. Sort and save

    df = df.sort_values(
        ["Year", "Round", "FinishPosition", "DriverId"],
        na_position="last"
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "driver_race_dataset.csv"
    df.to_csv(output_file, index=False)

    # 11. Validation report

    print("\nINTEGRATION COMPLETED")

    print(f"Total rows: {len(df)}")
    print(f"Total columns: {len(df.columns)}")

    duplicates = df.duplicated(
        subset=["Year", "Round", "DriverId"]
    ).sum()

    print(f"Duplicate driver-race records: {duplicates}")

    print(
        "Missing qualifying positions:",
        df["QualifyingPosition"].isna().sum()
    )

    print(
        "Missing pre-race driver standings:",
        df["DriverPositionBeforeRace"].isna().sum()
    )

    print(
        "Missing pre-race constructor standings:",
        df["ConstructorPositionBeforeRace"].isna().sum()
    )

    print("\nRows per season:")
    print(df.groupby("Year").size().to_string())

    print(f"\nSaved to: {output_file}")

    if len(df) != len(results) or duplicates > 0:
        raise ValueError("Integrated dataset validation failed.")

    print("\nVALIDATION PASSED")


if __name__ == "__main__":
    build_dataset()
