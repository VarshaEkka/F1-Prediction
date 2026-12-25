
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# 1. Paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "catboost_baseline.cbm"

VALIDATION_PATH = DATA_DIR / "validation_dataset.csv"

df = pd.read_csv(VALIDATION_PATH)

print("\n--- RACE-LEVEL RANKING EVALUATION ---")


# 2. Prepare features

TARGET = "FinishPosition"

EXCLUDED_COLUMNS = [
    TARGET,
    "Race",
    "Date"
]

FEATURE_COLUMNS = [
    col for col in df.columns
    if col not in EXCLUDED_COLUMNS
]

CATEGORICAL_FEATURES = [
    "DriverId",
    "ConstructorId",
    "CircuitId"
]

X = df[FEATURE_COLUMNS].copy()

for col in CATEGORICAL_FEATURES:
    X[col] = (
        X[col]
        .fillna("__MISSING__")
        .astype(str)
    )


# 3. Load trained model

model = CatBoostRegressor()

model.load_model(MODEL_PATH)

df["CatBoostRawPrediction"] = model.predict(X)


# 4. Create race-level predicted rankings

# Lower predicted finishing position means a better rank.

df["CatBoostPredictedRank"] = (
    df.groupby(["Year", "Round"])["CatBoostRawPrediction"]
    .rank(method="first", ascending=True)
)

# Grid and qualifying baselines
df["GridPredictedRank"] = (
    df.groupby(["Year", "Round"])["GridPositionClean"]
    .rank(method="first", ascending=True)
)

df["QualifyingPredictedRank"] = (
    df.groupby(["Year", "Round"])["QualifyingPosition"]
    .rank(method="first", ascending=True)
)


# 5. Evaluation function

def evaluate_ranking(data, prediction_column, model_name):

    valid = data[
        data[prediction_column].notna()
    ].copy()

    actual = valid[TARGET]
    predicted = valid[prediction_column]

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    exact_accuracy = np.mean(
        predicted == actual
    )

    # Winner prediction accuracy
    winner_results = []

    # Top-three overlap per race
    top3_overlaps = []

    for _, race in valid.groupby(["Year", "Round"]):

        actual_top3 = set(
            race.loc[race[TARGET] <= 3, "DriverId"]
        )

        predicted_top3 = set(
            race.loc[race[prediction_column] <= 3, "DriverId"]
        )

        if len(actual_top3) > 0:
            overlap = (
                len(actual_top3 & predicted_top3)
                / len(actual_top3)
            )

            top3_overlaps.append(overlap)

        actual_winner = race.loc[
            race[TARGET] == 1, "DriverId"
        ]

        predicted_winner = race.loc[
            race[prediction_column] == 1, "DriverId"
        ]

        if len(actual_winner) and len(predicted_winner):
            winner_results.append(
                actual_winner.iloc[0]
                == predicted_winner.iloc[0]
            )

    return {
        "Model": model_name,
        "RowsEvaluated": len(valid),
        "RacesEvaluated": valid[
            ["Year", "Round"]
        ].drop_duplicates().shape[0],
        "MAE": mae,
        "RMSE": rmse,
        "ExactRankAccuracy": exact_accuracy,
        "WinnerAccuracy": (
            np.mean(winner_results)
            if winner_results else np.nan
        ),
        "Top3Overlap": (
            np.mean(top3_overlaps)
            if top3_overlaps else np.nan
        )
    }


# 6. Compare models

results = []

comparisons = [
    ("GridPredictedRank", "Grid baseline"),
    ("QualifyingPredictedRank", "Qualifying baseline"),
    ("CatBoostPredictedRank", "CatBoost ranking")
]

for column, name in comparisons:

    result = evaluate_ranking(
        df,
        column,
        name
    )

    results.append(result)


results_df = pd.DataFrame(results)

print("\n--- RACE-LEVEL MODEL COMPARISON ---")
print(results_df.to_string(index=False))


# 7. Save results

OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "race_ranking_comparison.csv"
)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved results:")
print(OUTPUT_PATH)

print("\nRace-level ranking evaluation completed.")
