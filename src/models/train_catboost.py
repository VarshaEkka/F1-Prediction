
from pathlib import Path

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# 1. Project paths

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "train_dataset.csv"
VALIDATION_PATH = DATA_DIR / "validation_dataset.csv"


# 2. Load datasets

print("\n--- LOADING TRAINING DATA ---")

train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)

print("Training shape:", train_df.shape)
print("Validation shape:", validation_df.shape)


# 3. Define target and features

TARGET = "FinishPosition"

EXCLUDED_COLUMNS = [
    TARGET,
    "Race",
    "Date"
]

FEATURE_COLUMNS = [
    col for col in train_df.columns
    if col not in EXCLUDED_COLUMNS
]

CATEGORICAL_FEATURES = [
    "DriverId",
    "ConstructorId",
    "CircuitId"
]

print("\nNumber of features:", len(FEATURE_COLUMNS))
print("Categorical features:", CATEGORICAL_FEATURES)


# 4. Prepare feature matrices

X_train = train_df[FEATURE_COLUMNS].copy()
X_validation = validation_df[FEATURE_COLUMNS].copy()

y_train = train_df[TARGET]
y_validation = validation_df[TARGET]

# Make categorical features strings.
# Missing categories receive an explicit label.

for col in CATEGORICAL_FEATURES:
    X_train[col] = (
        X_train[col]
        .fillna("__MISSING__")
        .astype(str)
    )

    X_validation[col] = (
        X_validation[col]
        .fillna("__MISSING__")
        .astype(str)
    )

# Check feature consistency
assert list(X_train.columns) == list(X_validation.columns)

print("\nTraining feature matrix:", X_train.shape)
print("Validation feature matrix:", X_validation.shape)


# 5. Baseline evaluation

def evaluate_predictions(actual, predicted):
    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    rounded_predictions = np.clip(
        np.rint(predicted), 1, 22
    )

    exact_accuracy = np.mean(
        rounded_predictions == actual.to_numpy()
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "ExactPositionAccuracy": exact_accuracy
    }


print("\n--- BASELINE EVALUATION ---")

baseline_results = []

for column, name in [
    ("GridPositionClean", "Grid baseline"),
    ("QualifyingPosition", "Qualifying baseline")
]:
    valid_mask = validation_df[column].notna()

    actual = y_validation[valid_mask]
    predicted = validation_df.loc[valid_mask, column]

    metrics = evaluate_predictions(actual, predicted)

    baseline_results.append({
        "Model": name,
        "RowsEvaluated": len(actual),
        **metrics
    })

    print(f"\n{name}:")
    print("Rows evaluated:", len(actual))
    print(f"MAE: {metrics['MAE']:.4f}")
    print(f"RMSE: {metrics['RMSE']:.4f}")
    print(
        "Exact position accuracy: "
        f"{metrics['ExactPositionAccuracy']:.4f}"
    )


# 6. Train CatBoost model

print("\n--- TRAINING CATBOOST MODEL ---")

model = CatBoostRegressor(
    iterations=1500,
    learning_rate=0.03,
    depth=7,
    loss_function="RMSE",
    eval_metric="MAE",
    random_seed=42,
    verbose=200,
    early_stopping_rounds=100,
    allow_writing_files=False
)

model.fit(
    X_train,
    y_train,
    cat_features=CATEGORICAL_FEATURES,
    eval_set=(X_validation, y_validation),
    use_best_model=True
)


# 7. Evaluate CatBoost on validation data

print("\n--- CATBOOST VALIDATION RESULTS ---")

predictions = model.predict(X_validation)

catboost_metrics = evaluate_predictions(
    y_validation,
    predictions
)

print(f"MAE: {catboost_metrics['MAE']:.4f}")
print(f"RMSE: {catboost_metrics['RMSE']:.4f}")
print(
    "Exact position accuracy: "
    f"{catboost_metrics['ExactPositionAccuracy']:.4f}"
)

print("Best iteration:", model.get_best_iteration())


# 8. Save model

MODEL_PATH = MODEL_DIR / "catboost_baseline.cbm"

model.save_model(MODEL_PATH)

print("\nSaved model:")
print(MODEL_PATH)


# 9. Save evaluation results

all_results = baseline_results + [{
    "Model": "CatBoost",
    "RowsEvaluated": len(y_validation),
    **catboost_metrics
}]

results_df = pd.DataFrame(all_results)

RESULTS_PATH = REPORT_DIR / "baseline_model_comparison.csv"

results_df.to_csv(RESULTS_PATH, index=False)

print("\n--- MODEL COMPARISON ---")
print(results_df.to_string(index=False))

print("\nSaved comparison:")
print(RESULTS_PATH)


# 10. Feature importance

importance_df = pd.DataFrame({
    "Feature": FEATURE_COLUMNS,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

IMPORTANCE_PATH = REPORT_DIR / "catboost_feature_importance.csv"

importance_df.to_csv(IMPORTANCE_PATH, index=False)

print("\n--- TOP 15 IMPORTANT FEATURES ---")
print(importance_df.head(15).to_string(index=False))

print("\nFeature importance saved:")
print(IMPORTANCE_PATH)

print("\nCatBoost training and evaluation completed.")
