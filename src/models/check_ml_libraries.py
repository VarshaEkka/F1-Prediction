
import importlib.util
import sys

print("\n--- MACHINE LEARNING ENVIRONMENT CHECK ---")

print("\nPython executable:")
print(sys.executable)

libraries = [
    "pandas",
    "numpy",
    "sklearn",
    "catboost",
    "xgboost",
    "lightgbm",
    "matplotlib",
    "seaborn"
]

print("\nLibrary availability:")

for library in libraries:
    available = importlib.util.find_spec(library) is not None

    status = "Installed" if available else "Not installed"

    print(f"{library:<15} {status}")

if importlib.util.find_spec("sklearn"):
    import sklearn
    print("\nScikit-learn version:", sklearn.__version__)

if importlib.util.find_spec("catboost"):
    import catboost
    print("CatBoost version:", catboost.__version__)

if importlib.util.find_spec("xgboost"):
    import xgboost
    print("XGBoost version:", xgboost.__version__)

print("\nEnvironment check completed.")
