from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "clean.csv"
MODEL_PATH = BASE_DIR / "models" / "XGB_diabetes.joblib"
TARGET = "Outcome"
