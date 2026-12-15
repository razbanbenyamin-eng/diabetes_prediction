from config.setting import DATA_PATH, MODEL_PATH, TARGET
from src.evaluate import evaluate_model
from src.pipeline import build_pipeline
from src.preprocess import build_preprocessor
from src.train import train_model

import joblib
import pandas as pd


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Add your cleaned dataset as data/clean.csv."
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain the target column '{TARGET}'.")

    preprocessor = build_preprocessor(df, TARGET)
    pipeline = build_pipeline(preprocessor)
    model, X_test, y_test = train_model(df, TARGET, pipeline)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
