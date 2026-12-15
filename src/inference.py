import joblib
import pandas as pd

from config.setting import MODEL_PATH


def predict_one(input_data):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run 'python main.py' first."
        )

    model = joblib.load(MODEL_PATH)
    input_df = pd.DataFrame([input_data])
    return int(model.predict(input_df)[0])
