from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def build_pipeline(preprocessor):
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )
