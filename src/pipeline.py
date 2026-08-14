from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier


def build_pipeline(preprocessor):

    pipe = Pipeline([
        ('scaler',preprocessor),
        ('model',XGBClassifier(
            n_estimators = 200
        ))
    ])

    pipe1 = Pipeline([
        ('scaler',preprocessor),
        ('model',RandomForestClassifier(
            n_estimators=200,
            max_depth=4
        ))
    ])

    return pipe