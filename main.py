from src.preprocess import build_preprocessor
from src.pipeline import build_pipeline

from src.train import train_model
from src.evaluate import evaluate_model

import pandas as pd
import joblib 
from keras.models import save_model
from config.setting import(
    DATA_PATH,TARGET
)

df = pd.read_csv(DATA_PATH)

preprocessor = build_preprocessor(df,TARGET)

pipe = build_pipeline(preprocessor)

model_ml , X_test , y_test = train_model(df,TARGET,pipe)

joblib.dump(model_ml,'models/XGB_diabetes.pkl')

evaluate_model(model_ml,X_test,y_test)