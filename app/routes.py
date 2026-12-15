from fastapi import APIRouter, HTTPException
import pandas as pd

from app.model import load_model
from app.schema import DiabetesInput

router = APIRouter(prefix="/v1/api", tags=["diabetes"])


@router.get("/health")
def health_api():
    return {"message": "API is running"}


@router.post("/predict")
def predict(data: DiabetesInput):
    try:
        model = load_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    input_df = pd.DataFrame([data.model_dump()])
    prediction = int(model.predict(input_df)[0])

    return {
        "prediction": prediction,
        "result": "Positive prediction" if prediction == 1 else "Negative prediction",
        "note": "This educational model is not a medical diagnosis.",
    }
