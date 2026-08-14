from fastapi import APIRouter
from app.schema import diabetesInput
from app.model import load_model
import pandas as pd

router = APIRouter(prefix='/v1/api')


@router.get('/health')
def health_api():
    return{
        'message':'Api is running!'
    }



@router.post('/predict')
def predict(data: diabetesInput):

    model =  load_model()

    df = pd.DataFrame([data.dict()])
    
    pred = model.predict(df)
    if pred[0] == 0:
        message = 'دیابت نداری'
    else:
        message = 'دیابت داری'

    return {
        "result": message
    }