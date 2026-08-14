from fastapi import FastAPI
from app.routes import router

app = FastAPI(
    title = "Benymin ML proffesional",
    description='diabetes prediction',
    version='1.0.0'
)


app.include_router(router)