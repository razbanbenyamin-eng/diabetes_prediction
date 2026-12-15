# Diabetes Prediction (Educational ML Project)

This repository contains a tabular classification pipeline and a FastAPI endpoint.
It is an educational machine-learning project, not a medical diagnostic tool.

## Dataset
The training script expects a cleaned CSV at `data/clean.csv` with target column
`Outcome`. Expected input columns are `Pregnancies`, `Glucose`,
`BloodPressure`, `SkinThickness`, `Insulin`, `BMI`,
`DiabetesPedigreeFunction`, and `Age`.

The dataset is not included. Add your permitted dataset at `data/clean.csv`
before training. Do not commit private or sensitive data.

## Install

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Train

Run from the repository root:

```bash
python main.py
```

The complete preprocessing-and-model pipeline is saved to
`models/XGB_diabetes.joblib`.

## Run the API

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs`. Health check:
`GET /v1/api/health`. Prediction: `POST /v1/api/predict`.

The API returns HTTP 503 until a model has been trained. Predictions are for
learning only and must not be used to make healthcare decisions.
