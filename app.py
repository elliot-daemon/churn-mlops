"""Atelier 4 - REST API exposing the churn model with FastAPI."""

from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from model_pipeline import load_model, predict

MODEL_PATH = "model.joblib"
THRESHOLD = 0.5  # label = 1 if P(churn) >= THRESHOLD

YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]

app = FastAPI(title="Churn prediction API", version="1.0.0")

# Loaded once, at startup (not inside the route)
model = load_model(MODEL_PATH)
print(f"Model loaded from {MODEL_PATH}")


class CustomerFeatures(BaseModel):
    """The 19 input features, same names as the training columns."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }
    )

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1, description="1 if senior citizen")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=100, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=500)
    TotalCharges: float = Field(ge=0, le=50000)


@app.get("/health")
def health():
    """Tell whether the service is up and the model is loaded."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_churn(features: CustomerFeatures):
    """Return the churn probability and the 0/1 label for one customer."""
    try:
        X = pd.DataFrame([features.model_dump()])
        probability = float(predict(model, X)[0])  # NumPy float -> float
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Prediction failed: {exc}"
        ) from exc
    return {
        "prediction": int(probability >= THRESHOLD),
        "probability": round(probability, 4),
    }
