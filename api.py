"""
Threat Detector REST API
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import joblib
import os

app = FastAPI(title="ML Threat Detector API", version="1.0.0")

MODEL_DIR = "models"
rf_model = None
iso_model = None
scaler = None


@app.on_event("startup")
def load_models():
    global rf_model, iso_model, scaler
    try:
        rf_model = joblib.load(f"{MODEL_DIR}/rf_model.pkl")
        iso_model = joblib.load(f"{MODEL_DIR}/iso_model.pkl")
        scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
        print("[✓] Models loaded successfully")
    except Exception as e:
        print(f"[!] Could not load models: {e}")


class NetworkEvent(BaseModel):
    features: list[float]


class PredictionResult(BaseModel):
    threat_detected: bool
    confidence: float
    anomaly_score: float
    label: str


@app.post("/predict", response_model=PredictionResult)
def predict(event: NetworkEvent):
    if rf_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    X = np.array(event.features).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prediction = rf_model.predict(X_scaled)[0]
    confidence = rf_model.predict_proba(X_scaled)[0].max()
    anomaly_score = iso_model.score_samples(X_scaled)[0]

    return PredictionResult(
        threat_detected=bool(prediction),
        confidence=round(float(confidence), 4),
        anomaly_score=round(float(anomaly_score), 4),
        label="THREAT" if prediction else "NORMAL"
    )


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": rf_model is not None}
