"""
api.py
======
FastAPI REST API for TANEA predictions.

Endpoints:
  POST /predict   — single sample prediction
  POST /batch     — batch predictions
  GET  /health    — health check
  GET  /classes   — class label map

Usage:
  python api.py
  # or:
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Author : TANEA Project (Meta ML Engineering Style)
"""

import os
import sys
import numpy as np
import torch
import joblib
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(__file__))
from src.model import TANEAModel, ModelConfig

# ──────────────────────────────────────────────
# Request / Response schemas
# ──────────────────────────────────────────────
class VitalSigns(BaseModel):
    """One timestep of physiological readings."""
    heart_rate:  float = Field(..., ge=20,  le=300,  example=75.0,  description="Heart rate (bpm)")
    spo2:        float = Field(..., ge=50,  le=100,  example=98.5,  description="Oxygen saturation (%)")
    body_temp:   float = Field(..., ge=30,  le=45,   example=36.8,  description="Body temperature (°C)")
    resp_rate:   float = Field(..., ge=4,   le=60,   example=16.0,  description="Respiration rate (br/min)")
    systolic_bp: float = Field(..., ge=50,  le=250,  example=120.0, description="Systolic BP (mmHg)")


class PredictRequest(BaseModel):
    """
    Sequence of vital signs (multiple timesteps).
    Send at least 1 timestep; the API will pad/replicate to model's
    expected time_steps if needed.
    """
    vitals: List[VitalSigns] = Field(..., min_items=1, example=[
        {"heart_rate": 95, "spo2": 93, "body_temp": 38.7, "resp_rate": 24, "systolic_bp": 118}
    ])


class PredictResponse(BaseModel):
    predicted_class:  str
    binary_label:     str
    confidence:       float
    class_probabilities: dict
    is_abnormal:      bool


class BatchPredictRequest(BaseModel):
    samples: List[PredictRequest]


# ──────────────────────────────────────────────
# App + model loading
# ──────────────────────────────────────────────
app = FastAPI(
    title="TANEA — Physiological Abnormality Detector",
    description="Temporal Adaptive Neural Evolutionary Algorithm REST API",
    version="1.0.0",
)

MODEL_PATH  = "models/best_model.pt"
SCALER_PATH = "models/scaler.pkl"
N_FEATURES  = 5
TIME_STEPS  = 50
N_CLASSES   = 5
DEVICE      = torch.device("cpu")

CLASS_NAMES = {
    0: "Normal",
    1: "Fever",
    2: "Hypoxia",
    3: "Cardiac_Anomaly",
    4: "Hypotension",
}

_model  = None
_scaler = None


def _load_model():
    global _model, _scaler
    if _model is not None:
        return _model, _scaler

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model not found at {MODEL_PATH}. "
            "Please run 'python run.py' first to train the model."
        )

    # Default config (will match whatever was trained)
    config = ModelConfig()
    _model = TANEAModel(
        n_features  = N_FEATURES,
        hidden_size = config.hidden_size,
        num_layers  = config.num_layers,
        n_classes   = N_CLASSES,
        dropout     = 0.0,  # inference mode
    )
    _model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    _model.eval()

    if os.path.exists(SCALER_PATH):
        _scaler = joblib.load(SCALER_PATH)

    return _model, _scaler


def _vitals_to_array(vitals: List[VitalSigns]) -> np.ndarray:
    """Convert list of VitalSigns → (1, T, F) numpy array."""
    rows = [[v.heart_rate, v.spo2, v.body_temp, v.resp_rate, v.systolic_bp] for v in vitals]
    arr = np.array(rows, dtype=np.float32)  # (T, F)

    # Pad / truncate to TIME_STEPS
    T = TIME_STEPS
    if len(arr) < T:
        # Replicate last row to fill
        pad = np.tile(arr[-1:], (T - len(arr), 1))
        arr = np.vstack([arr, pad])
    else:
        arr = arr[:T]

    return arr[np.newaxis, :, :]  # (1, T, F)


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────
@app.on_event("startup")
async def startup():
    try:
        _load_model()
        print("[API] Model loaded successfully.")
    except RuntimeError as e:
        print(f"[API] Warning: {e}")


@app.get("/health")
def health():
    model_ready = os.path.exists(MODEL_PATH)
    return {"status": "ok", "model_loaded": model_ready}


@app.get("/classes")
def get_classes():
    return {"classes": CLASS_NAMES}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model, scaler = _load_model()

    X = _vitals_to_array(request.vitals)  # (1, T, F)

    if scaler is not None:
        shape = X.shape
        X = scaler.transform(X.reshape(-1, N_FEATURES)).reshape(shape)

    with torch.no_grad():
        Xt = torch.FloatTensor(X)
        logits, _ = model(Xt)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred  = int(probs.argmax())

    class_probs = {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(N_CLASSES)}

    return PredictResponse(
        predicted_class      = CLASS_NAMES[pred],
        binary_label         = "Abnormal" if pred > 0 else "Normal",
        confidence           = round(float(probs[pred]), 4),
        class_probabilities  = class_probs,
        is_abnormal          = pred > 0,
    )


@app.post("/batch")
def batch_predict(request: BatchPredictRequest):
    results = []
    for sample in request.samples:
        results.append(predict(sample))
    return {"predictions": results}


# ──────────────────────────────────────────────
# Dev server
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
