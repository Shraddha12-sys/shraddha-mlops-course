import os
from contextlib import asynccontextmanager
from typing import List, Optional

import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field

from src.features import ALL_FEATURES

load_dotenv()

MODEL_URI = os.getenv("FLEET_MODEL_URI", "models:/fleet_unplanned_repair_model@champion")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")

_model = None


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> str:
    expected = os.getenv("FLEET_API_KEY")
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server API key not configured.",
        )
    if x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
    return x_api_key


class VehicleFeatures(BaseModel):
    odometer_km: float = Field(..., ge=0, le=2_000_000)
    km_today: float = Field(..., ge=0, le=2000)
    engine_hours_today: float = Field(..., ge=0, le=24)
    idle_min: float = Field(..., ge=0, le=1440)
    avg_speed_kmh: float = Field(..., ge=0, le=180)
    harsh_brake_count: float = Field(..., ge=0, le=500)
    harsh_accel_count: float = Field(..., ge=0, le=500)
    max_engine_temp_c: Optional[float] = Field(default=None, ge=-40, le=160)
    min_oil_pressure_kpa: Optional[float] = Field(default=None, ge=0, le=1000)
    min_battery_v: Optional[float] = Field(default=None, ge=6, le=32)
    min_tire_pressure_kpa: Optional[float] = Field(default=None, ge=0, le=1200)
    fuel_l_per_100km: Optional[float] = Field(default=None, ge=0, le=150)
    active_fault_codes: float = Field(..., ge=0, le=100)
    cargo_load_pct: float = Field(..., ge=0, le=120)
    ambient_temp_c: float = Field(..., ge=-60, le=65)
    days_since_service: Optional[float] = Field(default=None, ge=0, le=5000)
    km_since_service: Optional[float] = Field(default=None, ge=0, le=500_000)
    model_year: int = Field(..., ge=1995, le=2026)
    temp_7d_mean: Optional[float] = Field(default=None, ge=-40, le=160)
    faults_7d_sum: float = Field(..., ge=0, le=1000)
    harsh_brake_7d_sum: float = Field(..., ge=0, le=5000)
    vehicle_type: str
    make: str
    depot: str
    fuel_type: str


class PredictRequest(BaseModel):
    records: List[VehicleFeatures] = Field(..., min_length=1, max_length=500)


class PredictResponse(BaseModel):
    model_uri: str
    probabilities: List[float]
    predictions: List[int]


def get_model():
    global _model
    if _model is None:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        _model = mlflow.sklearn.load_model(MODEL_URI)
    return _model


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        get_model()
    except Exception:
        # Allows health check / test startup before a model is registered
        pass
    yield


app = FastAPI(title="Fleet Unplanned Repair API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None, "model_uri": MODEL_URI}


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_api_key)])
def predict(payload: PredictRequest):
    model = get_model()
    df = pd.DataFrame([r.model_dump() for r in payload.records])[ALL_FEATURES]
    probs = model.predict_proba(df)[:, 1].tolist()
    preds = [int(p >= 0.5) for p in probs]
    return PredictResponse(
        model_uri=MODEL_URI,
        probabilities=[round(float(p), 6) for p in probs],
        predictions=preds,
    )