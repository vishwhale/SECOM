"""FastAPI application for the SECOM prediction service."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from src.config import MODELS_DIR, ROOT_DIR

app = FastAPI(
    title="SECOM Defect Predictor",
    description="Semiconductor Manufacturing Defect Prediction API",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=ROOT_DIR / "static"), name="static")
templates = Jinja2Templates(directory=ROOT_DIR / "templates")

_predictor = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from src.models.predictor import SECOMPredictor
        _predictor = SECOMPredictor()
    return _predictor


class SensorInput(BaseModel):
    sensors: dict[str, float | None]


class BatchInput(BaseModel):
    samples: list[dict[str, float | None]]


class PredictionResult(BaseModel):
    prediction: int
    label: str
    confidence: float
    fail_probability: float
    pass_probability: float


class ModelInfo(BaseModel):
    best_model: str
    n_features: int
    features: list[str]
    results_summary: dict


# --- API Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    try:
        predictor = get_predictor()
        info = predictor.get_model_info()
    except Exception:
        info = None
    return templates.TemplateResponse(request, "index.html", {"model_info": info})


@app.get("/api/health")
async def health():
    return {"status": "healthy", "service": "SECOM Defect Predictor"}


@app.get("/api/model-info", response_model=ModelInfo)
async def model_info():
    try:
        predictor = get_predictor()
        return predictor.get_model_info()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run the training pipeline first.")


@app.post("/api/predict", response_model=PredictionResult)
async def predict(input_data: SensorInput):
    try:
        predictor = get_predictor()
        result = predictor.predict(input_data.sensors)
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/predict/batch", response_model=list[PredictionResult])
async def predict_batch(input_data: BatchInput):
    try:
        predictor = get_predictor()
        df = pd.DataFrame(input_data.samples)
        results = predictor.predict(df)
        return results if isinstance(results, list) else [results]
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/sample-data")
async def sample_data():
    """Return a random sample from the test set for demo purposes."""
    from src.config import PROCESSED_DATA_DIR, TARGET_COLUMN
    test_path = PROCESSED_DATA_DIR / "test.csv"
    if not test_path.exists():
        raise HTTPException(status_code=503, detail="No processed data. Run preprocessing first.")

    test_df = pd.read_csv(test_path)
    sample = test_df.sample(1, random_state=None)
    actual_label = int(sample[TARGET_COLUMN].iloc[0])
    features = sample.drop(columns=[TARGET_COLUMN]).iloc[0].to_dict()
    features = {k: (None if pd.isna(v) else float(v)) for k, v in features.items()}

    return {"sensors": features, "actual_label": actual_label}


@app.get("/api/training-results")
async def training_results():
    meta_path = MODELS_DIR / "training_metadata.json"
    if not meta_path.exists():
        raise HTTPException(status_code=503, detail="No training results found.")
    with open(meta_path) as f:
        return json.load(f)
