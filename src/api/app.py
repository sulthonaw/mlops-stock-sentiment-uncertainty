"""FastAPI inference service for Indonesian Stock Sentiment Classification.

Loads the registered Production model from the MLflow Model Registry server
over the Docker Compose network (e.g., http://mlflow-server:5000).
"""

from contextlib import asynccontextmanager
import os
import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.predict_model import load_production_model, predict_sentiment
from src.utils.logger import get_logger

logger = get_logger("api_service")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow-server:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "StockSentimentClassifier")
MODEL_STAGE = os.getenv("MODEL_STAGE", "Production")
STARTUP_MAX_RETRIES = int(os.getenv("STARTUP_MAX_RETRIES", "5"))
STARTUP_RETRY_DELAY_S = float(os.getenv("STARTUP_RETRY_DELAY_S", "3.0"))


def _load_model_with_retry():
    """Load the production model from MLflow Registry with bounded retries."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, STARTUP_MAX_RETRIES + 1):
        try:
            logger.info(
                f"Attempt {attempt}/{STARTUP_MAX_RETRIES}: connecting to MLflow at "
                f"'{MLFLOW_TRACKING_URI}' for '{MODEL_NAME}/{MODEL_STAGE}'..."
            )
            return load_production_model(
                model_name=MODEL_NAME,
                stage=MODEL_STAGE,
                tracking_uri=MLFLOW_TRACKING_URI,
            )
        except Exception as exc:
            last_exc = exc
            logger.warning(f"Model load attempt {attempt} failed: {exc}")
            if attempt < STARTUP_MAX_RETRIES:
                time.sleep(STARTUP_RETRY_DELAY_S)
    raise RuntimeError(f"Failed to load model after {STARTUP_MAX_RETRIES} attempts: {last_exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load MLflow model on startup and release state on shutdown."""
    app.state.model = None
    app.state.model_error = None
    try:
        app.state.model = _load_model_with_retry()
    except Exception as exc:
        app.state.model_error = str(exc)
        logger.error(f"Startup model loading failed: {exc}")
    yield
    app.state.model = None


app = FastAPI(
    title="Stock Sentiment Inference API",
    description="MLOps sentiment analysis API backed by MLflow Model Registry.",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    texts: List[str] = Field(
        ...,
        min_length=1,
        examples=[["BBCA cetak laba bersih tertinggi sepanjang sejarah"]],
    )
    clean_text: bool = Field(default=True, description="Apply ID-SMSA text preprocessing.")


class SentimentPrediction(BaseModel):
    original_text: str
    processed_text: str
    predicted_sentiment: str
    per_item_latency_ms: float


class PredictResponse(BaseModel):
    model_name: str
    model_stage: str
    tracking_uri: str
    predictions: List[SentimentPrediction]


@app.get("/health")
def health_check():
    """Return service health and MLflow model connection status."""
    model_loaded = app.state.model is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_name": MODEL_NAME,
        "model_stage": MODEL_STAGE,
        "tracking_uri": MLFLOW_TRACKING_URI,
        "error": app.state.model_error,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Run sentiment inference on a list of Indonesian stock texts."""
    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model is not loaded: {app.state.model_error or 'unknown error'}",
        )

    results = predict_sentiment(
        texts=request.texts,
        model=app.state.model,
        model_name=MODEL_NAME,
        stage=MODEL_STAGE,
        tracking_uri=MLFLOW_TRACKING_URI,
        clean_text=request.clean_text,
    )
    return PredictResponse(
        model_name=MODEL_NAME,
        model_stage=MODEL_STAGE,
        tracking_uri=MLFLOW_TRACKING_URI,
        predictions=[SentimentPrediction(**item) for item in results],
    )
