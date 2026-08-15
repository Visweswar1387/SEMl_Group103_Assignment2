"""FastAPI inference service for the house price model.

Uses Pydantic schemas for request validation and typed responses.

Status codes:
    200  prediction produced
    400  model-side request error
    422  schema validation error
    503  model artifact unavailable

Run with:
    uvicorn house_price_ml.api_fastapi:app --reload --port 8000
"""

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, status

from house_price_ml.config import DEFAULT_MODEL_PATH
from house_price_ml.exceptions import PredictionError
from house_price_ml.inference import HousePricePredictor
from house_price_ml.logging_config import get_logger
from house_price_ml.schemas import (
    BatchPredictionResponse,
    BatchRequest,
    HealthResponse,
    HouseFeatures,
    PredictionResponse,
)

logger = get_logger(__name__)

# Bumped by hand whenever the training pipeline changes in a way that alters
# predictions. Returned with every response so a stored prediction can always be
# traced back to the model that produced it.
MODEL_VERSION = "1.0.0"


def build_app(model_path: Optional[str] = None) -> FastAPI:
    """Create the FastAPI application.

    The factory pattern lets the tests build an app pointed at a temporary
    model file without touching the module-level instance or the environment.

    Args:
        model_path: Optional override for the serialized pipeline location.

    Returns:
        A configured FastAPI application.
    """
    api = FastAPI(
        title="House Price Prediction API",
        description="Inference service for the Group 103 house price model.",
        version=MODEL_VERSION,
    )

    resolved_path = Path(model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))

    # Load the model once at startup.
    try:
        predictor: Optional[HousePricePredictor] = HousePricePredictor(resolved_path)
        logger.info("FastAPI service ready with model at %s", resolved_path)
    except Exception as exc:  # noqa: BLE001 - startup must never hard-crash
        predictor = None
        logger.error("Model could not be loaded at start-up: %s", exc)

    def _require_model() -> HousePricePredictor:
        """Return the predictor or refuse the request with 503."""
        if predictor is None:
            logger.error("Request rejected: model artifact is not loaded")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model artifact is not available. Train the model first.",
            )
        return predictor

    @api.get("/", tags=["operations"])
    def index():
        """Report API root information and available endpoints."""
        return {
            "name": "House Price Prediction API",
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
            "predict": "POST /predict",
            "batch_predict": "POST /predict/batch",
        }

    @api.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> HealthResponse:
        """Report whether the service is up and whether the model is loaded."""
        loaded = predictor is not None
        return HealthResponse(
            status="ok" if loaded else "degraded",
            model_loaded=loaded,
            model_version=MODEL_VERSION,
        )

    @api.post(
        "/predict",
        response_model=PredictionResponse,
        status_code=status.HTTP_200_OK,
        tags=["inference"],
    )
    def predict(house: HouseFeatures) -> PredictionResponse:
        """Predict the price of one house."""
        model = _require_model()
        try:
            price = model.predict_one(house.model_dump())
        except PredictionError as exc:
            logger.warning("Prediction rejected: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        return PredictionResponse(
            predicted_price=round(price, 2), model_version=MODEL_VERSION
        )

    @api.post(
        "/predict/batch",
        response_model=BatchPredictionResponse,
        status_code=status.HTTP_200_OK,
        tags=["inference"],
    )
    def predict_batch(payload: BatchRequest) -> BatchPredictionResponse:
        """Predict prices for up to 500 houses in one call."""
        model = _require_model()
        try:
            records = [house.model_dump() for house in payload.houses]
            frame = model.predict_many(records)
            values = [round(float(v), 2) for v in frame["predicted_price"]]
        except PredictionError as exc:
            logger.warning("Batch prediction rejected: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

        logger.info("Batch prediction served for %d records", len(values))
        return BatchPredictionResponse(
            predictions=values, count=len(values), model_version=MODEL_VERSION
        )

    return api


# Module-level instance used by ``uvicorn house_price_ml.api_fastapi:app``.
app = build_app()
