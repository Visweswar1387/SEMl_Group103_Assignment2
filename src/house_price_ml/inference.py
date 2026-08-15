"""Inference module used by the API and batch prediction scripts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import joblib
import pandas as pd

from house_price_ml.config import DEFAULT_MODEL_PATH, RAW_INPUT_COLUMNS
from house_price_ml.exceptions import PredictionError
from house_price_ml.features import FeatureEngineer
from house_price_ml.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class HousePricePredictor:
    """Load a persisted model and produce predictions from raw input."""

    model_path: Path = DEFAULT_MODEL_PATH

    def __post_init__(self) -> None:
        self.model = self.load_model(self.model_path)
        self.feature_engineer = FeatureEngineer()

    def load_model(self, model_path: Path):
        model_path = Path(model_path)
        logger.info("Loading model from %s", model_path)
        if not model_path.exists():
            logger.error("Model artifact not found: %s", model_path)
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        try:
            model = joblib.load(model_path)
            logger.info("Model loaded successfully")
            return model
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            raise PredictionError(f"Could not load model: {exc}") from exc

    def validate_payload(self, payload: Dict) -> None:
        if not isinstance(payload, dict):
            logger.error("Prediction payload must be a dictionary")
            raise PredictionError("Payload must be a JSON object/dictionary")
        missing = [col for col in RAW_INPUT_COLUMNS if col not in payload]
        if missing:
            logger.warning("Prediction request missing fields: %s", missing)
            raise PredictionError(f"Missing required fields: {missing}")

    def predict_one(self, payload: Dict) -> float:
        try:
            self.validate_payload(payload)
            features = self.feature_engineer.transform(pd.DataFrame([payload]))
            prediction = float(self.model.predict(features)[0])
            logger.info("Prediction completed successfully: %.2f", prediction)
            return prediction
        except PredictionError:
            raise
        except Exception as exc:
            logger.error("Prediction failed: %s", exc)
            raise PredictionError(f"Prediction failed: {exc}") from exc

    def predict_many(self, payloads: Iterable[Dict]) -> pd.DataFrame:
        try:
            records = list(payloads)
            for payload in records:
                self.validate_payload(payload)
            features = self.feature_engineer.transform(pd.DataFrame(records))
            predictions = self.model.predict(features)
            logger.info("Batch prediction completed for %d records", len(records))
            return pd.DataFrame({"predicted_price": predictions})
        except Exception as exc:
            logger.error("Batch prediction failed: %s", exc)
            raise PredictionError(f"Batch prediction failed: {exc}") from exc
