"""Flask API for house-price inference with production logging."""
import os
from pathlib import Path
from flask import Flask, jsonify, request
from house_price_ml import DEFAULT_MODEL_PATH
from house_price_ml import PredictionError
from house_price_ml.inference import HousePricePredictor
from house_price_ml import get_logger
logger = get_logger(__name__)

def create_app(model_path: str = None) -> Flask:
    app = Flask(__name__)
    selected_model_path = Path(model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    try:
        predictor = HousePricePredictor(selected_model_path)
        logger.info("API initialized with model path %s", selected_model_path)
    except Exception as exc:
        logger.error("API startup failed while loading model: %s", exc)
        raise

    @app.get("/health")
    def health():
        logger.info("Health endpoint called")
        return jsonify(status="ok", model_loaded=True), 200

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if payload is None:
            logger.warning("Invalid request: body is not valid JSON")
            return jsonify(error="Request body must be valid JSON."), 400
        try:
            predicted_price = predictor.predict_one(payload)
            return jsonify(predicted_price=round(predicted_price, 2), currency="USD"), 200
        except PredictionError as exc:
            logger.warning("Prediction request rejected: %s", exc)
            return jsonify(error=str(exc)), 400
        except Exception as exc:
            logger.error("Unexpected API prediction error: %s", exc)
            return jsonify(error="Internal prediction error."), 500
    return app

if __name__ == "__main__":
    application = create_app()
    logger.info("Starting House Price Prediction API on http://127.0.0.1:5000")
    application.run(host="127.0.0.1", port=5000, debug=False)
