"""Flask web application and JSON API for house-price inference.

This is the browser-facing surface of the system. The FastAPI service in
``api_fastapi.py`` is the machine-facing one (typed schemas, OpenAPI docs);
this module serves the interactive form a human uses plus the same
``/predict`` contract so the two stay interchangeable.

Routes
------
    GET  /         interactive valuation form (HTML), or a JSON service card
                   when the caller sends ``Accept: application/json``
    GET  /health   liveness probe
    POST /predict  JSON in, predicted price out

The web form groups fields by property, size, and location.
"""

import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, render_template_string, request

from house_price_ml.config import DEFAULT_MODEL_PATH
from house_price_ml.exceptions import PredictionError
from house_price_ml.inference import HousePricePredictor
from house_price_ml.logging_config import get_logger

logger = get_logger(__name__)

# Fallbacks used when data/data.csv cannot be read, so the form still renders.
FALLBACK_CITIES = ["Kent", "Seattle", "Bellevue", "Redmond", "Shoreline"]
FALLBACK_STATEZIPS = ["WA 98042", "WA 98133", "WA 98119", "WA 98008"]

# The page markup lives in templates/index.html rather than in a string here.
# Keeping presentation out of the module makes both easier to edit, and means
# the line-length rules that apply to Python are not being applied to HTML.
TEMPLATE_PATH = Path(__file__).parent / "templates" / "index.html"


def _load_template() -> str:
    """Read the HTML template from disk."""
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def _load_location_options():
    """Read the distinct city / statezip values used to populate the dropdowns.

    Falls back to a short hard-coded list so the page still renders if the
    dataset is not present next to the running service.
    """
    try:
        csv_path = Path("data/data.csv")
        if csv_path.exists():
            frame = pd.read_csv(csv_path)
            return (
                sorted(frame["city"].dropna().unique().tolist()),
                sorted(frame["statezip"].dropna().unique().tolist()),
            )
    except Exception as exc:  # noqa: BLE001 - the form must render regardless
        logger.warning("Could not read location options from dataset: %s", exc)
    return FALLBACK_CITIES, FALLBACK_STATEZIPS


def create_app(model_path: str = None) -> Flask:
    """Build the Flask application.

    Args:
        model_path: optional override for the serialized pipeline location.

    Returns:
        A configured Flask app.
    """
    app = Flask(__name__)
    selected_model_path = Path(
        model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    )
    try:
        predictor = HousePricePredictor(selected_model_path)
        logger.info("API initialized with model path %s", selected_model_path)
    except Exception as exc:
        logger.error("API startup failed while loading model: %s", exc)
        raise

    @app.get("/")
    def index():
        """Serve the valuation form, or a JSON service card for API clients."""
        logger.info("Root endpoint called")
        wants_json = request.headers.get(
            "Accept"
        ) == "application/json" or request.args.get("json")
        if wants_json:
            return (
                jsonify(
                    name="House Price Prediction API",
                    status="ok",
                    endpoints={"health": "GET /health", "predict": "POST /predict"},
                    message=(
                        "Service is running. Use GET /health for status or "
                        "POST /predict for inference."
                    ),
                ),
                200,
            )

        cities, statezips = _load_location_options()
        return render_template_string(
            _load_template(), cities=cities, statezips=statezips
        )

    @app.get("/health")
    def health():
        """Liveness probe."""
        logger.info("Health endpoint called")
        return jsonify(status="ok", model_loaded=True), 200

    @app.post("/predict")
    def predict():
        """Predict a single house price from a JSON payload."""
        payload = request.get_json(silent=True)
        if payload is None:
            logger.warning("Invalid request: body is not valid JSON")
            return jsonify(error="Request body must be valid JSON."), 400
        try:
            predicted_price = predictor.predict_one(payload)
            return (
                jsonify(predicted_price=round(predicted_price, 2), currency="USD"),
                200,
            )
        except PredictionError as exc:
            logger.warning("Prediction request rejected: %s", exc)
            return jsonify(error=str(exc)), 400
        except Exception as exc:  # noqa: BLE001 - never leak internals to a client
            logger.error("Unexpected API prediction error: %s", exc)
            return jsonify(error="Internal prediction error."), 500

    return app


if __name__ == "__main__":
    application = create_app()
    logger.info("Starting House Price Prediction API on http://127.0.0.1:5000")
    application.run(host="127.0.0.1", port=5000, debug=False)
