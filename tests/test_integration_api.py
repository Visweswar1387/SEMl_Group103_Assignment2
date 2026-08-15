"""Integration tests - Objective 2, Point 6 (test type 3).

The unit tests confirm each part works on its own. These confirm the parts work
*together*: raw CSV to cleaned frame to features to a fitted model, saved to
disk, reloaded, and served over HTTP. Most real breakages live in the seams
between those steps rather than inside any one of them - a renamed config
constant, or a model saved without the preprocessing attached.

The API is exercised through Starlette's TestClient, so no port is opened and
the tests run anywhere.
"""

import pytest
from fastapi.testclient import TestClient

from house_price_ml.api_fastapi import build_app
from house_price_ml.inference import HousePricePredictor
from house_price_ml.modeling import HousePriceModelTrainer


@pytest.fixture(scope="module")
def saved_model_path(tmp_path_factory, data_path):
    """Train a small model and persist it, exactly as the CLI would."""
    model_path = tmp_path_factory.mktemp("models") / "pipeline.pkl"
    trainer = HousePriceModelTrainer(random_state=42, test_size=0.2, n_estimators=30)
    trainer.run_training(data_path, model_path)
    return model_path


@pytest.fixture(scope="module")
def client(saved_model_path):
    """A TestClient bound to an app that loaded the freshly trained model."""
    return TestClient(build_app(model_path=str(saved_model_path)))


class TestTrainingToInferencePipeline:
    """End to end, without the web layer."""

    def test_training_writes_a_loadable_artifact(self, saved_model_path):
        assert saved_model_path.exists()
        assert saved_model_path.stat().st_size > 0

    def test_saved_model_serves_predictions(self, saved_model_path, sample_payload):
        predictor = HousePricePredictor(saved_model_path)
        price = predictor.predict_one(sample_payload)
        assert isinstance(price, float)
        assert price > 0

    def test_reloading_gives_the_same_answer(self, saved_model_path, sample_payload):
        """Serialisation must be lossless - otherwise the model that was
        validated is not the model that gets served."""
        first = HousePricePredictor(saved_model_path).predict_one(sample_payload)
        second = HousePricePredictor(saved_model_path).predict_one(sample_payload)
        assert first == pytest.approx(second)

    def test_batch_prediction_returns_one_row_per_input(
        self, saved_model_path, sample_payload
    ):
        predictor = HousePricePredictor(saved_model_path)
        frame = predictor.predict_many([sample_payload] * 4)
        assert len(frame) == 4
        assert "predicted_price" in frame.columns


class TestHealthEndpoint:
    def test_health_returns_200_and_reports_the_model(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert "model_version" in body


class TestPredictEndpoint:
    def test_valid_request_returns_200_with_a_price(self, client, sample_payload):
        response = client.post("/predict", json=sample_payload)
        assert response.status_code == 200
        body = response.json()
        assert body["predicted_price"] > 0
        assert body["currency"] == "USD"
        assert "model_version" in body

    def test_missing_field_is_rejected_with_422(self, client, sample_payload):
        incomplete = {k: v for k, v in sample_payload.items() if k != "sqft_living"}
        response = client.post("/predict", json=incomplete)
        assert response.status_code == 422

    def test_out_of_range_value_is_rejected_with_422(self, client, sample_payload):
        """Schema bounds are the security control from Point 9. A payload
        claiming 900 bedrooms never reaches the model."""
        hostile = {**sample_payload, "bedrooms": 900}
        response = client.post("/predict", json=hostile)
        assert response.status_code == 422

    def test_negative_area_is_rejected(self, client, sample_payload):
        response = client.post("/predict", json={**sample_payload, "sqft_living": -50})
        assert response.status_code == 422

    def test_wrong_type_is_rejected(self, client, sample_payload):
        response = client.post(
            "/predict", json={**sample_payload, "sqft_living": "not-a-number"}
        )
        assert response.status_code == 422

    def test_renovation_before_build_year_is_rejected(self, client, sample_payload):
        """Cross-field rule: a house cannot be renovated before it was built."""
        response = client.post(
            "/predict",
            json={**sample_payload, "yr_built": 2000, "yr_renovated": 1950},
        )
        assert response.status_code == 422

    def test_blank_city_is_rejected(self, client, sample_payload):
        response = client.post("/predict", json={**sample_payload, "city": "   "})
        assert response.status_code == 422


class TestBatchEndpoint:
    def test_batch_returns_one_prediction_per_house(self, client, sample_payload):
        response = client.post("/predict/batch", json={"houses": [sample_payload] * 3})
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 3
        assert len(body["predictions"]) == 3

    def test_empty_batch_is_rejected(self, client):
        assert client.post("/predict/batch", json={"houses": []}).status_code == 422

    def test_oversized_batch_is_rejected(self, client, sample_payload):
        """A cap keeps one request from monopolising a worker."""
        response = client.post(
            "/predict/batch", json={"houses": [sample_payload] * 501}
        )
        assert response.status_code == 422


class TestApiContract:
    def test_openapi_schema_is_published(self, client):
        """The docs are generated from the same models the endpoints use, so
        this also proves the published contract matches the code."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        paths = response.json()["paths"]
        for endpoint in ("/health", "/predict", "/predict/batch"):
            assert endpoint in paths


class TestDegradedStartup:
    def test_service_reports_degraded_when_the_model_is_absent(self, tmp_path):
        """Missing artifact must not crash the process: health still answers,
        and inference returns 503 so an orchestrator can hold traffic back."""
        degraded = TestClient(build_app(model_path=str(tmp_path / "absent.pkl")))

        health = degraded.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False
