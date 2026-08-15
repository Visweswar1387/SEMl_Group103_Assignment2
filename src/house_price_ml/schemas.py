"""Pydantic request/response schemas for the FastAPI inference service.

Keeping the schemas in their own module means the contract of the API is
readable in one place, and the same models can be imported by tests without
starting a web server.

The numeric bounds below are not cosmetic. They are the first line of defence
described in Objective 2 Point 9: a request carrying 900 bedrooms or a negative
living area is rejected by the schema layer before it ever reaches the model,
so the service cannot be probed with absurd inputs to map its decision surface.
"""

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator


class HouseFeatures(BaseModel):
    """One house described by the raw fields a client is expected to send.

    Bounds were chosen from the observed range of the training data with a
    generous margin, so genuine records are never rejected while obviously
    malformed or hostile payloads are.
    """

    bedrooms: float = Field(..., ge=0, le=20, description="Number of bedrooms")
    bathrooms: float = Field(..., ge=0, le=20, description="Number of bathrooms")
    sqft_living: int = Field(..., gt=0, le=50_000, description="Living area (sq ft)")
    sqft_lot: int = Field(..., gt=0, le=2_000_000, description="Lot area (sq ft)")
    floors: float = Field(..., ge=1, le=10, description="Number of floors")
    waterfront: int = Field(..., ge=0, le=1, description="1 if waterfront, else 0")
    view: int = Field(..., ge=0, le=4, description="View quality rating 0-4")
    condition: int = Field(..., ge=1, le=5, description="Condition rating 1-5")
    sqft_above: int = Field(..., ge=0, le=50_000, description="Area above ground")
    sqft_basement: int = Field(..., ge=0, le=20_000, description="Basement area")
    yr_built: int = Field(..., ge=1850, le=2025, description="Year the house was built")
    yr_renovated: int = Field(
        ..., ge=0, le=2025, description="Year renovated, or 0 if never"
    )
    city: str = Field(..., min_length=1, max_length=80, description="City name")
    statezip: str = Field(..., min_length=2, max_length=20, description="State and ZIP")

    @field_validator("city", "statezip")
    @classmethod
    def strip_and_reject_blank(cls, value: str) -> str:
        """Trim whitespace and refuse strings that are only whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned

    @field_validator("yr_renovated")
    @classmethod
    def renovation_not_before_build(cls, value: int, info) -> int:
        """A renovation cannot predate construction (0 means 'never renovated')."""
        built = info.data.get("yr_built")
        if value and built and value < built:
            raise ValueError(
                f"yr_renovated ({value}) is earlier than yr_built ({built})"
            )
        return value

    model_config = {
        "json_schema_extra": {
            "example": {
                "bedrooms": 3,
                "bathrooms": 2.0,
                "sqft_living": 1930,
                "sqft_lot": 11947,
                "floors": 1.0,
                "waterfront": 0,
                "view": 0,
                "condition": 4,
                "sqft_above": 1930,
                "sqft_basement": 0,
                "yr_built": 1966,
                "yr_renovated": 0,
                "city": "Kent",
                "statezip": "WA 98042",
            }
        }
    }


class BatchRequest(BaseModel):
    """A batch of houses. Capped so a single call cannot exhaust the worker."""

    houses: List[HouseFeatures] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    """Single prediction returned to the client."""

    predicted_price: float = Field(..., description="Predicted sale price")
    currency: Literal["USD"] = "USD"
    model_version: str = Field(..., description="Version tag of the served model")


class BatchPredictionResponse(BaseModel):
    """Batch prediction result."""

    predictions: List[float]
    count: int
    currency: Literal["USD"] = "USD"
    model_version: str


class HealthResponse(BaseModel):
    """Liveness / readiness payload."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str


class ErrorResponse(BaseModel):
    """Uniform error envelope so clients only ever parse one error shape."""

    detail: str

