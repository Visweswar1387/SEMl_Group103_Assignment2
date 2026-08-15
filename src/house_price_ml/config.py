"""Central configuration for the house price ML system."""

from pathlib import Path

REFERENCE_YEAR = 2015
TARGET = "price"
RAW_INPUT_COLUMNS = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "city",
    "statezip",
]
NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "house_age",
    "total_area",
    "renovated",
]
CATEGORICAL_FEATURES = ["city", "statezip"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_TRAINING_COLUMNS = RAW_INPUT_COLUMNS + [TARGET]
DEFAULT_DATA_PATH = Path("data/data.csv")
DEFAULT_MODEL_PATH = Path("models/house_price_pipeline.pkl")
DEFAULT_LOG_PATH = Path("logs/house_price_ml.log")
