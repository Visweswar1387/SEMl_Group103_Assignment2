"""Shared pytest fixtures.

Anything expensive (loading the CSV, fitting a model) is created once per test
session and reused, so the suite stays quick enough to run on every commit.
"""

from pathlib import Path

import pandas as pd
import pytest

from house_price_ml.data_ingestion import DataIngestion
from house_price_ml.features import FeatureEngineer
from house_price_ml.modeling import HousePriceModelTrainer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "data.csv"


@pytest.fixture(scope="session")
def data_path() -> Path:
    """Location of the raw dataset."""
    if not DATA_PATH.exists():
        pytest.skip(f"Dataset not found at {DATA_PATH}")
    return DATA_PATH


@pytest.fixture(scope="session")
def raw_df(data_path: Path) -> pd.DataFrame:
    """The dataset exactly as it sits on disk, before any cleaning."""
    return pd.read_csv(data_path)


@pytest.fixture(scope="session")
def clean_df(data_path: Path) -> pd.DataFrame:
    """Dataset after ingestion rules (non-positive prices and outliers removed)."""
    return DataIngestion(data_path, drop_outliers=True).load_and_clean()


@pytest.fixture(scope="session")
def engineered_df(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Cleaned dataset with the derived features attached."""
    return FeatureEngineer().transform(clean_df)


@pytest.fixture(scope="session")
def trained_model(engineered_df: pd.DataFrame):
    """A model fitted on a subset, kept small so the suite stays fast."""
    trainer = HousePriceModelTrainer(random_state=42, test_size=0.2, n_estimators=40)
    subset = engineered_df.sample(n=900, random_state=42)
    X_train, _, y_train, _ = trainer.split_data(subset)
    return trainer.train(X_train, y_train)


@pytest.fixture
def sample_payload() -> dict:
    """One valid raw request body, matching RAW_INPUT_COLUMNS."""
    return {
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
