"""Data ingestion and validation module.

Point 1: separates data loading/cleaning from notebook experimentation.
Point 3: includes INFO, WARNING, and ERROR logs plus explicit exceptions.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from house_price_ml.config import REQUIRED_TRAINING_COLUMNS, TARGET
from house_price_ml.exceptions import DataValidationError
from house_price_ml.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class DataIngestion:
    """Load, validate, and clean the house-price training dataset."""

    data_path: Path
    drop_outliers: bool = True
    outlier_quantile: float = 0.99

    def load(self) -> pd.DataFrame:
        data_path = Path(self.data_path)
        logger.info("Loading dataset from %s", data_path)
        if not data_path.exists():
            logger.error("Dataset file not found: %s", data_path)
            raise FileNotFoundError(f"Dataset file not found: {data_path}")
        try:
            df = pd.read_csv(data_path)
        except Exception as exc:
            logger.error("Failed to read dataset %s: %s", data_path, exc)
            raise DataValidationError(f"Could not read dataset: {exc}") from exc
        logger.info("Loaded dataset with shape %s", df.shape)
        return df

    def validate_schema(self, df: pd.DataFrame) -> None:
        missing_cols = [
            col for col in REQUIRED_TRAINING_COLUMNS if col not in df.columns
        ]
        if missing_cols:
            logger.error("Missing required training columns: %s", missing_cols)
            raise DataValidationError(f"Missing required columns: {missing_cols}")
        logger.info(
            "Schema validation passed with %d required columns",
            len(REQUIRED_TRAINING_COLUMNS),
        )

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        self.validate_schema(df)
        df_clean = df.copy()
        duplicate_count = int(df_clean.duplicated().sum())
        if duplicate_count > 0:
            logger.warning("Removing %d duplicate rows", duplicate_count)
        df_clean = df_clean.drop_duplicates()
        invalid_price_count = int((df_clean[TARGET] <= 0).sum())
        if invalid_price_count > 0:
            logger.warning(
                "Removing %d rows with non-positive prices", invalid_price_count
            )
        df_clean = df_clean[df_clean[TARGET] > 0].copy()
        if self.drop_outliers:
            price_cap = df_clean[TARGET].quantile(self.outlier_quantile)
            outlier_count = int((df_clean[TARGET] > price_cap).sum())
            if outlier_count > 0:
                logger.warning(
                    "Removing %d high-price outlier rows above cap %.2f",
                    outlier_count,
                    price_cap,
                )
            df_clean = df_clean[df_clean[TARGET] <= price_cap].copy()
        logger.info("Cleaned dataset shape: %s", df_clean.shape)
        return df_clean

    def load_and_clean(self) -> pd.DataFrame:
        return self.clean(self.load())
