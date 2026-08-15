"""Feature engineering module reused by training and inference."""

import pandas as pd

from house_price_ml.config import RAW_INPUT_COLUMNS, REFERENCE_YEAR
from house_price_ml.exceptions import FeatureEngineeringError
from house_price_ml.logging_config import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Create derived features consumed by the model pipeline."""

    required_raw_columns = RAW_INPUT_COLUMNS

    def validate_input_columns(self, df: pd.DataFrame) -> None:
        missing_cols = [
            col for col in self.required_raw_columns if col not in df.columns
        ]
        if missing_cols:
            logger.error(
                "Feature engineering failed. Missing raw columns: %s", missing_cols
            )
            raise FeatureEngineeringError(f"Missing raw input columns: {missing_cols}")
        logger.info(
            "Feature input validation passed for %d columns",
            len(self.required_raw_columns),
        )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            self.validate_input_columns(df)
            transformed = df.copy()
            logger.info("Starting feature engineering for shape %s", transformed.shape)
            transformed["house_age"] = REFERENCE_YEAR - transformed["yr_built"]
            transformed["total_area"] = (
                transformed["sqft_living"] + transformed["sqft_basement"]
            )
            transformed["renovated"] = (transformed["yr_renovated"] > 0).astype(int)
            logger.info(
                "Feature engineering completed. Added house_age, total_area, renovated"
            )
            return transformed
        except FeatureEngineeringError:
            raise
        except Exception as exc:
            logger.error("Unexpected feature engineering error: %s", exc)
            raise FeatureEngineeringError(f"Feature engineering failed: {exc}") from exc
