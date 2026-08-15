"""Reusable model training and evaluation module."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from house_price_ml.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    NUMERIC_FEATURES,
    TARGET,
)
from house_price_ml.data_ingestion import DataIngestion
from house_price_ml.exceptions import ModelTrainingError
from house_price_ml.features import FeatureEngineer
from house_price_ml.logging_config import get_logger

logger = get_logger(__name__)


@dataclass
class HousePriceModelTrainer:
    """Build, train, evaluate, and persist the house-price model pipeline."""

    random_state: int = 42
    test_size: float = 0.2
    n_estimators: int = 300

    def build_pipeline(self) -> TransformedTargetRegressor:
        logger.info("Building production model pipeline")
        try:
            try:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", "passthrough", NUMERIC_FEATURES),
                    ("cat", encoder, CATEGORICAL_FEATURES),
                ]
            )
            regressor = Pipeline(
                steps=[
                    ("preprocess", preprocessor),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=self.n_estimators,
                            random_state=self.random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            return TransformedTargetRegressor(
                regressor=regressor, func=np.log1p, inverse_func=np.expm1
            )
        except Exception as exc:
            logger.error("Model pipeline construction failed: %s", exc)
            raise ModelTrainingError(f"Could not build model pipeline: {exc}") from exc

    def split_data(
        self, data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        missing = [col for col in ALL_FEATURES + [TARGET] if col not in data.columns]
        if missing:
            logger.error(
                "Training data missing required engineered columns: %s", missing
            )
            raise ModelTrainingError(f"Training data missing columns: {missing}")
        X = data[ALL_FEATURES]
        y = data[TARGET]
        logger.info(
            "Splitting data with test_size=%s, random_state=%s",
            self.test_size,
            self.random_state,
        )
        return train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )

    def train(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> TransformedTargetRegressor:
        try:
            model = self.build_pipeline()
            logger.info(
                "Training model on %d rows and %d features",
                X_train.shape[0],
                X_train.shape[1],
            )
            model.fit(X_train, y_train)
            logger.info("Model training completed successfully")
            return model
        except Exception as exc:
            logger.error("Model training failed: %s", exc)
            raise ModelTrainingError(f"Model training failed: {exc}") from exc

    def evaluate(
        self, model: TransformedTargetRegressor, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, float]:
        try:
            predictions = model.predict(X_test)
            metrics = {
                "r2": float(r2_score(y_test, predictions)),
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            }
            logger.info("Model metrics: %s", metrics)
            return metrics
        except Exception as exc:
            logger.error("Model evaluation failed: %s", exc)
            raise ModelTrainingError(f"Model evaluation failed: {exc}") from exc

    def save_model(self, model: TransformedTargetRegressor, model_path: Path) -> None:
        try:
            model_path = Path(model_path)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_path)
            logger.info("Saved model pipeline to %s", model_path)
        except Exception as exc:
            logger.error("Model saving failed: %s", exc)
            raise ModelTrainingError(f"Model saving failed: {exc}") from exc

    def run_training(self, data_path: Path, model_path: Path) -> Dict[str, float]:
        logger.info("Starting end-to-end model training workflow")
        data = DataIngestion(Path(data_path)).load_and_clean()
        engineered = FeatureEngineer().transform(data)
        X_train, X_test, y_train, y_test = self.split_data(engineered)
        model = self.train(X_train, y_train)
        metrics = self.evaluate(model, X_test, y_test)
        self.save_model(model, Path(model_path))
        logger.info("Training workflow completed")
        return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train house price prediction model")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()
    print(
        HousePriceModelTrainer().run_training(
            Path(args.data_path), Path(args.model_path)
        )
    )


if __name__ == "__main__":
    main()
