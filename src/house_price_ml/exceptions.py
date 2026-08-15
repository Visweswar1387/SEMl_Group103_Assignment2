"""Custom exceptions for the production-style ML package."""


class HousePriceMLError(Exception):
    """Base exception for the house price ML system."""


class DataValidationError(HousePriceMLError):
    """Raised when input data fails validation checks."""


class FeatureEngineeringError(HousePriceMLError):
    """Raised when feature engineering cannot be completed."""


class ModelTrainingError(HousePriceMLError):
    """Raised when model training or evaluation fails."""


class PredictionError(HousePriceMLError):
    """Raised when prediction fails."""
