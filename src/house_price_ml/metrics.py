"""Model and data quality metrics."""

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from house_price_ml.config import RAW_INPUT_COLUMNS, TARGET
from house_price_ml.logging_config import get_logger

logger = get_logger(__name__)

# Physically plausible bands, used by the range check. Deliberately wide: the
# aim is to catch corruption (negative area, year 9999), not to second-guess
# genuine but unusual houses.
PLAUSIBLE_RANGES = {
    "bedrooms": (0, 20),
    "bathrooms": (0, 20),
    "sqft_living": (1, 50_000),
    "sqft_lot": (1, 2_000_000),
    "floors": (1, 10),
    "waterfront": (0, 1),
    "view": (0, 4),
    "condition": (1, 5),
    "sqft_above": (0, 50_000),
    "sqft_basement": (0, 20_000),
    "yr_built": (1850, 2025),
    "yr_renovated": (0, 2025),
}


# --------------------------------------------------------------------------- #
# Model quality
# --------------------------------------------------------------------------- #
def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> Dict:
    """Return the four headline regression metrics.

    Why four rather than one:
        r2   - share of variance explained; comparable across datasets.
        mae  - average error in dollars; the number a business user understands.
        rmse - penalises large misses, so it moves when the tail gets worse.
        mape - relative error, which stops cheap houses being drowned out by
               expensive ones in the average.
    """
    y_true = np.asarray(list(y_true), dtype=float)
    y_pred = np.asarray(list(y_pred), dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )
    if y_true.size == 0:
        raise ValueError("Cannot compute metrics on an empty array")

    # Exclude zero targets from MAPE.
    safe = y_true != 0
    mape = float(
        np.mean(np.abs((y_true[safe] - y_pred[safe]) / y_true[safe])) * 100
        if safe.any()
        else np.nan
    )

    results = {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_percent": mape,
        "n_samples": int(y_true.size),
    }
    logger.info(
        "Model quality: r2=%.4f mae=%.0f rmse=%.0f mape=%.2f%%",
        results["r2"],
        results["mae"],
        results["rmse"],
        results["mape_percent"],
    )
    return results


def calibration_by_decile(
    y_true: Iterable[float], y_pred: Iterable[float], n_bins: int = 10
) -> pd.DataFrame:
    """Compare mean predicted and actual values by predicted decile."""
    frame = pd.DataFrame(
        {
            "actual": np.asarray(list(y_true), dtype=float),
            "predicted": np.asarray(list(y_pred), dtype=float),
        }
    )
    # Drop duplicate bin edges when predictions tie.
    frame["bucket"] = pd.qcut(
        frame["predicted"], q=n_bins, labels=False, duplicates="drop"
    )

    summary = (
        frame.groupby("bucket", observed=True)
        .agg(
            n=("actual", "size"),
            mean_predicted=("predicted", "mean"),
            mean_actual=("actual", "mean"),
        )
        .reset_index()
    )
    summary["bias"] = summary["mean_predicted"] - summary["mean_actual"]
    summary["bias_percent"] = 100 * summary["bias"] / summary["mean_actual"]
    return summary


# --------------------------------------------------------------------------- #
# Data quality
# --------------------------------------------------------------------------- #
def schema_report(df: pd.DataFrame, required: Optional[Iterable[str]] = None) -> Dict:
    """Check that every required column is present and numerically typed.

    Returns a dict rather than raising, because this is a monitoring function:
    the caller decides whether a given failure should block a batch or just
    raise an alert.
    """
    required = list(required or RAW_INPUT_COLUMNS)
    present = [c for c in required if c in df.columns]
    missing = [c for c in required if c not in df.columns]

    # Columns we expect to be numeric, restricted to those actually present.
    expected_numeric = [c for c in PLAUSIBLE_RANGES if c in df.columns]
    wrong_dtype = [
        c for c in expected_numeric if not pd.api.types.is_numeric_dtype(df[c])
    ]

    report = {
        "n_required": len(required),
        "n_present": len(present),
        "missing_columns": missing,
        "wrong_dtype_columns": wrong_dtype,
        "passed": not missing and not wrong_dtype,
    }
    if report["passed"]:
        logger.info("Schema check passed for %d required columns", len(required))
    else:
        logger.warning(
            "Schema check failed. Missing=%s wrong_dtype=%s", missing, wrong_dtype
        )
    return report


def data_quality_report(df: pd.DataFrame) -> Dict:
    """Run the full data-quality suite over a dataframe.

    Combines the schema check with missing-value, duplicate and range scans so a
    single call gives the whole picture for one batch.
    """
    schema = schema_report(df)

    null_counts = df.isna().sum()
    columns_with_nulls = {
        col: int(count) for col, count in null_counts.items() if count > 0
    }
    total_cells = int(df.shape[0] * df.shape[1]) or 1

    duplicate_rows = int(df.duplicated().sum())

    # Range violations: values outside the physically plausible band.
    range_violations = {}
    for column, (low, high) in PLAUSIBLE_RANGES.items():
        if column not in df.columns:
            continue
        if not pd.api.types.is_numeric_dtype(df[column]):
            continue
        offending = int(((df[column] < low) | (df[column] > high)).sum())
        if offending:
            range_violations[column] = offending

    report = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "schema": schema,
        "columns_with_nulls": columns_with_nulls,
        "missing_cell_rate_percent": float(100 * int(null_counts.sum()) / total_cells),
        "duplicate_rows": duplicate_rows,
        "duplicate_rate_percent": float(100 * duplicate_rows / max(df.shape[0], 1)),
        "range_violations": range_violations,
    }
    report["passed"] = (
        schema["passed"]
        and not columns_with_nulls
        and not range_violations
        and duplicate_rows == 0
    )

    if report["passed"]:
        logger.info("Data quality check passed on %d rows", report["n_rows"])
    else:
        logger.warning(
            "Data quality issues: nulls=%s duplicates=%d range=%s",
            columns_with_nulls,
            duplicate_rows,
            range_violations,
        )
    return report


def target_summary(df: pd.DataFrame, target: str = TARGET) -> Dict:
    """Small helper describing the label column, used in the notebook write-up."""
    if target not in df.columns:
        raise KeyError(f"Target column '{target}' not present")
    series = df[target].astype(float)
    return {
        "count": int(series.size),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "min": float(series.min()),
        "max": float(series.max()),
        "non_positive": int((series <= 0).sum()),
    }
