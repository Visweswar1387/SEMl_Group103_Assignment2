"""Data validation tests - Objective 2, Point 6 (test type 2).

These assert properties of the *dataset* rather than of the code. They are the
tests that fail when someone swaps in a new extract with a renamed column or a
batch of corrupt rows, which is a far more common production incident than a
genuine code regression.
"""

import pandas as pd
import pytest

from house_price_ml.config import RAW_INPUT_COLUMNS, TARGET
from house_price_ml.data_ingestion import DataIngestion
from house_price_ml.data_ingestion import DataValidationError
from house_price_ml.metrics import data_quality_report, schema_report


class TestRawDatasetSchema:
    def test_every_required_column_is_present(self, raw_df: pd.DataFrame):
        missing = [c for c in RAW_INPUT_COLUMNS + [TARGET] if c not in raw_df.columns]
        assert missing == [], f"Dataset is missing columns: {missing}"

    def test_dataset_is_not_empty(self, raw_df: pd.DataFrame):
        assert len(raw_df) > 0

    def test_numeric_columns_are_numeric(self, raw_df: pd.DataFrame):
        for column in ["sqft_living", "sqft_lot", "yr_built", TARGET]:
            assert pd.api.types.is_numeric_dtype(raw_df[column])

    def test_schema_report_passes_on_the_shipped_dataset(self, raw_df: pd.DataFrame):
        assert schema_report(raw_df)["passed"] is True


class TestCleaningRules:
    """The ingestion layer promises two things: no non-positive prices, and no
    extreme outliers. Both are asserted directly."""

    def test_no_non_positive_prices_survive_cleaning(self, clean_df: pd.DataFrame):
        assert (clean_df[TARGET] > 0).all()

    def test_cleaning_removes_rows(self, raw_df, clean_df):
        assert len(clean_df) < len(raw_df)

    def test_outlier_cap_is_applied(self, clean_df: pd.DataFrame):
        """With drop_outliers=True nothing above the 99th percentile cap should
        remain, so the maximum must sit below the raw maximum."""
        assert clean_df[TARGET].max() < 3_000_000

    def test_no_nulls_in_required_columns_after_cleaning(self, clean_df: pd.DataFrame):
        assert clean_df[RAW_INPUT_COLUMNS].isna().sum().sum() == 0


class TestSchemaViolationsAreCaught:
    """A malformed file must be rejected loudly, not silently half-processed."""

    def test_missing_column_raises(self, tmp_path, raw_df: pd.DataFrame):
        broken = raw_df.drop(columns=["sqft_living"])
        path = tmp_path / "broken.csv"
        broken.to_csv(path, index=False)

        with pytest.raises(DataValidationError):
            DataIngestion(path).load_and_clean()

    def test_missing_file_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            DataIngestion(tmp_path / "does_not_exist.csv").load_and_clean()


class TestDataQualityReport:
    def test_clean_data_reports_no_nulls(self, clean_df: pd.DataFrame):
        report = data_quality_report(clean_df)
        assert report["columns_with_nulls"] == {}
        assert report["missing_cell_rate_percent"] == pytest.approx(0.0)

    def test_report_flags_injected_nulls(self, clean_df: pd.DataFrame):
        corrupted = clean_df.copy()
        corrupted.loc[corrupted.index[:5], "sqft_living"] = None
        report = data_quality_report(corrupted)
        assert report["columns_with_nulls"].get("sqft_living") == 5
        assert report["passed"] is False

    def test_report_flags_impossible_values(self, clean_df: pd.DataFrame):
        corrupted = clean_df.copy()
        corrupted.loc[corrupted.index[0], "yr_built"] = 9999
        report = data_quality_report(corrupted)
        assert "yr_built" in report["range_violations"]
        assert report["passed"] is False

    def test_report_flags_duplicates(self, clean_df: pd.DataFrame):
        duplicated = pd.concat([clean_df.head(20), clean_df.head(20)])
        report = data_quality_report(duplicated)
        assert report["duplicate_rows"] == 20
        assert report["passed"] is False
