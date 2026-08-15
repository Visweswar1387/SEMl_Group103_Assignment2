"""Unit tests - Objective 2, Point 6 (test type 1).

Each test here exercises one function or class in isolation, with inputs we
construct by hand so the expected answer can be worked out on paper. Nothing in
this file touches the dataset or a trained model.
"""

import pandas as pd
import pytest

from house_price_ml.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_INPUT_COLUMNS,
    REFERENCE_YEAR,
)
from house_price_ml.features import FeatureEngineeringError
from house_price_ml.features import FeatureEngineer


def _row(**overrides) -> dict:
    """Build a single valid raw row, letting a test override any field."""
    row = {
        "bedrooms": 3,
        "bathrooms": 2.0,
        "sqft_living": 2000,
        "sqft_lot": 8000,
        "floors": 1.0,
        "waterfront": 0,
        "view": 0,
        "condition": 4,
        "sqft_above": 1500,
        "sqft_basement": 500,
        "yr_built": 1990,
        "yr_renovated": 0,
        "city": "Seattle",
        "statezip": "WA 98115",
    }
    row.update(overrides)
    return row


class TestFeatureEngineer:
    """The derived columns are the part of the pipeline we hand-wrote, so they
    are the part most likely to be wrong."""

    def test_house_age_is_reference_year_minus_build_year(self):
        df = pd.DataFrame([_row(yr_built=1990)])
        out = FeatureEngineer().transform(df)
        assert out.loc[0, "house_age"] == REFERENCE_YEAR - 1990

    def test_total_area_adds_living_and_basement(self):
        df = pd.DataFrame([_row(sqft_living=2000, sqft_basement=500)])
        out = FeatureEngineer().transform(df)
        assert out.loc[0, "total_area"] == 2500

    @pytest.mark.parametrize("yr_renovated,expected", [(0, 0), (1995, 1), (2010, 1)])
    def test_renovated_flag_is_binary(self, yr_renovated, expected):
        df = pd.DataFrame([_row(yr_renovated=yr_renovated)])
        out = FeatureEngineer().transform(df)
        assert out.loc[0, "renovated"] == expected

    def test_original_columns_are_preserved(self):
        df = pd.DataFrame([_row()])
        out = FeatureEngineer().transform(df)
        for column in RAW_INPUT_COLUMNS:
            assert column in out.columns

    def test_input_frame_is_not_mutated(self):
        """transform() must copy - a silent in-place edit would corrupt the
        caller's dataframe and is the kind of bug that only shows up later."""
        df = pd.DataFrame([_row()])
        before = df.copy(deep=True)
        FeatureEngineer().transform(df)
        pd.testing.assert_frame_equal(df, before)

    def test_missing_columns_raise_feature_engineering_error(self):
        df = pd.DataFrame({"bedrooms": [3]})
        with pytest.raises(FeatureEngineeringError) as exc:
            FeatureEngineer().transform(df)
        assert "Missing raw input columns" in str(exc.value)

    def test_error_message_names_every_missing_column(self):
        df = pd.DataFrame([{"bedrooms": 3, "bathrooms": 2.0}])
        with pytest.raises(FeatureEngineeringError) as exc:
            FeatureEngineer().transform(df)
        assert "sqft_living" in str(exc.value)
        assert "statezip" in str(exc.value)


class TestConfigConsistency:
    """Config drift is a real failure mode: if the feature lists and the raw
    input list disagree, training and serving quietly diverge."""

    def test_all_features_is_numeric_plus_categorical(self):
        assert ALL_FEATURES == NUMERIC_FEATURES + CATEGORICAL_FEATURES

    def test_no_duplicate_feature_names(self):
        assert len(ALL_FEATURES) == len(set(ALL_FEATURES))

    def test_derived_features_are_not_requested_from_the_client(self):
        """house_age, total_area and renovated are computed server-side, so a
        client must never be asked to supply them."""
        for derived in ("house_age", "total_area", "renovated"):
            assert derived in NUMERIC_FEATURES
            assert derived not in RAW_INPUT_COLUMNS
