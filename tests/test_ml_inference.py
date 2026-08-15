"""Model-inference tests - Objective 2, Point 7(b).

Four families, each answering a different question about the served model:

    shape        does it return one number per row, in the right container?
    range        are the numbers physically plausible?
    directional  does it respond to a change the way domain knowledge says?
    invariance   does it *ignore* changes that should not matter?

Directional and invariance tests are the ones that catch a model which is
accurate on average but has learned something nonsensical, and they need no
labels - which makes them usable as monitoring checks in production too.
"""

import numpy as np
import pandas as pd
import pytest

from house_price_ml.config import ALL_FEATURES
from house_price_ml.features import FeatureEngineer


def _predict(model, payloads):
    """Run raw payload dicts through feature engineering and the model."""
    frame = FeatureEngineer().transform(pd.DataFrame(payloads))
    return model.predict(frame[ALL_FEATURES])


class TestOutputShape:
    def test_single_row_returns_one_prediction(self, trained_model, sample_payload):
        assert _predict(trained_model, [sample_payload]).shape == (1,)

    @pytest.mark.parametrize("n_rows", [1, 5, 25])
    def test_batch_length_matches_input_length(
        self, trained_model, sample_payload, n_rows
    ):
        assert _predict(trained_model, [sample_payload] * n_rows).shape == (n_rows,)

    def test_predictions_are_finite_floats(self, trained_model, sample_payload):
        preds = _predict(trained_model, [sample_payload] * 5)
        assert np.issubdtype(preds.dtype, np.floating)
        assert np.isfinite(preds).all()


class TestOutputRange:
    def test_predicted_price_is_positive(self, trained_model, sample_payload):
        assert _predict(trained_model, [sample_payload])[0] > 0

    def test_predicted_price_is_plausible(self, trained_model, sample_payload):
        """An ordinary 3-bed house should not be valued at 50 dollars or at
        50 million. The band is wide on purpose - this is a smoke check for
        catastrophic failure, not an accuracy assertion."""
        price = _predict(trained_model, [sample_payload])[0]
        assert 50_000 < price < 5_000_000

    def test_whole_test_sample_stays_in_range(self, trained_model, engineered_df):
        sample = engineered_df.sample(n=200, random_state=3)
        preds = trained_model.predict(sample[ALL_FEATURES])
        assert (preds > 0).all()
        assert (preds < 10_000_000).all()


class TestDirectionalBehaviour:
    """Domain knowledge encoded as tests. A random forest is not monotone by
    construction, so each check is made across many houses and asserted on the
    average and the majority direction rather than on a single pair - that keeps
    it meaningful without being flaky."""

    def test_more_living_space_raises_the_prediction(
        self, trained_model, engineered_df
    ):
        sample = engineered_df.sample(n=120, random_state=11).copy()
        base = trained_model.predict(sample[ALL_FEATURES])

        bigger = sample.copy()
        bigger["sqft_living"] = bigger["sqft_living"] + 1200
        bigger["total_area"] = bigger["sqft_living"] + bigger["sqft_basement"]
        raised = trained_model.predict(bigger[ALL_FEATURES])

        assert raised.mean() > base.mean(), "Extra living space lowered the mean price"
        assert (
            raised >= base
        ).mean() > 0.70, (
            "Extra living space raised the price for fewer than 70% of houses"
        )

    def test_newer_houses_are_not_valued_below_identical_older_ones(
        self, trained_model, engineered_df
    ):
        sample = engineered_df.sample(n=120, random_state=13).copy()
        base = trained_model.predict(sample[ALL_FEATURES])

        newer = sample.copy()
        newer["yr_built"] = newer["yr_built"] + 25
        newer["house_age"] = newer["house_age"] - 25
        updated = trained_model.predict(newer[ALL_FEATURES])

        assert updated.mean() >= base.mean() * 0.95

    def test_worse_condition_does_not_raise_the_mean_price(
        self, trained_model, engineered_df
    ):
        sample = (
            engineered_df[engineered_df["condition"] >= 4]
            .sample(n=100, random_state=17)
            .copy()
        )
        base = trained_model.predict(sample[ALL_FEATURES])

        worse = sample.copy()
        worse["condition"] = 1
        degraded = trained_model.predict(worse[ALL_FEATURES])

        assert degraded.mean() <= base.mean() * 1.05


class TestInvariance:
    """Things the model must ignore."""

    def test_prediction_is_deterministic(self, trained_model, sample_payload):
        first = _predict(trained_model, [sample_payload])[0]
        second = _predict(trained_model, [sample_payload])[0]
        assert first == pytest.approx(second)

    def test_column_order_does_not_change_the_prediction(
        self, trained_model, sample_payload
    ):
        """Callers should not have to care about key order in their JSON."""
        reversed_payload = dict(reversed(list(sample_payload.items())))
        assert _predict(trained_model, [sample_payload])[0] == pytest.approx(
            _predict(trained_model, [reversed_payload])[0]
        )

    def test_row_order_does_not_change_individual_predictions(
        self, trained_model, engineered_df
    ):
        sample = engineered_df.sample(n=30, random_state=5)
        straight = trained_model.predict(sample[ALL_FEATURES])
        shuffled_index = sample.index[::-1]
        reversed_preds = trained_model.predict(sample.loc[shuffled_index, ALL_FEATURES])
        np.testing.assert_allclose(straight, reversed_preds[::-1])

    def test_batch_matches_one_by_one(self, trained_model, engineered_df):
        """Batching is an optimisation and must not alter results."""
        sample = engineered_df.sample(n=12, random_state=19)
        batch = trained_model.predict(sample[ALL_FEATURES])
        singles = np.array(
            [
                trained_model.predict(sample.iloc[[i]][ALL_FEATURES])[0]
                for i in range(12)
            ]
        )
        np.testing.assert_allclose(batch, singles)
