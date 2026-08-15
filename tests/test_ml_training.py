"""Model-training tests - Objective 2, Point 7(a).

Ordinary unit tests check that code runs. These check that *learning happened*,
which is a different question. A training pipeline can execute end to end, save
an artifact and report a metric while having learned nothing at all - for
example if the target were accidentally shuffled. The tests below would catch
that; a smoke test would not.
"""

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score

from house_price_ml.config import ALL_FEATURES, TARGET
from house_price_ml.modeling import HousePriceModelTrainer


class TestOverfitSmallBatch:
    """The canonical sanity check for any supervised model: given a handful of
    rows and enough capacity, it must be able to memorise them. If it cannot,
    something upstream is broken - features not reaching the model, the target
    misaligned, the pipeline dropping columns - and no amount of tuning will
    help."""

    def test_model_can_memorise_a_tiny_sample(self, engineered_df):
        small = engineered_df.sample(n=60, random_state=0)
        X, y = small[ALL_FEATURES], small[TARGET]

        trainer = HousePriceModelTrainer(random_state=0, n_estimators=200)
        model = trainer.train(X, y)

        train_r2 = r2_score(y, model.predict(X))
        assert train_r2 > 0.90, (
            f"Model could not overfit 60 rows (train R2={train_r2:.3f}). "
            "This usually means features or the target are not wired correctly."
        )

    def test_predictions_track_targets_on_the_memorised_sample(self, engineered_df):
        small = engineered_df.sample(n=60, random_state=0)
        X, y = small[ALL_FEATURES], small[TARGET]
        model = HousePriceModelTrainer(random_state=0, n_estimators=200).train(X, y)

        correlation = np.corrcoef(y, model.predict(X))[0, 1]
        assert correlation > 0.95


class TestErrorDecreasesWithCapacity:
    """A random forest has no epoch-wise loss curve, so the analogue of
    'training loss decreases' is that error falls as we add trees and then
    plateaus. If error were flat or rising, the ensemble is not converging."""

    def test_training_error_falls_as_trees_are_added(self, engineered_df):
        sample = engineered_df.sample(n=700, random_state=1)
        X, y = sample[ALL_FEATURES], sample[TARGET]

        errors = []
        for n_trees in (1, 5, 40):
            model = HousePriceModelTrainer(random_state=1, n_estimators=n_trees).train(
                X, y
            )
            errors.append(float(np.mean(np.abs(y - model.predict(X)))))

        assert (
            errors[-1] < errors[0]
        ), f"Training MAE did not improve with more trees: {errors}"
        assert errors[1] <= errors[0]


class TestBeatsBaseline:
    """Explaining more variance than 'always predict the mean' is the lowest bar
    a regression model has to clear. Stating it as a test means a future change
    that silently breaks learning cannot pass CI."""

    def test_model_outperforms_mean_predictor(self, engineered_df):
        trainer = HousePriceModelTrainer(
            random_state=42, test_size=0.2, n_estimators=60
        )
        sample = engineered_df.sample(n=1500, random_state=42)
        X_train, X_test, y_train, y_test = trainer.split_data(sample)

        model = trainer.train(X_train, y_train)
        model_r2 = r2_score(y_test, model.predict(X_test))

        dummy = DummyRegressor(strategy="mean").fit(X_train[ALL_FEATURES], y_train)
        dummy_r2 = r2_score(y_test, dummy.predict(X_test[ALL_FEATURES]))

        assert model_r2 > dummy_r2 + 0.25, (
            f"Model R2 {model_r2:.3f} is not clearly better than the "
            f"mean baseline {dummy_r2:.3f}"
        )

    def test_held_out_r2_meets_the_agreed_threshold(self, engineered_df):
        """The team's release gate. Kept deliberately below the number we
        currently achieve so that normal run-to-run noise does not fail CI,
        while a genuine regression still does."""
        trainer = HousePriceModelTrainer(
            random_state=42, test_size=0.2, n_estimators=120
        )
        sample = engineered_df.sample(n=2500, random_state=42)
        X_train, X_test, y_train, y_test = trainer.split_data(sample)
        model = trainer.train(X_train, y_train)

        assert r2_score(y_test, model.predict(X_test)) > 0.55


class TestReproducibility:
    def test_same_seed_gives_identical_predictions(self, engineered_df):
        sample = engineered_df.sample(n=400, random_state=7)
        X, y = sample[ALL_FEATURES], sample[TARGET]

        first = HousePriceModelTrainer(random_state=7, n_estimators=30).train(X, y)
        second = HousePriceModelTrainer(random_state=7, n_estimators=30).train(X, y)

        np.testing.assert_allclose(first.predict(X), second.predict(X))

    def test_evaluate_returns_the_expected_metric_keys(self, engineered_df):
        trainer = HousePriceModelTrainer(random_state=42, n_estimators=30)
        sample = engineered_df.sample(n=600, random_state=42)
        X_train, X_test, y_train, y_test = trainer.split_data(sample)
        metrics = trainer.evaluate(trainer.train(X_train, y_train), X_test, y_test)

        for key in ("r2", "mae", "rmse"):
            assert key in metrics
            assert isinstance(metrics[key], float)
        assert metrics["rmse"] >= metrics["mae"] - 1e-9  # RMSE >= MAE always
