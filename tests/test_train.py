import json

import joblib
import numpy as np

import creditaudit.train as training
from creditaudit.data import NUMERIC_FEATURES, SCORING_FEATURES, load_german_credit
from creditaudit.train import train


def test_training_end_to_end(synthetic_data_file, tmp_path):
    output = tmp_path / "trained"
    metrics = train(synthetic_data_file, output)
    assert (output / "baseline_logreg.joblib").is_file()
    assert (output / "metrics.json").is_file()
    assert (output / "metadata.json").is_file()
    assert len(SCORING_FEATURES) == 18
    assert 0 <= metrics["roc_auc"] <= 1
    assert metrics["n_train"] + metrics["n_test"] == 100
    assert sum(metrics["confusion_matrix"].values()) == metrics["n_test"]
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["normalized_target"] == "0 good, 1 bad"
    model = joblib.load(output / "baseline_logreg.joblib")  # trusted local test artifact only
    df = load_german_credit(synthetic_data_file)
    assert model.predict_proba(df[SCORING_FEATURES].iloc[:1]).shape == (1, 2)
    original_probabilities = model.predict_proba(df)
    df["age"] = 999
    df["personal_status_sex"] = "withheld"
    np.testing.assert_array_equal(model.predict_proba(df), original_probabilities)


def test_training_isolates_holdout_and_preprocessing(synthetic_data_file, tmp_path, monkeypatch):
    original_cv = training.cross_val_score
    original_evaluate = training.evaluate
    observed = {}

    def checked_cv(model, x, y, **kwargs):
        assert not hasattr(model["preprocessor"], "transformers_")
        assert list(x.columns) == SCORING_FEATURES
        assert x.index.equals(y.index)
        observed["train"] = x.copy()
        # sklearn clones and fits the complete pipeline separately in each fold.
        return original_cv(model, x, y, **kwargs)

    def checked_evaluate(model, x, y):
        x_train = observed["train"]
        assert set(x.index).isdisjoint(x_train.index)
        assert x.index.equals(y.index)
        assert len(x) + len(x_train) == 100
        scaler = model["preprocessor"].named_transformers_["numeric"]["scaler"]
        np.testing.assert_allclose(scaler.mean_, x_train[NUMERIC_FEATURES].mean())
        assert scaler.n_samples_seen_ == len(x_train)
        observed["evaluated"] = True
        return original_evaluate(model, x, y)

    monkeypatch.setattr(training, "cross_val_score", checked_cv)
    monkeypatch.setattr(training, "evaluate", checked_evaluate)
    train(synthetic_data_file, tmp_path / "isolated")
    assert observed["evaluated"]
