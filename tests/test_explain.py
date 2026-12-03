"""Offline SHAP correctness tests; synthetic records are not benchmark evidence."""

import copy
import json

import joblib
import numpy as np
import pytest
from scipy.special import expit
from sklearn.model_selection import train_test_split

from creditaudit.data import SCORING_FEATURES, TARGET_COLUMN, load_german_credit
from creditaudit.explain import (
    TOLERANCE,
    aggregate_contributions,
    explain_cases,
    feature_groups,
    global_importance,
    load_trusted_model,
    reconstruct_split,
    run_explanations,
    sample_background,
    sha256_file,
    transform_bounded,
    validate_model,
    validate_reconstruction,
)
from creditaudit.model import build_pipeline
from creditaudit.train import train


@pytest.fixture
def fitted(synthetic_data_file):
    df = load_german_credit(synthetic_data_file)
    x_train, x_test, y_train, _ = train_test_split(
        df[SCORING_FEATURES],
        df[TARGET_COLUMN],
        test_size=0.2,
        stratify=df[TARGET_COLUMN],
        random_state=42,
    )
    return build_pipeline().fit(x_train, y_train), x_train, x_test


def test_background_is_stable_training_only(fitted):
    _, train_rows, holdout = fitted
    first = sample_background(train_rows, 30, 42)
    assert first.equals(sample_background(train_rows, 30, 42))
    assert not first.equals(sample_background(train_rows, 30, 43))
    assert set(first.index) <= set(train_rows.index)
    assert set(first.index).isdisjoint(holdout.index)
    assert len(first) == first.index.nunique() == 30


def test_shap_direction_additivity_and_independent_formula(fitted):
    model, train_rows, cases = fitted
    background = sample_background(train_rows, 30)
    # Explanation code must never fit any part of the pipeline.
    before = joblib.hash(model)
    batch = explain_cases(model, background, cases)
    assert joblib.hash(model) == before
    encoded = transform_bounded(model, cases)
    background_encoded = transform_bounded(model, background)
    assert batch.values.shape == encoded.shape
    assert batch.base_values.shape == (len(cases),)
    assert batch.grouped_values.shape == (len(cases), 18)
    assert validate_model(model) == list(model.classes_).index(1)
    expected_values = (encoded - background_encoded.mean(axis=0)) * model["classifier"].coef_[0]
    expected_base = (
        model["classifier"].intercept_[0]
        + background_encoded.mean(axis=0) @ model["classifier"].coef_[0]
    )
    np.testing.assert_allclose(batch.values, expected_values, atol=TOLERANCE, rtol=0)
    np.testing.assert_allclose(batch.base_values, expected_base, atol=TOLERANCE, rtol=0)
    reconstruction = batch.base_values + batch.values.sum(axis=1)
    np.testing.assert_allclose(
        reconstruction, model.decision_function(cases), atol=TOLERANCE, rtol=0
    )
    np.testing.assert_allclose(
        expit(reconstruction), model.predict_proba(cases)[:, 1], atol=TOLERANCE, rtol=0
    )
    np.testing.assert_allclose(
        batch.grouped_values.sum(axis=1), batch.values.sum(axis=1), atol=TOLERANCE, rtol=0
    )


def test_group_mapping_underscores_and_exclusions(fitted):
    model, _, _ = fitted
    names, groups = feature_groups(model["preprocessor"])
    assert names == list(model["preprocessor"].get_feature_names_out())
    assert set(groups) == set(SCORING_FEATURES)
    assert "age" not in groups
    assert "personal_status_sex" not in groups
    assert groups.count("checking_status") == 2
    for index, name in enumerate(names):
        if name in {"categorical__checking_status_A11", "categorical__checking_status_A14"}:
            assert groups[index] == "checking_status"
    # Opposite one-hot contributions cancel before absolute values are averaged.
    values = np.zeros((2, len(names)))
    columns = [i for i, group in enumerate(groups) if group == "checking_status"]
    values[:, columns] = [3, -2]
    grouped = aggregate_contributions(values, groups)
    np.testing.assert_array_equal(grouped[:, SCORING_FEATURES.index("checking_status")], [1, 1])
    assert global_importance(grouped)[0] == {
        "feature": "checking_status",
        "mean_absolute_grouped_shap": 1.0,
    }


def test_reconstruction_rejects_tampering(fitted):
    model, train_rows, cases = fitted
    batch = explain_cases(model, sample_background(train_rows, 30), cases)
    encoded = transform_bounded(model, cases)
    damaged = batch.values.copy()
    damaged[0, 0] += 0.1
    with pytest.raises(ValueError, match="reconstruction failed"):
        validate_reconstruction(model, cases, encoded, damaged, batch.base_values)
    with pytest.raises(ValueError, match="shape"):
        validate_reconstruction(model, cases, encoded, batch.values[:, :-1], batch.base_values)
    with pytest.raises(ValueError, match="Tolerance"):
        validate_reconstruction(model, cases, encoded, batch.values, batch.base_values, 1)
    damaged[0, 0] = np.nan
    with pytest.raises(ValueError, match="reconstruction failed"):
        validate_reconstruction(model, cases, encoded, damaged, batch.base_values)
    # Logits remain correct, but a corrupted full-pipeline probability must fail too.
    model.predict_proba = lambda x: np.tile([0.5, 0.5], (len(x), 1))
    with pytest.raises(ValueError, match="reconstruction failed"):
        validate_reconstruction(model, cases, encoded, batch.values, batch.base_values)


@pytest.mark.parametrize("count", [0, -1, 81, 1001])
def test_invalid_background_count(fitted, count):
    with pytest.raises(ValueError, match="Background count"):
        sample_background(fitted[1], count)


def test_invalid_model_and_inputs(fitted, tmp_path):
    model, train_rows, cases = fitted
    with pytest.raises(ValueError, match="trusted=True"):
        load_trusted_model(tmp_path / "untrusted.joblib")
    with pytest.raises(ValueError, match="18 scoring"):
        sample_background(train_rows.assign(age=30), 10)
    with pytest.raises(ValueError, match="unique source indices"):
        sample_background(train_rows.iloc[:0], 10)
    with pytest.raises(ValueError, match="disjoint"):
        explain_cases(model, train_rows.iloc[:10], train_rows.iloc[:2])
    bad_model = copy.deepcopy(model)
    bad_model["classifier"].classes_ = np.array([1, 0])
    with pytest.raises(ValueError, match="classes"):
        validate_model(bad_model)
    with pytest.raises(ValueError, match="contribution"):
        aggregate_contributions(np.ones((2, 1)), ["age"])
    with pytest.raises(ValueError, match="18 original"):
        global_importance(np.empty((0, 18)))
    with pytest.raises(ValueError, match="18 scoring"):
        transform_bounded(model, cases[cases.columns[::-1]])


def test_provenance_reports_plots_and_repeatability(synthetic_data_file, tmp_path, monkeypatch):
    baseline = tmp_path / "baseline"
    train(synthetic_data_file, baseline)
    paths = [
        baseline / filename
        for filename in ("baseline_logreg.joblib", "metadata.json", "metrics.json")
    ]
    hashes = [sha256_file(path) for path in paths]
    metadata = json.loads(paths[1].read_text())
    train_rows, holdout = reconstruct_split(synthetic_data_file, metadata)
    assert len(train_rows) == 80 and len(holdout) == 20
    for key, invalid in [
        ("dataset_sha256", "wrong"),
        ("dataset_rows", 101),
        ("features_used", ["age"]),
        ("normalized_target", "1 good, 0 bad"),
        ("python_package_sklearn_version", "0.0"),
    ]:
        with pytest.raises(ValueError, match=key):
            reconstruct_split(synthetic_data_file, {**metadata, key: invalid})

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Explanation must not fit preprocessing or classifier")

    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", forbidden_fit)
    monkeypatch.setattr("sklearn.compose.ColumnTransformer.fit", forbidden_fit)
    monkeypatch.setattr("sklearn.linear_model.LogisticRegression.fit", forbidden_fit)
    reports = []
    for name in ("first", "second"):
        output = tmp_path / name
        report = run_explanations(
            synthetic_data_file,
            paths[0],
            paths[1],
            output,
            trusted=True,
            background_count=30,
            local_count=3,
            global_count=10,
        )
        assert json.loads((output / "report.json").read_text()) == report
        assert report["validation"]["all_passed"]
        assert len(report["cases"]) == 10 and len(report["local_case_indices"]) == 3
        assert set(report["background"]["source_row_indices"]).isdisjoint(
            case["source_row_index"] for case in report["cases"]
        )
        for filename in report["plots"].values():
            assert (output / filename).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
            assert (output / filename).stat().st_size > 1000
        reports.append(report)
    assert reports[0] == reports[1]
    assert hashes == [sha256_file(path) for path in paths]
