"""Offline counterfactual audit tests; no benchmark or actionability claims."""

import copy
import json
import random
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from raiutils.exceptions import UserConfigValidationException

import creditaudit.counterfactual as cf
from creditaudit.constraints import build_policy, schema_errors
from creditaudit.data import SCORING_FEATURES, TARGET_COLUMN, load_german_credit
from creditaudit.explain import reconstruct_split, sha256_file
from creditaudit.train import train


class AmountModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        bad = np.where(frame.credit_amount.astype(float) > 2000, 0.8, 0.2)
        columns = {0: 1 - bad, 1: bad}
        return np.column_stack([columns[label] for label in self.classes_])

    def predict(self, frame):
        return (frame.credit_amount.astype(float).to_numpy() > 2000).astype(int)


@pytest.fixture
def records(synthetic_data_file):
    data = load_german_credit(synthetic_data_file)[SCORING_FEATURES].copy()
    data["duration"] = np.resize([12, 24, 36], len(data))
    original = data.iloc[70].copy()
    candidate = original.copy()
    candidate["credit_amount"] = 2000
    candidate["duration"] = 24
    return data, build_policy(data), original, candidate


def test_valid_candidate_and_class_direction(records):
    _, policy, query, candidate = records
    model = AmountModel()
    result = cf.validate_candidate(model, query, candidate, policy)
    assert result["accepted"] and result["constraints_passed"] and result["prediction_flip"]
    assert result["p_bad_before"] == 0.8 and result["p_bad_after"] == 0.2
    assert result["delta_p_bad"] == pytest.approx(-0.6)
    assert result["actionability"] == "NOT_ESTABLISHED"
    model.classes_ = np.array([1, 0])
    assert cf.validate_candidate(model, query, candidate, policy) == result
    assert schema_errors(candidate.astype(object), policy) == []


@pytest.mark.parametrize(
    ("feature", "value", "reason"),
    [
        ("credit_amount", 6000, "AMOUNT_INCREASED"),
        ("credit_amount", -1, "INVALID_INTEGER:credit_amount"),
        ("credit_amount", 0, "INVALID_INTEGER:credit_amount"),
        ("credit_amount", 1000.5, "INVALID_INTEGER:credit_amount"),
        ("credit_amount", 900, "AMOUNT_OUT_OF_TRAINING_BOUNDS"),
        ("credit_amount", 99999, "AMOUNT_OUT_OF_TRAINING_BOUNDS"),
        ("duration", 18, "DURATION_NOT_OBSERVED_IN_TRAINING"),
        ("duration", 40, "DURATION_OUT_OF_TRAINING_BOUNDS"),
        ("duration", 24.5, "INVALID_INTEGER:duration"),
        ("duration", np.nan, "INVALID_INTEGER:duration"),
        ("duration", np.inf, "INVALID_INTEGER:duration"),
        ("credit_amount", "1000", "INVALID_INTEGER:credit_amount"),
        ("credit_amount", True, "INVALID_INTEGER:credit_amount"),
        ("checking_status", "A999", "INVALID_CATEGORY:checking_status"),
        ("checking_status", 11, "INVALID_CATEGORY:checking_status"),
        ("installment_rate", 1.5, "INVALID_INTEGER:installment_rate"),
    ],
)
def test_reject_constraints_and_malformed_values(records, feature, value, reason):
    _, policy, query, candidate = records
    candidate[feature] = value
    result = cf.validate_candidate(AmountModel(), query, candidate, policy)
    assert not result["accepted"]
    assert reason in result["rejection_reasons"]


def test_changed_frozen_field_rejected_even_when_model_flips(records):
    _, policy, query, candidate = records
    candidate["checking_status"] = "A11" if query.checking_status == "A14" else "A14"
    result = cf.validate_candidate(AmountModel(), query, candidate, policy)
    assert result["prediction_flip"]
    assert not result["constraints_passed"] and not result["accepted"]
    assert "FROZEN_FEATURE_CHANGED:checking_status" in result["rejection_reasons"]


@pytest.mark.parametrize("kind", ["missing", "extra", "protected", "order", "duplicate"])
def test_reject_wrong_fields(records, kind):
    _, policy, query, candidate = records
    if kind == "missing":
        candidate = candidate.drop("job")
    elif kind == "extra":
        candidate["hidden"] = 1
    elif kind == "protected":
        candidate["age"] = 35
    elif kind == "order":
        candidate = candidate.iloc[::-1]
    else:
        candidate = pd.concat([candidate, candidate.iloc[:1]])
    result = cf.validate_candidate(AmountModel(), query, candidate, policy)
    assert result["rejection_reasons"] == ["SCHEMA_FIELDS_OR_ORDER"]
    assert result["p_bad_after"] is None
    assert not result["accepted"]


def test_reject_nonflip_and_identical_query(records):
    _, policy, query, candidate = records
    candidate["credit_amount"] = query.credit_amount - 1
    result = cf.validate_candidate(AmountModel(), query, candidate, policy)
    assert result["constraints_passed"] and not result["accepted"]
    assert "NO_PREDICTION_FLIP" in result["rejection_reasons"]
    result = cf.validate_candidate(AmountModel(), query, query.copy(), policy)
    assert "IDENTICAL_TO_QUERY" in result["rejection_reasons"]
    assert not result["accepted"]


def test_probability_threshold_checked_independently(records):
    _, policy, query, candidate = records
    model = AmountModel()
    model.predict_proba = lambda frame: np.tile([0.5, 0.5], (len(frame), 1))
    assert not cf.validate_candidate(model, query, candidate, policy)["accepted"]


class FakeGenerator:
    def __init__(self, frame=None, error=None):
        self.frame = pd.DataFrame(columns=SCORING_FEATURES) if frame is None else frame
        self.error = error
        self.calls = 0

    def generate(self, *args):
        self.calls += 1
        if self.error:
            raise self.error
        return self.frame.copy(deep=True)


def test_case_statuses_and_undefined_measurements(records):
    _, policy, query, candidate = records
    settings = cf.SearchSettings(attempts=2)
    generator = FakeGenerator()
    case = cf.audit_case(AmountModel(), query, policy, generator, settings)
    assert case["status"] == "NO_VALID_CANDIDATE_FOUND" and generator.calls == 2
    metrics = cf.summarize([case])
    assert metrics["coverage"] == 0 and metrics["mean_l0_valid"] is None
    assert metrics["prediction_flip_rate"] is None
    assert metrics["mean_absolute_probability_reduction_valid"] is None
    assert (
        cf.audit_case(AmountModel(), candidate, policy, generator, settings)["status"]
        == "ALREADY_TARGET"
    )
    assert generator.calls == 2
    invalid = query.copy()
    invalid["age"] = 35
    assert (
        cf.audit_case(AmountModel(), invalid, policy, generator, settings)["status"]
        == "INVALID_INPUT"
    )
    error = FakeGenerator(error=RuntimeError("test failure"))
    case = cf.audit_case(AmountModel(), query, policy, error, settings)
    assert case["status"] == "GENERATION_ERROR"
    assert "RuntimeError" in case["attempts"][0]["error"]
    success = FakeGenerator(candidate.to_frame().T)
    case = cf.audit_case(AmountModel(), query, policy, success, settings)
    assert case["status"] == "SUCCESS"
    assert cf.summarize([case])["validated_candidates"] == 1
    assert cf.summarize([case])["rejection_reason_counts"] == {"DUPLICATE_CANDIDATE": 1}


def test_selection_is_stable_and_rejects_training_rows(records):
    data, _, _, _ = records
    holdout = data.iloc[[80, 4, 70, 3, 95]]
    first, eligible = cf.select_cases(AmountModel(), holdout, 2)
    assert first == [80, 70] and eligible == 3
    assert cf.select_cases(AmountModel(), holdout, 2) == (first, eligible)
    assert cf.select_cases(AmountModel(), holdout, 2, 4)[0] == [4]
    with pytest.raises(ValueError, match="holdout"):
        cf.select_cases(AmountModel(), holdout, 2, 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_cases=11),
        dict(total_cfs=4),
        dict(attempts=0),
        dict(sample_size=5001),
        dict(seed=-1),
    ],
)
def test_search_budget_validation(kwargs):
    with pytest.raises(ValueError):
        cf.SearchSettings(**kwargs)


def test_adapter_rng_and_exception_handling(records, monkeypatch):
    data, policy, query, _ = records
    reference = data.assign(**{TARGET_COLUMN: AmountModel().predict(data)})
    generator = cf.DiceGenerator(AmountModel(), reference)
    before = joblib.hash((random.getstate(), np.random.get_state()))
    settings = cf.SearchSettings(total_cfs=1, sample_size=50)
    first = generator.generate(query.to_frame().T, policy, settings, 42)
    second = generator.generate(query.to_frame().T, policy, settings, 42)
    pd.testing.assert_frame_equal(first, second)
    assert before == joblib.hash((random.getstate(), np.random.get_state()))

    def no_solution(*args, **kwargs):
        raise UserConfigValidationException(
            "No counterfactuals found for any of the query points! Kindly check your configuration."
        )

    monkeypatch.setattr(generator.explainer, "generate_counterfactuals", no_solution)
    assert generator.generate(query.to_frame().T, policy, settings, 42).empty

    def wrong_config(*args, **kwargs):
        raise UserConfigValidationException("Invalid test configuration")

    monkeypatch.setattr(generator.explainer, "generate_counterfactuals", wrong_config)
    with pytest.raises(UserConfigValidationException, match="Invalid test"):
        generator.generate(query.to_frame().T, policy, settings, 42)
    assert before == joblib.hash((random.getstate(), np.random.get_state()))

    malformed = query.to_frame().T.assign(age=35, **{TARGET_COLUMN: 0})
    monkeypatch.setattr(
        generator.explainer,
        "generate_counterfactuals",
        lambda *a, **k: SimpleNamespace(cf_examples_list=[SimpleNamespace(final_cfs_df=malformed)]),
    )
    returned = generator.generate(query.to_frame().T, policy, settings, 42)
    assert "age" in returned.columns and TARGET_COLUMN not in returned.columns
    assert not cf.validate_candidate(AmountModel(), query, returned.iloc[0], policy)["accepted"]


def without_runtime(value):
    if isinstance(value, dict):
        return {key: without_runtime(item) for key, item in value.items() if "runtime" not in key}
    if isinstance(value, list):
        return [without_runtime(item) for item in value]
    return value


def test_real_adapter_synthetic_artifacts_and_training_reference(
    synthetic_data_file, tmp_path, monkeypatch
):
    baseline = tmp_path / "baseline"
    train(synthetic_data_file, baseline)
    phase2 = baseline / "explain"
    phase2.mkdir()
    (phase2 / "report.json").write_text('{"schema_version":"1.0"}')
    paths = [
        baseline / name for name in ("baseline_logreg.joblib", "metrics.json", "metadata.json")
    ]
    paths.append(phase2 / "report.json")
    before = {str(path): sha256_file(path) for path in paths}
    training, holdout = reconstruct_split(synthetic_data_file, json.loads(paths[2].read_text()))
    original_init = cf.DiceGenerator.__init__
    observed = []

    def checked_init(self, model, reference):
        assert reference.index.equals(training.index)
        assert set(reference.index).isdisjoint(holdout.index)
        assert list(reference.columns) == [*SCORING_FEATURES, TARGET_COLUMN]
        pd.testing.assert_frame_equal(reference[SCORING_FEATURES], training)
        observed.append(reference.copy())
        original_init(self, model, reference)

    monkeypatch.setattr(cf.DiceGenerator, "__init__", checked_init)

    def forbidden(*args, **kwargs):
        raise AssertionError("Refitting is forbidden during counterfactual generation")

    monkeypatch.setattr("sklearn.pipeline.Pipeline.fit", forbidden)
    monkeypatch.setattr("sklearn.compose.ColumnTransformer.fit_transform", forbidden)
    monkeypatch.setattr("sklearn.linear_model.LogisticRegression.fit", forbidden)
    settings = cf.SearchSettings(max_cases=1, total_cfs=1, attempts=1, sample_size=50)
    reports = []
    for name in ("first", "second"):
        report = cf.run_counterfactuals(
            synthetic_data_file,
            paths[0],
            paths[2],
            tmp_path / name,
            trusted=True,
            settings=settings,
        )
        assert report["artifact_integrity"]["unchanged"]
        assert json.loads((tmp_path / name / "report.json").read_text()) == json.loads(
            json.dumps(report)
        )
        assert (tmp_path / name / "summary.csv").is_file()
        assert report["schema_version"] == "1.0"
        assert report["cases"][0]["status"] in {"SUCCESS", "NO_VALID_CANDIDATE_FOUND"}
        reports.append(without_runtime(copy.deepcopy(report)))
    assert reports[0] == reports[1] and len(observed) == 2
    assert before == {str(path): sha256_file(path) for path in paths}
    with pytest.raises(ValueError, match="holdout"):
        cf.run_counterfactuals(
            synthetic_data_file,
            paths[0],
            paths[2],
            tmp_path / "invalid",
            trusted=True,
            row_id=int(training.index[0]),
        )
    for output in (baseline, phase2, phase2 / "nested"):
        with pytest.raises(ValueError, match="Phase 1/2"):
            cf.run_counterfactuals(synthetic_data_file, paths[0], paths[2], output, trusted=True)
    with pytest.raises(ValueError, match="trusted=True"):
        cf.run_counterfactuals(synthetic_data_file, paths[0], paths[2], tmp_path / "untrusted")
    monkeypatch.setattr(cf, "schema_errors", lambda row, policy: ["INVALID_CATEGORY:job"])
    invalid_report = cf.run_counterfactuals(
        synthetic_data_file,
        paths[0],
        paths[2],
        tmp_path / "policy-invalid",
        trusted=True,
        settings=settings,
    )
    assert invalid_report["cases"][0]["status"] == "INVALID_INPUT"
    assert invalid_report["measurements"]["eligible_cases"] == 1
    assert invalid_report["measurements"]["coverage"] == 0
    assert invalid_report["measurements"]["attempted_cases"] == 0


def test_retries_request_only_remaining_candidates(records):
    _, policy, query, candidate = records
    requested = []

    class PartialGenerator:
        def generate(self, frame, policy, settings, seed):
            requested.append(settings.total_cfs)
            rows = []
            for i in range(1 if len(requested) == 1 else settings.total_cfs):
                row = candidate.copy()
                row["credit_amount"] = 1900 - 10 * len(requested) - i
                rows.append(row)
            return pd.DataFrame(rows)

    case = cf.audit_case(AmountModel(), query, policy, PartialGenerator(), cf.SearchSettings())
    assert requested == [3, 2]
    assert sum(c["accepted"] for c in case["candidates"]) == 3
