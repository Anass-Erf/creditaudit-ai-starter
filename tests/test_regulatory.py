import copy

import numpy as np

from creditaudit.constraints import build_policy
from creditaudit.counterfactual import SearchSettings, audit_case, summarize
from creditaudit.data import SCORING_FEATURES, TARGET_COLUMN, load_german_credit
from creditaudit.explain import explain_cases, feature_groups, local_summary
from creditaudit.model import build_pipeline
from creditaudit.regulatory import (
    RULES,
    Evidence,
    check_counterfactual_evidence,
    check_shap_evidence,
    regulatory_report,
)


def test_missing_evidence_never_passes_and_legal_scope_cannot_be_overridden():
    report = regulatory_report({})
    findings = {item["rule_id"]: item for item in report["findings"]}
    assert findings["AUD-003"]["finding"] == "NOT_ASSESSED"
    assert findings["AUD-006"]["finding"] == "REVIEW_REQUIRED"
    forged = regulatory_report(
        {rule.rule_id: Evidence("PASS", ("forged sign-off",), "test") for rule in RULES}
    )
    for finding in forged["findings"]:
        if finding["kind"] == "legal_reference" or finding["rule_id"] == "AUD-006":
            assert finding["finding"] != "PASS"
    assert findings["LAW-MA-011"]["applicability"] == "unknown"
    assert findings["LAW-EU-022"]["applicability"] == "reference_only"
    required = {
        "rule_id",
        "jurisdiction",
        "title",
        "source_url",
        "legal_reference",
        "rule_version",
        "applicability",
        "evidence_required",
        "evidence_found",
        "finding",
        "rationale",
        "limitations",
    }
    assert all(required <= item.keys() for item in report["findings"])


def test_shap_evidence_rechecked_not_just_boolean(synthetic_data_file):
    data = load_german_credit(synthetic_data_file)
    training = data[SCORING_FEATURES].iloc[:80]
    holdout = data[SCORING_FEATURES].iloc[80:]
    model = build_pipeline().fit(training, data[TARGET_COLUMN].iloc[:80])
    background = training.iloc[:20]
    batch = explain_cases(model, background, holdout)
    names, groups = feature_groups(model["preprocessor"])
    report = {
        "provenance": {"dataset_sha256": "data", "model_sha256": "model"},
        "background": {"source_row_indices": background.index.tolist(), "count": len(background)},
        "cases": [local_summary(batch, i, index) for i, index in enumerate(holdout.index)],
        "encoded_to_original": dict(zip(names, groups, strict=True)),
        "validation": {"all_passed": True},
    }

    def check(r):
        return check_shap_evidence(r, model, training, holdout, "data", "model")

    assert check(None).finding == "NOT_ASSESSED"
    assert check(report).finding == "PASS"
    bad = copy.deepcopy(report)
    bad["cases"][0]["encoded_contributions"][names[0]] += 1
    assert check(bad).finding == "FAIL"
    bad = copy.deepcopy(report)
    bad["provenance"]["model_sha256"] = "foreign"
    assert check(bad).finding == "FAIL"
    bad = copy.deepcopy(report)
    bad["background"]["source_row_indices"][0] = int(holdout.index[0])
    assert check(bad).finding == "FAIL"


def test_cf_evidence_replays_accepted_candidate(synthetic_data_file):
    data = load_german_credit(synthetic_data_file)
    training, holdout = data[SCORING_FEATURES].iloc[:80], data[SCORING_FEATURES].iloc[80:]
    policy = build_policy(training)

    class Model:
        classes_ = np.array([0, 1])

        def predict_proba(self, frame):
            bad = np.where(frame.credit_amount.astype(float) > 2000, 0.8, 0.2)
            return np.column_stack([1 - bad, bad])

        def predict(self, frame):
            return (frame.credit_amount.astype(float).to_numpy() > 2000).astype(int)

    class Generator:
        def generate(self, query, policy, settings, seed):
            candidate = query.copy()
            candidate["credit_amount"] = 1500
            return candidate

    model = Model()
    case = audit_case(model, holdout.iloc[0], policy, Generator(), SearchSettings(total_cfs=1))
    assert case["status"] == "SUCCESS"
    import json

    report = {
        "dataset_sha256": "data",
        "artifact_integrity": {
            "before": {"baseline_logreg.joblib": "model"},
            "after": {"baseline_logreg.joblib": "model"},
            "unchanged": True,
        },
        "split": {
            "training_indices": training.index.tolist(),
            "holdout_indices": holdout.index.tolist(),
        },
        "policy": json.loads(json.dumps(policy.to_dict())),
        "cases": [case],
        "measurements": summarize([case]),
    }

    def check(r):
        return check_counterfactual_evidence(r, model, training, holdout, "data", "model")

    assert check(None).finding == "NOT_ASSESSED"
    assert check(report).finding == "PASS"
    bad = copy.deepcopy(report)
    bad["cases"][0]["candidates"][0]["changed_fields"]["credit_amount"]["after"] = 6000
    assert check(bad).finding == "FAIL"
    bad = copy.deepcopy(report)
    bad["policy"]["duration_values"] = [999]
    assert check(bad).finding == "FAIL"
    bad = copy.deepcopy(report)
    bad["cases"][0]["candidates"][0]["p_bad_before"] = 0.99
    assert check(bad).finding == "FAIL"
    bad = copy.deepcopy(report)
    bad["policy"]["threshold"] = 0.6
    assert check(bad).finding == "FAIL"
