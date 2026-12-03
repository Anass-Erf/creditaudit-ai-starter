import json

import numpy as np
import pandas as pd
import pytest

from creditaudit.audit_policy import AuditPolicy
from creditaudit.fairness import assess_fairness, extract_groups, public_report


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("A91", "male_as_coded"),
        ("A93", "male_as_coded"),
        ("A94", "male_as_coded"),
        ("A92", "female_as_coded"),
        ("A95", "female_as_coded"),
    ],
)
def test_exact_sex_mapping(code, expected):
    groups = extract_groups(pd.DataFrame({"age": [30], "personal_status_sex": [code]}))
    assert groups.sex_as_coded.iloc[0] == expected


@pytest.mark.parametrize("code", ["A90", "A96", "male", None, 93])
def test_unknown_sex_fails_closed(code):
    with pytest.raises(ValueError, match="AUDIT_SCHEMA_ERROR"):
        extract_groups(pd.DataFrame({"age": [30], "personal_status_sex": [code]}))


def test_age_boundaries():
    groups = extract_groups(
        pd.DataFrame({"age": [24, 25, 44, 45], "personal_status_sex": ["A93"] * 4})
    )
    assert groups.age_bin.tolist() == ["under_25", "25_to_44", "25_to_44", "45_plus"]


@pytest.mark.parametrize("age", [0, -2, 24.5, np.nan, np.inf, "25", True])
def test_invalid_age(age):
    with pytest.raises(ValueError, match="AUDIT_SCHEMA_ERROR"):
        extract_groups(pd.DataFrame({"age": [age], "personal_status_sex": ["A93"]}))


def audit_example(y, p, sex=None, ages=None, replicates=100):
    n = len(y)
    groups = extract_groups(
        pd.DataFrame(
            {
                "age": [30] * n if ages is None else ages,
                "personal_status_sex": ["A93"] * n if sex is None else sex,
            }
        )
    )
    return assess_fairness(
        pd.Series(y),
        pd.Series(p),
        pd.Series(np.array(p) * 0.8 + 0.1),
        groups,
        AuditPolicy(bootstrap_replicates=replicates),
    )


def test_class_semantics_and_manual_counts():
    report = audit_example([0, 0, 0, 1, 1], [0, 0, 1, 0, 1])
    group = report["dimensions"]["sex_as_coded"]["groups"]["male_as_coded"]
    assert group["confusion"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}
    assert group["selection_rate_good"] == 3 / 5
    assert group["false_positive_rate_bad"] == 1 / 3
    assert group["false_negative_rate_bad"] == group["true_positive_rate_bad"] == 1 / 2
    assert group["denominators"]["false_positive_rate_bad"] == 3
    assert group["denominators"]["false_negative_rate_bad"] == 2
    assert group["accuracy"] == 3 / 5
    assert group["actual_good_n"] == 3 and group["actual_bad_n"] == 2
    assert group["predicted_good_n"] == 3 and group["predicted_bad_n"] == 2
    assert "LOW_SUPPORT:n" in group["warnings"]
    json.dumps(report, allow_nan=False)


def test_undefined_rates_and_public_complementary_suppression():
    report = audit_example([0] * 12, [0] * 12, sex=["A92"] * 3 + ["A93"] * 9)
    female = report["dimensions"]["sex_as_coded"]["groups"]["female_as_coded"]
    assert female["true_positive_rate_bad"] is None
    assert "UNDEFINED_METRIC:true_positive_rate_bad" in female["warnings"]
    ci = female["confidence_intervals"]["true_positive_rate_bad"]
    assert ci == {
        "lower": None,
        "upper": None,
        "effective_replicates": 0,
        "undefined_replicates": 100,
    }
    public = public_report(report)
    assert public["overall"] == {"status": "SUPPRESSED_SMALL_GROUP"}
    for dimension in public["dimensions"].values():
        for group in dimension["groups"].values():
            assert group == {"status": "SUPPRESSED_SMALL_GROUP"}
    assert report["overall"]["n"] == 12  # no mutation of internal report
    json.dumps(public, allow_nan=False)


def test_bootstrap_reproducible_and_missing_resamples_counted():
    first = audit_example([0] * 9 + [1], [0] * 10, replicates=500)
    second = audit_example([0] * 9 + [1], [0] * 10, replicates=500)
    assert first == second
    ci = first["overall"]["confidence_intervals"]["false_negative_rate_bad"]
    assert 0 < ci["effective_replicates"] < 500
    assert ci["effective_replicates"] + ci["undefined_replicates"] == 500
    assert ci["lower"] == ci["upper"] == 1.0


def test_overall_accuracy_hides_subgroup_fpr_gap():
    y = ([0] * 20 + [1] * 20) * 2
    p = [1] * 8 + [0] * 12 + [1] * 20 + [0] * 20 + [0] * 8 + [1] * 12
    report = audit_example(y, p, sex=["A92"] * 40 + ["A93"] * 40, ages=np.resize([24, 30, 45], 80))
    assert report["overall"]["accuracy"] == 0.8
    dim = report["dimensions"]["sex_as_coded"]
    assert all(group["accuracy"] == 0.8 for group in dim["groups"].values())
    gap = dim["disparities"]["false_positive_rate_bad"]
    assert gap["difference_max_min"] == 0.4
    assert "DESCRIPTIVE_DISPARITY_REVIEW" in gap["warnings"]
    assert gap["confidence_interval"]["effective_replicates"] == 100
    assert "not a discrimination finding" in report["limitations"]
    assert public_report(report)["overall"]["accuracy"] == 0.8


def test_input_alignment_and_scores():
    groups = extract_groups(pd.DataFrame({"age": [24, 25], "personal_status_sex": ["A91", "A92"]}))
    with pytest.raises(ValueError, match="ordering"):
        assess_fairness(
            pd.Series([0, 1], index=[1, 0]), pd.Series([0, 1]), pd.Series([0.1, 0.9]), groups
        )
    with pytest.raises(ValueError, match="finite"):
        assess_fairness(pd.Series([0, 1]), pd.Series([0, 1]), pd.Series([0.1, np.inf]), groups)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(bootstrap_replicates=0),
        dict(bootstrap_replicates=2001),
        dict(seed=-1),
        dict(public_min_n=0),
        dict(confidence=1),
    ],
)
def test_policy_bounds(kwargs):
    with pytest.raises(ValueError):
        AuditPolicy(**kwargs)
