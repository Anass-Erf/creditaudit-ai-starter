"""Aggregate Fairlearn evaluation with count cross-checks and seeded uncertainty."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    false_negative_rate,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score

from creditaudit.audit_policy import AuditPolicy

SEX_CODES = {
    "A91": "male_as_coded",
    "A93": "male_as_coded",
    "A94": "male_as_coded",
    "A92": "female_as_coded",
    "A95": "female_as_coded",
}
GROUPS = {
    "sex_as_coded": ("female_as_coded", "male_as_coded"),
    "age_bin": ("under_25", "25_to_44", "45_plus"),
}
RATES = (
    "selection_rate_good",
    "false_positive_rate_bad",
    "false_negative_rate_bad",
    "true_positive_rate_bad",
    "accuracy",
    "mean_predicted_bad_score",
)
LIMITATIONS = (
    "Descriptive diagnostics, not a discrimination finding or legal certification. "
    "Historical binary sex/marital-status coding is not a modern account of gender. "
    "Scores are not established default probabilities. Bootstrap uncertainty is conditional "
    "on this holdout and fixed model; it does not establish population representativeness. "
    "Correlated predictors, confounding and proxy bias remain."
    " Percentile intervals for nonnegative max-min gaps can be biased away from zero; "
    "they are descriptive, not significance tests."
)


def extract_groups(attributes: pd.DataFrame) -> pd.DataFrame:
    if list(attributes.columns) != ["age", "personal_status_sex"] or not attributes.index.is_unique:
        raise ValueError(
            "AUDIT_SCHEMA_ERROR: expected separate age and personal_status_sex columns"
        )
    codes = attributes["personal_status_sex"]
    if not codes.isin(SEX_CODES).all():
        raise ValueError("AUDIT_SCHEMA_ERROR: unknown historical sex/status code")
    age = attributes["age"]
    if (
        not pd.api.types.is_numeric_dtype(age)
        or pd.api.types.is_bool_dtype(age)
        or not np.isfinite(age).all()
        or (age <= 0).any()
        or (age % 1 != 0).any()
    ):
        raise ValueError("AUDIT_SCHEMA_ERROR: age must be a finite positive integer")
    return pd.DataFrame(
        {
            "sex_as_coded": codes.map(SEX_CODES),
            "age_bin": np.where(age < 25, "under_25", np.where(age < 45, "25_to_44", "45_plus")),
        },
        index=attributes.index,
    )


def count_metrics(y: np.ndarray, prediction: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Independent confusion-count arithmetic; undefined conditional rates remain None."""
    n = len(y)
    tn = int(np.sum((y == 0) & (prediction == 0)))
    fp = int(np.sum((y == 0) & (prediction == 1)))
    fn = int(np.sum((y == 1) & (prediction == 0)))
    tp = int(np.sum((y == 1) & (prediction == 1)))
    good, bad = tn + fp, fn + tp
    return {
        "n": n,
        "actual_good_n": good,
        "actual_bad_n": bad,
        "predicted_good_n": tn + fn,
        "predicted_bad_n": fp + tp,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "denominators": {
            "selection_rate_good": n,
            "false_positive_rate_bad": good,
            "false_negative_rate_bad": bad,
            "true_positive_rate_bad": bad,
            "accuracy": n,
            "mean_predicted_bad_score": n,
        },
        "selection_rate_good": (tn + fn) / n if n else None,
        "false_positive_rate_bad": fp / good if good else None,
        "false_negative_rate_bad": fn / bad if bad else None,
        "true_positive_rate_bad": tp / bad if bad else None,
        "accuracy": (tn + tp) / n if n else None,
        "mean_predicted_bad_score": float(np.mean(scores)) if n else None,
    }


def _conditional(y, prediction, *, metric, label):
    return metric(y, prediction, pos_label=1) if np.any(np.asarray(y) == label) else np.nan


def _mean_score(y, prediction, *, scores):
    return float(np.mean(scores))


def metric_frame(y, prediction, scores, groups) -> MetricFrame:
    return MetricFrame(
        metrics={
            "selection_rate_good": partial(selection_rate, pos_label=0),
            "false_positive_rate_bad": partial(_conditional, metric=false_positive_rate, label=0),
            "false_negative_rate_bad": partial(_conditional, metric=false_negative_rate, label=1),
            "true_positive_rate_bad": partial(_conditional, metric=true_positive_rate, label=1),
            "accuracy": accuracy_score,
            "mean_predicted_bad_score": _mean_score,
        },
        y_true=y,
        y_pred=prediction,
        sensitive_features=groups,
        sample_params={"mean_predicted_bad_score": {"scores": scores}},
    )


def _cross_check(manual: dict, measured: pd.Series) -> None:
    for metric in RATES:
        value = manual[metric]
        if value is None:
            if not pd.isna(measured[metric]):
                raise ValueError(f"Fairlearn mismatch for undefined {metric}")
        elif not np.isclose(value, measured[metric], atol=1e-12, rtol=0):
            raise ValueError(f"Fairlearn/count cross-check failed: {metric}")


def _rng(seed: int, key: str) -> np.random.Generator:
    digest = hashlib.sha256(key.encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([seed, int.from_bytes(digest[:8], "big")]))


def bootstrap(y, prediction, scores, policy: AuditPolicy, key: str) -> dict[str, np.ndarray]:
    rng = _rng(policy.seed, key)
    samples = {metric: np.full(policy.bootstrap_replicates, np.nan) for metric in RATES}
    if len(y):
        for replicate in range(policy.bootstrap_replicates):
            index = rng.integers(0, len(y), len(y))
            measured = count_metrics(y[index], prediction[index], scores[index])
            for metric in RATES:
                if measured[metric] is not None:
                    samples[metric][replicate] = measured[metric]
    return samples


def interval(samples: np.ndarray, policy: AuditPolicy) -> dict[str, Any]:
    valid = samples[np.isfinite(samples)]
    alpha = (1 - policy.confidence) / 2
    bounds = np.quantile(valid, [alpha, 1 - alpha]).tolist() if len(valid) else [None, None]
    return {
        "lower": bounds[0],
        "upper": bounds[1],
        "effective_replicates": len(valid),
        "undefined_replicates": len(samples) - len(valid),
    }


def _decorate(metrics: dict, samples: dict, policy: AuditPolicy) -> dict:
    warnings = []
    if metrics["n"] < policy.min_group_n:
        warnings.append("LOW_SUPPORT:n")
    for key in ("actual_good_n", "actual_bad_n"):
        if metrics[key] < policy.min_class_n:
            warnings.append(f"LOW_SUPPORT:{key}")
    for metric in RATES:
        if metrics[metric] is None:
            warnings.append(f"UNDEFINED_METRIC:{metric}")
        if not np.isfinite(samples[metric]).all():
            warnings.append(f"UNDEFINED_BOOTSTRAP_REPLICATES:{metric}")
    return {
        **metrics,
        "warnings": warnings,
        "confidence_intervals": {metric: interval(samples[metric], policy) for metric in RATES},
    }


def assess_fairness(
    labels: pd.Series,
    predictions: pd.Series,
    scores: pd.Series,
    groups: pd.DataFrame,
    policy: AuditPolicy | None = None,
) -> dict[str, Any]:
    policy = policy or AuditPolicy()
    for series in (labels, predictions, scores):
        if not series.index.equals(groups.index) or not series.index.is_unique:
            raise ValueError("Audit inputs must have identical unique row ordering")
    if groups.empty or list(groups.columns) != list(GROUPS):
        raise ValueError("Expected nonempty audit group schema")
    if not labels.isin([0, 1]).all() or not predictions.isin([0, 1]).all():
        raise ValueError("Expected labels/predictions 0=good and 1=bad")
    if not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise ValueError("Bad-credit scores must be finite probabilities")
    for dimension, levels in GROUPS.items():
        if not groups[dimension].isin(levels).all():
            raise ValueError("Unknown audit group")
    y, p, s = labels.to_numpy(), predictions.to_numpy(), scores.to_numpy()
    overall = count_metrics(y, p, s)
    report = {
        "schema_version": "1.0",
        "report_type": "fairness",
        "visibility": "internal",
        "policy": asdict(policy),
        "overall": _decorate(overall, bootstrap(y, p, s, policy, "overall"), policy),
        "dimensions": {},
        "cross_check": "Fairlearn MetricFrame equals confusion counts",
        "uncertainty_method": (
            "Within-group percentile bootstrap; fixed model; no multiplicity correction"
        ),
        "limitations": LIMITATIONS,
    }
    for dimension, levels in GROUPS.items():
        frame = metric_frame(y, p, s, groups[dimension])
        _cross_check(overall, frame.overall)
        records, draws = {}, {}
        for level in levels:
            mask = (groups[dimension] == level).to_numpy()
            metrics = count_metrics(y[mask], p[mask], s[mask])
            if mask.any():
                _cross_check(metrics, frame.by_group.loc[level])
            samples = bootstrap(y[mask], p[mask], s[mask], policy, f"{dimension}/{level}")
            records[level] = _decorate(metrics, samples, policy)
            draws[level] = samples
        gaps = {}
        for metric in RATES:
            valid = [level for level in levels if records[level][metric] is not None]
            value = None
            gap_draws = np.full(policy.bootstrap_replicates, np.nan)
            if len(valid) >= 2:
                values = [records[level][metric] for level in valid]
                value = max(values) - min(values)
                stacked = np.stack([draws[level][metric] for level in valid])
                supported = np.isfinite(stacked).all(axis=0)
                gap_draws[supported] = np.ptp(stacked[:, supported], axis=0)
            warnings = []
            if value is None:
                warnings.append("UNDEFINED_METRIC")
            if value is not None and value >= policy.disparity_warning:
                warnings.append("DESCRIPTIVE_DISPARITY_REVIEW")
            if len(valid) != len(levels):
                warnings.append("EXCLUDED_UNDEFINED_GROUPS")
            gaps[metric] = {
                "difference_max_min": value,
                "valid_groups": valid,
                "confidence_interval": interval(gap_draws, policy),
                "warnings": warnings,
            }
        report["dimensions"][dimension] = {"groups": records, "disparities": gaps}
    return report


def public_report(internal: dict[str, Any]) -> dict[str, Any]:
    """Conservative complementary suppression prevents subtraction from group totals."""
    result = copy.deepcopy(internal)
    result["visibility"] = "shareable_aggregate"
    threshold = result["policy"]["public_min_n"]
    suppressed = any(
        record["n"] < threshold
        for dimension in result["dimensions"].values()
        for record in dimension["groups"].values()
    )
    if suppressed:
        # Suppress all demographic breakdowns and totals, not only one reconstructable cell.
        result["overall"] = {"status": "SUPPRESSED_SMALL_GROUP"}
        for dimension in result["dimensions"].values():
            dimension["groups"] = {
                level: {"status": "SUPPRESSED_SMALL_GROUP"} for level in dimension["groups"]
            }
            dimension["disparities"] = {"status": "SUPPRESSED_SMALL_GROUP"}
        result["suppression"] = "All breakdowns/totals withheld to prevent complementary disclosure"
    else:
        result["suppression"] = "No group below configured public threshold"
    return result
