"""Versioned, training-derived constraints for raw-feature counterfactual audits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from creditaudit.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, SCORING_FEATURES


@dataclass(frozen=True)
class ConstraintPolicy:
    version: str
    mutable_features: tuple[str, ...]
    amount_bounds: tuple[int, int]
    duration_bounds: tuple[int, int]
    duration_values: tuple[int, ...]
    categorical_levels: dict[str, tuple[str, ...]]
    threshold: float = 0.5

    @property
    def frozen_features(self) -> tuple[str, ...]:
        return tuple(name for name in SCORING_FEATURES if name not in self.mutable_features)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "frozen_features": self.frozen_features,
            "amount_direction": "non-increasing; strictly positive integer",
            "duration_direction": "either direction; observed training integers only",
            "actionability": "NOT_ESTABLISHED",
            "economic_consistency": "Installment-related features are not recomputed",
            "amount_units": "Original dataset scale; no MAD/EUR conversion or denomination claim",
        }


def is_positive_integer(value: Any) -> bool:
    return (
        isinstance(value, Real)
        and not isinstance(value, (bool, np.bool_))
        and np.isfinite(value)
        and float(value).is_integer()
        and value > 0
    )


def schema_errors(row: pd.Series, policy: ConstraintPolicy) -> list[str]:
    """Fail closed; do not coerce strings, round fractions, or discard extra fields."""
    if not isinstance(row, pd.Series) or list(row.index) != SCORING_FEATURES:
        return ["SCHEMA_FIELDS_OR_ORDER"]
    errors = []
    for name in NUMERIC_FEATURES:
        if not is_positive_integer(row[name]):
            errors.append(f"INVALID_INTEGER:{name}")
    for name in CATEGORICAL_FEATURES:
        value = row[name]
        if not isinstance(value, str) or value not in policy.categorical_levels[name]:
            errors.append(f"INVALID_CATEGORY:{name}")
    return errors


def build_policy(training: pd.DataFrame) -> ConstraintPolicy:
    """Derive levels and bounds solely from the already verified training partition."""
    if list(training.columns) != SCORING_FEATURES or training.empty:
        raise ValueError("Policy requires nonempty training data in scoring-feature order")
    for name in NUMERIC_FEATURES:
        if not training[name].map(is_positive_integer).all():
            raise ValueError(f"Invalid training integer column: {name}")
    for name in CATEGORICAL_FEATURES:
        if (
            not training[name].map(lambda value: isinstance(value, str)).all()
            or not training[name].str.fullmatch(r"A\d{2,3}").all()
        ):
            raise ValueError(f"Invalid training symbolic column: {name}")
    return ConstraintPolicy(
        version="german-credit-exploratory-1.0",
        mutable_features=("credit_amount", "duration"),
        amount_bounds=(int(training.credit_amount.min()), int(training.credit_amount.max())),
        duration_bounds=(int(training.duration.min()), int(training.duration.max())),
        duration_values=tuple(sorted(int(value) for value in training.duration.unique())),
        categorical_levels={
            name: tuple(sorted(training[name].unique())) for name in CATEGORICAL_FEATURES
        },
    )


def constraint_errors(
    original: pd.Series, candidate: pd.Series, policy: ConstraintPolicy
) -> list[str]:
    """Independent structural and policy checks, with no generator or model dependency."""
    original_errors = schema_errors(original, policy)
    if original_errors:
        return [f"INVALID_QUERY:{reason}" for reason in original_errors]
    errors = schema_errors(candidate, policy)
    if errors:
        return errors
    for name in policy.frozen_features:
        if candidate[name] != original[name]:
            errors.append(f"FROZEN_FEATURE_CHANGED:{name}")
    amount = candidate["credit_amount"]
    if not policy.amount_bounds[0] <= amount <= policy.amount_bounds[1]:
        errors.append("AMOUNT_OUT_OF_TRAINING_BOUNDS")
    if amount > original["credit_amount"]:
        errors.append("AMOUNT_INCREASED")
    duration = candidate["duration"]
    if not policy.duration_bounds[0] <= duration <= policy.duration_bounds[1]:
        errors.append("DURATION_OUT_OF_TRAINING_BOUNDS")
    if duration not in policy.duration_values:
        errors.append("DURATION_NOT_OBSERVED_IN_TRAINING")
    if all(candidate[name] == original[name] for name in SCORING_FEATURES):
        errors.append("IDENTICAL_TO_QUERY")
    return errors
