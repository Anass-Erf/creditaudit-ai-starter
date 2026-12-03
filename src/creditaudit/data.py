"""Load the ORIGINAL (symbolic) UCI Statlog German Credit dataset.

Reference: https://archive.ics.uci.edu/dataset/144/statlog-german-credit-data
Original target: 1=good risk, 2=bad risk.
Our target: 0=good risk, 1=bad risk.
"""
from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings", "employment_since", "installment_rate", "personal_status_sex",
    "other_debtors", "residence_since", "property", "age", "other_installments",
    "housing", "existing_credits", "job", "dependents", "telephone", "foreign_worker",
]
TARGET_COLUMN = "bad_credit"
ALL_COLUMNS = [*FEATURE_COLUMNS, TARGET_COLUMN]

# Protected / sensitive attributes are withheld from the baseline scoring model.
# They can be retained separately for careful, appropriately qualified fairness analysis.
EXCLUDED_FROM_SCORING = {"age", "personal_status_sex"}
NUMERIC_FEATURES = [
    "duration", "credit_amount", "installment_rate", "residence_since",
    "existing_credits", "dependents",
]
CATEGORICAL_FEATURES = [
    feature for feature in FEATURE_COLUMNS
    if feature not in NUMERIC_FEATURES and feature not in EXCLUDED_FROM_SCORING
]
SCORING_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_german_credit(path: str | Path) -> pd.DataFrame:
    """Read whitespace-delimited german.data; fail loudly for unexpected format."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset missing: {path}. Run `uv run python scripts/download_data.py`."
        )

    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(ALL_COLUMNS):
        raise ValueError(f"Expected 21 columns in german.data; found {df.shape[1]}")
    df.columns = ALL_COLUMNS
    if df.isnull().any().any():
        raise ValueError("Unexpected missing values in original German Credit dataset")

    for name in [*NUMERIC_FEATURES, "age"]:
        df[name] = pd.to_numeric(df[name], errors="raise")
    for name in [*CATEGORICAL_FEATURES, "personal_status_sex"]:
        if not df[name].astype(str).str.fullmatch(r"A\d{2,3}").all():
            raise ValueError(f"Expected original symbolic category codes in {name}")
    labels = set(df[TARGET_COLUMN].unique())
    if labels != {1, 2}:
        raise ValueError(f"Expected both original classes 1 (good) and 2 (bad); got {labels}")
    # Explicit remapping: positive class = *bad* credit risk.
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({1: 0, 2: 1}).astype(int)
    return df
