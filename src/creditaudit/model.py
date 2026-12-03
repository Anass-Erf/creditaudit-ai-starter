"""Leakage-safe baseline ML pipeline and evaluation helpers."""
from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from creditaudit.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_pipeline() -> Pipeline:
    """Fit all learned preprocessing only on training folds."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], remainder="drop")
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=3000, random_state=42)),
    ])


def evaluate(model: Pipeline, x_test: Any, y_test: Any) -> dict[str, Any]:
    """Out-of-sample metrics for positive class 1 = bad credit risk."""
    prob_bad = model.predict_proba(x_test)[:, 1]
    pred_bad = (prob_bad >= 0.5).astype(int)
    y = np.asarray(y_test, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred_bad, labels=[0, 1]).ravel()
    return {
        "positive_class": "bad_credit",
        "decision_threshold": 0.5,
        "roc_auc": float(roc_auc_score(y, prob_bad)),
        "pr_auc": float(average_precision_score(y, prob_bad)),
        "accuracy": float(accuracy_score(y, pred_bad)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred_bad)),
        "precision_bad": float(precision_score(y, pred_bad, zero_division=0)),
        "recall_bad": float(recall_score(y, pred_bad, zero_division=0)),
        "brier_score": float(brier_score_loss(y, prob_bad)),
        "confusion_matrix": {
            "true_good_pred_good": int(tn),
            "true_good_pred_bad": int(fp),
            "true_bad_pred_good": int(fn),
            "true_bad_pred_bad": int(tp),
        },
    }
