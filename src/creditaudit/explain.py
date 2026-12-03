"""Validated class-1 log-odds explanations of the trusted Phase 1 baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from creditaudit.data import (
    EXCLUDED_FROM_SCORING,
    SCORING_FEATURES,
    TARGET_COLUMN,
    load_german_credit,
)

TOLERANCE = 1e-6
MAX_ROWS = 1000
MAX_CELLS = 1_000_000
DISCLAIMER = (
    "Educational research only; no automated loan decisions or legal certification. "
    "SHAP values describe this model relative to a training background, not causal effects. "
    "Contributions are class-1 bad-credit log-odds, not probability percentage points. "
    "Sensitive-feature exclusions do not establish fairness."
)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_model(model: Pipeline) -> int:
    """Require the fitted binary Phase 1 pipeline and resolve its positive class."""
    if not isinstance(model, Pipeline) or list(model.named_steps) != ["preprocessor", "classifier"]:
        raise ValueError("Expected Phase 1 preprocessor/classifier Pipeline")
    classifier = model["classifier"]
    preprocessor = model["preprocessor"]
    if not isinstance(preprocessor, ColumnTransformer):
        raise ValueError("Expected fitted ColumnTransformer")
    check_is_fitted(preprocessor)
    if list(preprocessor.feature_names_in_) != SCORING_FEATURES:
        raise ValueError("Model input features do not match Phase 1 scoring features")
    if not isinstance(classifier, LogisticRegression):
        raise ValueError("Expected LogisticRegression classifier")
    check_is_fitted(classifier)
    if not np.array_equal(classifier.classes_, [0, 1]):
        raise ValueError("Expected classes [0, 1], with raw logit directed toward bad_credit=1")
    return int(np.flatnonzero(classifier.classes_ == 1)[0])


def load_trusted_model(path: str | Path, *, trusted: bool = False) -> Pipeline:
    """Deserialize only explicitly trusted local artifacts; pickle can execute code."""
    if not trusted:
        raise ValueError(
            "Loading requires trusted=True / --trust-model; never load untrusted pickle"
        )
    model = joblib.load(Path(path))
    validate_model(model)
    return model


def reconstruct_split(
    data_path: str | Path, metadata: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Verify provenance and recreate Phase 1 partitions; discard labels after splitting."""
    expected = {
        "dataset_sha256": sha256_file(data_path),
        "features_used": SCORING_FEATURES,
        "source_target": "1 good, 2 bad",
        "normalized_target": "0 good, 1 bad",
        "excluded_sensitive_from_scoring": sorted(EXCLUDED_FROM_SCORING),
        "python_package_sklearn_version": version("scikit-learn"),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Baseline metadata mismatch: {key}")
    df = load_german_credit(data_path)
    if metadata.get("dataset_rows") != len(df):
        raise ValueError("Baseline metadata mismatch: dataset_rows")
    train, holdout = train_test_split(
        df[SCORING_FEATURES], test_size=0.2, stratify=df[TARGET_COLUMN], random_state=42
    )
    return train.copy(), holdout.copy()


def _check_rows(frame: pd.DataFrame) -> None:
    if list(frame.columns) != SCORING_FEATURES:
        raise ValueError("Inputs must contain exactly the 18 scoring features in Phase 1 order")
    if not 1 <= len(frame) <= MAX_ROWS or not frame.index.is_unique:
        raise ValueError(f"Require 1..{MAX_ROWS} rows with unique source indices")


def sample_background(train: pd.DataFrame, count: int = 100, seed: int = 42) -> pd.DataFrame:
    """Sample without replacement from the supplied training partition only."""
    _check_rows(train)
    if not 1 <= count <= min(len(train), MAX_ROWS):
        raise ValueError("Background count must be positive and no greater than training size")
    return train.sample(n=count, random_state=seed).copy()


def transform_bounded(model: Pipeline, rows: pd.DataFrame) -> np.ndarray:
    _check_rows(rows)
    width = len(model["preprocessor"].get_feature_names_out())
    if width * len(rows) > MAX_CELLS:
        raise ValueError("Transformed input exceeds dense SHAP cell limit")
    transformed = model["preprocessor"].transform(rows)
    dense = transformed.toarray() if sparse.issparse(transformed) else np.asarray(transformed)
    if dense.shape != (len(rows), width) or not np.isfinite(dense).all():
        raise ValueError("Invalid transformed data shape or non-finite values")
    return dense


def feature_groups(preprocessor: ColumnTransformer) -> tuple[list[str], list[str]]:
    """Map each encoded column using fitted selectors, output slices and category counts."""
    names = list(preprocessor.get_feature_names_out())
    groups: list[str | None] = [None] * len(names)
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder":
            if transformer != "drop":
                raise ValueError("Expected remainder='drop'")
            continue
        columns = list(columns)
        if name == "numeric":
            assigned = columns
        elif name == "categorical":
            encoder = transformer.named_steps["onehot"]
            if (
                encoder.drop is not None
                or encoder.min_frequency is not None
                or encoder.max_categories is not None
            ):
                raise ValueError("Expected baseline one-hot encoder without dropped/grouped levels")
            assigned = [
                column
                for column, categories in zip(columns, encoder.categories_, strict=True)
                for _ in categories
            ]
        else:
            raise ValueError(f"Unexpected transformer: {name}")
        output = preprocessor.output_indices_[name]
        indices = list(range(output.start, output.stop))
        if len(indices) != len(assigned):
            raise ValueError("Transformer feature mapping width mismatch")
        for index, column in zip(indices, assigned, strict=True):
            if groups[index] is not None or column not in SCORING_FEATURES:
                raise ValueError("Duplicate or non-scoring feature mapping")
            groups[index] = column
    if any(group is None for group in groups) or set(groups) != set(SCORING_FEATURES):
        raise ValueError("Mapping must cover every encoded column and all 18 scoring features")
    return names, [str(group) for group in groups]


def aggregate_contributions(values: np.ndarray, groups: list[str]) -> np.ndarray:
    """Sum encoded contributions per original feature before taking any absolute values."""
    if (
        values.ndim != 2
        or values.shape[1] != len(groups)
        or set(groups) != set(SCORING_FEATURES)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid contribution shape, mapping or values")
    grouped = np.column_stack(
        [values[:, np.array(groups) == feature].sum(axis=1) for feature in SCORING_FEATURES]
    )
    if not np.allclose(grouped.sum(axis=1), values.sum(axis=1), atol=TOLERANCE, rtol=0):
        raise ValueError("Grouped SHAP contributions do not conserve row totals")
    return grouped


def validate_reconstruction(
    model: Pipeline,
    cases: pd.DataFrame,
    transformed: np.ndarray,
    values: np.ndarray,
    base_values: np.ndarray,
    tolerance: float = TOLERANCE,
) -> dict[str, np.ndarray]:
    """Independently compare SHAP sums to classifier logits and full pipeline probabilities."""
    class_index = validate_model(model)
    if not np.isfinite(tolerance) or not 0 < tolerance <= TOLERANCE:
        raise ValueError("Tolerance must be positive and at most 1e-6")
    if (
        values.shape != transformed.shape
        or base_values.shape != (len(cases),)
        or values.shape[0] != len(cases)
    ):
        raise ValueError("Invalid SHAP attribution/base shape")
    reconstructed = base_values + values.sum(axis=1)
    logits = np.asarray(model["classifier"].decision_function(transformed))
    probabilities = model.predict_proba(cases)[:, class_index]
    reconstructed_probabilities = expit(reconstructed)
    logit_errors = reconstructed - logits
    probability_errors = reconstructed_probabilities - probabilities
    if (
        not np.isfinite(values).all()
        or not np.isfinite(base_values).all()
        or not np.allclose(reconstructed, logits, atol=tolerance, rtol=0)
        or not np.allclose(reconstructed_probabilities, probabilities, atol=tolerance, rtol=0)
    ):
        raise ValueError(
            "SHAP reconstruction failed: logits/probabilities exceed absolute tolerance"
        )
    return {
        "logits": logits,
        "probabilities": probabilities,
        "reconstructed_logits": reconstructed,
        "reconstructed_probabilities": reconstructed_probabilities,
        "logit_errors": logit_errors,
        "probability_errors": probability_errors,
    }


@dataclass
class ExplanationBatch:
    encoded_names: list[str]
    encoded_groups: list[str]
    values: np.ndarray
    base_values: np.ndarray
    grouped_values: np.ndarray
    validation: dict[str, np.ndarray]


def explain_cases(
    model: Pipeline, background: pd.DataFrame, cases: pd.DataFrame
) -> ExplanationBatch:
    validate_model(model)
    if not background.index.intersection(cases.index).empty:
        raise ValueError("Training background and holdout cases must be disjoint")
    background_encoded = transform_bounded(model, background)
    cases_encoded = transform_bounded(model, cases)
    names, groups = feature_groups(model["preprocessor"])
    # Explicit max_samples prevents SHAP silently subsampling the selected background.
    masker = shap.maskers.Independent(background_encoded, max_samples=len(background))
    explainer = shap.LinearExplainer(model["classifier"], masker)
    explanation = explainer(cases_encoded)
    values = np.asarray(explanation.values, dtype=float)
    bases = np.asarray(explanation.base_values, dtype=float)
    validation = validate_reconstruction(model, cases, cases_encoded, values, bases)
    grouped = aggregate_contributions(values, groups)
    return ExplanationBatch(names, groups, values, bases, grouped, validation)


def global_importance(grouped: np.ndarray) -> list[dict[str, Any]]:
    if (
        grouped.ndim != 2
        or grouped.shape[1] != len(SCORING_FEATURES)
        or len(grouped) == 0
        or not np.isfinite(grouped).all()
    ):
        raise ValueError("Expected finite, nonempty per-row contributions for 18 original features")
    importance = np.abs(grouped).mean(axis=0)
    order = np.argsort(-importance, kind="stable")
    return [
        {"feature": SCORING_FEATURES[i], "mean_absolute_grouped_shap": float(importance[i])}
        for i in order
    ]


def local_summary(batch: ExplanationBatch, position: int, row_index: int) -> dict[str, Any]:
    return {
        "source_row_index": int(row_index),
        "probability_bad": float(batch.validation["probabilities"][position]),
        "model_logit": float(batch.validation["logits"][position]),
        "base_logit": float(batch.base_values[position]),
        "shap_sum": float(batch.values[position].sum()),
        "reconstructed_logit": float(batch.validation["reconstructed_logits"][position]),
        "reconstructed_probability": float(
            batch.validation["reconstructed_probabilities"][position]
        ),
        "logit_residual": float(batch.validation["logit_errors"][position]),
        "probability_residual": float(batch.validation["probability_errors"][position]),
        "encoded_contributions": dict(
            zip(batch.encoded_names, batch.values[position].tolist(), strict=True)
        ),
        "grouped_contributions": dict(
            zip(SCORING_FEATURES, batch.grouped_values[position].tolist(), strict=True)
        ),
    }


def save_plots(batch: ExplanationBatch, row_index: int, output_dir: Path) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    local_path = output_dir / "local_waterfall.png"
    global_path = output_dir / "global_importance.png"
    try:
        explanation = shap.Explanation(
            values=batch.grouped_values[0],
            base_values=batch.base_values[0],
            feature_names=SCORING_FEATURES,
        )
        shap.plots.waterfall(explanation, max_display=18, show=False)
        figure = plt.gcf()
        figure.set_size_inches(11, 10)
        plt.xlabel("Class-1 bad-credit log-odds")
        plt.title(f"Holdout row {row_index}: grouped SHAP contributions")
        figure.savefig(local_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close("all")
    ranking = global_importance(batch.grouped_values)
    figure, axis = plt.subplots(figsize=(10, 8))
    try:
        axis.barh(
            [item["feature"] for item in ranking][::-1],
            [item["mean_absolute_grouped_shap"] for item in ranking][::-1],
        )
        axis.set_xlabel("Mean absolute grouped SHAP contribution (log-odds)")
        axis.set_title(f"Class-1 model importance: {len(batch.values)} holdout rows")
        figure.tight_layout()
        figure.savefig(global_path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(figure)
    return {"local_waterfall": local_path.name, "global_bar": global_path.name}


def run_explanations(
    data_path: str | Path,
    model_path: str | Path,
    metadata_path: str | Path,
    output_dir: str | Path,
    *,
    trusted: bool = False,
    background_count: int = 100,
    background_seed: int = 42,
    local_count: int = 20,
    global_count: int = 200,
) -> dict[str, Any]:
    """Run bounded, deterministic explanations without fitting or altering the baseline."""
    if not 1 <= local_count <= global_count <= MAX_ROWS:
        raise ValueError(f"Require 1 <= local_count <= global_count <= {MAX_ROWS}")
    metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    train, holdout = reconstruct_split(data_path, metadata)
    model = load_trusted_model(model_path, trusted=trusted)
    background = sample_background(train, background_count, background_seed)
    cases = holdout.iloc[:global_count].copy()
    batch = explain_cases(model, background, cases)
    output_dir = Path(output_dir)
    inputs = {Path(path).resolve() for path in (data_path, model_path, metadata_path)}
    for filename in ("report.json", "local_waterfall.png", "global_importance.png"):
        if (output_dir / filename).resolve() in inputs:
            raise ValueError("Explanation output must not overwrite an input artifact")
    output_dir.mkdir(parents=True, exist_ok=True)
    plots = save_plots(batch, int(cases.index[0]), output_dir)
    report = {
        "schema_version": "1.0",
        "provenance": {
            "dataset_sha256": sha256_file(data_path),
            "model_sha256": sha256_file(model_path),
            "baseline_metadata_sha256": sha256_file(metadata_path),
            "dataset_rows": metadata["dataset_rows"],
            "model_type": "LogisticRegression",
            "versions": {
                name: version(name)
                for name in (
                    "creditaudit-ai",
                    "scikit-learn",
                    "shap",
                    "numpy",
                    "pandas",
                    "scipy",
                    "matplotlib",
                    "joblib",
                )
            },
            "python_version": platform.python_version(),
        },
        "split": {
            "seed": 42,
            "test_size": 0.2,
            "stratified": True,
            "n_train": len(train),
            "n_holdout": len(holdout),
        },
        "background": {
            "seed": background_seed,
            "count": len(background),
            "source_row_indices": [int(i) for i in background.index],
            "selection": "training-only sample without replacement",
        },
        "class_direction": {
            "label": 1,
            "name": "bad_credit",
            "probability_column": validate_model(model),
        },
        "units": "class-1 raw log-odds",
        "method": "LinearExplainer with Independent masker (interventional)",
        "absolute_tolerance": TOLERANCE,
        "encoded_to_original": dict(zip(batch.encoded_names, batch.encoded_groups, strict=True)),
        "local_case_indices": [int(i) for i in cases.index[:local_count]],
        "cases": [local_summary(batch, i, index) for i, index in enumerate(cases.index)],
        "global_summary": {
            "count": len(cases),
            "selection": "first rows in reconstructed holdout order",
            "definition": "mean(abs(sum(encoded SHAP per original feature per row)))",
            "ranking": global_importance(batch.grouped_values),
        },
        "validation": {
            "all_passed": True,
            "max_absolute_logit_residual": float(np.abs(batch.validation["logit_errors"]).max()),
            "max_absolute_probability_residual": float(
                np.abs(batch.validation["probability_errors"]).max()
            ),
        },
        "plots": plots,
        "disclaimer": DISCLAIMER,
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/german.data")
    parser.add_argument("--model", default="artifacts/baseline_logreg.joblib")
    parser.add_argument("--metadata", default="artifacts/metadata.json")
    parser.add_argument("--out", default="artifacts/explain")
    parser.add_argument("--trust-model", action="store_true", help="Only for trusted local pickle")
    parser.add_argument("--background-count", type=int, default=100)
    parser.add_argument("--background-seed", type=int, default=42)
    parser.add_argument("--local-count", type=int, default=20)
    parser.add_argument("--global-count", type=int, default=200)
    args = parser.parse_args()
    report = run_explanations(
        args.data,
        args.model,
        args.metadata,
        args.out,
        trusted=args.trust_model,
        background_count=args.background_count,
        background_seed=args.background_seed,
        local_count=args.local_count,
        global_count=args.global_count,
    )
    print(json.dumps(report["validation"], indent=2))
    print(f"Validated {len(report['cases'])} holdout explanations; saved to {args.out}/")


if __name__ == "__main__":
    main()
