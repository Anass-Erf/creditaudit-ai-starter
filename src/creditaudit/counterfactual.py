"""Bounded DiCE search and independent raw-feature counterfactual auditing."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import random
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import joblib
import numpy as np
import pandas as pd

from creditaudit.constraints import ConstraintPolicy, build_policy, constraint_errors, schema_errors
from creditaudit.data import NUMERIC_FEATURES, SCORING_FEATURES, TARGET_COLUMN, load_german_credit
from creditaudit.explain import load_trusted_model, reconstruct_split, sha256_file

DISCLAIMER = (
    "Research-only model prediction flips, not loan approvals or financial advice. "
    "Actionability and causal effects are not established. Changing duration without "
    "recomputing installment features does not establish economic consistency. "
    "Amounts retain the original dataset scale, not MAD or EUR. "
    "No valid candidate within this finite search is not proof that none exists."
)


class Predictor(Protocol):
    classes_: np.ndarray

    def predict(self, data: pd.DataFrame) -> np.ndarray: ...

    def predict_proba(self, data: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class SearchSettings:
    max_cases: int = 10
    total_cfs: int = 3
    attempts: int = 3
    sample_size: int = 1000
    seed: int = 42

    def __post_init__(self) -> None:
        for name, upper in (
            ("max_cases", 10),
            ("total_cfs", 3),
            ("attempts", 5),
            ("sample_size", 5000),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"{name} must be an integer in 1..{upper}")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in 0..2**32-1")


def predict_bad(model: Predictor, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Resolve class 1 by label, including models exposing reversed class columns."""
    classes = np.asarray(model.classes_)
    if classes.shape != (2,) or set(classes.tolist()) != {0, 1}:
        raise ValueError("Expected binary class labels 0 and 1")
    column = int(np.flatnonzero(classes == 1)[0])
    probabilities = np.asarray(model.predict_proba(frame), dtype=float)
    predictions = np.asarray(model.predict(frame))
    if (
        probabilities.shape != (len(frame), 2)
        or predictions.shape != (len(frame),)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or (probabilities > 1).any()
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-8, rtol=0)
        or not set(predictions.tolist()) <= {0, 1}
    ):
        raise ValueError("Invalid model predictions/probabilities")
    return predictions, probabilities[:, column]


def _native(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def validate_candidate(
    model: Predictor,
    original: pd.Series,
    candidate: pd.Series,
    policy: ConstraintPolicy,
) -> dict[str, Any]:
    """Never trust DiCE's outcome column, feasibility checks, or claimed probability."""
    query_errors = schema_errors(original, policy)
    errors = schema_errors(candidate, policy)
    result: dict[str, Any] = {
        "accepted": False,
        "constraints_passed": False,
        "prediction_flip": False,
        "rejection_reasons": [],
        "p_bad_before": None,
        "p_bad_after": None,
        "delta_p_bad": None,
        "changed_fields": {},
        "l0": None,
        "actionability": "NOT_ESTABLISHED",
    }
    if query_errors:
        result["rejection_reasons"] = [f"QUERY:{reason}" for reason in query_errors]
        return result
    before_class, before_prob = predict_bad(model, original.to_frame().T)
    result["p_bad_before"] = float(before_prob[0])
    if errors:
        result["rejection_reasons"] = errors
        return result
    constraints = constraint_errors(original, candidate, policy)
    result["constraints_passed"] = not constraints
    errors.extend(constraints)
    changes = {
        name: {"before": _native(original[name]), "after": _native(candidate[name])}
        for name in SCORING_FEATURES
        if original[name] != candidate[name]
    }
    result["changed_fields"] = changes
    result["l0"] = len(changes)
    after_class, after_prob = predict_bad(model, candidate.to_frame().T)
    result["p_bad_after"] = float(after_prob[0])
    result["delta_p_bad"] = float(after_prob[0] - before_prob[0])
    if before_class[0] != 1:
        errors.append("QUERY_NOT_PREDICTED_BAD")
    flip = bool(before_class[0] == 1 and after_class[0] == 0 and after_prob[0] < policy.threshold)
    result["prediction_flip"] = flip
    if not flip:
        errors.append("NO_PREDICTION_FLIP")
    result["rejection_reasons"] = errors
    result["accepted"] = not errors
    return result


def select_cases(
    model: Predictor,
    holdout: pd.DataFrame,
    maximum: int,
    row_id: int | None = None,
) -> tuple[list[int], int]:
    predictions, _ = predict_bad(model, holdout)
    eligible = [
        int(index)
        for index, prediction in zip(holdout.index, predictions, strict=True)
        if prediction == 1
    ]
    if row_id is not None:
        if row_id not in holdout.index:
            raise ValueError("Requested source row must belong to the verified holdout")
        return [row_id], len(eligible)
    return eligible[:maximum], len(eligible)


class DiceGenerator:
    """Serial adapter: raw training data and the original fitted sklearn pipeline."""

    def __init__(self, model: Predictor, reference: pd.DataFrame):
        import dice_ml

        if list(reference.columns) != [*SCORING_FEATURES, TARGET_COLUMN]:
            raise ValueError("DiCE reference schema mismatch")
        if not set(reference[TARGET_COLUMN].unique()) <= {0, 1}:
            raise ValueError("DiCE reference requires normalized binary outcomes")
        self.reference = reference.copy(deep=True)
        data = dice_ml.Data(
            dataframe=self.reference.copy(deep=True),
            continuous_features=NUMERIC_FEATURES,
            outcome_name=TARGET_COLUMN,
            continuous_features_precision={name: 0 for name in NUMERIC_FEATURES},
        )
        self.explainer = dice_ml.Dice(
            data, dice_ml.Model(model=model, backend="sklearn"), method="random"
        )

    def generate(
        self,
        query: pd.DataFrame,
        policy: ConstraintPolicy,
        settings: SearchSettings,
        seed: int,
    ) -> pd.DataFrame:
        from raiutils.exceptions import UserConfigValidationException

        upper = min(policy.amount_bounds[1], int(query.iloc[0].credit_amount))
        if upper < policy.amount_bounds[0]:
            return pd.DataFrame(columns=SCORING_FEATURES)
        # DiCE 0.12 seeds Python/NumPy global RNGs and pandas uses the latter.
        # Restore the caller's states even when generation fails; use this adapter serially.
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            try:
                result = self.explainer.generate_counterfactuals(
                    query.copy(deep=True),
                    total_CFs=settings.total_cfs,
                    desired_class=0,
                    features_to_vary=list(policy.mutable_features),
                    permitted_range={
                        "credit_amount": [policy.amount_bounds[0], upper],
                        "duration": list(policy.duration_bounds),
                    },
                    random_seed=seed,
                    sample_size=settings.sample_size,
                    stopping_threshold=policy.threshold,
                    posthoc_sparsity_param=0,
                    verbose=False,
                )
            except UserConfigValidationException as exc:
                if str(exc).startswith("No counterfactuals found for any of the query points"):
                    return pd.DataFrame(columns=SCORING_FEATURES)
                raise
            frame = result.cf_examples_list[0].final_cfs_df
            if frame is None:
                return pd.DataFrame(columns=SCORING_FEATURES)
            # Remove only DiCE's documented output column; retain unexpected columns for rejection.
            return frame.drop(columns=[TARGET_COLUMN], errors="ignore").copy(deep=True)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def audit_case(
    model: Predictor,
    query: pd.Series,
    policy: ConstraintPolicy,
    generator: Any,
    settings: SearchSettings,
) -> dict[str, Any]:
    case: dict[str, Any] = {
        "source_row_index": int(query.name),
        "status": "INVALID_INPUT",
        "eligible": False,
        "p_bad_before": None,
        "candidates": [],
        "attempts": [],
        "input_errors": schema_errors(query, policy),
        "generation_runtime_seconds": 0.0,
        "actionability": "NOT_ESTABLISHED",
    }
    if case["input_errors"]:
        return case
    prediction, probability = predict_bad(model, query.to_frame().T)
    case["p_bad_before"] = float(probability[0])
    case["eligible"] = bool(prediction[0] == 1)
    if not case["eligible"]:
        case["status"] = "ALREADY_TARGET"
        return case
    accepted_keys: set[tuple] = set()
    for attempt in range(settings.attempts):
        seed = (settings.seed + int(query.name) * settings.attempts + attempt) % 2**32
        started = perf_counter()
        try:
            remaining = replace(settings, total_cfs=settings.total_cfs - len(accepted_keys))
            proposed = generator.generate(query.to_frame().T, policy, remaining, seed)
            if not isinstance(proposed, pd.DataFrame):
                raise TypeError("Generator must return a DataFrame")
            runtime = perf_counter() - started
            case["generation_runtime_seconds"] += runtime
            case["attempts"].append(
                {"seed": seed, "proposed": len(proposed), "runtime_seconds": runtime, "error": None}
            )
            for _, candidate in proposed.iterrows():
                finding = validate_candidate(model, query, candidate, policy)
                if finding["accepted"]:
                    key = tuple(candidate[name] for name in SCORING_FEATURES)
                    if key in accepted_keys:
                        finding["accepted"] = False
                        finding["rejection_reasons"].append("DUPLICATE_CANDIDATE")
                    else:
                        accepted_keys.add(key)
                finding["attempt"] = attempt + 1
                finding["candidate_number"] = len(case["candidates"]) + 1
                case["candidates"].append(finding)
        except Exception as exc:
            # A failed search is an explicit error, never silently treated as no solution.
            runtime = perf_counter() - started
            if len(case["attempts"]) <= attempt:
                case["generation_runtime_seconds"] += runtime
                case["attempts"].append(
                    {"seed": seed, "proposed": 0, "runtime_seconds": runtime, "error": None}
                )
            case["attempts"][-1]["error"] = f"{type(exc).__name__}: {exc}"
            case["status"] = "GENERATION_ERROR"
            return case
        if len(accepted_keys) >= settings.total_cfs:
            break
    case["status"] = "SUCCESS" if accepted_keys else "NO_VALID_CANDIDATE_FOUND"
    return case


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    candidates = [candidate for case in cases for candidate in case["candidates"]]
    valid = [candidate for candidate in candidates if candidate["accepted"]]
    checked = [candidate for candidate in candidates if candidate["p_bad_after"] is not None]
    eligible = sum(case["eligible"] for case in cases)
    successful = sum(case["status"] == "SUCCESS" for case in cases)
    return {
        "selected_cases": len(cases),
        "eligible_cases": eligible,
        "attempted_cases": sum(bool(case["attempts"]) for case in cases),
        "successful_cases": successful,
        "coverage": successful / eligible if eligible else None,
        "case_status_counts": dict(Counter(case["status"] for case in cases)),
        "proposed_candidates": len(candidates),
        "validated_candidates": len(valid),
        "rejected_candidates": len(candidates) - len(valid),
        "rejection_reason_counts": dict(
            Counter(reason for candidate in candidates for reason in candidate["rejection_reasons"])
        ),
        "prediction_flip_numerator": sum(candidate["prediction_flip"] for candidate in checked),
        "prediction_flip_denominator": len(checked),
        "prediction_flip_rate": (
            sum(candidate["prediction_flip"] for candidate in checked) / len(checked)
            if checked
            else None
        ),
        "mean_l0_valid": float(np.mean([c["l0"] for c in valid])) if valid else None,
        "median_l0_valid": float(np.median([c["l0"] for c in valid])) if valid else None,
        "mean_absolute_probability_reduction_valid": (
            float(np.mean([abs(c["delta_p_bad"]) for c in valid])) if valid else None
        ),
        "generation_runtime_seconds": sum(case["generation_runtime_seconds"] for case in cases),
    }


def artifact_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path.resolve()): sha256_file(path) for path in sorted(set(paths))}


def atomic_write(path: Path, text: str) -> None:
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = handle.name
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and Path(temporary).exists():
            Path(temporary).unlink()


def write_reports(report: dict[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(
        [
            "source_row_index",
            "status",
            "p_bad_before",
            "proposed",
            "validated",
            "generation_runtime_seconds",
        ]
    )
    for case in report["cases"]:
        writer.writerow(
            [
                case["source_row_index"],
                case["status"],
                case["p_bad_before"],
                len(case["candidates"]),
                sum(c["accepted"] for c in case["candidates"]),
                case["generation_runtime_seconds"],
            ]
        )
    atomic_write(output / "summary.csv", text.getvalue())
    atomic_write(output / "report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")


def run_counterfactuals(
    data_path: str | Path = "data/raw/german.data",
    model_path: str | Path = "artifacts/baseline_logreg.joblib",
    metadata_path: str | Path = "artifacts/metadata.json",
    output_dir: str | Path = "artifacts/counterfactual",
    *,
    trusted: bool = False,
    settings: SearchSettings | None = None,
    row_id: int | None = None,
) -> dict[str, Any]:
    settings = settings or SearchSettings()
    output = Path(output_dir).resolve()
    model_path, metadata_path, data_path = Path(model_path), Path(metadata_path), Path(data_path)
    phase2_dir = model_path.parent / "explain"
    protected = [
        model_path,
        metadata_path,
        model_path.parent / "metrics.json",
        *[path for path in phase2_dir.rglob("*") if path.is_file()],
    ]
    protected = [path for path in protected if path.is_file()]
    if output == model_path.parent.resolve() or output.is_relative_to(phase2_dir.resolve()):
        raise ValueError("Output must not overwrite Phase 1/2 artifact directories")
    for name in ("report.json", "summary.csv"):
        if (output / name).resolve() in {path.resolve() for path in [*protected, data_path]}:
            raise ValueError("Output overlaps protected input artifacts")
    if (output / "report.json").exists():
        previous = json.loads((output / "report.json").read_text())
        if previous.get("report_type") != "counterfactual_audit":
            raise ValueError("Refusing to overwrite a report from another phase")
    before = artifact_hashes(protected)
    model = load_trusted_model(model_path, trusted=trusted)
    model_before = joblib.hash(model)
    metadata = json.loads(metadata_path.read_text())
    training, holdout = reconstruct_split(data_path, metadata)
    policy = build_policy(training)
    # Only training labels are attached to the reference table after the existing split check.
    reference = training.copy()
    reference[TARGET_COLUMN] = load_german_credit(data_path).loc[training.index, TARGET_COLUMN]
    selected, eligible_count = select_cases(model, holdout, settings.max_cases, row_id)
    generator = DiceGenerator(model, reference)
    cases = [
        audit_case(model, holdout.loc[index], policy, generator, settings) for index in selected
    ]
    # Selection already scored these rows. A policy-invalid query must not disappear
    # from the predicted-bad coverage denominator (e.g. an unseen frozen category).
    for case in cases:
        if case["status"] == "INVALID_INPUT":
            prediction, probability = predict_bad(model, holdout.loc[[case["source_row_index"]]])
            case["eligible"] = bool(prediction[0] == 1)
            case["p_bad_before"] = float(probability[0])
    after = artifact_hashes(protected)
    if before != after or joblib.hash(model) != model_before:
        raise RuntimeError("Baseline artifact or in-memory fitted model changed during generation")
    report = {
        "report_type": "counterfactual_audit",
        "schema_version": "1.0",
        "dataset_sha256": sha256_file(data_path),
        "artifact_integrity": {"before": before, "after": after, "unchanged": True},
        "versions": {
            name: version(name)
            for name in ("creditaudit-ai", "dice-ml", "scikit-learn", "pandas", "numpy", "joblib")
        },
        "python_version": platform.python_version(),
        "split": {
            "seed": 42,
            "test_size": 0.2,
            "training_indices": [int(i) for i in training.index],
            "holdout_indices": [int(i) for i in holdout.index],
        },
        "policy": policy.to_dict(),
        "generator": {
            "method": "random",
            **asdict(settings),
            "desired_class": 0,
            "stopping_threshold": 0.5,
            "posthoc_sparsity_param": 0,
            "seed_formula": "(seed + source_row_index * attempts + attempt_zero_based) % 2**32",
            "rng": "Python/NumPy state seeded per call and restored; serial execution only",
        },
        "holdout_rows_checked": len(holdout),
        "eligible_holdout_rows": eligible_count,
        "selected_query_ids": selected,
        "cases": cases,
        "measurements": summarize(cases),
        "disclaimer": DISCLAIMER,
    }
    write_reports(report, output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/german.data")
    parser.add_argument("--model", default="artifacts/baseline_logreg.joblib")
    parser.add_argument("--metadata", default="artifacts/metadata.json")
    parser.add_argument("--out", default="artifacts/counterfactual")
    parser.add_argument("--trust-model", action="store_true")
    parser.add_argument("--max-cases", type=int, default=10)
    parser.add_argument("--total-cfs", type=int, default=3)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--row-id", type=int)
    args = parser.parse_args()
    settings = SearchSettings(
        args.max_cases, args.total_cfs, args.attempts, args.sample_size, args.seed
    )
    report = run_counterfactuals(
        args.data,
        args.model,
        args.metadata,
        args.out,
        trusted=args.trust_model,
        settings=settings,
        row_id=args.row_id,
    )
    print(json.dumps(report["measurements"], indent=2))
    print(f"Saved counterfactual audit to {args.out}/")


if __name__ == "__main__":
    main()
