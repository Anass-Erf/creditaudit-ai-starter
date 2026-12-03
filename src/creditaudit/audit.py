"""Read-only holdout fairness and noncertifying regulatory evidence CLI."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from creditaudit.audit_policy import AuditPolicy
from creditaudit.counterfactual import atomic_write, predict_bad
from creditaudit.data import SCORING_FEATURES, TARGET_COLUMN, load_german_credit
from creditaudit.explain import load_trusted_model, reconstruct_split, sha256_file
from creditaudit.fairness import assess_fairness, extract_groups, public_report
from creditaudit.model import evaluate
from creditaudit.regulatory import (
    Evidence,
    check_counterfactual_evidence,
    check_shap_evidence,
    regulatory_report,
)

DISCLAIMER = (
    "Research and decision support only. Model predicts good/bad credit risk, not a loan "
    "decision or established default probability. No automated credit decision is made "
    "by this audit. No human sign-off, causal fairness finding or legal compliance certification."
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def object_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def optional_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return result


def minimization_check(value: Any) -> bool:
    forbidden = {
        "age",
        "personal_status_sex",
        "source_row_index",
        "source_row_indices",
        "training_indices",
        "holdout_indices",
        "selected_query_ids",
        "cases",
        "reviewer_name",
        "reviewer_id",
    }
    if isinstance(value, dict):
        return not forbidden.intersection(value) and all(
            minimization_check(v) for v in value.values()
        )
    if isinstance(value, list):
        return all(minimization_check(v) for v in value)
    return True


def score_holdout(model, scoring: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if list(scoring.columns) != SCORING_FEATURES:
        raise ValueError("Scoring must receive exactly the 18 scoring features")
    prediction, score = predict_bad(model, scoring)
    if not np.array_equal(prediction, (score >= 0.5).astype(int)):
        raise ValueError("Pipeline prediction disagrees with the fixed Phase 1 threshold")
    return prediction, score


def run_audit(
    data_path: str | Path = "data/raw/german.data",
    model_path: str | Path = "artifacts/baseline_logreg.joblib",
    metadata_path: str | Path = "artifacts/metadata.json",
    output_dir: str | Path = "artifacts/audit",
    *,
    trusted: bool = False,
    policy: AuditPolicy | None = None,
) -> dict[str, Any]:
    policy = policy or AuditPolicy()
    data_path, model_path, metadata_path = map(Path, (data_path, model_path, metadata_path))
    root = model_path.parent.resolve()
    output = Path(output_dir).resolve()
    if output == root or any(
        output.is_relative_to(root / name) for name in ("explain", "counterfactual")
    ):
        raise ValueError("Audit outputs must not overwrite previous phase directories")
    protected = [model_path, metadata_path, root / "metrics.json"]
    protected += [
        p for name in ("explain", "counterfactual") for p in (root / name).rglob("*") if p.is_file()
    ]
    protected = sorted(set(p.resolve() for p in protected if p.is_file()))
    filenames = ("fairness.json", "fairness_public.json", "regulatory.json", "summary.json")
    for name in filenames:
        if (output / name).resolve() in [*protected, data_path.resolve()]:
            raise ValueError("Output overlaps protected input")
        if (output / name).exists():
            prior = optional_json(output / name)
            if prior.get("audit_policy_version") != policy.version:
                raise ValueError("Refusing to overwrite an unrelated report")
    before = {
        str(p.relative_to(root)) if p.is_relative_to(root) else p.name: sha256_file(p)
        for p in protected
    }
    model = load_trusted_model(model_path, trusted=trusted)
    model_state = joblib.hash(model)
    metadata = optional_json(metadata_path)
    training, holdout = reconstruct_split(data_path, metadata)
    data_hash, model_hash = sha256_file(data_path), sha256_file(model_path)
    shap_report = optional_json(root / "explain/report.json")
    cf_report = optional_json(root / "counterfactual/report.json")
    # Existing phase outputs bind this audit to the saved baseline, not a substituted model.
    if shap_report is not None:
        provenance = shap_report.get("provenance", {})
        if (
            provenance.get("dataset_sha256") != data_hash
            or provenance.get("model_sha256") != model_hash
        ):
            raise ValueError("Phase 2 model/dataset provenance mismatch")
    if cf_report is not None:
        digests = cf_report.get("artifact_integrity", {}).get("before", {})
        candidates = [digest for path, digest in digests.items() if path.endswith(model_path.name)]
        if candidates != [model_hash] or cf_report.get("dataset_sha256") != data_hash:
            raise ValueError("Phase 3 model/dataset provenance mismatch")
    df = load_german_credit(data_path)
    scoring = holdout.loc[:, SCORING_FEATURES].copy()
    attributes = df.loc[holdout.index, ["age", "personal_status_sex"]].copy()
    labels = df.loc[holdout.index, TARGET_COLUMN].copy()
    prediction, scores = score_holdout(model, scoring)
    metrics = optional_json(root / "metrics.json")
    if metrics is None or metrics.get("decision_threshold") != 0.5:
        raise ValueError("Missing or changed baseline threshold evidence")
    actual = evaluate(model, scoring, labels)
    if any(metrics.get(key) != value for key, value in actual.items()):
        raise ValueError("Saved baseline held-out metrics do not match unchanged model")
    if metrics.get("n_train") != len(training) or metrics.get("n_test") != len(holdout):
        raise ValueError("Saved split sizes do not match reconstructed split")
    fairness = assess_fairness(
        labels,
        pd.Series(prediction, index=holdout.index),
        pd.Series(scores, index=holdout.index),
        extract_groups(attributes),
        policy,
    )
    shared = public_report(fairness)
    evidence = {
        "AUD-001": Evidence(
            "PASS",
            ("dataset/metadata SHA-256 verified", "seed-42 split reconstructed"),
            "Provenance verified; original metadata does not attest signed training history.",
        ),
        "AUD-002": Evidence(
            "PASS",
            ("saved held-out evaluation reproduced", "predict and 0.5 threshold agree"),
            "Original fitted pipeline reused; no tuning or fitting.",
        ),
        "AUD-003": check_shap_evidence(
            shap_report, model, training, holdout, data_hash, model_hash
        ),
        "AUD-004": check_counterfactual_evidence(
            cf_report, model, training, holdout, data_hash, model_hash
        ),
        "AUD-005": Evidence(
            "PASS",
            (
                "Fairlearn/count checks passed",
                "group and disparity bootstrap intervals",
            ),
            "Computed metrics, support flags and bootstrap counts; no fairness certification.",
        ),
        "AUD-007": Evidence(
            "PASS" if minimization_check(shared) else "FAIL",
            ("aggregate-only schema checked", "public complementary suppression applied"),
            "Public output contains no row IDs, raw audit attributes or membership lists.",
        ),
        "AUD-008": Evidence(
            "PASS",
            ("audit produces aggregate JSON only", "research disclaimer attached"),
            "No lending decision in this audit; external deployment behavior not assessed.",
        ),
    }
    for rule_id, path in (
        ("AUD-003", root / "explain/report.json"),
        ("AUD-004", root / "counterfactual/report.json"),
    ):
        if path.is_file():
            evidence[rule_id] = replace(
                evidence[rule_id],
                evidence_found=(
                    *evidence[rule_id].evidence_found,
                    f"{path.parent.name}/{path.name} SHA-256 {sha256_file(path)}",
                ),
            )
    regulatory = regulatory_report(evidence)
    after = {
        str(p.relative_to(root)) if p.is_relative_to(root) else p.name: sha256_file(p)
        for p in protected
    }
    if before != after or joblib.hash(model) != model_state:
        raise RuntimeError("Prior artifacts or fitted model changed during audit")
    common = {
        "audit_policy_version": policy.version,
        "dataset_sha256": data_hash,
        "model_sha256": model_hash,
        "metadata_sha256": sha256_file(metadata_path),
        "threshold": 0.5,
        "class_semantics": {"0": "good_credit", "1": "bad_credit"},
        "split_identity": {
            "seed": 42,
            "test_size": 0.2,
            "stratified": True,
            "n_train": len(training),
            "n_holdout": len(holdout),
            "training_index_sha256": object_hash(training.index.tolist()),
            "holdout_index_sha256": object_hash(holdout.index.tolist()),
        },
        "versions": {
            name: version(name)
            for name in ("creditaudit-ai", "fairlearn", "scikit-learn", "numpy", "pandas", "shap")
        },
        "python_version": platform.python_version(),
    }
    fairness.update(common)
    shared.update(common)
    regulatory.update(common)
    reports = {
        "fairness.json": fairness,
        "fairness_public.json": shared,
        "regulatory.json": regulatory,
    }
    summary = {
        **common,
        "schema_version": "1.0",
        "report_type": "audit_summary",
        "policy": asdict(policy),
        "artifact_integrity": {"before": before, "after": after, "unchanged": True},
        "regulatory_status_counts": regulatory["status_counts"],
        "human_review": "REVIEW_REQUIRED: no reviewer record supplied",
        "report_hashes": {
            name: hashlib.sha256(canonical_json(report).encode()).hexdigest()
            for name, report in reports.items()
        },
        "disclaimer": DISCLAIMER,
    }
    if not all(minimization_check(report) for report in (shared, regulatory, summary)):
        raise ValueError("Public report data minimization failed")
    reports["summary.json"] = summary
    output.mkdir(parents=True, exist_ok=True)
    for name, report in reports.items():
        atomic_write(output / name, canonical_json(report))
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/german.data")
    parser.add_argument("--model", default="artifacts/baseline_logreg.joblib")
    parser.add_argument("--metadata", default="artifacts/metadata.json")
    parser.add_argument("--out", default="artifacts/audit")
    parser.add_argument("--trust-model", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-group-n", type=int, default=20)
    parser.add_argument("--min-class-n", type=int, default=5)
    parser.add_argument("--public-min-n", type=int, default=10)
    args = parser.parse_args()
    policy = AuditPolicy(
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        min_group_n=args.min_group_n,
        min_class_n=args.min_class_n,
        public_min_n=args.public_min_n,
    )
    reports = run_audit(
        args.data, args.model, args.metadata, args.out, trusted=args.trust_model, policy=policy
    )
    print(
        canonical_json(
            {
                "holdout_n": reports["fairness.json"]["overall"]["n"],
                "regulatory": reports["regulatory.json"]["status_counts"],
                "artifact_integrity": "unchanged",
            }
        )
    )
    print(f"Saved read-only research audit to {args.out}/")


if __name__ == "__main__":
    main()
