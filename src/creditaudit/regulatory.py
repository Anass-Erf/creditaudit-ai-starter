"""Deterministic evidence checks. Engineering PASS is never legal certification."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from creditaudit.constraints import build_policy
from creditaudit.counterfactual import summarize, validate_candidate
from creditaudit.data import SCORING_FEATURES
from creditaudit.explain import feature_groups, transform_bounded, validate_reconstruction

REGISTRY_VERSION = "evidence-registry-1.0"
SOURCE_REVIEW_DATE = "2026-12-03"
MA_URL = "https://www.dgssi.gov.ma/sites/default/files/legislative/brochure/2023-07/loi%2009-08.pdf"
GDPR_URL = "https://eur-lex.europa.eu/eli/reg/2016/679/oj"
AI_URL = "https://eur-lex.europa.eu/eli/reg/2024/1689/oj"


@dataclass(frozen=True)
class Evidence:
    finding: Literal["PASS", "FAIL", "REVIEW_REQUIRED", "NOT_ASSESSED"]
    evidence_found: tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class Rule:
    rule_id: str
    jurisdiction: str
    title: str
    source_url: str
    legal_reference: str
    applicability: Literal["applicable", "reference_only", "unknown", "out_of_scope"]
    evidence_required: tuple[str, ...]
    limitations: str
    rule_version: str = REGISTRY_VERSION
    kind: str = "engineering_control"


TITLES = (
    "Provenance and reproducibility",
    "Frozen model and threshold",
    "SHAP validation evidence",
    "Constrained counterfactual validation evidence",
    "Subgroup metrics and uncertainty",
    "Human-review evidence",
    "Output data minimization",
    "Research-only decision support",
)
REQUIREMENTS = (
    ("dataset/metadata verification", "split identity", "artifact hashes"),
    ("unchanged fitted model", "saved evaluation reproduced", "threshold 0.5"),
    ("same-model/dataset SHAP report", "per-case reconstruction checks"),
    ("same-model/dataset counterfactual report", "policy identity", "accepted-candidate replay"),
    ("Fairlearn/count agreement", "denominators and support flags", "bootstrap intervals"),
    ("actual attributable reviewer record",),
    ("aggregate-only public schema", "small-cell suppression"),
    ("research labels", "no decision output in this audit execution"),
)
RULES = tuple(
    Rule(
        f"AUD-{i:03}",
        "internal",
        title,
        "docs/PHASE_04_FAIRNESS_REGULATORY.md",
        "Internal engineering evidence control; not a legal obligation",
        "applicable",
        required,
        "Checks this audit's supplied artifacts only, not organizational compliance.",
    )
    for i, (title, required) in enumerate(zip(TITLES, REQUIREMENTS, strict=True), 1)
) + (
    Rule(
        "LAW-MA-011",
        "Morocco",
        "Certain solely automated decisions",
        MA_URL,
        "Loi 09-08 Article 11; BO 5714 p.349 (PDF page 5)",
        "unknown",
        ("deployment/legal scope", "decision procedure", "Article 11 qualifications assessed"),
        "No deployment/legal context supplied; developer location establishes no scope.",
        kind="legal_reference",
    ),
    Rule(
        "LAW-EU-022",
        "EU comparison",
        "Automated individual decision-making",
        GDPR_URL,
        "GDPR Article 22(1), (2)(a)-(c), (3), (4)",
        "reference_only",
        ("EU scope established", "exceptions and safeguards assessed", "human procedures"),
        "Comparison only. Direct EUR-Lex access challenged; official indexed provisions inspected.",
        kind="legal_reference",
    ),
    Rule(
        "LAW-EU-AIA",
        "EU comparison",
        "Creditworthiness and high-risk system requirements",
        AI_URL,
        "Regulation (EU) 2024/1689 Annex III 5(b); Articles 9, 14, 113",
        "reference_only",
        (
            "scope/classification",
            "current application dates",
            "risk management and oversight evidence",
        ),
        "Commission service desk Article 113 reviewed: Annex III requirements from 2027-12-02; "
        "EUR-Lex access challenged. No scope or conformity determination.",
        kind="legal_reference",
    ),
)


def regulatory_report(evidence: dict[str, Evidence]) -> dict[str, Any]:
    findings = []
    for rule in RULES:
        if rule.kind == "legal_reference":
            item = Evidence(
                "REVIEW_REQUIRED" if rule.applicability == "unknown" else "NOT_ASSESSED",
                ("docs/REGULATORY_SOURCES.md", f"source review {SOURCE_REVIEW_DATE}"),
                "Official references documented; deployment and legal scope unestablished.",
            )
        elif rule.rule_id == "AUD-006":
            item = Evidence(
                "REVIEW_REQUIRED",
                (),
                "No actual reviewer record supplied. No human sign-off claimed or simulated.",
            )
        else:
            item = evidence.get(
                rule.rule_id, Evidence("NOT_ASSESSED", (), "Required evidence missing.")
            )
        findings.append({**asdict(rule), **asdict(item)})
    return {
        "schema_version": "1.0",
        "report_type": "regulatory_evidence",
        "registry_version": REGISTRY_VERSION,
        "source_review_date": SOURCE_REVIEW_DATE,
        "findings": findings,
        "status_counts": dict(Counter(item["finding"] for item in findings)),
        "disclaimer": "PASS denotes internal evidence only, never legal compliance. "
        "No legal certification, approval, or human sign-off is produced.",
    }


def check_shap_evidence(
    report: dict | None,
    model,
    training: pd.DataFrame,
    holdout: pd.DataFrame,
    dataset_hash: str,
    model_hash: str,
) -> Evidence:
    if report is None:
        return Evidence("NOT_ASSESSED", (), "Phase 2 report missing.")
    try:
        provenance = report["provenance"]
        if provenance["dataset_sha256"] != dataset_hash or provenance["model_sha256"] != model_hash:
            raise ValueError("SHAP model/dataset provenance mismatch")
        background = report["background"]["source_row_indices"]
        if (
            not background
            or len(background) != len(set(background))
            or len(background) != report["background"]["count"]
            or not set(background) <= set(training.index)
        ):
            raise ValueError("SHAP background is not a unique training-only sample")
        cases = report["cases"]
        indices = [case["source_row_index"] for case in cases]
        if (
            not indices
            or len(indices) != len(set(indices))
            or not set(indices) <= set(holdout.index)
        ):
            raise ValueError("Invalid SHAP held-out cases")
        names, groups = feature_groups(model["preprocessor"])
        if report["encoded_to_original"] != dict(zip(names, groups, strict=True)):
            raise ValueError("SHAP feature mapping mismatch")
        values = np.array(
            [[case["encoded_contributions"][name] for name in names] for case in cases]
        )
        bases = np.array([case["base_logit"] for case in cases])
        rows = holdout.loc[indices, SCORING_FEATURES]
        checked = validate_reconstruction(
            model, rows, transform_bounded(model, rows), values, bases
        )
        if report["validation"]["all_passed"] is not True:
            raise ValueError("Stored SHAP validation failed")
        for i, case in enumerate(cases):
            if set(case["encoded_contributions"]) != set(names):
                raise ValueError("SHAP encoded-feature schema mismatch")
            if set(case["grouped_contributions"]) != set(SCORING_FEATURES):
                raise ValueError("SHAP grouped feature mismatch")
            for name in SCORING_FEATURES:
                grouped = values[i, np.array(groups) == name].sum()
                if not np.isclose(grouped, case["grouped_contributions"][name], atol=1e-6, rtol=0):
                    raise ValueError("SHAP grouped attribution mismatch")
            if not np.isclose(
                checked["probabilities"][i], case["probability_bad"], atol=1e-6, rtol=0
            ):
                raise ValueError("SHAP stored probability mismatch")
        return Evidence(
            "PASS",
            (f"{len(cases)} same-model held-out reconstructions rechecked",),
            "Stored encoded/grouped contributions reconstruct the unchanged pipeline. "
            "This is not a causal or legal explanation certification.",
        )
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return Evidence("FAIL", (), f"Phase 2 evidence rejected: {exc}")


def check_counterfactual_evidence(
    report: dict | None,
    model,
    training: pd.DataFrame,
    holdout: pd.DataFrame,
    dataset_hash: str,
    model_hash: str,
) -> Evidence:
    if report is None:
        return Evidence("NOT_ASSESSED", (), "Phase 3 report missing.")
    try:
        integrity = report["artifact_integrity"]
        model_digests = [
            digest
            for path, digest in integrity["before"].items()
            if path.endswith("baseline_logreg.joblib")
        ]
        if (
            report["dataset_sha256"] != dataset_hash
            or model_digests != [model_hash]
            or integrity["before"] != integrity["after"]
            or integrity["unchanged"] is not True
        ):
            raise ValueError("Counterfactual model/dataset integrity mismatch")
        if (
            report["split"]["training_indices"] != training.index.tolist()
            or report["split"]["holdout_indices"] != holdout.index.tolist()
        ):
            raise ValueError("Counterfactual split mismatch")
        policy = build_policy(training)
        if report["policy"] != json.loads(json.dumps(policy.to_dict())):
            raise ValueError("Counterfactual policy mismatch")
        indices = [case["source_row_index"] for case in report["cases"]]
        if len(indices) != len(set(indices)) or not set(indices) <= set(holdout.index):
            raise ValueError("Counterfactual cases not unique holdout rows")
        validated = 0
        for case in report["cases"]:
            original = holdout.loc[case["source_row_index"], SCORING_FEATURES]
            for candidate in case["candidates"]:
                if candidate["accepted"] is not True:
                    continue
                raw = original.copy()
                for name, change in candidate["changed_fields"].items():
                    if name not in SCORING_FEATURES or change["before"] != original[name]:
                        raise ValueError("Counterfactual raw change mismatch")
                    raw[name] = change["after"]
                checked = validate_candidate(model, original, raw, policy)
                if (
                    not checked["accepted"]
                    or candidate["constraints_passed"] is not True
                    or candidate["prediction_flip"] is not True
                    or not np.isclose(
                        checked["p_bad_after"], candidate["p_bad_after"], atol=1e-12, rtol=0
                    )
                ):
                    raise ValueError("Counterfactual candidate replay failed")
                for field in ("p_bad_before", "p_bad_after", "delta_p_bad", "l0"):
                    if not np.isclose(checked[field], candidate[field], atol=1e-12, rtol=0):
                        raise ValueError(f"Counterfactual stored {field} mismatch")
                if (
                    candidate["rejection_reasons"]
                    or candidate["actionability"] != "NOT_ESTABLISHED"
                ):
                    raise ValueError(
                        "Accepted candidate has invalid validation/actionability status"
                    )
                validated += 1
        recalculated = summarize(report["cases"])
        if any(report["measurements"].get(key) != value for key, value in recalculated.items()):
            raise ValueError("Counterfactual measurements mismatch")
        return Evidence(
            "PASS",
            (f"{len(indices)} audited queries; {validated} accepted candidates replayed",),
            "Versioned constraints and same-model prediction flips verified. "
            "Economic feasibility and actionability remain NOT_ESTABLISHED.",
        )
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        return Evidence("FAIL", (), f"Phase 3 evidence rejected: {exc}")
