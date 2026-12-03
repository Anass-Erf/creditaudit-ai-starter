"""Read-only adapters. Raw frames live here, never in checkpoints or reports."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from creditaudit.audit import object_hash, score_holdout
from creditaudit.audit_policy import AuditPolicy
from creditaudit.constraints import build_policy
from creditaudit.counterfactual import DiceGenerator, SearchSettings, audit_case, validate_candidate
from creditaudit.data import SCORING_FEATURES, TARGET_COLUMN, load_german_credit
from creditaudit.explain import (
    explain_cases,
    feature_groups,
    load_trusted_model,
    local_summary,
    reconstruct_split,
    sample_background,
    sha256_file,
    transform_bounded,
    validate_reconstruction,
)
from creditaudit.fairness import assess_fairness, extract_groups, public_report
from creditaudit.regulatory import REGISTRY_VERSION, regulatory_report


class IntegrityError(ValueError):
    """Evidence mismatch: never retry into a supportive result."""


class RecheckRequested(RuntimeError):
    """Missing agent evidence can trigger a targeted, bounded recheck."""

    def __init__(self, node: str):
        self.node = node
        super().__init__(node)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def strip_runtime(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_runtime(v) for k, v in value.items() if "runtime" not in k}
    if isinstance(value, list):
        return [strip_runtime(v) for v in value]
    return value


class AuditTools:
    """One context per graph; fitted objects are loaded only after trust/provenance checks."""

    def __init__(
        self,
        data: Path,
        root: Path,
        *,
        trusted: bool = False,
        generator_factory=DiceGenerator,
        settings: SearchSettings | None = None,
    ):
        self.data, self.root = Path(data), Path(root)
        self.trusted = trusted
        self.generator_factory = generator_factory
        self.settings = settings or SearchSettings(max_cases=1)
        self.loaded = False

    def hashes(self) -> dict[str, str]:
        paths = [self.root / n for n in ("baseline_logreg.joblib", "metrics.json", "metadata.json")]
        paths += [
            p
            for d in ("explain", "counterfactual", "audit")
            for p in (self.root / d).rglob("*")
            if p.is_file()
        ]
        return {str(p.relative_to(self.root)): sha256_file(p) for p in sorted(paths)}

    def check_integrity(self, expected: dict | None = None) -> None:
        if self.hashes() != (expected or self.before):
            raise IntegrityError("ARTIFACT_HASH_MISMATCH")
        if sha256_file(self.data) != self.dataset_hash:
            raise IntegrityError("DATASET_HASH_MISMATCH")
        if joblib.hash(self.model) != self.model_state:
            raise IntegrityError("FITTED_MODEL_MUTATED")

    def intake(self, state: dict) -> dict:
        if not self.trusted:
            raise IntegrityError("TRUST_REQUIRED")
        before = self.hashes()
        summary = read_json(self.root / "audit/summary.json")
        for name, digest in summary["artifact_integrity"]["after"].items():
            if before.get(name) != digest:
                raise IntegrityError("PRIOR_ARTIFACT_MISMATCH")
        if summary["artifact_integrity"]["before"] != summary["artifact_integrity"]["after"]:
            raise IntegrityError("PRIOR_INTEGRITY_FAILURE")
        for name, digest in summary["report_hashes"].items():
            if before.get("audit/" + name) != digest:
                raise IntegrityError("AUDIT_REPORT_HASH_MISMATCH")
        self.dataset_hash = sha256_file(self.data)
        self.before = before
        for name in ("summary.json", "fairness.json", "fairness_public.json", "regulatory.json"):
            report = read_json(self.root / "audit" / name)
            if (
                report["schema_version"] != "1.0"
                or report["dataset_sha256"] != self.dataset_hash
                or report["model_sha256"] != before["baseline_logreg.joblib"]
                or report["metadata_sha256"] != before["metadata.json"]
                or report["threshold"] != 0.5
                or report["class_semantics"] != {"0": "good_credit", "1": "bad_credit"}
            ):
                raise IntegrityError("AUDIT_PROVENANCE_MISMATCH")
        self.model = load_trusted_model(self.root / "baseline_logreg.joblib", trusted=True)
        self.model_state = joblib.hash(self.model)
        self.training, self.holdout = reconstruct_split(
            self.data, read_json(self.root / "metadata.json")
        )
        if state["source_row_id"] not in self.holdout.index:
            raise IntegrityError("NOT_HOLDOUT_ROW")
        split = summary["split_identity"]
        if split["holdout_index_sha256"] != object_hash(self.holdout.index.tolist()) or split[
            "training_index_sha256"
        ] != object_hash(self.training.index.tolist()):
            raise IntegrityError("SPLIT_MISMATCH")
        self.policy = build_policy(self.training)
        prior = read_json(self.root / "explain/report.json")
        if (
            prior["schema_version"] != "1.0"
            or prior["provenance"]["model_sha256"] != before["baseline_logreg.joblib"]
            or prior["provenance"]["dataset_sha256"] != self.dataset_hash
        ):
            raise IntegrityError("SHAP_PROVENANCE_MISMATCH")
        self.background = sample_background(
            self.training, prior["background"]["count"], prior["background"]["seed"]
        )
        if self.background.index.tolist() != prior["background"]["source_row_indices"]:
            raise IntegrityError("BACKGROUND_MISMATCH")
        self.loaded = True
        self.check_integrity()
        result = {
            "provenance": {
                "artifact_hashes": before,
                "dataset_sha256": self.dataset_hash,
                "policy_sha256": object_hash(self.policy.to_dict()),
                "policy_version": self.policy.version,
                "background_sha256": object_hash(self.background.index.tolist()),
                "settings": asdict(self.settings),
                "n_holdout": len(self.holdout),
                "versions": {
                    n: version(n)
                    for n in (
                        "langgraph",
                        "langgraph-checkpoint-sqlite",
                        "scikit-learn",
                        "shap",
                        "dice-ml",
                        "fairlearn",
                    )
                },
            }
        }

        self.expected_provenance = copy.deepcopy(result["provenance"])
        return result

    def row(self, state: dict) -> pd.DataFrame:
        return self.holdout.loc[[state["source_row_id"]], SCORING_FEATURES].copy()

    def score(self, state: dict) -> dict:
        prediction, probability = score_holdout(self.model, self.row(state))
        return {
            "scoring_result": {
                "source_row_id": state["source_row_id"],
                "probability_bad": float(probability[0]),
                "predicted_class": int(prediction[0]),
                "threshold": 0.5,
                "positive_class": "bad_credit",
                "evidence_id": "score",
            }
        }

    def explanation(self, state: dict) -> dict:
        result = local_summary(
            explain_cases(self.model, self.background, self.row(state)), 0, state["source_row_id"]
        )
        result.update(
            units="log-odds",
            positive_class=1,
            evidence_id="shap",
            background_sha256=state["provenance"]["background_sha256"],
        )
        result["top_features"] = sorted(
            result["grouped_contributions"], key=lambda k: -abs(result["grouped_contributions"][k])
        )[:5]
        return {"explanation_result": result}

    def counterfactual(self, state: dict) -> dict:
        reference = self.training.copy()
        reference[TARGET_COLUMN] = load_german_credit(self.data).loc[
            self.training.index, TARGET_COLUMN
        ]
        result = audit_case(
            self.model,
            self.row(state).iloc[0],
            self.policy,
            self.generator_factory(self.model, reference),
            self.settings,
        )
        if result["status"] in ("INVALID_INPUT", "GENERATION_ERROR"):
            raise IntegrityError("COUNTERFACTUAL_" + result["status"])
        accepted = [c for c in result["candidates"] if c["accepted"]]
        result = strip_runtime(result)
        result.update(
            evidence_id="counterfactual",
            accepted_count=len(accepted),
            accepted_ids=[object_hash(c) for c in accepted],
            limitations="Bounded search only; actionability NOT_ESTABLISHED. "
            "No solution does not establish infeasibility.",
        )
        status = "SUCCESS" if accepted else "NO_VALID_CANDIDATE"
        return {"counterfactual_result": result, "counterfactual_status": status}

    def fairness(self, state: dict) -> dict:
        self.check_integrity(state["provenance"]["artifact_hashes"])
        report = read_json(self.root / "audit/fairness_public.json")
        return {
            "fairness_context": {
                "scope": "aggregate_population",
                "evidence_id": "fairness",
                "individual_fairness_verdict": "NOT_ASSESSED",
                "report": report,
            }
        }

    def regulatory(self, state: dict) -> dict:
        self.check_integrity(state["provenance"]["artifact_hashes"])
        return {"regulatory_findings": read_json(self.root / "audit/regulatory.json")}

    def verify(self, state: dict) -> dict:
        """Replay numerical checks independently of agents' success flags."""
        self.check_integrity(state["provenance"]["artifact_hashes"])
        for node, key in (
            ("score", "scoring_result"),
            ("explanation", "explanation_result"),
            ("fairness", "fairness_context"),
            ("regulatory", "regulatory_findings"),
        ):
            if key not in state:
                raise RecheckRequested(node)
        if state["provenance"] != self.expected_provenance:
            raise IntegrityError("WORKFLOW_PROVENANCE_MISMATCH")
        if self.score(state)["scoring_result"] != state["scoring_result"]:
            raise IntegrityError("SCORE_MISMATCH")
        explanation = state["explanation_result"]
        if (
            explanation["source_row_index"] != state["source_row_id"]
            or explanation["units"] != "log-odds"
            or explanation["positive_class"] != 1
            or explanation["background_sha256"] != state["provenance"]["background_sha256"]
        ):
            raise IntegrityError("SHAP_IDENTITY_MISMATCH")
        names, groups = feature_groups(self.model["preprocessor"])
        if set(explanation["encoded_contributions"]) != set(names) or set(
            explanation["grouped_contributions"]
        ) != set(SCORING_FEATURES):
            raise IntegrityError("SHAP_FEATURE_MISMATCH")
        values = np.array([[explanation["encoded_contributions"][n] for n in names]])
        validate_reconstruction(
            self.model,
            self.row(state),
            transform_bounded(self.model, self.row(state)),
            values,
            np.array([explanation["base_logit"]]),
        )
        for name in SCORING_FEATURES:
            if not np.isclose(
                values[0, np.array(groups) == name].sum(),
                explanation["grouped_contributions"][name],
                atol=1e-6,
                rtol=0,
            ):
                raise IntegrityError("SHAP_GROUP_MISMATCH")
        expected = self.explanation(state)["explanation_result"]
        if expected != explanation:
            raise IntegrityError("SHAP_CONFIGURATION_OR_VALUE_MISMATCH")
        cf = state["counterfactual_result"]
        if state["scoring_result"]["predicted_class"] == 0:
            if state["counterfactual_status"] != "NOT_APPLICABLE" or cf["accepted_count"]:
                raise IntegrityError("COUNTERFACTUAL_BRANCH_MISMATCH")
        else:
            if cf["source_row_index"] != state["source_row_id"]:
                raise IntegrityError("COUNTERFACTUAL_IDENTITY_MISMATCH")
            accepted = [c for c in cf["candidates"] if c["accepted"]]
            if (
                cf["accepted_ids"] != [object_hash(c) for c in accepted]
                or len(set(cf["accepted_ids"])) != len(accepted)
                or len({object_hash(c["changed_fields"]) for c in accepted}) != len(accepted)
                or cf["accepted_count"] != len(accepted)
                or state["counterfactual_status"]
                != ("SUCCESS" if accepted else "NO_VALID_CANDIDATE")
            ):
                raise IntegrityError("COUNTERFACTUAL_COUNT_MISMATCH")
            for candidate in accepted:
                query = self.row(state).iloc[0]
                changed = query.copy()
                for name, change in candidate["changed_fields"].items():
                    if name not in self.policy.mutable_features or query[name] != change["before"]:
                        raise IntegrityError("COUNTERFACTUAL_POLICY_MISMATCH")
                    changed[name] = change["after"]
                checked = validate_candidate(self.model, query, changed, self.policy)
                if not checked["accepted"] or any(candidate[k] != v for k, v in checked.items()):
                    raise IntegrityError("COUNTERFACTUAL_REPLAY_FAILED")
        # Independently re-evaluate aggregates with existing Phase 4 implementation, never refit.
        prior = read_json(self.root / "audit/fairness.json")
        df = load_german_credit(self.data)
        predictions, scores = score_holdout(self.model, self.holdout)
        calculated = public_report(
            assess_fairness(
                df.loc[self.holdout.index, TARGET_COLUMN],
                pd.Series(predictions, index=self.holdout.index),
                pd.Series(scores, index=self.holdout.index),
                extract_groups(df.loc[self.holdout.index, ["age", "personal_status_sex"]]),
                AuditPolicy(**prior["policy"]),
            )
        )
        context = state["fairness_context"]
        if context != self.fairness(state)["fairness_context"] or any(
            context["report"].get(k) != v for k, v in calculated.items()
        ):
            raise IntegrityError("FAIRNESS_MISMATCH")
        findings = state["regulatory_findings"]
        original = self.regulatory(state)["regulatory_findings"]
        template = regulatory_report({})
        if (
            findings != original
            or findings["registry_version"] != REGISTRY_VERSION
            or [r["rule_id"] for r in findings["findings"]]
            != [r["rule_id"] for r in template["findings"]]
        ):
            raise IntegrityError("REGULATORY_MISMATCH")
        allowed = {"PASS", "FAIL", "REVIEW_REQUIRED", "NOT_ASSESSED"}
        rules = {item["rule_id"]: item for item in template["findings"]}
        for item in findings["findings"]:
            rule = rules[item["rule_id"]]
            if item["finding"] not in allowed:
                raise IntegrityError("UNKNOWN_REGULATORY_STATUS")
            for field in ("kind", "source_url", "rule_version", "legal_reference", "applicability"):
                if item[field] != rule[field]:
                    raise IntegrityError("REGULATORY_SOURCE_MISMATCH")
            if item["rule_id"].startswith("LAW-") and item["finding"] != rule["finding"]:
                raise IntegrityError("LEGAL_STATUS_MISMATCH")
            if item["rule_id"] == "AUD-006" and item["finding"] != "REVIEW_REQUIRED":
                raise IntegrityError("UNSUPPORTED_HUMAN_REVIEW")
        return {
            "verification_findings": [
                {
                    "status": "PASS",
                    "evidence_ids": ["score", "shap", "counterfactual", "fairness", "regulatory"],
                    "checks": "Identity, frozen artifacts, reconstruction, candidate replay, "
                    "aggregate recomputation and unchanged registry verified.",
                }
            ]
        }

    def restore(self, state: dict) -> None:
        """Reload trusted sources on resume, rejecting changed artifacts/configuration."""
        expected = copy.deepcopy(state["provenance"])
        current = self.intake(state)["provenance"]
        if current != expected:
            raise IntegrityError("RESUME_PROVENANCE_MISMATCH")
