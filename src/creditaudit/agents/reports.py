"""Deterministic synthesis and separate operational measurements."""

from pathlib import Path

from creditaudit.audit import canonical_json, object_hash
from creditaudit.counterfactual import atomic_write

SCIENTIFIC_KEYS = (
    "schema_version",
    "source_row_id",
    "provenance",
    "scoring_result",
    "explanation_result",
    "counterfactual_status",
    "counterfactual_result",
    "fairness_context",
    "regulatory_findings",
    "verification_findings",
    "warnings",
)


def scientific_payload(state: dict) -> dict:
    return {key: state[key] for key in SCIENTIFIC_KEYS if key in state}


def synthesize(state: dict) -> dict:
    payload = scientific_payload(state)
    return {
        "evidence_sha256": object_hash(payload),
        "workflow_status": "REVIEW_REQUIRED",
        "synopsis": {
            "mode": "research_decision_support",
            "evidence_ids": ["score", "shap", "counterfactual", "fairness", "regulatory"],
            "text": "The frozen model score is explained in class-1 log-odds. "
            "Counterfactuals are bounded model-input experiments, not recommendations. "
            "Fairness statistics describe the holdout population, not this individual. "
            "Legal applicability remains unresolved. Human review is pending. "
            "No loan decision or legal certification is made.",
        },
    }


def export_report(state: dict, output: Path) -> None:
    """Only a new run directory or its matching existing report can be written."""
    output = Path(output)
    if output.is_symlink():
        raise ValueError("Symlink output refused")
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("audit_result.json", "trace.json"):
        path = output / filename
        if path.is_symlink():
            raise ValueError("Symlink report refused")
    result = {
        k: v
        for k, v in state.items()
        if not k.startswith("__") and k not in ("timings", "route_trace")
    }
    atomic_write(output / "audit_result.json", canonical_json(result))
    atomic_write(
        output / "trace.json",
        canonical_json(
            {
                "schema_version": state["schema_version"],
                "run_id": state["run_id"],
                "route_trace": state["route_trace"],
                "graph_step_count": len(state["route_trace"]),
                "tool_timings": state["timings"],
                "retry_counts": state["retry_counts"],
                "integrity_failures": sum(
                    e.get("category", e["code"]) == "INTEGRITY_FAILURE" for e in state["errors"]
                ),
            }
        ),
    )
