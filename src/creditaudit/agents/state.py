"""Versioned JSON-only graph contracts."""

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "agentic-1.0"


class RunInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    run_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    thread_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    source_row_id: int = Field(ge=0)
    reviewer_id: str = Field(default="project-reviewer", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    max_retries: int = Field(default=1, ge=0, le=2)


class AuditState(TypedDict, total=False):
    schema_version: str
    run_id: str
    thread_id: str
    source_row_id: int
    reviewer_id: str
    max_retries: int
    workflow_status: str
    provenance: dict[str, Any]
    scoring_result: dict[str, Any]
    explanation_result: dict[str, Any]
    counterfactual_result: dict[str, Any]
    counterfactual_status: str
    fairness_context: dict[str, Any]
    regulatory_findings: dict[str, Any]
    verification_findings: list[dict[str, Any]]
    warnings: list[str]
    errors: list[dict[str, Any]]
    retry_counts: dict[str, int]
    route_trace: list[str]
    timings: list[dict[str, Any]]
    completed: list[str]
    failure: dict[str, Any] | None
    next_node: str
    synopsis: dict[str, Any]
    evidence_sha256: str
    human_review_status: Literal["PENDING", "ACKNOWLEDGED", "ESCALATED"]
    review_event: dict[str, Any]
