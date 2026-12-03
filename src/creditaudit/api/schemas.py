"""Strict public contracts. Graph internals and credentials are never response models."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

RunId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
WorkflowStatus = Literal["REVIEW_REQUIRED", "REVIEWED", "ESCALATED", "FAILED_REVIEW_REQUIRED"]
ReviewStatus = Literal["PENDING", "ACKNOWLEDGED", "ESCALATED"]
DISCLAIMER = (
    "Academic research only. Model classes are credit-risk predictions, never loan decisions. "
    "SHAP is not causal proof; counterfactual actionability is NOT_ESTABLISHED. "
    "Aggregate disparities are descriptive. Internal PASS is not legal compliance."
)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class ErrorResponse(Contract):
    error: str


class Health(Contract):
    status: Literal["ok"] = "ok"
    mode: Literal["local_research_demo"] = "local_research_demo"


class Principal(Contract):
    subject: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    role: Literal["viewer", "reviewer"]
    identity_assurance: Literal["local_demo_only"] = "local_demo_only"


class CreateRun(Contract):
    source_row_id: int = Field(ge=0, le=999)


class ReviewRequest(Contract):
    action: Literal["acknowledge", "request_changes", "escalate"]
    evidence_sha256: Digest
    notes: str = Field(default="", max_length=1000, pattern=r"^[^\x00-\x08\x0b-\x1f<>]*$")


class Score(Contract):
    probability_bad: float = Field(ge=0, le=1)
    predicted_class: Literal[0, 1]
    threshold: Literal[0.5]
    positive_class: Literal["bad_credit"]


class RunResponse(Contract):
    schema_version: Literal["application-1.0"] = "application-1.0"
    run_id: RunId
    source_row_id: int
    workflow_status: WorkflowStatus
    human_review_status: ReviewStatus
    counterfactual_status: str
    score: Score | None
    evidence_sha256: Digest | None
    summary: str = Field(max_length=2000)
    warnings: list[str]
    error_codes: list[str]
    disclaimer: str = DISCLAIMER


class Explanation(Contract):
    units: Literal["log-odds"]
    positive_class: Literal[1]
    base_logit: float
    model_logit: float
    reconstructed_logit: float
    reconstructed_probability: float
    logit_residual: float
    probability_residual: float
    grouped_contributions: dict[str, float]
    top_features: list[str] = Field(max_length=18)


class Change(Contract):
    before: float | int
    after: float | int


class Candidate(Contract):
    candidate_id: Digest
    changed_fields: dict[Literal["credit_amount", "duration"], Change]
    p_bad_before: float = Field(ge=0, le=1)
    p_bad_after: float = Field(ge=0, lt=0.5)
    l0: int = Field(ge=1, le=2)
    actionability: Literal["NOT_ESTABLISHED"]


class Finding(Contract):
    rule_id: str
    title: str
    kind: str
    finding: Literal["PASS", "FAIL", "REVIEW_REQUIRED", "NOT_ASSESSED"]
    applicability: str
    source_url: str
    legal_reference: str
    evidence_found: list[str]
    rationale: str
    limitations: str


class EvidenceResponse(Contract):
    schema_version: Literal["application-1.0"] = "application-1.0"
    run_id: RunId
    evidence_sha256: Digest
    provenance: dict[str, JsonValue]
    explanation: Explanation
    counterfactual_status: str
    candidates: list[Candidate] = Field(max_length=3)
    counterfactual_limitations: str
    fairness_scope: Literal["aggregate_population"] = "aggregate_population"
    fairness: dict[str, JsonValue]
    regulatory: list[Finding] = Field(max_length=30)
    verification: list[dict[str, JsonValue]] = Field(max_length=20)
    disclaimer: str = DISCLAIMER


class ResearchReport(Contract):
    schema_version: Literal["application-1.0"] = "application-1.0"
    run: RunResponse
    evidence: EvidenceResponse
