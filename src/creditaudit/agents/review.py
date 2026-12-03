"""An interrupt is not a review event. Only explicit validated input records review."""

from datetime import datetime
from typing import Literal

from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, field_validator

from creditaudit.agents.reports import scientific_payload
from creditaudit.audit import object_hash


class ReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    thread_id: str
    run_id: str
    reviewer_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    evidence_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    action: Literal["acknowledge", "escalate", "request_changes"]
    scope: Literal["academic_research_findings_only"]
    reviewed_at: str
    timezone: str | None = Field(default=None, max_length=100)
    review_notes: str | None = Field(default=None, max_length=2000)

    @field_validator("reviewed_at")
    @classmethod
    def explicit_timezone(cls, value: str) -> str:
        if datetime.fromisoformat(value).tzinfo is None:
            raise ValueError("An explicit reviewer-supplied timezone is required")
        return value


def validate_review(state: dict, payload: dict) -> dict:
    response = ReviewResponse.model_validate(payload).model_dump(exclude_none=True)
    if state["human_review_status"] != "PENDING" or state["workflow_status"] != "REVIEW_REQUIRED":
        raise ValueError("No pending review; replay refused")
    for field in ("thread_id", "run_id", "reviewer_id", "evidence_sha256"):
        if response[field] != state[field]:
            raise ValueError("Review identity or evidence mismatch")
    if object_hash(scientific_payload(state)) != state["evidence_sha256"]:
        raise ValueError("Review evidence changed")
    return response


def human_review(state: dict) -> dict:
    # Never catch GraphInterrupt. The node re-executes on resume; no writes precede it.
    response = interrupt(
        {
            "run_id": state["run_id"],
            "thread_id": state["thread_id"],
            "evidence_sha256": state["evidence_sha256"],
            "status": "REVIEW_REQUIRED",
            "scope": "academic_research_findings_only",
            "actions": ["acknowledge", "request_changes", "escalate"],
        }
    )
    event = validate_review(state, response)
    status = "ACKNOWLEDGED" if event["action"] == "acknowledge" else "ESCALATED"
    return {
        "review_event": event,
        "human_review_status": status,
        "workflow_status": "REVIEWED" if status == "ACKNOWLEDGED" else "ESCALATED",
        "synopsis": {
            **state["synopsis"],
            "human_review": status,
            "text": state["synopsis"]["text"].replace(
                "Human review is pending.", "Research review status: " + status + "."
            ),
        },
        "route_trace": [*state["route_trace"], "human_review_resume"],
    }
