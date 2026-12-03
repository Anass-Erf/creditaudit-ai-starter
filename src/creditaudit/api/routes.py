"""Transport only: scientific operations belong to GraphService."""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request, Response

from creditaudit.api.schemas import (
    CreateRun,
    EvidenceResponse,
    Health,
    Principal,
    ResearchReport,
    ReviewRequest,
    RunId,
    RunResponse,
)
from creditaudit.api.security import ServiceError


def authenticated(request: Request, authorization: Annotated[str | None, Header()] = None):
    return request.app.state.credentials.authenticate(authorization)


Auth = Annotated[Principal, Depends(authenticated)]


router = APIRouter(prefix="/api/v1")


@router.get("/health", response_model=Health)
def health():
    return Health()


@router.get("/me", response_model=Principal)
def me(principal: Auth):
    return principal


@router.post("/runs", response_model=RunResponse, status_code=201)
def create(
    request: Request,
    body: CreateRun,
    principal: Auth,
    idempotency_key: Annotated[str, Header(max_length=64)],
):
    return request.app.state.service.create(body, principal, idempotency_key)


@router.get("/runs/{run_id}", response_model=RunResponse)
def get_run(request: Request, run_id: RunId, principal: Auth):
    return request.app.state.service.read(run_id, principal)


@router.get("/runs/{run_id}/evidence", response_model=EvidenceResponse)
def evidence(request: Request, run_id: RunId, principal: Auth):
    return request.app.state.service.read(run_id, principal, evidence=True)


@router.post("/runs/{run_id}/reviews", response_model=RunResponse)
def review(request: Request, run_id: RunId, body: ReviewRequest, principal: Auth):
    if principal.role != "reviewer":
        raise ServiceError(403, "REVIEWER_REQUIRED")
    return request.app.state.service.review(run_id, principal, body)


@router.get("/runs/{run_id}/report", response_model=ResearchReport)
def report(request: Request, response: Response, run_id: RunId, principal: Auth):
    result = request.app.state.service.read(run_id, principal, evidence="report")
    response.headers["Content-Disposition"] = f'attachment; filename="research-{run_id}.json"'
    return result

