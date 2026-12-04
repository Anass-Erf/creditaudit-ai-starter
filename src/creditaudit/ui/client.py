"""Typed HTTP client; no model/graph imports, credentials never reach browser widgets."""

import os
from urllib.parse import urlparse

import httpx

from creditaudit.api.schemas import (
    EvidenceResponse,
    Principal,
    ResearchReport,
    RunResponse,
)


class APIError(Exception):
    pass


def validate(model, value):
    try:
        return model.model_validate(value)
    except ValueError:
        raise APIError("API returned an invalid evidence contract.") from None


class APIClient:
    def __init__(self, base_url: str, token: str):
        parsed = urlparse(base_url)
        internal = (
            os.environ.get("CREDITAUDIT_CONTAINER_MODE") == "1"
            and base_url == "http://api:8000"
        )
        if (
            parsed.scheme != "http"
            or (parsed.hostname not in ("127.0.0.1", "localhost") and not internal)
            or parsed.username
            or parsed.password
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise APIError("Configure a localhost HTTP API URL")
        if not token:
            raise APIError("Configure CREDITAUDIT_UI_TOKEN for this local operator")
        self._url, self._token = base_url.rstrip("/"), token

    @classmethod
    def from_env(cls):
        return cls(
            os.environ.get("CREDITAUDIT_API_URL", "http://127.0.0.1:8000"),
            os.environ.get("CREDITAUDIT_UI_TOKEN", ""),
        )

    def request(self, method: str, path: str, **kwargs) -> dict:
        headers = {"Authorization": "Bearer " + self._token, **kwargs.pop("headers", {})}
        try:
            with httpx.Client(
                base_url=self._url, timeout=120, trust_env=False, follow_redirects=False
            ) as client:
                response = client.request(method, "/api/v1" + path, headers=headers, **kwargs)
            if response.status_code >= 400:
                messages = {
                    401: "Authentication failed. Check the local API credential.",
                    403: "This local identity cannot perform that action.",
                    404: "Run unavailable to this identity.",
                    409: "Run busy, evidence changed, or review already consumed. Refresh.",
                    422: "Request rejected. Check the case ID and review fields.",
                    429: "Local run capacity reached. Contact the operator.",
                }
                raise APIError(messages.get(response.status_code, "API request failed safely."))
            if len(response.content) > 524288:
                raise APIError("API response exceeded the size limit")
            return response.json()
        except (httpx.HTTPError, ValueError):
            raise APIError(
                "API unavailable or response invalid. Refresh; do not repeat review blindly."
            ) from None

    def me(self) -> Principal:
        return validate(Principal, self.request("GET", "/me"))

    def create(self, row_id: int, request_key: str) -> RunResponse:
        return validate(
            RunResponse,
            self.request(
                "POST",
                "/runs",
                json={"source_row_id": row_id},
                headers={"Idempotency-Key": request_key},
            ),
        )

    def run(self, run_id: str) -> RunResponse:
        return validate(RunResponse, self.request("GET", f"/runs/{run_id}"))

    def evidence(self, run_id: str) -> EvidenceResponse:
        return validate(EvidenceResponse, self.request("GET", f"/runs/{run_id}/evidence"))

    def review(self, run_id: str, digest: str, action: str, notes: str) -> RunResponse:
        return validate(
            RunResponse,
            self.request(
                "POST",
                f"/runs/{run_id}/reviews",
                json={"evidence_sha256": digest, "action": action, "notes": notes},
            ),
        )

    def report(self, run_id: str) -> ResearchReport:
        return validate(ResearchReport, self.request("GET", f"/runs/{run_id}/report"))
