"""Checkpoint 6A: real graph with synthetic artifacts, adversarial HTTP requests."""

import secrets
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from test_agent_tools import bundle as bundle
from test_agent_tools import eligible, toolset

from creditaudit.api.main import create_app
from creditaudit.api.schemas import Principal
from creditaudit.api.security import Credentials
from creditaudit.api.service import GraphService


@pytest.fixture
def backend(bundle, tmp_path):
    tokens = {name: secrets.token_urlsafe(32) for name in ("alice", "bob", "reviewer")}
    credentials = Credentials.from_mapping(
        {
            token: {"subject": name, "role": "reviewer" if name == "reviewer" else "viewer"}
            for name, token in tokens.items()
        }
    )
    service = GraphService(
        *bundle, tmp_path / "appstore", "reviewer", tools_factory=lambda: toolset(bundle)
    )
    client = TestClient(create_app(service, credentials), base_url="http://localhost")
    tools = toolset(bundle)
    rows = {kind: eligible(tools, kind) for kind in (0, 1)}
    return client, service, credentials, tokens, rows


def auth(backend, name="alice"):
    return {"Authorization": "Bearer " + backend[3][name]}


def create(backend, kind=0, key="unique-request-1"):
    return backend[0].post(
        "/api/v1/runs",
        json={"source_row_id": backend[4][kind]},
        headers={**auth(backend), "Idempotency-Key": key},
    )


def action(state, **changes):
    return {"action": "acknowledge", "evidence_sha256": state["evidence_sha256"], **changes}


@pytest.mark.parametrize("kind,cf_status", [(0, "NOT_APPLICABLE"), (1, "NO_VALID_CANDIDATE")])
def test_create_read_export_branch_and_minimization(backend, kind, cf_status):
    client, service, _, _, _ = backend
    response = create(backend, kind)
    assert response.status_code == 201, response.text
    state = response.json()
    assert state["human_review_status"] == "PENDING"
    assert state["score"]["predicted_class"] == kind
    assert state["counterfactual_status"] == cf_status
    run_id = state["run_id"]
    assert client.get(f"/api/v1/runs/{run_id}", headers=auth(backend)).json() == state
    evidence = client.get(f"/api/v1/runs/{run_id}/evidence", headers=auth(backend))
    assert evidence.status_code == 200, evidence.text
    assert evidence.json()["fairness_scope"] == "aggregate_population"
    report = client.get(f"/api/v1/runs/{run_id}/report", headers=auth(backend))
    assert report.status_code == 200 and "attachment" in report.headers["content-disposition"]
    text = report.text
    for private in (
        '"age":',
        '"personal_status_sex":',
        '"thread_id":',
        '"reviewer_id":',
        '"encoded_contributions":',
        str(service.store),
        *backend[3].values(),
    ):
        assert private not in text
    assert report.headers["cache-control"] == "no-store"
    # Same owner and idempotency key never reruns an expensive workflow.
    assert create(backend, kind).json() == state
    assert create(backend, 1 - kind).status_code == 409
    assert service.db.stat().st_mode & 0o077 == 0
    assert service.store.stat().st_mode & 0o077 == 0


def test_auth_and_object_authorization(backend):
    client = backend[0]
    assert client.get("/api/v1/health").json() == {"status": "ok", "mode": "local_research_demo"}
    assert client.get("/api/v1/me").status_code == 401
    assert client.get("/api/v1/me", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/v1/me", headers=auth(backend)).json()["role"] == "viewer"
    state = create(backend).json()
    for suffix in ("", "/evidence", "/report"):
        path = f"/api/v1/runs/{state['run_id']}{suffix}"
        assert client.get(path).status_code == 401
        assert client.get(path, headers=auth(backend, "bob")).status_code == 404
        assert client.get(path, headers=auth(backend, "reviewer")).status_code == 200
    assert client.get("/api/v1/runs/" + "f" * 32, headers=auth(backend)).status_code == 404
    assert (
        client.post(
            f"/api/v1/runs/{state['run_id']}/reviews", json=action(state), headers=auth(backend)
        ).status_code
        == 403
    )


@pytest.mark.parametrize(
    "choice,status",
    [("acknowledge", "ACKNOWLEDGED"), ("escalate", "ESCALATED"), ("request_changes", "ESCALATED")],
)
def test_review_server_identity_timestamp_unchanged_science_and_replay(backend, choice, status):
    client, service, _, _, _ = backend
    state = create(backend).json()
    path = f"/api/v1/runs/{state['run_id']}"
    original = client.get(path + "/evidence", headers=auth(backend)).json()
    result = client.post(
        path + "/reviews",
        json=action(state, action=choice, notes="Synthetic test"),
        headers=auth(backend, "reviewer"),
    )
    assert result.status_code == 200, result.text
    assert result.json()["human_review_status"] == status
    assert client.get(path + "/evidence", headers=auth(backend)).json() == original
    assert (
        client.post(
            path + "/reviews", json=action(state), headers=auth(backend, "reviewer")
        ).status_code
        == 409
    )
    with service.connection() as conn:
        row = conn.execute("SELECT * FROM app_reviews").fetchone()
    assert row["subject"] == row["role"] == "reviewer"
    assert datetime.fromisoformat(row["timestamp"]).tzinfo is not None
    assert row["digest"] == state["evidence_sha256"]


@pytest.mark.parametrize(
    "mutation,code",
    [
        ({"evidence_sha256": "0" * 64}, 409),
        ({"reviewer_id": "reviewer"}, 422),
        ({"thread_id": "forged"}, 422),
        ({"action": "approve_loan"}, 422),
        ({"notes": "<script>bad</script>"}, 422),
        ({"notes": "n" * 1001}, 422),
        ({"reviewed_at": "fake"}, 422),
    ],
)
def test_bad_review_does_not_consume_checkpoint(backend, mutation, code):
    client = backend[0]
    state = create(backend).json()
    path = f"/api/v1/runs/{state['run_id']}"
    assert (
        client.post(
            path + "/reviews", json=action(state, **mutation), headers=auth(backend, "reviewer")
        ).status_code
        == code
    )
    assert client.get(path, headers=auth(backend)).json()["human_review_status"] == "PENDING"


def test_restart_concurrent_review_and_wrong_run_digest(backend):
    client, service, credentials, _, rows = backend
    state = create(backend).json()
    second = create(backend, 1, key="another-request").json()
    assert (
        client.post(
            f"/api/v1/runs/{second['run_id']}/reviews",
            json=action(state),
            headers=auth(backend, "reviewer"),
        ).status_code
        == 409
    )
    restarted = GraphService(
        service.data, service.artifacts, service.store, "reviewer", tools_factory=service.factory
    )
    fresh = TestClient(create_app(restarted, credentials), base_url="http://localhost")
    path = f"/api/v1/runs/{state['run_id']}"
    assert fresh.get(path, headers=auth(backend)).json()["human_review_status"] == "PENDING"

    def submit(client):
        return client.post(
            path + "/reviews", json=action(state), headers=auth(backend, "reviewer")
        ).status_code

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(submit, [client, fresh]))
    assert sorted(results) == [200, 409]
    with service.connection() as conn:
        assert conn.execute("SELECT count(*) FROM app_reviews").fetchone()[0] == 1


def test_invalid_inputs_limits_and_safe_errors(backend, monkeypatch, caplog):
    client, service, _, _, _ = backend
    headers = {**auth(backend), "Idempotency-Key": "test-request"}
    training = next(i for i in range(100) if i not in service.holdout_ids)
    for body in (
        {"source_row_id": training},
        {"source_row_id": 999},
        {"source_row_id": True},
        {"source_row_id": -1},
        {"source_row_id": 30, "run_id": "../private"},
    ):
        assert client.post("/api/v1/runs", json=body, headers=headers).status_code == 422
    assert client.post("/api/v1/runs", content=b"x" * 9000, headers=headers).status_code == 413
    assert (
        client.post("/api/v1/runs", json={"source_row_id": 30}, headers=auth(backend)).status_code
        == 422
    )
    assert client.get("/api/v1/health", headers={"Host": "attacker.example"}).status_code == 400
    assert (
        client.get("/api/v1/health", headers={"Origin": "https://attacker.example"}).status_code
        == 403
    )
    secret = backend[3]["reviewer"]

    def failure(*args, **kwargs):
        raise RuntimeError(secret + " /private/path")

    monkeypatch.setattr(service, "create", failure)
    response = create(backend)
    assert response.status_code == 500 and response.json() == {"error": "INTERNAL_ERROR"}
    assert secret not in response.text + caplog.text


def test_capacity_busy_and_old_stores_refused(backend):
    _, service, _, _, _ = backend
    service.max_runs = 1
    assert create(backend).status_code == 201
    assert create(backend, key="second-request").status_code == 429
    with service.exclusive():
        assert create(backend).status_code == 409
    for path in (service.artifacts, service.artifacts / "agentic", service.artifacts / "audit"):
        with pytest.raises(ValueError, match="overlap"):
            GraphService(service.data, service.artifacts, path, "reviewer")


def test_credentials_fail_closed_and_no_client_subject_override():
    with pytest.raises(ValueError):
        Credentials.from_mapping({"short": {"subject": "x", "role": "reviewer"}})
    with pytest.raises(ValueError):
        Principal(subject="../admin", role="reviewer")


def test_changed_scientific_artifact_blocks_resume(backend):
    client, service, _, _, _ = backend
    state = create(backend).json()
    metrics = service.artifacts / "metrics.json"
    metrics.write_text(metrics.read_text() + " ")  # isolated synthetic fixture only
    response = client.post(
        f"/api/v1/runs/{state['run_id']}/reviews",
        json=action(state),
        headers=auth(backend, "reviewer"),
    )
    assert response.status_code == 409
    assert response.json()["error"] == "REVIEW_EVIDENCE_INVALID"
    assert (
        client.get(f"/api/v1/runs/{state['run_id']}", headers=auth(backend)).json()[
            "human_review_status"
        ]
        == "PENDING"
    )
