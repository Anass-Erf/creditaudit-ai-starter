"""Real-data HTTP transport smoke test in disposable stores, not human sign-off.

Run explicitly after installing the application extra. Synthetic credentials remain in
memory. Output contains sanitized evidence only; no tokens or private review notes.
"""

import hashlib
import json
import secrets
import tempfile
from pathlib import Path
from time import perf_counter

from fastapi.testclient import TestClient

from creditaudit.api.main import create_app
from creditaudit.api.security import Credentials
from creditaudit.api.service import GraphService


def main() -> None:
    root = Path("artifacts")
    protected = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and "application" not in p.parts and p.name != "application-demo.json"
    }
    tokens = {role: secrets.token_urlsafe(48) for role in ("viewer", "reviewer")}
    credentials = Credentials.from_mapping(
        {
            token: {"subject": "transport-test-" + role, "role": role}
            for role, token in tokens.items()
        }
    )
    headers = {role: {"Authorization": "Bearer " + token} for role, token in tokens.items()}
    output = {"mode": "automated_http_transport_test", "human_signoff": False, "cases": []}
    with tempfile.TemporaryDirectory(prefix="creditaudit-phase6-") as temp:
        store = Path(temp) / "store"
        service = GraphService(
            Path("data/raw/german.data"), root, store, credentials.reviewer, trusted=True
        )
        client = TestClient(create_app(service, credentials), base_url="http://localhost")
        for row, expected in ((289, 0.5939821483031011), (30, 0.23626297722176093)):
            started = perf_counter()
            response = client.post(
                "/api/v1/runs",
                json={"source_row_id": row},
                headers={**headers["viewer"], "Idempotency-Key": f"case-{row}-test"},
            )
            assert response.status_code == 201, response.text
            run = response.json()
            assert abs(run["score"]["probability_bad"] - expected) < 1e-12
            assert run["score"]["threshold"] == 0.5 and run["human_review_status"] == "PENDING"
            path = "/api/v1/runs/" + run["run_id"]
            result = client.get(path + "/report", headers=headers["viewer"])
            assert result.status_code == 200, result.text
            report = result.json()
            explanation = report["evidence"]["explanation"]
            assert abs(explanation["logit_residual"]) < 1e-6
            assert abs(explanation["probability_residual"]) < 1e-6
            assert len(report["evidence"]["candidates"]) == (3 if row == 289 else 0)
            review = {
                "action": "acknowledge",
                "evidence_sha256": run["evidence_sha256"],
                "notes": "Automated transport smoke test; no human sign-off claimed.",
            }
            denied = client.post(path + "/reviews", json=review, headers=headers["viewer"])
            assert denied.status_code == 403
            stale = client.post(
                path + "/reviews",
                json={**review, "evidence_sha256": "0" * 64},
                headers=headers["reviewer"],
            )
            assert stale.status_code == 409
            item = {
                "source_row_id": row,
                "run_id": run["run_id"],
                "create_status": 201,
                "viewer_review_status": 403,
                "stale_digest_status": 409,
                "seconds_until_pending_and_checks": perf_counter() - started,
                "report": report,
            }
            if row == 289:
                # New service and new SQLite connection simulate backend restart.
                restored = GraphService(
                    Path("data/raw/german.data"), root, store, credentials.reviewer, trusted=True
                )
                client = TestClient(create_app(restored, credentials), base_url="http://localhost")
                resumed = client.post(path + "/reviews", json=review, headers=headers["reviewer"])
                assert resumed.status_code == 200, resumed.text
                assert resumed.json()["human_review_status"] == "ACKNOWLEDGED"
                repeated = client.post(path + "/reviews", json=review, headers=headers["reviewer"])
                assert repeated.status_code == 409
                after = client.get(path + "/report", headers=headers["viewer"]).json()
                assert after["evidence"] == report["evidence"]
                item.update(
                    restart_resume_status=200,
                    replay_status=409,
                    review_is_automated_test=True,
                    resumed_status="ACKNOWLEDGED",
                )
            output["cases"].append(item)
            print(json.dumps({k: v for k, v in item.items() if k != "report"}))
    after = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in protected}
    assert protected == after
    output["integrity"] = {"unchanged": True, "before": protected, "after": after}
    (root / "application-demo.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print("Prior artifacts unchanged:", len(protected))


if __name__ == "__main__":
    main()
