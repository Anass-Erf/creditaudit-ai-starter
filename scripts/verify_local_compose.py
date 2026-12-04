"""Real container transport/restart checks; automated test review is not human sign-off.

Requires running services from compose.yaml and .local/demo.env. Writes only Phase 7
results, never historical artifacts. Stops services without removing the volume.
"""
import json
import os
import subprocess
from pathlib import Path
from uuid import uuid4

COMPOSE = ["docker", "compose", "--env-file", ".local/demo.env", "-p", "creditaudit-phase7"]
TRIAL = uuid4().hex
REMOTE = r'''
import json, os, stat
from pathlib import Path
import httpx
mapping = json.loads(os.environ["CREDITAUDIT_TOKENS"])
headers = {p["role"]: {"Authorization": "Bearer " + t} for t,p in mapping.items()}
client = httpx.Client(base_url="http://api:8000/api/v1", timeout=180, trust_env=False)
assert os.getuid() == 10001
assert stat.S_IMODE(Path("/state").stat().st_mode) == 0o700
assert stat.S_IMODE(Path("/state/application.sqlite").stat().st_mode) == 0o600
assert client.get("/health").status_code == 200
assert client.get("/me").status_code == 401
assert client.get("/me", headers={"Authorization": "Bearer wrong"}).status_code == 401
assert client.get("/me", headers=headers["viewer"]).json()["role"] == "viewer"
results = []
for row, probability in ((289, .5939821483031011), (30, .23626297722176093)):
    response = client.post("/runs", json={"source_row_id": row},
        headers={**headers["viewer"], "Idempotency-Key": "phase7-" + TRIAL + "-" + str(row)})
    assert response.status_code == 201, response.text
    run = response.json()
    assert abs(run["score"]["probability_bad"] - probability) < 1e-12
    path = "/runs/" + run["run_id"]
    report = client.get(path + "/report", headers=headers["viewer"])
    assert report.status_code == 200
    evidence = report.json()["evidence"]
    assert len(evidence["candidates"]) == (3 if row == 289 else 0)
    assert abs(evidence["explanation"]["logit_residual"]) < 1e-6
    for private in ('"age":', '"personal_status_sex":', '"thread_id":', '/state', *mapping):
        assert private not in report.text
    review = {"action": "acknowledge", "evidence_sha256": run["evidence_sha256"],
        "notes": "Automated Phase 7 container test. NOT actual human review."}
    assert client.post(path + "/reviews", json=review, headers=headers["viewer"]).status_code == 403
    assert client.post(path + "/reviews", json={**review, "evidence_sha256": "0"*64},
        headers=headers["reviewer"]).status_code == 409
    if STAGE == "before":
        assert run["human_review_status"] == "PENDING"
    elif row == 289:
        resumed = client.post(path + "/reviews", json=review, headers=headers["reviewer"])
        assert resumed.status_code == 200, resumed.text
        assert resumed.json()["human_review_status"] == "ACKNOWLEDGED"
        replayed = client.post(path + "/reviews", json=review, headers=headers["reviewer"])
        assert replayed.status_code == 409
        updated = client.get(path + "/report", headers=headers["viewer"]).json()
        assert updated["evidence"] == evidence
    results.append({"row": row, "run_id": run["run_id"], "digest": run["evidence_sha256"],
        "probability_bad": probability, "candidates": len(evidence["candidates"]),
        "human_review": "NO_ACTUAL_HUMAN_REVIEW", "stage": STAGE})
print(json.dumps(results))
'''


def command(args: list[str], **kwargs) -> str:
    result = subprocess.run(
        args, check=True, text=True, capture_output=True,
        env={**os.environ, "CREDITAUDIT_TRUST_MODEL": "yes"}, **kwargs,
    )
    return result.stdout


def probe(stage: str) -> list:
    output = command(
        [*COMPOSE, "exec", "-T", "api", "python", "-"],
        input="STAGE = " + repr(stage) + "\nTRIAL = " + repr(TRIAL) + "\n" + REMOTE,
    )
    return json.loads(output.strip().splitlines()[-1])


def main() -> None:
    command([*COMPOSE, "config", "--quiet"])
    ui_probe = (
        "import os; from creditaudit.ui.client import APIClient; "
        "assert os.getuid() == 10001; "
        "assert APIClient.from_env().me().role == 'viewer'; print('PASS')"
    )
    assert command([*COMPOSE, "exec", "-T", "ui", "python", "-c", ui_probe]).strip() == "PASS"
    before = probe("before")
    # Actual container recreation, persistent named volume retained.
    command([*COMPOSE, "down"])
    command([*COMPOSE, "up", "-d", "--no-build", "--wait"])
    after = probe("after")
    for first, second in zip(before, after, strict=True):
        assert first["run_id"] == second["run_id"]
        assert first["digest"] == second["digest"]
    import urllib.request
    with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=10) as response:
        assert response.status == 200
    api_id = command([*COMPOSE, "ps", "-q", "api"]).strip()
    ui_id = command([*COMPOSE, "ps", "-q", "ui"]).strip()
    api = json.loads(command(["docker", "inspect", api_id]))[0]
    ui = json.loads(command(["docker", "inspect", ui_id]))[0]
    assert not api["HostConfig"]["PortBindings"]
    assert ui["HostConfig"]["PortBindings"]["8501/tcp"][0]["HostIp"] == "127.0.0.1"
    assert api["HostConfig"]["ReadonlyRootfs"] and ui["HostConfig"]["ReadonlyRootfs"]
    assert api["Config"]["User"] == ui["Config"]["User"] == "10001:10001"
    command([*COMPOSE, "down"])
    command(["docker", "volume", "inspect", "creditaudit-phase7_checkpoints"])
    output = {"mode": "automated_container_test_not_human_review", "trial_id": TRIAL,
              "before": before,
              "after": after, "health": "PASS", "authorization": "PASS",
              "review_conflicts": "PASS", "restart_persistence": "PASS",
              "localhost_only": "PASS", "nonroot": "PASS", "volume_preserved": True}
    Path("artifacts/experiments/container_validation.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
