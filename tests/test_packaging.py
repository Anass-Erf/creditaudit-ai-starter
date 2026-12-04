"""Local packaging boundaries; no container daemon required for these tests."""
import importlib.util
import json
from pathlib import Path

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Interrupt
from pydantic import BaseModel

from creditaudit.api.security import Credentials
from creditaudit.ui.client import APIClient, APIError


class Unregistered(BaseModel):
    value: int


def test_strict_serializer_blocks_custom_constructor():
    serde = JsonPlusSerializer(allowed_msgpack_modules=None, pickle_fallback=False)
    value = {"interrupt": Interrupt(value={"review": "pending"}, id="test"), "count": 1}
    assert serde.loads_typed(serde.dumps_typed(value)) == value
    result = serde.loads_typed(serde.dumps_typed(Unregistered(value=42)))
    assert not isinstance(result, Unregistered)
    with pytest.raises(NotImplementedError):
        serde.loads_typed(("pickle", b"malicious payload"))


def test_internal_url_requires_explicit_exact_opt_in(monkeypatch):
    monkeypatch.delenv("CREDITAUDIT_CONTAINER_MODE", raising=False)
    with pytest.raises(APIError):
        APIClient("http://api:8000", "token")
    monkeypatch.setenv("CREDITAUDIT_CONTAINER_MODE", "1")
    APIClient("http://api:8000", "token")
    for url in ("https://api:8000", "http://api:8001", "http://evil:8000", "http://api:8000/x"):
        with pytest.raises(APIError):
            APIClient(url, "token")


@pytest.mark.parametrize("weak", ["a" * 40, "password" * 5, " " * 40, "short"])
def test_weak_credentials_rejected(weak):
    with pytest.raises(ValueError):
        Credentials.from_mapping({
            weak: {"subject": "viewer", "role": "viewer"},
            "abcdefghijklmnopqrstuvwxyz0123456789": {"subject": "reviewer", "role": "reviewer"},
        })


def test_bundle_allowlist_and_no_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "bundle_script", "scripts/prepare_local_bundle.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root, target = tmp_path / "source", tmp_path / "bundle"
    for name in module.FILES:
        path = root / "artifacts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    raw = root / "data/raw/german.data"
    raw.parent.mkdir(parents=True)
    raw.write_text("synthetic test data")
    (root / "artifacts/secret.sqlite").write_text("must not copy")
    manifest = module.prepare(root, target)
    assert len(manifest) == 13
    assert json.loads((target / "manifest.json").read_text()) == manifest
    assert not list(target.rglob("*.sqlite"))
    with pytest.raises(ValueError):
        module.prepare(root, target)


def test_compose_security_boundaries():
    # Inspect textual configuration without adding a runtime YAML dependency.
    compose = Path("compose.yaml").read_text()
    assert '127.0.0.1:8501:8501' in compose
    assert compose.count('ports:') == 1
    assert 'networks: [research, browser]' in compose
    assert 'networks: [research]' in compose
    for required in ("internal: true", "service_healthy", "read_only: true", "10001:10001",
                     "no-new-privileges:true", "checkpoints:/state", "/evidence:ro", "/data:ro"):
        assert required in compose
    dockerfile = Path("Dockerfile").read_text()
    assert "--locked --no-dev --extra application" in dockerfile
    assert "COPY artifacts" not in dockerfile


def test_api_internal_host_requires_opt_in(monkeypatch):
    from fastapi.testclient import TestClient

    from creditaudit.api.main import create_app

    credentials = Credentials.from_mapping({
        "abcdefghijklmnopqrstuvwxyz0123456789": {"subject": "v", "role": "viewer"},
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ9876543210": {"subject": "r", "role": "reviewer"},
    })
    monkeypatch.delenv("CREDITAUDIT_CONTAINER_MODE", raising=False)
    with TestClient(create_app(object(), credentials), base_url="http://api:8000") as client:
        assert client.get("/api/v1/health").status_code == 400
    monkeypatch.setenv("CREDITAUDIT_CONTAINER_MODE", "1")
    with TestClient(create_app(object(), credentials), base_url="http://api:8000") as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/health", headers={"Host": "evil"}).status_code == 400


def test_provision_creates_private_distinct_credentials_and_refuses_overwrite(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "provision_script", "scripts/provision_local_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "demo.env"
    module.provision(path)
    assert path.stat().st_mode & 0o777 == 0o600
    line = path.read_text().splitlines()[0]
    mapping = json.loads(line.split("=", 1)[1].strip("'"))
    credentials = Credentials.from_mapping(mapping)
    assert credentials.reviewer == "demo-reviewer"
    assert "TRUST_MODEL" not in path.read_text()
    with pytest.raises(FileExistsError):
        module.provision(path)
