"""Create private, disposable demo credentials without printing secrets."""
import json
import os
import secrets
from pathlib import Path


def provision(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    viewer, reviewer = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    mapping = {
        viewer: {"subject": "demo-viewer", "role": "viewer"},
        reviewer: {"subject": "demo-reviewer", "role": "reviewer"},
    }
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write("CREDITAUDIT_TOKENS='" + json.dumps(mapping) + "'\n")
        stream.write("CREDITAUDIT_UI_TOKEN=" + viewer + "\n")
        # Operator must explicitly attest trust separately when starting Compose.
    print("Private demo credentials created. UI uses viewer role; no human review recorded.")


if __name__ == "__main__":
    provision(Path(".local/demo.env"))
