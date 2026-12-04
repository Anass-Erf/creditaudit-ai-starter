"""Copy only frozen scientific inputs; never copy checkpoints or credentials."""
import json
from pathlib import Path

from creditaudit.explain import sha256_file

FILES = (
    "baseline_logreg.joblib", "metadata.json", "metrics.json",
    "explain/report.json", "explain/global_importance.png", "explain/local_waterfall.png",
    "counterfactual/report.json", "counterfactual/summary.csv",
    "audit/summary.json", "audit/fairness.json", "audit/fairness_public.json",
    "audit/regulatory.json",
)


def prepare(root: Path, target: Path) -> dict[str, str]:
    if target.exists():
        raise ValueError("Refusing to overwrite an existing runtime bundle")
    sources = {"artifacts/" + name: root / "artifacts" / name for name in FILES}
    sources["data/german.data"] = root / "data/raw/german.data"
    before = {name: sha256_file(path) for name, path in sources.items()}
    for name, source in sources.items():
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        destination.chmod(0o644)
    assert before == {name: sha256_file(target / name) for name in sources}
    assert before == {name: sha256_file(path) for name, path in sources.items()}
    (target / "manifest.json").write_text(json.dumps(before, indent=2) + "\n")
    return before


if __name__ == "__main__":
    prepare(Path.cwd(), Path(".local/runtime"))
    print("Verified minimal runtime bundle created; original artifacts unchanged.")
