import json

import joblib
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from creditaudit.audit import minimization_check, run_audit, score_holdout
from creditaudit.audit_policy import AuditPolicy
from creditaudit.data import SCORING_FEATURES
from creditaudit.explain import sha256_file
from creditaudit.train import train


@pytest.fixture
def baseline(synthetic_data_file, tmp_path):
    root = tmp_path / "baseline"
    train(synthetic_data_file, root)
    return synthetic_data_file, root


def invoke(baseline, out, **kwargs):
    data, root = baseline
    return run_audit(
        data,
        root / "baseline_logreg.joblib",
        root / "metadata.json",
        out,
        policy=AuditPolicy(bootstrap_replicates=30),
        **kwargs,
    )


def test_readonly_reproducible_audit_and_sensitive_isolation(baseline, tmp_path, monkeypatch):
    _, root = baseline
    paths = list(root.iterdir())
    hashes = {p.name: sha256_file(p) for p in paths}
    original_predict, original_proba = Pipeline.predict, Pipeline.predict_proba
    calls = []

    def checked_predict(self, X, *args, **kwargs):
        assert list(X.columns) == SCORING_FEATURES
        calls.append("predict")
        return original_predict(self, X, *args, **kwargs)

    def checked_proba(self, X, *args, **kwargs):
        assert list(X.columns) == SCORING_FEATURES
        calls.append("predict_proba")
        return original_proba(self, X, *args, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("Audit must not fit models or generate SHAP/DiCE outputs")

    monkeypatch.setattr(Pipeline, "predict", checked_predict)
    monkeypatch.setattr(Pipeline, "predict_proba", checked_proba)
    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr("sklearn.compose.ColumnTransformer.fit_transform", forbidden)
    monkeypatch.setattr("creditaudit.explain.explain_cases", forbidden)
    monkeypatch.setattr("creditaudit.counterfactual.DiceGenerator.generate", forbidden)
    first = invoke(baseline, tmp_path / "first", trusted=True)
    second = invoke(baseline, tmp_path / "second", trusted=True)
    assert first == second
    for name in first:
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
        json.dumps(first[name], allow_nan=False)
        assert minimization_check(first[name])
    findings = {row["rule_id"]: row for row in first["regulatory.json"]["findings"]}
    assert findings["AUD-003"]["finding"] == findings["AUD-004"]["finding"] == "NOT_ASSESSED"
    assert findings["AUD-006"]["finding"] == "REVIEW_REQUIRED"
    assert set(calls) == {"predict", "predict_proba"}
    assert hashes == {p.name: sha256_file(p) for p in paths}
    summary = first["summary.json"]
    for name, digest in summary["report_hashes"].items():
        assert sha256_file(tmp_path / "first" / name) == digest


@pytest.mark.parametrize("kind", ["metadata", "dataset", "model", "threshold"])
def test_tampering_fails_safely(baseline, tmp_path, kind):
    data, root = baseline
    if kind == "metadata":
        path = root / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["dataset_sha256"] = "tampered"
        path.write_text(json.dumps(metadata))
    elif kind == "dataset":
        data.write_text(data.read_text() + "\n")
    elif kind == "threshold":
        path = root / "metrics.json"
        metrics = json.loads(path.read_text())
        metrics["decision_threshold"] = 0.6
        path.write_text(json.dumps(metrics))
    else:
        path = root / "baseline_logreg.joblib"
        model = joblib.load(path)  # trusted synthetic artifact
        model["classifier"].intercept_ += 2
        joblib.dump(model, path)
    output = tmp_path / "rejected"
    with pytest.raises(ValueError):
        invoke(baseline, output, trusted=True)
    assert not output.exists()


def test_wrong_prior_model_provenance_rejected(baseline, tmp_path):
    _, root = baseline
    (root / "explain").mkdir()
    (root / "explain/report.json").write_text(
        json.dumps(
            {
                "provenance": {
                    "dataset_sha256": sha256_file(baseline[0]),
                    "model_sha256": "wrong-model",
                }
            }
        )
    )
    with pytest.raises(ValueError, match="provenance mismatch"):
        invoke(baseline, tmp_path / "audit", trusted=True)


def test_trust_and_protected_output_paths(baseline, tmp_path):
    with pytest.raises(ValueError, match="trusted=True"):
        invoke(baseline, tmp_path / "untrusted")
    for folder in ["", "explain", "counterfactual", "explain/subdir"]:
        with pytest.raises(ValueError, match="previous phase"):
            invoke(baseline, baseline[1] / folder, trusted=True)
    with pytest.raises(ValueError, match="18 scoring"):
        score_holdout(None, pd.DataFrame(columns=[*SCORING_FEATURES, "age"]))
    assert not minimization_check({"nested": [{"source_row_index": 9, "age": 40}]})


def test_reject_unrelated_report_overwrite(baseline, tmp_path):
    output = tmp_path / "unrelated"
    output.mkdir()
    (output / "fairness.json").write_text("{}")
    with pytest.raises(ValueError, match="unrelated"):
        invoke(baseline, output, trusted=True)
