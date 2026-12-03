"""Adapter integration on artificial data, with no network or baseline retraining."""

import copy
import json

import pandas as pd
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sklearn.pipeline import Pipeline

from creditaudit.agents.graph import build_graph, resume, start
from creditaudit.agents.reports import scientific_payload
from creditaudit.agents.state import RunInput
from creditaudit.agents.tools import AuditTools, IntegrityError
from creditaudit.audit import run_audit
from creditaudit.audit_policy import AuditPolicy
from creditaudit.counterfactual import SearchSettings
from creditaudit.data import SCORING_FEATURES
from creditaudit.explain import run_explanations
from creditaudit.train import train


class EmptyGenerator:
    def __init__(self, model, reference):
        self.reference = reference

    def generate(self, query, policy, settings, seed):
        return pd.DataFrame(columns=SCORING_FEATURES)


@pytest.fixture
def bundle(synthetic_data_file, tmp_path):
    root = tmp_path / "artifacts"
    rows = [line.split() for line in synthetic_data_file.read_text().splitlines()]
    for row in rows:
        row[-1] = "2" if int(row[4]) > 4000 else "1"
    synthetic_data_file.write_text("\n".join(" ".join(row) for row in rows))
    # Only synthetic fixture training. Production workflow never imports train.
    train(synthetic_data_file, root)
    run_explanations(
        synthetic_data_file,
        root / "baseline_logreg.joblib",
        root / "metadata.json",
        root / "explain",
        trusted=True,
        background_count=30,
        local_count=1,
        global_count=20,
    )
    run_audit(
        synthetic_data_file,
        root / "baseline_logreg.joblib",
        root / "metadata.json",
        root / "audit",
        trusted=True,
        policy=AuditPolicy(bootstrap_replicates=20),
    )
    return synthetic_data_file, root


def toolset(bundle, trusted=True):
    return AuditTools(
        *bundle,
        trusted=trusted,
        generator_factory=EmptyGenerator,
        settings=SearchSettings(max_cases=1, attempts=1, sample_size=20),
    )


def eligible(tools, predicted):
    from creditaudit.audit import score_holdout
    from creditaudit.explain import reconstruct_split

    training, holdout = reconstruct_split(
        tools.data, json.loads((tools.root / "metadata.json").read_text())
    )
    tools.intake({"source_row_id": int(holdout.index[0])})
    labels, _ = score_holdout(tools.model, holdout)
    return int(holdout.index[labels == predicted][0])


def test_actual_tools_predictions_reconstruction_skip_and_integrity(bundle, monkeypatch):
    tools = toolset(bundle)
    row = eligible(tools, 0)
    before = tools.hashes()
    original = Pipeline.predict_proba

    def scoring_only(self, X, *args, **kwargs):
        assert list(X.columns) == SCORING_FEATURES
        return original(self, X, *args, **kwargs)

    def no_fit(*args, **kwargs):
        raise AssertionError("Fitting forbidden")

    monkeypatch.setattr(Pipeline, "predict_proba", scoring_only)
    monkeypatch.setattr(Pipeline, "fit", no_fit)
    monkeypatch.setattr("sklearn.compose.ColumnTransformer.fit_transform", no_fit)
    graph = build_graph(tools, InMemorySaver())
    state = start(graph, RunInput(run_id="good", thread_id="good", source_row_id=row))
    assert state["errors"] == []
    assert state["counterfactual_status"] == "NOT_APPLICABLE"
    assert abs(state["explanation_result"]["logit_residual"]) < 1e-6
    prior = json.loads((bundle[1] / "explain/report.json").read_text())
    case = next(c for c in prior["cases"] if c["source_row_index"] == row)
    for key, value in case.items():
        assert state["explanation_result"][key] == pytest.approx(value, abs=1e-12, rel=0)
    assert state["fairness_context"]["scope"] == "aggregate_population"
    assert state["regulatory_findings"]["status_counts"]["REVIEW_REQUIRED"] == 2
    text = json.dumps(state)
    assert '"age":' not in text and '"personal_status_sex":' not in text
    assert "A93" not in text and "A92" not in text
    for snapshot in graph.get_state_history({"configurable": {"thread_id": "good"}}):
        checkpoint = json.dumps(snapshot.values)
        assert '"age":' not in checkpoint and '"personal_status_sex":' not in checkpoint
        assert "A93" not in checkpoint and "A92" not in checkpoint
    assert before == tools.hashes()
    again = start(graph, RunInput(run_id="again", thread_id="again", source_row_id=row))
    assert scientific_payload(again) == scientific_payload(state)


def test_actual_bad_case_no_solution_and_training_only_reference(bundle):
    tools = toolset(bundle)
    row = eligible(tools, 1)
    observed = []

    def factory(model, reference):
        assert reference.index.equals(tools.training.index)
        assert not reference.index.intersection(tools.holdout.index).size
        observed.append(reference)
        return EmptyGenerator(model, reference)

    tools.generator_factory = factory
    state = start(
        build_graph(tools, InMemorySaver()),
        RunInput(run_id="bad", thread_id="bad", source_row_id=row),
    )
    assert state["workflow_status"] == "REVIEW_REQUIRED", state["errors"]
    assert state["counterfactual_status"] == "NO_VALID_CANDIDATE"
    assert state["counterfactual_result"]["accepted_count"] == 0
    assert len(observed) == 1


@pytest.mark.parametrize(
    "name",
    [
        "baseline_logreg.joblib",
        "metrics.json",
        "metadata.json",
        "explain/report.json",
        "audit/fairness_public.json",
        "audit/regulatory.json",
    ],
)
def test_corrupted_and_missing_artifacts_fail_closed_before_load(bundle, name, monkeypatch):
    tools = toolset(bundle)
    target = bundle[1] / name
    target.write_bytes(target.read_bytes() + b" ")

    def forbidden(*args, **kwargs):
        raise AssertionError("Must not load mismatched model")

    monkeypatch.setattr("creditaudit.agents.tools.load_trusted_model", forbidden)
    state = start(
        build_graph(tools, InMemorySaver()),
        RunInput(run_id="corrupt", thread_id="corrupt", source_row_id=1),
    )
    assert state["workflow_status"] == "FAILED_REVIEW_REQUIRED"
    assert "scoring_result" not in state
    assert state["errors"][0]["exception_type"] == "IntegrityError"
    target.unlink()
    state = start(
        build_graph(tools, InMemorySaver()),
        RunInput(run_id="missing", thread_id="missing", source_row_id=1),
    )
    assert state["workflow_status"] == "FAILED_REVIEW_REQUIRED"


def test_untrusted_training_id_and_changed_resume_rejected(bundle):
    tools = toolset(bundle, trusted=False)
    with pytest.raises(IntegrityError, match="TRUST_REQUIRED"):
        tools.intake({"source_row_id": 1})
    tools = toolset(bundle)
    row = eligible(tools, 0)
    with pytest.raises(IntegrityError, match="NOT_HOLDOUT_ROW"):
        tools.intake({"source_row_id": int(tools.training.index[0])})
    graph = build_graph(tools, InMemorySaver())
    state = start(graph, RunInput(run_id="resume", thread_id="resume", source_row_id=row))
    payload = {
        **{k: state[k] for k in ("thread_id", "run_id", "reviewer_id", "evidence_sha256")},
        "scope": "academic_research_findings_only",
        "action": "acknowledge",
        "reviewed_at": "2026-12-03T12:00:00+01:00",
    }
    target = bundle[1] / "metrics.json"
    target.write_text(target.read_text() + " ")
    with pytest.raises(IntegrityError):
        resume(graph, tools, "resume", payload)


@pytest.mark.parametrize(
    "field", ["score", "shap", "fairness", "regulatory", "identity", "provenance"]
)
def test_verifier_independently_rejects_modified_evidence(bundle, field):
    tools = toolset(bundle)
    row = eligible(tools, 0)
    state = start(
        build_graph(tools, InMemorySaver()),
        RunInput(run_id="verify", thread_id="verify", source_row_id=row),
    )
    altered = copy.deepcopy(state)
    if field == "score":
        altered["scoring_result"]["probability_bad"] += 0.01
    elif field == "shap":
        altered["explanation_result"]["grouped_contributions"]["credit_amount"] += 0.01
    elif field == "fairness":
        altered["fairness_context"]["scope"] = "individual"
    elif field == "regulatory":
        altered["regulatory_findings"]["findings"][0]["finding"] = "FAIL"
    elif field == "provenance":
        altered["provenance"]["policy_sha256"] = "fake"
    else:
        altered["explanation_result"]["source_row_index"] += 1
    with pytest.raises((IntegrityError, ValueError)):
        tools.verify(altered)


def test_accepted_counterfactual_replayed_and_policy_tampering_rejected(bundle):
    tools = toolset(bundle)
    row = eligible(tools, 1)

    class LowerAmount(EmptyGenerator):
        def generate(self, query, policy, settings, seed):
            result = query.copy()
            result["credit_amount"] = policy.amount_bounds[0]
            return result

    tools.generator_factory = LowerAmount
    state = start(
        build_graph(tools, InMemorySaver()),
        RunInput(run_id="flip", thread_id="flip", source_row_id=row),
    )
    assert state["workflow_status"] == "REVIEW_REQUIRED", state["errors"]
    assert state["counterfactual_status"] == "SUCCESS"
    candidate = state["counterfactual_result"]["candidates"][0]
    assert candidate["accepted"] and candidate["p_bad_after"] < 0.5
    assert set(candidate["changed_fields"]) <= {"credit_amount", "duration"}
    candidate["changed_fields"]["credit_amount"]["after"] = 999999
    # Even if an agent recomputes its ID, the independent policy check rejects it.
    from creditaudit.audit import object_hash

    state["counterfactual_result"]["accepted_ids"] = [object_hash(candidate)]
    with pytest.raises(IntegrityError, match="REPLAY_FAILED"):
        tools.verify(state)


def test_real_critic_requests_missing_explanation_once(bundle, monkeypatch):
    tools = toolset(bundle)
    row = eligible(tools, 0)
    original = tools.explanation
    calls = []

    def omitted_once(state):
        calls.append(1)
        return {} if len(calls) == 1 else original(state)

    monkeypatch.setattr(tools, "explanation", omitted_once)
    state = start(
        build_graph(tools, InMemorySaver()),
        RunInput(run_id="recheck", thread_id="recheck", source_row_id=row),
    )
    assert state["workflow_status"] == "REVIEW_REQUIRED", state["errors"]
    assert state["retry_counts"] == {"explanation": 1}
    assert state["route_trace"].count("verify") == 2


def test_cli_separate_process_run_inspect_resume_and_paths(bundle, tmp_path):
    import subprocess
    import sys

    tools = toolset(bundle)
    row = eligible(tools, 0)
    data, root = bundle
    base = [sys.executable, "-m", "creditaudit.agents.cli"]
    common = [
        "--thread-id",
        "cli-test",
        "--data",
        str(data),
        "--artifacts",
        str(root),
        "--out",
        str(root / "agentic"),
        "--checkpoint",
        str(root / "agentic/checkpoints.sqlite"),
    ]

    def invoke(action, extra=()):
        return subprocess.run([*base, action, *common, *extra], capture_output=True, text=True)

    initial = invoke(
        "run",
        [
            "--run-id",
            "cli-test",
            "--row-id",
            str(row),
            "--reviewer-id",
            "test-reviewer",
            "--trust-model",
        ],
    )
    assert initial.returncode == 0, initial.stderr
    pending = json.loads(initial.stdout)
    assert pending["human_review_status"] == "PENDING"
    assert json.loads(invoke("inspect").stdout) == pending
    payload = {
        **{k: pending[k] for k in ("thread_id", "run_id", "evidence_sha256")},
        "reviewer_id": "test-reviewer",
        "action": "acknowledge",
        "scope": "academic_research_findings_only",
        "reviewed_at": "2026-12-03T12:00:00+01:00",
    }
    review_path = tmp_path / "explicit-test-review.json"
    review_path.write_text(json.dumps(payload))
    result = invoke("resume", ["--review-json", str(review_path), "--trust-model"])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["human_review_status"] == "ACKNOWLEDGED"
    assert invoke("resume", ["--review-json", str(review_path), "--trust-model"]).returncode == 2
    assert invoke("inspect", ["--out", str(root)]).returncode == 2
    assert tools.hashes() == tools.before


def test_workflow_offline_even_with_tracing_environment(bundle, monkeypatch):
    import socket

    tools = toolset(bundle)
    row = eligible(tools, 0)

    def no_network(*args, **kwargs):
        raise AssertionError("Network forbidden")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    state = start(
        build_graph(tools, InMemorySaver()),
        RunInput(run_id="offline", thread_id="offline", source_row_id=row),
    )
    assert state["workflow_status"] == "REVIEW_REQUIRED", state["errors"]
