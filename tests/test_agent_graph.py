"""Synthetic graph contracts: offline branches, retries, isolation and human review."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from creditaudit.agents.graph import build_graph, config, inspect, resume, start
from creditaudit.agents.nodes import RecheckRequested
from creditaudit.agents.reports import scientific_payload
from creditaudit.agents.state import RunInput
from creditaudit.agents.tools import IntegrityError


class FakeTools:
    """Contract double; numerical correctness is tested against real adapters separately."""

    def __init__(self, predicted=1, accepted=1):
        self.predicted, self.accepted = predicted, accepted
        self.calls = []
        self.failures = {}

    def call(self, name):
        self.calls.append(name)
        failures = self.failures.get(name, [])
        if failures:
            raise failures.pop(0)

    def intake(self, state):
        self.call("intake")
        return {"provenance": {"fixture": "synthetic"}}

    def score(self, state):
        self.call("score")
        return {"scoring_result": {"predicted_class": self.predicted}}

    def explanation(self, state):
        self.call("explanation")
        return {"explanation_result": {"units": "log-odds"}}

    def counterfactual(self, state):
        self.call("counterfactual")
        return {
            "counterfactual_status": "SUCCESS" if self.accepted else "NO_VALID_CANDIDATE",
            "counterfactual_result": {"accepted_count": self.accepted},
        }

    def fairness(self, state):
        self.call("fairness")
        return {"fairness_context": {"scope": "aggregate_population"}}

    def regulatory(self, state):
        self.call("regulatory")
        return {"regulatory_findings": {"AUD-006": "REVIEW_REQUIRED"}}

    def verify(self, state):
        self.call("verify")
        return {"verification_findings": [{"status": "PASS"}]}

    def restore(self, state):
        self.call("restore")


def request(name="test", retries=1):
    return RunInput(run_id=name, thread_id=name, source_row_id=1, max_retries=retries)


def review(state, action="acknowledge"):
    return {
        **{k: state[k] for k in ("thread_id", "run_id", "reviewer_id", "evidence_sha256")},
        "action": action,
        "scope": "academic_research_findings_only",
        "reviewed_at": "2026-12-03T12:00:00+01:00",
    }


@pytest.mark.parametrize(
    "predicted,accepted,status",
    [(1, 1, "SUCCESS"), (1, 0, "NO_VALID_CANDIDATE"), (0, 0, "NOT_APPLICABLE")],
)
def test_conditional_routes_pause_and_json_state(predicted, accepted, status):
    tools = FakeTools(predicted, accepted)
    graph = build_graph(tools, InMemorySaver())
    state = start(graph, request())
    assert state["counterfactual_status"] == status
    assert ("counterfactual" in tools.calls) == bool(predicted)
    assert state["human_review_status"] == "PENDING"
    assert state["workflow_status"] == "REVIEW_REQUIRED"
    assert "review_event" not in state
    assert graph.get_state(config("test")).next == ("human_review",)
    assert json.loads(json.dumps(state, allow_nan=False)) == state
    assert "age" not in state and "personal_status_sex" not in state


@pytest.mark.parametrize(
    "action,status",
    [("acknowledge", "ACKNOWLEDGED"), ("escalate", "ESCALATED"), ("request_changes", "ESCALATED")],
)
def test_review_resume_and_replay_rejected(action, status):
    tools = FakeTools()
    graph = build_graph(tools, InMemorySaver())
    initial = start(graph, request())
    payload = review(initial, action)
    final = resume(graph, tools, "test", payload)
    assert final["human_review_status"] == status
    assert final["review_event"] == payload
    assert final["regulatory_findings"] == initial["regulatory_findings"]
    assert scientific_payload(final) == scientific_payload(initial)
    assert graph.get_state(config("test")).next == ()
    with pytest.raises(ValueError, match="replay refused"):
        resume(graph, tools, "test", payload)


@pytest.mark.parametrize(
    "field,value",
    [
        ("reviewer_id", "intruder"),
        ("thread_id", "other"),
        ("run_id", "other"),
        ("evidence_sha256", "a" * 64),
        ("scope", "approve_loan"),
        ("action", "approve"),
        ("reviewed_at", "2026-12-03"),
        ("extra", "forbidden"),
    ],
)
def test_invalid_review_cannot_consume_interrupt(field, value):
    tools = FakeTools()
    graph = build_graph(tools, InMemorySaver())
    state = start(graph, request())
    with pytest.raises(ValueError):
        resume(graph, tools, "test", {**review(state), field: value})
    assert inspect(graph, "test")["human_review_status"] == "PENDING"
    assert "restore" not in tools.calls


def test_unique_threads_and_stable_science():
    tools = FakeTools()
    graph = build_graph(tools, InMemorySaver())
    first = start(graph, request("first"))
    second = start(graph, request("second"))
    assert scientific_payload(first) == scientific_payload(second)
    resume(graph, tools, "first", review(first))
    assert inspect(graph, "second")["human_review_status"] == "PENDING"
    with pytest.raises(ValueError, match="already exists"):
        start(graph, request("first"))
    with pytest.raises(ValueError, match="Unknown thread"):
        inspect(graph, "unknown")


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_retry_budget_exhaustion(budget):
    tools = FakeTools()
    tools.failures["explanation"] = [TimeoutError("secret raw data")] * 5
    graph = build_graph(tools, InMemorySaver())
    state = start(graph, request(retries=budget))
    assert tools.calls.count("explanation") == budget + 1
    assert state["workflow_status"] == "FAILED_REVIEW_REQUIRED"
    assert state["retry_counts"].get("explanation", 0) == budget
    assert "secret raw data" not in json.dumps(state)
    assert not graph.get_state(config("test")).next


def test_transient_failure_and_critic_targeted_feedback():
    tools = FakeTools()
    tools.failures["explanation"] = [TimeoutError()]
    tools.failures["verify"] = [RecheckRequested("score")]
    state = start(build_graph(tools, InMemorySaver()), request())
    assert state["workflow_status"] == "REVIEW_REQUIRED"
    assert state["retry_counts"] == {"explanation": 1, "score": 1}
    assert tools.calls.count("score") == tools.calls.count("explanation") == 2
    assert tools.calls.count("counterfactual") == 1
    assert len(state["errors"]) == 2


@pytest.mark.parametrize(
    "node,error",
    [
        ("intake", IntegrityError("HASH_MISMATCH")),
        ("counterfactual", TimeoutError()),
        ("fairness", RuntimeError("raw secret")),
        ("verify", RecheckRequested("counterfactual")),
    ],
)
def test_nonretryable_failures_stop_without_fabricated_success(node, error):
    tools = FakeTools()
    tools.failures[node] = [error]
    state = start(build_graph(tools, InMemorySaver()), request())
    assert state["workflow_status"] == "FAILED_REVIEW_REQUIRED"
    assert not state["retry_counts"]
    assert "synopsis" not in state


def test_sqlite_reopens_in_new_graph_and_review_stays_explicit(tmp_path):
    db = str(tmp_path / "checkpoints.sqlite")
    with SqliteSaver.from_conn_string(db) as saver:
        state = start(build_graph(FakeTools(), saver), request())
    with SqliteSaver.from_conn_string(db) as saver:
        tools = FakeTools()
        graph = build_graph(tools, saver)
        assert inspect(graph, "test") == state
        final = resume(graph, tools, "test", review(state))
        assert final["human_review_status"] == "ACKNOWLEDGED"
        assert tools.calls == ["restore"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_retries": 3},
        {"source_row_id": True},
        {"source_row_id": -1},
        {"run_id": "../escape"},
        {"thread_id": ""},
    ],
)
def test_request_bounds(kwargs):
    with pytest.raises(ValueError):
        RunInput(**{**request().model_dump(), **kwargs})
