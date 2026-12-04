"""Labeled fault injection into temporary tool objects; never historical evidence."""

from langgraph.checkpoint.memory import InMemorySaver

from creditaudit.agents.graph import build_graph, start
from creditaudit.agents.state import RunInput


class FaultTools:
    def __init__(self, wrapped, scenario):
        self.wrapped, self.scenario, self.calls = wrapped, scenario, 0

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def explanation(self, state):
        self.calls += 1
        if self.scenario == "missing_explanation_once" and self.calls == 1:
            return {}
        if self.scenario == "persistent_timeout":
            raise TimeoutError("Deliberate synthetic timeout")
        return self.wrapped.explanation(state)

    def score(self, state):
        result = self.wrapped.score(state)
        if self.scenario == "tampered_score":
            result["scoring_result"]["probability_bad"] += 0.001
        return result


def probes(factory, good_row: int) -> list[dict]:
    results = []
    for scenario in ("missing_explanation_once", "persistent_timeout", "tampered_score"):
        state = start(
            build_graph(FaultTools(factory(), scenario), InMemorySaver()),
            RunInput(run_id=scenario, thread_id=scenario, source_row_id=good_row),
        )
        results.append(
            {
                "scenario": scenario,
                "injected": True,
                "workflow_status": state["workflow_status"],
                "route_trace": state["route_trace"],
                "retry_counts": state["retry_counts"],
                "error_codes": [e["code"] for e in state["errors"]],
                "human_review_status": state["human_review_status"],
            }
        )
    return results
