"""StateGraph composition and guarded start/inspect/resume operations."""

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langsmith import tracing_context

from creditaudit.agents.nodes import worker
from creditaudit.agents.reports import synthesize
from creditaudit.agents.review import human_review, validate_review
from creditaudit.agents.routing import ORDER, supervisor
from creditaudit.agents.state import SCHEMA_VERSION, AuditState, RunInput


def build_graph(tools, checkpointer):
    builder = StateGraph(AuditState)
    for name in ORDER:
        builder.add_node(name, worker(name, getattr(tools, name)))
        builder.add_edge(name, "supervisor")
    builder.add_node("supervisor", supervisor)
    builder.add_node(
        "synthesis",
        lambda s: {
            **synthesize(s),
            "route_trace": [*s["route_trace"], "synthesis", "human_review_interrupt"],
        },
    )
    builder.add_node("human_review", human_review)
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        lambda s: s["next_node"],
        {**{n: n for n in ORDER}, "synthesis": "synthesis", "stop": END},
    )
    builder.add_edge("synthesis", "human_review")
    builder.add_edge("human_review", END)
    return builder.compile(checkpointer=checkpointer)


def config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 80}


def start(graph, request: RunInput) -> dict:
    cfg = config(request.thread_id)
    with tracing_context(enabled=False):
        if graph.get_state(cfg).values:
            raise ValueError("Thread already exists; use inspect/resume")
        initial = {
            **request.model_dump(),
            "schema_version": SCHEMA_VERSION,
            "workflow_status": "RUNNING",
            "human_review_status": "PENDING",
            "completed": [],
            "warnings": ["Research only; no loan decision or certification"],
            "errors": [],
            "retry_counts": {},
            "route_trace": [],
            "timings": [],
            "verification_findings": [],
            "failure": None,
        }
        graph.invoke(initial, cfg)
        return dict(graph.get_state(cfg).values)


def inspect(graph, thread_id: str) -> dict:
    with tracing_context(enabled=False):
        snapshot = graph.get_state(config(thread_id))
    if not snapshot.values:
        raise ValueError("Unknown thread")
    return dict(snapshot.values)


def resume(graph, tools, thread_id: str, payload: dict) -> dict:
    cfg = config(thread_id)
    state = inspect(graph, thread_id)
    response = validate_review(state, payload)
    with tracing_context(enabled=False):
        snapshot = graph.get_state(cfg)
        if snapshot.next != ("human_review",) or not any(t.interrupts for t in snapshot.tasks):
            raise ValueError("Thread is not paused at human review")
        tools.restore(state)
        graph.invoke(Command(resume=response), cfg)
        return dict(graph.get_state(cfg).values)
