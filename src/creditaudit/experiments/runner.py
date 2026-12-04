"""Paired, counterbalanced experiments. No mutation of historical evidence or checkpoints."""

from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable

from langgraph.checkpoint.memory import InMemorySaver

from creditaudit.agents.graph import build_graph, config, start
from creditaudit.agents.state import RunInput
from creditaudit.agents.tools import AuditTools, IntegrityError
from creditaudit.audit import canonical_json, object_hash, score_holdout
from creditaudit.counterfactual import DiceGenerator, validate_candidate
from creditaudit.data import TARGET_COLUMN, load_german_credit
from creditaudit.experiments.faults import probes
from creditaudit.experiments.metrics import summarize
from creditaudit.explain import explain_cases, sha256_file
from creditaudit.model import evaluate

SCIENCE_KEYS = (
    "scoring_result",
    "explanation_result",
    "counterfactual_status",
    "counterfactual_result",
    "fairness_context",
    "regulatory_findings",
)


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: str = "paired-experiment-1.0"
    repetitions: int = 3
    max_cases: int = 200

    def __post_init__(self):
        if not 1 <= self.repetitions <= 5 or not 1 <= self.max_cases <= 200:
            raise ValueError("Bounded experiments require 1–5 repetitions and 1–200 cases")


def manifest(root: Path, data: Path) -> dict:
    return {
        str(p): sha256_file(p)
        for p in [data, *sorted(root.rglob("*"))]
        if p.is_file() and not p.is_relative_to(root / "experiments")
    }


class TimedGenerator:
    def __init__(self, generator, measurements: list[float]):
        self.generator, self.measurements = generator, measurements

    def generate(self, *args, **kwargs):
        started = perf_counter()
        try:
            return self.generator.generate(*args, **kwargs)
        finally:
            self.measurements.append(perf_counter() - started)


def direct(tools: AuditTools, request: RunInput) -> dict:
    """Call the same adapters directly, retaining inherent SHAP and DiCE validation."""
    state = {
        **request.model_dump(),
        "errors": [],
        "route_trace": [],
        "retry_counts": {},
        "verification_findings": [],
        "workflow_status": "DIRECT_COMPLETE",
    }
    for name in ("intake", "score", "explanation", "counterfactual", "fairness", "regulatory"):
        if name == "counterfactual" and state["scoring_result"]["predicted_class"] == 0:
            state.update(
                counterfactual_status="NOT_APPLICABLE",
                counterfactual_result={
                    "accepted_count": 0,
                    "accepted_ids": [],
                    "evidence_id": "counterfactual",
                    "reason": "Already predicted class 0; no loan approval",
                },
            )
            continue
        state["route_trace"].append(name)
        try:
            state.update(getattr(tools, name)(state))
        except Exception as exc:
            state["errors"].append(
                {"code": str(exc) if isinstance(exc, IntegrityError) else type(exc).__name__}
            )
            state["workflow_status"] = "DIRECT_FAILED"
            break
    tools.check_integrity()
    return state


def replay_accepted(tools: AuditTools, state: dict) -> int:
    count = 0
    for candidate in state.get("counterfactual_result", {}).get("candidates", []):
        if not candidate["accepted"]:
            continue
        query = tools.row(state).iloc[0]
        changed = query.copy()
        for feature, change in candidate["changed_fields"].items():
            if query[feature] != change["before"]:
                raise ValueError("Candidate query mismatch")
            changed[feature] = change["after"]
        checked = validate_candidate(tools.model, query, changed, tools.policy)
        if not checked["accepted"] or any(candidate[k] != v for k, v in checked.items()):
            raise ValueError("Accepted candidate replay failed")
        count += 1
    return count


def trial(system: str, row_id: int, repetition: int, factory: Callable) -> dict:
    calls = []
    tools = factory()
    generator_factory = tools.generator_factory
    tools.generator_factory = lambda model, reference: TimedGenerator(
        generator_factory(model, reference), calls
    )
    request = RunInput(
        run_id=f"bench-{system}-{row_id}-{repetition}",
        thread_id=f"bench-{system}-{row_id}-{repetition}",
        source_row_id=row_id,
    )
    began = perf_counter()
    interrupted = False
    if system == "direct":
        state = direct(tools, request)
    elif system == "graph":
        graph = build_graph(tools, InMemorySaver())
        state = start(graph, request)
        interrupted = any(t.interrupts for t in graph.get_state(config(request.thread_id)).tasks)
    else:
        raise ValueError("Unknown comparator")
    elapsed = perf_counter() - began
    # Independent experimental measurement applied equally, outside either timed workflow.
    replay_started = perf_counter()
    replays = replay_accepted(tools, state)
    science = {k: state[k] for k in SCIENCE_KEYS if k in state}
    predicted = state.get("scoring_result", {}).get("predicted_class")
    cf = state.get("counterfactual_result", {})
    cf_status = state.get("counterfactual_status", "EXECUTION_FAILURE")
    explanation = state.get("explanation_result", {})
    return {
        "system": system,
        "source_row_id": row_id,
        "repetition": repetition,
        "predicted_class": predicted,
        "probability_bad": state.get("scoring_result", {}).get("probability_bad"),
        "counterfactual_status": cf_status,
        "candidates": cf.get("candidates", []),
        "accepted_replay_passes": replays,
        "measurement_replay_seconds": perf_counter() - replay_started,
        "science_sha256": object_hash(science),
        "explanation": explanation,
        "workflow_seconds": elapsed,
        "generator_seconds": sum(calls),
        "generator_calls": len(calls),
        "route_trace": state["route_trace"],
        "graph_node_visits": len(state["route_trace"]) if system == "graph" else None,
        "routing_correct": ("counterfactual" in state["route_trace"]) == (predicted == 1),
        "evidence_complete": all(k in state for k in SCIENCE_KEYS),
        "verification_passed": any(v["status"] == "PASS" for v in state["verification_findings"]),
        "interrupted": bool(interrupted),
        "workflow_status": state["workflow_status"],
        "retry_count": sum(state["retry_counts"].values()),
        "errors": [e["code"] for e in state["errors"]],
    }


def run_experiment(
    data: Path,
    root: Path,
    out: Path,
    *,
    trusted=False,
    settings: ExperimentConfig | None = None,
    tools_factory=None,
) -> dict:
    data, root, out = Path(data).resolve(), Path(root).resolve(), Path(out).resolve()
    settings = settings or ExperimentConfig()
    if not out.is_relative_to(root / "experiments") or out.exists():
        raise ValueError("Use a new output directory under <artifacts>/experiments")
    before = manifest(root, data)
    factory = tools_factory or (
        lambda: AuditTools(data, root, trusted=trusted, generator_factory=DiceGenerator)
    )
    initial = factory()
    # Obtain split IDs using the existing verified helper, then trusted intake.
    from creditaudit.explain import reconstruct_split

    _, holdout = reconstruct_split(data, json.loads((root / "metadata.json").read_text()))
    initial.intake({"source_row_id": int(holdout.index[0])})
    prediction, _ = score_holdout(initial.model, initial.holdout)
    actual = evaluate(
        initial.model,
        initial.holdout,
        load_german_credit(data).loc[initial.holdout.index, TARGET_COLUMN],
    )
    saved = json.loads((root / "metrics.json").read_text())
    if any(saved[k] != value for k, value in actual.items()):
        raise ValueError("Frozen baseline evaluation mismatch")
    shap = explain_cases(initial.model, initial.background, initial.holdout)
    rows = [int(i) for i in initial.holdout.index[: settings.max_cases]]
    out.mkdir(parents=True)
    records = []
    with (out / "cases.jsonl").open("x") as stream:
        for repetition in range(settings.repetitions):
            for pos, row_id in enumerate(rows):
                order = ("direct", "graph") if (pos + repetition) % 2 == 0 else ("graph", "direct")
                for system in order:
                    record = trial(system, row_id, repetition, factory)
                    records.append(record)
                    stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                    stream.flush()
                if (pos + 1) % 25 == 0:
                    print(
                        f"Repetition {repetition + 1}: {pos + 1}/{len(rows)} paired cases",
                        flush=True,
                    )
    after = manifest(root, data)
    if before != after:
        raise RuntimeError("Historical artifact mutation detected")
    summary = {
        "config": asdict(settings),
        "selection": "First holdout rows in original split order; no outcome selection",
        "selected_source_rows": rows,
        "holdout_n": len(prediction),
        "eligible_predicted_bad_holdout_n": int(sum(prediction == 1)),
        "model_metrics": actual,
        "settings": asdict(initial.settings),
        "provenance": initial.expected_provenance,
        "shap": {
            "cases": len(initial.holdout),
            "max_absolute_logit_residual": float(abs(shap.validation["logit_errors"]).max()),
            "max_absolute_probability_residual": float(
                abs(shap.validation["probability_errors"]).max()
            ),
        },
        "measurements": summarize(records),
        "fault_probes": probes(factory, int(initial.holdout.index[prediction == 0][0])),
        "fairness_context": initial.fairness({"provenance": initial.expected_provenance}),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
        },
        "timing_scope": "Serial counterbalanced pairs; fresh model load per trial; "
        "imports/process startup excluded. "
        "Graph compilation and InMemorySaver checkpoints included; SQLite, HTTP, UI and "
        "experimental replay excluded. Generator timing covers generate() only.",
        "artifact_integrity": {"before": before, "after": after, "unchanged": True},
        "cases_sha256": sha256_file(out / "cases.jsonl"),
        "limitations": [
            "Repeats reuse the same cases and seeds; not independent samples.",
            "No economic actionability, individual fairness or legal certification.",
            "Direct baseline retains normal SHAP and counterfactual validation.",
        ],
    }
    if manifest(root, data) != before:
        raise RuntimeError("Historical artifact mutation during fault probes")
    (out / "summary.json").write_text(canonical_json(summary))
    return summary
