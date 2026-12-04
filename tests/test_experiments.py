"""Experiment measurement and non-mutation tests, using synthetic scientific artifacts."""

import json

import pytest
from test_agent_tools import bundle as bundle
from test_agent_tools import eligible, toolset

from creditaudit.experiments.faults import probes
from creditaudit.experiments.metrics import summarize
from creditaudit.experiments.reporting import render
from creditaudit.experiments.runner import ExperimentConfig, manifest, run_experiment, trial


def test_equal_comparators_reproducible_without_touching_checkpoint(bundle):
    data, root = bundle
    old = root / "agentic/checkpoints.sqlite"
    old.parent.mkdir()
    old.write_bytes(b"historical-checkpoint-never-open")
    factory = lambda: toolset(bundle)  # noqa: E731
    before = manifest(root, data)
    result = run_experiment(
        data,
        root,
        root / "experiments",
        trusted=True,
        settings=ExperimentConfig(repetitions=2, max_cases=2),
        tools_factory=factory,
    )
    assert result["measurements"]["paired"]["scientific_equal"] == 4
    assert result["measurements"]["reproducibility"]["identical_across_repetitions"] == 4
    assert manifest(root, data) == before
    records = [json.loads(s) for s in (root / "experiments/cases.jsonl").read_text().splitlines()]
    assert len(records) == 8
    assert result["measurements"] == summarize(records)
    for repetition in (0, 1):
        assert {
            r["source_row_id"]
            for r in records
            if r["system"] == "direct" and r["repetition"] == repetition
        } == {
            r["source_row_id"]
            for r in records
            if r["system"] == "graph" and r["repetition"] == repetition
        }
    assert result["shap"]["cases"] == 20
    assert result["shap"]["max_absolute_logit_residual"] < 1e-6
    assert render(root / "experiments") == result["measurements"]
    assert (root / "experiments/workflow_runtime.png").stat().st_size > 0
    cases = root / "experiments/cases.jsonl"
    cases.write_text(cases.read_text() + "\n")
    with pytest.raises(ValueError, match="evidence changed"):
        render(root / "experiments")


def test_explicit_denominators_and_errors_are_not_no_solution(bundle):
    tools = toolset(bundle)
    row = eligible(tools, 1)
    records = [trial(system, row, 0, lambda: toolset(bundle)) for system in ("direct", "graph")]
    results = summarize(records)
    for system in ("direct", "graph"):
        assert results[system]["eligible_queries"] == 1
        assert results[system]["successful_queries"] == 0
        assert results[system]["coverage"] == 0
        assert results[system]["eligible_status_counts"] == {"NO_VALID_CANDIDATE": 1}

    class FailedGenerator:
        def generate(self, *args):
            raise RuntimeError("Injected generator failure")

    def factory():
        result = toolset(bundle)
        result.generator_factory = lambda *args: FailedGenerator()
        return result

    failures = [trial(system, row, 0, factory) for system in ("direct", "graph")]
    for record in failures:
        assert record["counterfactual_status"] == "EXECUTION_FAILURE"
        assert record["errors"] == ["COUNTERFACTUAL_GENERATION_ERROR"]
        assert not record["evidence_complete"]
    assert summarize(failures)["graph"]["eligible_status_counts"] == {"EXECUTION_FAILURE": 1}
    with pytest.raises(ValueError, match="same case"):
        summarize([*records[:1], {**records[1], "source_row_id": row + 1}])


def test_fault_probes_recovery_exhaustion_and_integrity_halt(bundle):
    tools = toolset(bundle)
    cases = probes(lambda: toolset(bundle), eligible(tools, 0))
    assert cases[0]["workflow_status"] == "REVIEW_REQUIRED"
    assert cases[0]["retry_counts"] == {"explanation": 1}
    assert cases[1]["workflow_status"] == "FAILED_REVIEW_REQUIRED"
    assert cases[1]["retry_counts"] == {"explanation": 1}
    assert cases[2]["workflow_status"] == "FAILED_REVIEW_REQUIRED"
    assert cases[2]["error_codes"] == ["SCORE_MISMATCH"]


@pytest.mark.parametrize("folder", ["", "agentic", "audit", "explain", "counterfactual"])
def test_cannot_overwrite_prior_phases(bundle, folder):
    data, root = bundle
    with pytest.raises(ValueError, match="new output"):
        run_experiment(data, root, root / folder)


@pytest.mark.parametrize("settings", [{"repetitions": 0}, {"repetitions": 6}, {"max_cases": 201}])
def test_bounded_config(settings):
    with pytest.raises(ValueError):
        ExperimentConfig(**settings)
