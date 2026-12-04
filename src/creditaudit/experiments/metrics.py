"""Explicit denominators; repeated trials are not additional independent cases."""

from collections import Counter

import numpy as np


def distribution(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "min": min(values),
        "max": max(values),
    }


def summarize(records: list[dict]) -> dict:
    result = {}
    for system in ("direct", "graph"):
        trials = [r for r in records if r["system"] == system]
        first = [r for r in trials if r["repetition"] == 0]
        eligible = [r for r in first if r["predicted_class"] == 1]
        successful = [r for r in eligible if r["counterfactual_status"] == "SUCCESS"]
        candidates = [c for r in eligible for c in r["candidates"]]
        accepted = [c for c in candidates if c["accepted"]]
        scored = [c for c in candidates if c.get("p_bad_after") is not None]
        result[system] = {
            "unique_cases": len(first),
            "trials": len(trials),
            "eligible_queries": len(eligible),
            "successful_queries": len(successful),
            "coverage": len(successful) / len(eligible) if eligible else None,
            "eligible_status_counts": dict(Counter(r["counterfactual_status"] for r in eligible)),
            "returned_candidates": len(candidates),
            "accepted_candidates": len(accepted),
            "rejected_candidates": len(candidates) - len(accepted),
            "returned_prediction_flips": sum(c["prediction_flip"] is True for c in scored),
            "scored_candidate_denominator": len(scored),
            "returned_policy_passes": sum(c["constraints_passed"] is True for c in candidates),
            "accepted_replay_passes": sum(r["accepted_replay_passes"] for r in first),
            "routing_correct_trials": sum(r["routing_correct"] for r in trials),
            "complete_evidence_trials": sum(r["evidence_complete"] for r in trials),
            "verification_pass_trials": sum(r["verification_passed"] for r in trials),
            "pending_interrupt_trials": sum(r["interrupted"] for r in trials),
            "retry_count": sum(r["retry_count"] for r in trials),
            "errors": dict(Counter(e for r in trials for e in r["errors"])),
            "workflow_seconds": distribution([r["workflow_seconds"] for r in trials]),
            "generator_seconds": distribution([r["generator_seconds"] for r in trials]),
        }
    pairs = {}
    for record in records:
        pairs.setdefault((record["source_row_id"], record["repetition"]), {})[record["system"]] = (
            record
        )
    if any(set(pair) != {"direct", "graph"} for pair in pairs.values()):
        raise ValueError("Comparators must contain exactly the same case/repetition pairs")
    result["paired"] = {
        "pairs": len(pairs),
        "scientific_equal": sum(
            p["direct"]["science_sha256"] == p["graph"]["science_sha256"] for p in pairs.values()
        ),
        "overhead_seconds": distribution(
            [
                p["graph"]["workflow_seconds"] - p["direct"]["workflow_seconds"]
                for p in pairs.values()
            ]
        ),
        "ratio_of_total_workflow_time": sum(
            r["workflow_seconds"] for r in records if r["system"] == "graph"
        )
        / sum(r["workflow_seconds"] for r in records if r["system"] == "direct"),
    }
    repeats = {}
    for r in records:
        repeats.setdefault((r["source_row_id"], r["system"]), set()).add(r["science_sha256"])
    result["reproducibility"] = {
        "case_system_groups": len(repeats),
        "identical_across_repetitions": sum(len(v) == 1 for v in repeats.values()),
    }
    return result
